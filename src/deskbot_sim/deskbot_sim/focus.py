"""Find a color, confirm it is in the camera, and leave the tracker following it.

/focus_on is a ROS action: a long job with progress and cancel, like a Promise
that emits progress events and can be aborted. /focus is a different thing,
a fire-and-forget topic that only tells the tracker to follow or hold.

The execute callback is the async job. Subscriptions are event handlers that
only store the latest message. A single-threaded executor would be like
awaiting that job on the only event loop, so those handlers could not run.
This node uses MultiThreadedExecutor and one ReentrantCallbackGroup, and the
job waits in 50 ms slices.
"""

import json
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from deskbot_interfaces.action import FocusOn
from deskbot_interfaces.srv import Forget, WhereIs
from std_msgs.msg import Float64, String

# servo.py / tracker.py joint limit. urdf/head.urdf horizontal_fov.
PAN_LIMIT = 1.222
HORIZONTAL_FOV = 1.085
SEARCH_STEP = min(0.6, max(0.3, 0.6 * HORIZONTAL_FOV))

SETTLE_TOLERANCE = 0.02
SETTLE_TIMEOUT = 3.0
SEARCH_SETTLE_TIMEOUT = 1.5
CONFIRM_WINDOW = 1.5
CONFIRM_FRAMES = 3
CENTER_TOLERANCE = 0.05
CENTER_HOLD = 0.5
CENTER_TIMEOUT = 4.0
SEARCH_WATCH = 0.6
SLICE = 0.05
SERVICE_TIMEOUT = 2.5


class Focus(Node):
    def __init__(self):
        super().__init__('focus')
        self.group = ReentrantCallbackGroup()
        self.detections = []
        self.det_seq = 0
        self.pan = None
        self.tilt = None
        self.ticket = 0
        self.executing = 0
        self.ticket_lock = threading.Lock()
        self.create_subscription(
            String, '/detections', self.on_detections, 10, callback_group=self.group)
        self.create_subscription(
            Float64, '/servo/pan', self.on_pan, 10, callback_group=self.group)
        self.create_subscription(
            Float64, '/servo/tilt', self.on_tilt, 10, callback_group=self.group)
        self.where_is = self.create_client(WhereIs, '/where_is', callback_group=self.group)
        self.forget = self.create_client(Forget, '/forget', callback_group=self.group)
        self.focus_pub = self.create_publisher(String, '/focus', 10)
        self.pan_pub = self.create_publisher(Float64, '/pan_cmd', 10)
        self.tilt_pub = self.create_publisher(Float64, '/tilt_cmd', 10)
        self.server = ActionServer(
            self,
            FocusOn,
            '/focus_on',
            execute_callback=self.execute,
            goal_callback=self.on_goal,
            handle_accepted_callback=self.on_accepted,
            cancel_callback=self.on_cancel,
            callback_group=self.group,
        )

    def on_detections(self, msg):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            payload = []
        self.detections = payload if isinstance(payload, list) else []
        self.det_seq += 1

    def on_pan(self, msg):
        self.pan = msg.data

    def on_tilt(self, msg):
        self.tilt = msg.data

    def on_goal(self, goal):
        if not goal.label.strip():
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_accepted(self, goal_handle):
        # Stamp the goal here, where we have the handle, so a newer goal can
        # preempt this one even if the two execute callbacks overlap.
        with self.ticket_lock:
            self.ticket += 1
            goal_handle.deskbot_ticket = self.ticket
            busy = self.executing > 0
        if busy:
            self.get_logger().info(
                f'preempting focus_on for {goal_handle.request.label.strip()}')
        goal_handle.execute()

    def on_cancel(self, goal_handle):
        del goal_handle
        return CancelResponse.ACCEPT

    def blob(self, label):
        best = None
        for item in self.detections:
            if not isinstance(item, dict):
                continue
            if str(item.get('label', '')).strip().lower() != label:
                continue
            if best is None or float(item.get('size', 0.0)) > float(best.get('size', 0.0)):
                best = item
        return best

    def publish_focus_mode(self, payload):
        self.focus_pub.publish(String(data=json.dumps(payload)))

    def hold(self):
        self.publish_focus_mode({'mode': 'hold'})

    def follow(self, label):
        self.publish_focus_mode({'mode': 'follow', 'label': label})

    def command(self, pan, tilt):
        self.pan_pub.publish(Float64(data=float(pan)))
        self.tilt_pub.publish(Float64(data=float(tilt)))

    def feedback(self, goal_handle, label, state):
        self.get_logger().info(f'focus_on {label}: {state}')
        message = FocusOn.Feedback()
        message.state = state
        goal_handle.publish_feedback(message)

    def angles(self):
        return (
            0.0 if self.pan is None else float(self.pan),
            0.0 if self.tilt is None else float(self.tilt),
        )

    def fill(self, result, found, message):
        pan, tilt = self.angles()
        result.found = found
        result.pan = pan
        result.tilt = tilt
        result.message = message
        return result

    def stopped(self, goal_handle, ticket):
        if goal_handle.is_cancel_requested:
            return 'cancel'
        if ticket != self.ticket:
            return 'preempt'
        return None

    def wait_slice(self, goal_handle, ticket, predicate, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reason = self.stopped(goal_handle, ticket)
            if reason:
                return reason
            if predicate():
                return 'ok'
            time.sleep(SLICE)
        return 'timeout'

    def settled(self, pan, tilt):
        if self.pan is None or self.tilt is None:
            return False
        return (
            abs(self.pan - pan) <= SETTLE_TOLERANCE
            and abs(self.tilt - tilt) <= SETTLE_TOLERANCE
        )

    def move_to(self, goal_handle, ticket, label, pan, tilt, timeout):
        self.hold()
        self.command(pan, tilt)

        def ready():
            if self.blob(label) is not None:
                return True
            return self.settled(pan, tilt)

        return self.wait_slice(goal_handle, ticket, ready, timeout)

    def confirm(self, goal_handle, ticket, label):
        streak = 0
        seen_seq = self.det_seq
        deadline = time.monotonic() + CONFIRM_WINDOW
        while time.monotonic() < deadline:
            reason = self.stopped(goal_handle, ticket)
            if reason:
                return reason
            if self.det_seq != seen_seq:
                seen_seq = self.det_seq
                if self.blob(label) is not None:
                    streak += 1
                    if streak >= CONFIRM_FRAMES:
                        return 'ok'
                else:
                    streak = 0
            time.sleep(SLICE)
        return 'miss'

    def center(self, goal_handle, ticket, label):
        self.follow(label)
        held_since = None
        seen = False
        deadline = time.monotonic() + CENTER_TIMEOUT
        while time.monotonic() < deadline:
            reason = self.stopped(goal_handle, ticket)
            if reason:
                return reason
            item = self.blob(label)
            now = time.monotonic()
            if item is None:
                held_since = None
            else:
                seen = True
                if abs(float(item['x'])) <= CENTER_TOLERANCE and abs(float(item['y'])) <= CENTER_TOLERANCE:
                    if held_since is None:
                        held_since = now
                    if now - held_since >= CENTER_HOLD:
                        return 'centered'
                else:
                    held_since = None
            time.sleep(SLICE)
        if seen and self.blob(label) is not None:
            return 'in_view'
        return 'lost'

    def search(self, goal_handle, ticket, label):
        self.hold()
        _, tilt = self.angles()
        pan = -PAN_LIMIT
        points = []
        while pan < PAN_LIMIT:
            points.append(pan)
            pan += SEARCH_STEP
        points.append(PAN_LIMIT)
        for waypoint in points:
            status = self.move_to(
                goal_handle, ticket, label, waypoint, tilt, SEARCH_SETTLE_TIMEOUT)
            if status in ('cancel', 'preempt'):
                return status
            if self.blob(label) is not None or status == 'ok' and self.blob(label) is not None:
                return 'found'
            watch = self.wait_slice(
                goal_handle, ticket, lambda: self.blob(label) is not None, SEARCH_WATCH)
            if watch in ('cancel', 'preempt'):
                return watch
            if watch == 'ok':
                return 'found'
        return 'miss'

    def finish_stop(self, goal_handle, result, kind, message):
        self.hold()
        self.fill(result, False, message)
        if kind == 'cancel':
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def mark_stale(self, label):
        if not self.forget.wait_for_service(timeout_sec=0.5):
            self.get_logger().warn(f'memory entry for {label} may be stale')
            return
        request = Forget.Request()
        request.label = label
        future = self.forget.call_async(request)
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while not future.done() and time.monotonic() < deadline:
            time.sleep(SLICE)

    def recall(self, label):
        if not self.where_is.wait_for_service(timeout_sec=SERVICE_TIMEOUT):
            self.get_logger().error('where_is unavailable, searching instead')
            return None
        request = WhereIs.Request()
        request.label = label
        future = self.where_is.call_async(request)
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while not future.done():
            if time.monotonic() > deadline:
                self.get_logger().error('where_is timed out, searching instead')
                return None
            time.sleep(SLICE)
        result = future.result()
        if result is None or not result.found:
            return None
        return result.pan, result.tilt

    def execute(self, goal_handle):
        label = goal_handle.request.label.strip().lower()
        ticket = goal_handle.deskbot_ticket
        result = FocusOn.Result()
        with self.ticket_lock:
            self.executing += 1
        try:
            return self._execute(goal_handle, label, ticket, result)
        finally:
            with self.ticket_lock:
                self.executing -= 1

    def _execute(self, goal_handle, label, ticket, result):
        self.feedback(goal_handle, label, 'recalling')
        pose = self.recall(label)
        remembered = pose is not None
        if self.stopped(goal_handle, ticket):
            kind = self.stopped(goal_handle, ticket)
            text = 'canceled' if kind == 'cancel' else 'preempted'
            return self.finish_stop(goal_handle, result, kind, text)

        if pose is not None:
            self.feedback(goal_handle, label, 'moving')
            status = self.move_to(goal_handle, ticket, label, pose[0], pose[1], SETTLE_TIMEOUT)
            if status in ('cancel', 'preempt'):
                text = 'canceled' if status == 'cancel' else 'preempted'
                return self.finish_stop(goal_handle, result, status, text)
            self.feedback(goal_handle, label, 'confirming')
            confirmed = self.confirm(goal_handle, ticket, label)
            if confirmed in ('cancel', 'preempt'):
                text = 'canceled' if confirmed == 'cancel' else 'preempted'
                return self.finish_stop(goal_handle, result, confirmed, text)
            if confirmed != 'ok':
                self.get_logger().info(f'{label} was not at the remembered pose')
                pose = None

        if pose is None:
            self.feedback(goal_handle, label, 'searching')
            found = self.search(goal_handle, ticket, label)
            if found in ('cancel', 'preempt'):
                text = 'canceled' if found == 'cancel' else 'preempted'
                return self.finish_stop(goal_handle, result, found, text)
            if found != 'found':
                self.mark_stale(label)
                self.hold()
                reason = (
                    'not found during search' if remembered
                    else 'not in memory and not found during search')
                self.fill(result, False, reason)
                goal_handle.succeed()
                return result

        self.feedback(goal_handle, label, 'centering')
        centered = self.center(goal_handle, ticket, label)
        if centered in ('cancel', 'preempt'):
            text = 'canceled' if centered == 'cancel' else 'preempted'
            return self.finish_stop(goal_handle, result, centered, text)
        if centered == 'lost':
            self.feedback(goal_handle, label, 'searching')
            found = self.search(goal_handle, ticket, label)
            if found in ('cancel', 'preempt'):
                text = 'canceled' if found == 'cancel' else 'preempted'
                return self.finish_stop(goal_handle, result, found, text)
            if found != 'found':
                self.mark_stale(label)
                self.hold()
                self.fill(result, False, 'not found during search')
                goal_handle.succeed()
                return result
            centered = self.center(goal_handle, ticket, label)
            if centered in ('cancel', 'preempt'):
                text = 'canceled' if centered == 'cancel' else 'preempted'
                return self.finish_stop(goal_handle, result, centered, text)
            if centered == 'lost':
                self.mark_stale(label)
                self.hold()
                self.fill(result, False, 'not found during search')
                goal_handle.succeed()
                return result

        if centered == 'centered':
            message = f'centered on {label}'
        else:
            message = f'{label} is in view but not fully centered'
        self.fill(result, True, message)
        goal_handle.succeed()
        return result


def main():
    rclpy.init()
    node = Focus()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
