"""Resolve an attention request into one look point.

/attention_request says what to look at. This node stores source and
priority and logs them. Priority does not choose between requests yet;
the latest request replaces the stored one.

/look_at is geometry_msgs/PointStamped. While the target is visible the
frame_id is "camera_normalized" and x, y are -1..1. That point is
published only for a fresh /faces message (largest_face), a fresh
/people message (person), or once when a point request arrives. Its
stamp is the capture stamp, because the camera is on the head and the
pixel goes stale as soon as the head moves.

When a person, an unknown face, or a largest_face drops out of the
newest message, the state becomes searching. The 5 Hz timer then
publishes /look_at in the "head" frame: x is absolute pan, y is
absolute tilt, stamped now. Those angles are not clamped here.
gaze_node owns pan_limit and tilt_limit and clamps the head target.

A loss while tracking steps from the last /gaze/target_angle. Direction
is that angle's velocity, or how far it sits from the current head.
Neither axis having a direction goes straight to the small sweep.

A person, largest_face, or unknown request that is not in the first
fresh message after it scans instead: pan across +/- scan_pan_amplitude
at each tilt in scan_tilts, starting toward the nearer pan end, until
find_timeout_s. "point" never searches. A point request stays "done point".

/attention_status is "tracking <kind> <id>", "searching <kind> <id>",
"lost <kind> <id>", "idle", or "done point". unknown is the exception:
"searching unknown", "tracking unknown <track_id>", and "lost unknown".

"largest_face" uses /faces. "person" uses /people: id is a name,
person_id, or track id. "unknown" uses /people and locks the first
unfamiliar face (no person_id and no name). "object" stays unresolved.

    source /opt/ros/jazzy/setup.bash
    source ~/projects/ros2_ws/install/setup.bash
    ros2 run deskbot_attention attention_node
"""

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Float64, String
from deskbot_interfaces.msg import AttentionRequest, FaceArray, TrackedPersonArray

from deskbot_attention.control import (
    HEAD_FRAME,
    AttentionCommand,
    AttentionMachine,
    SearchConfig,
    face_stamp_is_stale,
    record_target_sample,
    step_attention,
)


class AttentionNode(Node):
    def __init__(self) -> None:
        super().__init__('attention_node')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('exit_burst_s', 1.0)
        self.declare_parameter('exit_step_rad', 0.3)
        self.declare_parameter('min_exit_speed', 0.05)
        self.declare_parameter('sweep_amplitude', 0.3)
        self.declare_parameter('search_timeout_s', 3.0)
        self.declare_parameter('scan_pan_amplitude', 1.2)
        self.declare_parameter('scan_tilts', [0.0, 0.2])
        self.declare_parameter('find_timeout_s', 10.0)

        self._faces = []
        self._people = []
        self._command = AttentionCommand()
        self._machine = AttentionMachine()
        self._status = ''
        self._last_face_ns = None
        self._last_people_ns = None
        # Capture stamps copied out of the message. (sec, nanosec) or None.
        self._face_stamp = None
        self._people_stamp = None
        self._pan = None
        self._tilt = None
        self._point_done = False

        self._look_pub = self.create_publisher(PointStamped, '/look_at', 10)
        self._status_pub = self.create_publisher(String, '/attention_status', 10)
        # Depth 10 is the default reliable queue, same as /faces from face_node.
        self.create_subscription(AttentionRequest, '/attention_request', self._on_request, 10)
        self.create_subscription(FaceArray, '/faces', self._on_faces, 10)
        self.create_subscription(TrackedPersonArray, '/people', self._on_people, 10)
        self.create_subscription(Float64, '/servo/pan', self._on_pan, 10)
        self.create_subscription(Float64, '/servo/tilt', self._on_tilt, 10)
        self.create_subscription(
            PointStamped, '/gaze/target_angle', self._on_target_angle, 10)
        # Status every tick. A head-frame search target is published here too.
        # A camera_normalized point is not: that pixel goes stale as the head moves.
        self.create_timer(0.2, self._on_status_timer)
        self.get_logger().info('attention node started, idle')

    def _int_param(self, name: str) -> int:
        return self.get_parameter(name).get_parameter_value().integer_value

    def _float_param(self, name: str) -> float:
        return self.get_parameter(name).get_parameter_value().double_value

    def _stamp_ns(self, stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _search_config(self) -> SearchConfig:
        # Read on each pass so `ros2 param set` applies without a restart.
        return SearchConfig(
            exit_burst_s=self._float_param('exit_burst_s'),
            exit_step_rad=self._float_param('exit_step_rad'),
            min_exit_speed=self._float_param('min_exit_speed'),
            sweep_amplitude=self._float_param('sweep_amplitude'),
            search_timeout_s=self._float_param('search_timeout_s'),
            scan_pan_amplitude=self._float_param('scan_pan_amplitude'),
            scan_tilts=self._scan_tilts(),
            find_timeout_s=self._float_param('find_timeout_s'),
        )

    def _scan_tilts(self) -> tuple:
        values = self.get_parameter('scan_tilts').get_parameter_value().double_array_value
        tilts = tuple(float(value) for value in values)
        if not tilts:
            return (0.0, 0.2)
        return tilts

    def _on_pan(self, msg: Float64) -> None:
        self._pan = float(msg.data)

    def _on_tilt(self, msg: Float64) -> None:
        self._tilt = float(msg.data)

    def _on_target_angle(self, msg: PointStamped) -> None:
        # Only the raw aim recorded while the target is still in frame.
        # A sample that arrives after the loss is the search, not the exit.
        if self._machine.phase != 'tracking':
            return
        stamp_s = self._stamp_ns(msg.header.stamp) * 1e-9
        record_target_sample(
            self._machine, stamp_s, float(msg.point.x), float(msg.point.y),
            self._search_config().history_s)

    def _on_faces(self, msg: FaceArray) -> None:
        stamp_ns = self._stamp_ns(msg.header.stamp)
        if face_stamp_is_stale(stamp_ns, self._last_face_ns):
            self.get_logger().info('ignoring stale /faces', throttle_duration_sec=5.0)
            return
        self._last_face_ns = stamp_ns
        self._face_stamp = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        self._faces = list(msg.faces)
        # Only largest_face is aimed from this frame. person and unknown
        # wait for /people.
        kind = (self._command.kind or '').strip()
        if kind == 'largest_face':
            self._apply('faces')

    def _on_people(self, msg: TrackedPersonArray) -> None:
        stamp_ns = self._stamp_ns(msg.header.stamp)
        if face_stamp_is_stale(stamp_ns, self._last_people_ns):
            self.get_logger().info('ignoring stale /people', throttle_duration_sec=5.0)
            return
        self._last_people_ns = stamp_ns
        self._people_stamp = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        self._people = list(msg.people)
        kind = (self._command.kind or '').strip()
        if kind in ('person', 'unknown'):
            self._apply('people')

    def _on_request(self, msg: AttentionRequest) -> None:
        # Latest request wins. priority is stored here and not compared.
        self._command = AttentionCommand(
            kind=msg.kind,
            id=msg.id,
            x=float(msg.x),
            y=float(msg.y),
            source=msg.source,
            priority=int(msg.priority),
        )
        self._point_done = False
        self.get_logger().info(
            f'request kind={msg.kind} id={msg.id} '
            f'source={msg.source} priority={msg.priority}')
        # Only a point is valid at the moment the request arrives.
        # A face target waits for the next fresh /faces or /people message.
        self._apply('request')
        if (msg.kind or '').strip() == 'point':
            self._point_done = True

    def _on_status_timer(self) -> None:
        self._apply('timer')

    def _apply(self, event: str) -> None:
        cycle = step_attention(
            self._machine,
            self._command,
            now_s=self._now_s(),
            event=event,
            faces=self._faces,
            people=self._people,
            point_done=self._point_done,
            config=self._search_config(),
            image_width=self._int_param('image_width'),
            image_height=self._int_param('image_height'),
            pan=self._pan,
            tilt=self._tilt,
        )
        if cycle.status != self._status:
            self._status = cycle.status
            self.get_logger().info(
                f'{cycle.status} source={cycle.source} priority={cycle.priority}')
            if cycle.note:
                self.get_logger().info(cycle.note, throttle_duration_sec=5.0)
        status = String()
        status.data = cycle.status
        self._status_pub.publish(status)
        if not cycle.publish_look or cycle.look_x is None or cycle.look_y is None:
            return
        look = PointStamped()
        look.header.frame_id = cycle.look_frame
        # Head goals are stamped now. A camera point keeps the capture
        # stamp, which is older than a head stamp from this same moment.
        if cycle.look_frame == HEAD_FRAME:
            look.header.stamp = self.get_clock().now().to_msg()
        else:
            capture = self._capture_stamp()
            if capture is None:
                look.header.stamp = self.get_clock().now().to_msg()
            else:
                look.header.stamp.sec = capture[0]
                look.header.stamp.nanosec = capture[1]
        look.point.x = float(cycle.look_x)
        look.point.y = float(cycle.look_y)
        look.point.z = 0.0
        self._look_pub.publish(look)

    def _capture_stamp(self):
        kind = (self._command.kind or '').strip()
        if kind in ('person', 'unknown'):
            return self._people_stamp
        if kind == 'largest_face':
            return self._face_stamp
        return None


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AttentionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
