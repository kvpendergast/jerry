"""Deskbot brain: Grok on the xAI API, not an OpenAI model.

The HTTP client is the Python standard library. Requests go to
https://api.x.ai/v1/chat/completions. The key is XAI_API_KEY, from the
process environment or from a gitignored .env file (see _load_env). The ROS
parameter `model` defaults to grok-4.3, the general-purpose model named on
docs.x.ai (override it if you want another Grok id such as grok-4.7). No key
is written to the log.

A slow HTTP call must not run inside the rclpy subscription callback, or the
node stops processing anything else until Grok answers. /voice_cmd only
enqueues the text. A worker thread does the tool loop. Service clients live
in a ReentrantCallbackGroup and the node is spun with MultiThreadedExecutor,
so call_async futures still complete while the worker waits.
"""

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from deskbot_interfaces.action import FocusOn
from deskbot_interfaces.srv import ListObjects, WhereIs
from std_msgs.msg import Float64, String

# Joint limits copied from servo.py so the prompt matches the real head.
PAN_LIMIT = 1.222
TILT_LIMIT = 0.873
API_URL = 'https://api.x.ai/v1/chat/completions'
MAX_TOOL_ROUNDS = 5
HTTP_TIMEOUT = 30
SERVICE_TIMEOUT = 2.5
FOCUS_TIMEOUT = 60.0
# Fixed paths, not the colcon install tree. The install copy of this file
# does not sit next to the secret.
ENV_FILES = (
    os.path.expanduser('~/projects/ros2_ws/.env'),
    os.path.expanduser('~/projects/ros2_ws/src/deskbot_sim/.env'),
)


def _load_env():
    """Fill missing variables from a .env file. An existing export wins."""
    for path in ENV_FILES:
        if not os.path.isfile(path):
            continue
        with open(path, encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                # An empty export must not hide the value in the file.
                if key and not os.environ.get(key, '').strip():
                    os.environ[key] = value

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'where_is',
            'description': 'Last remembered pan/tilt for a color label, in radians.',
            'parameters': {
                'type': 'object',
                'properties': {'label': {'type': 'string'}},
                'required': ['label'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_objects',
            'description': 'Every color the robot remembers, with pan, tilt, and seconds_ago.',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'look_at',
            'description': 'Hold tracking and point the head at a pan/tilt pose in radians.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'pan': {'type': 'number'},
                    'tilt': {'type': 'number'},
                },
                'required': ['pan', 'tilt'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'follow',
            'description': 'Tell the tracker to follow a color label.',
            'parameters': {
                'type': 'object',
                'properties': {'label': {'type': 'string'}},
                'required': ['label'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'focus_on',
            'description': (
                'Find a color, confirm it is in the camera, center it, and keep following it. '
                'Use this for where-is, look-at, find, and show-me commands.'
            ),
            'parameters': {
                'type': 'object',
                'properties': {'label': {'type': 'string'}},
                'required': ['label'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'stop_following',
            'description': 'Tell the tracker to hold so it stops publishing pan and tilt.',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
]


class Brain(Node):
    def __init__(self):
        super().__init__('brain')
        # grok-4.3: docs.x.ai general-purpose Grok as of the model list read for this change.
        self.declare_parameter('model', 'grok-4.3')
        self.model = self.get_parameter('model').get_parameter_value().string_value
        _load_env()
        self.api_key = os.environ.get('XAI_API_KEY', '').strip()
        self.group = ReentrantCallbackGroup()
        self.commands = queue.Queue()
        self.busy = False
        self.where_is = self.create_client(WhereIs, '/where_is', callback_group=self.group)
        self.list_objects = self.create_client(ListObjects, '/list_objects', callback_group=self.group)
        self.pan_pub = self.create_publisher(Float64, '/pan_cmd', 10)
        self.tilt_pub = self.create_publisher(Float64, '/tilt_cmd', 10)
        self.focus_pub = self.create_publisher(String, '/focus', 10)
        self.reply_pub = self.create_publisher(String, '/brain_reply', 10)
        self.status_pub = self.create_publisher(String, '/brain_status', 10)
        self.focus_on_client = ActionClient(
            self, FocusOn, '/focus_on', callback_group=self.group)
        self.create_subscription(
            String, '/voice_cmd', self.on_command, 10, callback_group=self.group)
        if not self.api_key:
            self.get_logger().error(
                'XAI_API_KEY is not set. Brain will stay up and reply that it cannot answer.')
        else:
            self.get_logger().info(f'brain using Grok model {self.model}')
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()

    def on_command(self, msg):
        if self.busy:
            self._reply('I am still working on the previous command.')
            return
        if not self.api_key:
            self._reply('Brain is running but XAI_API_KEY is not set, so I cannot answer.')
            return
        self.busy = True
        self.commands.put(msg.data)

    def _reply(self, text):
        self.get_logger().info(text)
        self.reply_pub.publish(String(data=text))

    def _worker(self):
        while rclpy.ok():
            try:
                text = self.commands.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._handle(text)
            except Exception as exc:  # noqa: BLE001 — surface any failure as a reply
                self._reply(f'Brain error: {exc}')
            finally:
                self.busy = False

    def _handle(self, text):
        system = (
            'You are the brain of a small pan-tilt desk robot. '
            'Use tools to look up remembered objects and to move the head. '
            f'Angles are radians. Pan is left/right within ±{PAN_LIMIT}, '
            f'tilt is up/down within ±{TILT_LIMIT}. '
            'For "where is X", "look at X", "find X", or "show me X", you must call '
            'focus_on with that label. Do not only call where_is or look_at and then '
            'claim you found it. Say you found X, or that you are looking at X, only if '
            'focus_on returned found=true. If found=false, say you could not find it '
            'and use the tool message. Do not invent a sighting. '
            'After a successful focus_on, give a short spoken confirmation that you '
            'found the object and have it in view. '
            'Use where_is or list_objects when the user is asking about memory and not '
            'asking you to look, for example "what colors do you remember?" or '
            '"when did you last see red?". '
            'Use look_at only for an explicit angle or direction, not as a substitute '
            'for finding an object. follow and stop_following are for starting or '
            'stopping tracking when the user is already looking at something. '
            'If where_is returns found=false, say you have not seen that object yet '
            'and do not invent a pose. '
            'After look_at or follow, give a short spoken-style confirmation, '
            'including seconds_ago when you have it.'
        )
        messages = [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': text},
        ]
        for _ in range(MAX_TOOL_ROUNDS):
            message = self._complete(messages)
            tool_calls = message.get('tool_calls') or []
            if not tool_calls:
                content = message.get('content') or ''
                self._reply(content if content else '(empty reply)')
                return
            messages.append({
                'role': 'assistant',
                'content': message.get('content') or '',
                'tool_calls': tool_calls,
            })
            for call in tool_calls:
                name = call.get('function', {}).get('name', '')
                raw_args = call.get('function', {}).get('arguments') or '{}'
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}
                result = self._run_tool(name, args if isinstance(args, dict) else {})
                messages.append({
                    'role': 'tool',
                    'tool_call_id': call.get('id', name),
                    'content': json.dumps(result),
                })
        self._reply('I hit the tool-call limit before I could finish.')

    def _complete(self, messages):
        body = json.dumps({
            'model': self.model,
            'messages': messages,
            'tools': TOOLS,
            'temperature': 0.2,
        }).encode('utf-8')
        request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                payload = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')[:300]
            raise RuntimeError(f'Grok HTTP {exc.code}: {detail}') from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f'Grok request failed: {exc.reason}') from exc
        choices = payload.get('choices') or []
        if not choices:
            raise RuntimeError(f'Grok returned no choices: {payload}')
        return choices[0].get('message') or {}

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=SERVICE_TIMEOUT):
            return None
        future = client.call_async(request)
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while not future.done():
            if time.monotonic() > deadline:
                return None
            time.sleep(0.02)
        return future.result()

    def _publish_focus(self, payload):
        self.focus_pub.publish(String(data=json.dumps(payload)))

    def _run_tool(self, name, args):
        if name == 'where_is':
            request = WhereIs.Request()
            request.label = str(args.get('label', ''))
            result = self._call(self.where_is, request)
            if result is None:
                return {'error': 'service timeout'}
            if not result.found:
                return {'found': False}
            return {
                'found': True,
                'pan': result.pan,
                'tilt': result.tilt,
                'seconds_ago': result.seconds_ago,
            }
        if name == 'list_objects':
            result = self._call(self.list_objects, ListObjects.Request())
            if result is None:
                return {'error': 'service timeout'}
            objects = []
            for index, label in enumerate(result.labels):
                objects.append({
                    'label': label,
                    'pan': result.pan[index],
                    'tilt': result.tilt[index],
                    'seconds_ago': result.seconds_ago[index],
                })
            return {'objects': objects}
        if name == 'look_at':
            pan = float(args.get('pan', 0.0))
            tilt = float(args.get('tilt', 0.0))
            self._publish_focus({'mode': 'hold'})
            self.pan_pub.publish(Float64(data=pan))
            self.tilt_pub.publish(Float64(data=tilt))
            return {'ok': True, 'pan': pan, 'tilt': tilt}
        if name == 'follow':
            label = str(args.get('label', '')).strip().lower()
            self._publish_focus({'mode': 'follow', 'label': label})
            return {'ok': True, 'mode': 'follow', 'label': label}
        if name == 'stop_following':
            self._publish_focus({'mode': 'hold'})
            return {'ok': True, 'mode': 'hold'}
        if name == 'focus_on':
            return self._focus_on(str(args.get('label', '')).strip().lower())
        return {'error': f'unknown tool {name}'}

    def _status(self, text):
        self.get_logger().info(text)
        self.status_pub.publish(String(data=text))

    def _wait_future(self, future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def _focus_on(self, label):
        if not label:
            return {'error': 'empty label'}
        if not self.focus_on_client.wait_for_server(timeout_sec=2.0):
            return {'error': 'focus action server not available'}
        goal = FocusOn.Goal()
        goal.label = label

        def on_feedback(feedback):
            self._status(f'focus_on {label}: {feedback.feedback.state}')

        send_future = self.focus_on_client.send_goal_async(goal, feedback_callback=on_feedback)
        if not self._wait_future(send_future, FOCUS_TIMEOUT):
            return {'error': 'focus_on timed out'}
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return {'error': 'focus_on goal rejected'}
        result_future = goal_handle.get_result_async()
        if not self._wait_future(result_future, FOCUS_TIMEOUT):
            goal_handle.cancel_goal_async()
            return {'error': 'focus_on timed out'}
        wrapped = result_future.result()
        if wrapped is None:
            return {'error': 'focus_on returned no result'}
        result = wrapped.result
        return {
            'found': bool(result.found),
            'pan': result.pan,
            'tilt': result.tilt,
            'message': result.message,
        }


def main():
    rclpy.init()
    node = Brain()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
