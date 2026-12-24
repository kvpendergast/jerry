import json
import math
import os
import time

import rclpy
from rclpy.node import Node
from deskbot_interfaces.srv import Forget, ListObjects, WhereIs
from std_msgs.msg import Float64, String

# From urdf/head.urdf <horizontal_fov> and <image> width/height.
# From servo.py / tracker.py joint limits.
HORIZONTAL_FOV = 1.085
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
VERTICAL_FOV = 2.0 * math.atan(math.tan(HORIZONTAL_FOV / 2.0) / (IMAGE_WIDTH / IMAGE_HEIGHT))
PAN_LIMIT = 1.222
TILT_LIMIT = 0.873
# tracker.py: pan -= GAIN * err_x, tilt += GAIN * err_y.
# Detector x/y use the same center-zero normalization as that error.
PAN_SIGN = -1.0
TILT_SIGN = 1.0
SMOOTH = 0.4


def clamp(value, limit):
    return max(-limit, min(limit, value))


class Memory(Node):
    def __init__(self):
        super().__init__('memory')
        self.declare_parameter('memory_file', os.path.expanduser('~/.deskbot/memory.json'))
        self.path = os.path.expanduser(self.get_parameter('memory_file').value)
        self.store = {}
        self.pan = None
        self.tilt = None
        self.dirty = False
        self._load()

        self.create_subscription(String, '/detections', self.on_detections, 10)
        self.create_subscription(Float64, '/servo/pan', self.on_pan, 10)
        self.create_subscription(Float64, '/servo/tilt', self.on_tilt, 10)
        self.create_service(WhereIs, '/where_is', self.on_where_is)
        self.create_service(ListObjects, '/list_objects', self.on_list)
        self.create_service(Forget, '/forget', self.on_forget)
        self.pub = self.create_publisher(String, '/memory/objects', 10)
        self.create_timer(1.0, self.on_timer)

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, 'r', encoding='utf-8') as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                self.store = data
                self.get_logger().info(f'loaded {len(self.store)} object(s) from {self.path}')
        except (OSError, json.JSONDecodeError) as exc:
            self.get_logger().warn(f'ignoring corrupt memory file {self.path}: {exc}')
            self.store = {}

    def _write(self):
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as handle:
            json.dump(self.store, handle, indent=2)
            handle.write('\n')
        os.replace(tmp, self.path)
        self.dirty = False

    def on_pan(self, msg):
        self.pan = msg.data

    def on_tilt(self, msg):
        self.tilt = msg.data

    def on_detections(self, msg):
        if self.pan is None or self.tilt is None:
            return
        try:
            detections = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn('bad /detections json', throttle_duration_sec=1.0)
            return
        if not isinstance(detections, list):
            return
        best = {}
        for item in detections:
            if not isinstance(item, dict) or 'label' not in item:
                continue
            label = str(item['label']).strip().lower()
            size = float(item.get('size', 0.0))
            if label not in best or size > best[label]['size']:
                best[label] = item
        for label, item in best.items():
            pan = clamp(
                self.pan + PAN_SIGN * float(item['x']) * (HORIZONTAL_FOV / 2.0),
                PAN_LIMIT)
            tilt = clamp(
                self.tilt + TILT_SIGN * float(item['y']) * (VERTICAL_FOV / 2.0),
                TILT_LIMIT)
            now = time.time()
            previous = self.store.get(label)
            if previous is not None:
                pan = SMOOTH * pan + (1.0 - SMOOTH) * float(previous['pan'])
                tilt = SMOOTH * tilt + (1.0 - SMOOTH) * float(previous['tilt'])
                count = int(previous.get('seen_count', 0)) + 1
            else:
                count = 1
                self.get_logger().info(f'remembered {label} at pan={pan:.2f} tilt={tilt:.2f}')
            self.store[label] = {
                'pan': pan,
                'tilt': tilt,
                'size': float(item.get('size', 0.0)),
                'seen_at': now,
                'seen_count': count,
                'stale': False,
            }
            self.dirty = True

    def _seconds_ago(self, entry):
        return max(0.0, time.time() - float(entry['seen_at']))

    def on_where_is(self, request, response):
        label = request.label.strip().lower()
        entry = self.store.get(label)
        if entry is None:
            response.found = False
            response.pan = 0.0
            response.tilt = 0.0
            response.seconds_ago = 0.0
            return response
        response.found = True
        response.pan = float(entry['pan'])
        response.tilt = float(entry['tilt'])
        response.seconds_ago = self._seconds_ago(entry)
        return response

    def on_list(self, request, response):
        del request
        for label, entry in self.store.items():
            response.labels.append(label)
            response.pan.append(float(entry['pan']))
            response.tilt.append(float(entry['tilt']))
            response.seconds_ago.append(self._seconds_ago(entry))
        return response

    def on_forget(self, request, response):
        # Keep the pose so a later focus_on can try it first. stale means the
        # last search did not see this label there.
        label = request.label.strip().lower()
        entry = self.store.get(label)
        if entry is None:
            response.forgotten = False
            return response
        entry['stale'] = True
        self.dirty = True
        response.forgotten = True
        self.get_logger().info(f'marked {label} stale')
        return response

    def on_timer(self):
        if self.dirty:
            try:
                self._write()
            except OSError as exc:
                self.get_logger().warn(f'memory write failed: {exc}')
        snapshot = {}
        for label, entry in self.store.items():
            snapshot[label] = dict(entry)
            snapshot[label]['seconds_ago'] = self._seconds_ago(entry)
        self.pub.publish(String(data=json.dumps(snapshot)))


def main():
    rclpy.init()
    rclpy.spin(Memory())
    rclpy.shutdown()
