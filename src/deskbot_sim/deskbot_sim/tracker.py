import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

PAN_LIMIT = 1.222
TILT_LIMIT = 0.873
GAIN = 0.1


class RedTracker(Node):
    """Follow one labeled blob from /detections. /focus can hand the head to the brain."""

    def __init__(self):
        super().__init__('red_tracker')
        self.declare_parameter('target', 'red')
        self.mode = 'follow'
        self.target = self.get_parameter('target').get_parameter_value().string_value
        self.pan = 0.0
        self.tilt = 0.0
        self.create_subscription(String, '/detections', self.on_detections, 10)
        self.create_subscription(String, '/focus', self.on_focus, 10)
        self.pan_pub = self.create_publisher(Float64, '/pan_cmd', 10)
        self.tilt_pub = self.create_publisher(Float64, '/tilt_cmd', 10)

    def on_focus(self, msg):
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f'bad /focus json: {msg.data}')
            return
        mode = command.get('mode')
        if mode == 'hold':
            self.mode = 'hold'
            self.get_logger().info('focus hold')
            return
        if mode == 'follow':
            label = str(command.get('label', '')).strip().lower()
            if not label:
                self.get_logger().warn('follow focus missing label')
                return
            self.mode = 'follow'
            self.target = label
            self.get_logger().info(f'focus follow {label}')
            return
        self.get_logger().warn(f'unknown focus mode {mode}')

    def on_detections(self, msg):
        if self.mode != 'follow':
            self.get_logger().info('holding (focus hold)', throttle_duration_sec=1.0)
            return
        try:
            detections = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        chosen = None
        for item in detections if isinstance(detections, list) else []:
            if str(item.get('label', '')).strip().lower() != self.target:
                continue
            if chosen is None or float(item.get('size', 0.0)) > float(chosen.get('size', 0.0)):
                chosen = item
        if chosen is None:
            # Same as the old tracker: no blob means keep the last command.
            self.get_logger().info(
                f'{self.target} not in view (holding)', throttle_duration_sec=1.0)
            return

        err_x = float(chosen['x'])
        err_y = float(chosen['y'])
        self.pan -= GAIN * err_x
        self.tilt += GAIN * err_y
        self.pan = max(-PAN_LIMIT, min(PAN_LIMIT, self.pan))
        self.tilt = max(-TILT_LIMIT, min(TILT_LIMIT, self.tilt))
        self.get_logger().info(
            f'target={self.target} size={float(chosen.get("size", 0.0)):.3f} '
            f'err=({err_x:.2f},{err_y:.2f}) pan={self.pan:.2f} tilt={self.tilt:.2f}',
            throttle_duration_sec=1.0)
        self.pan_pub.publish(Float64(data=self.pan))
        self.tilt_pub.publish(Float64(data=self.tilt))


def main():
    rclpy.init()
    rclpy.spin(RedTracker())
    rclpy.shutdown()
