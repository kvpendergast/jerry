import json

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

# Same red rule as tracker.py. Green and blue use the same margin.
MIN_PIXELS = 500


class ColorDetector(Node):
    def __init__(self):
        super().__init__('color_detector')
        self.create_subscription(Image, '/camera/image', self.on_image, 10)
        self.pub = self.create_publisher(String, '/detections', 10)

    def on_image(self, msg):
        if msg.encoding not in ('rgb8', 'bgr8'):
            self.get_logger().warn(
                f'unsupported encoding {msg.encoding}', throttle_duration_sec=2.0)
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        img = raw[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            img = img[:, :, ::-1]
        # int16 so a later channel comparison cannot wrap uint8.
        r = img[:, :, 0].astype(np.int16)
        g = img[:, :, 1].astype(np.int16)
        b = img[:, :, 2].astype(np.int16)

        masks = {
            'red': (r > 60) & (r > g + 30) & (r > b + 30),
            'green': (g > 60) & (g > r + 30) & (g > b + 30),
            'blue': (b > 60) & (b > r + 30) & (b > g + 30),
        }
        area = msg.width * msg.height
        detections = []
        for label, mask in masks.items():
            ys, xs = np.nonzero(mask)
            count = len(xs)
            if count < MIN_PIXELS:
                continue
            detections.append({
                'label': label,
                'x': round((xs.mean() / msg.width) * 2 - 1, 3),
                'y': round((ys.mean() / msg.height) * 2 - 1, 3),
                'size': round(count / area, 3),
            })

        self.pub.publish(String(data=json.dumps(detections)))
        labels = [item['label'] for item in detections]
        self.get_logger().info(f'saw: {labels}', throttle_duration_sec=1.0)


def main():
    rclpy.init()
    rclpy.spin(ColorDetector())
    rclpy.shutdown()
