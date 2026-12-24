import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

PAN_LIMIT = 1.222
TILT_LIMIT = 0.873
MAX_SPEED = 2.0
RATE = 50.0
PULSE_CENTER = 1500.0
PULSE_PER_RAD = 1000.0 / (math.pi / 2)


class ServoNode(Node):
    def __init__(self):
        super().__init__('servo_node')
        self.limits = {'pan': PAN_LIMIT, 'tilt': TILT_LIMIT}
        self.target = {'pan': 0.0, 'tilt': 0.0}
        self.current = {'pan': 0.0, 'tilt': 0.0}
        self.create_subscription(Float64, '/pan_cmd', lambda m: self.set_target('pan', m.data), 10)
        self.create_subscription(Float64, '/tilt_cmd', lambda m: self.set_target('tilt', m.data), 10)
        self.out = {
            'pan': self.create_publisher(Float64, '/servo/pan', 10),
            'tilt': self.create_publisher(Float64, '/servo/tilt', 10),
        }
        self.create_timer(1.0 / RATE, self.tick)
        self.get_logger().info('servo node started')

    def set_target(self, joint, angle):
        limit = self.limits[joint]
        self.target[joint] = max(-limit, min(limit, angle))

    def tick(self):
        step = MAX_SPEED / RATE
        for joint in ('pan', 'tilt'):
            diff = self.target[joint] - self.current[joint]
            self.current[joint] += max(-step, min(step, diff))
            self.out[joint].publish(Float64(data=self.current[joint]))
        pan_us = PULSE_CENTER + self.current['pan'] * PULSE_PER_RAD
        tilt_us = PULSE_CENTER + self.current['tilt'] * PULSE_PER_RAD
        self.get_logger().info(f'pan {pan_us:.0f}us  tilt {tilt_us:.0f}us', throttle_duration_sec=1.0)


def main():
    rclpy.init()
    rclpy.spin(ServoNode())
    rclpy.shutdown()
