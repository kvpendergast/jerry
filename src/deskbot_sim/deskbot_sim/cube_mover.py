import math
import subprocess
import rclpy
from rclpy.node import Node


class CubeMover(Node):
    def __init__(self):
        super().__init__('cube_mover')
        self.t = 0.0
        self.create_timer(0.2, self.tick)

    def tick(self):
        self.t += 0.2
        y = 0.3 * math.sin(self.t * 0.5)
        z = 0.1 + 0.1 * math.sin(self.t * 0.3)
        req = f'name: "red_box", position: {{x: 0.5, y: {y:.3f}, z: {z:.3f}}}'
        subprocess.Popen([
            'gz', 'service', '-s', '/world/empty/set_pose',
            '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
            '--timeout', '300', '--req', req,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    rclpy.init()
    rclpy.spin(CubeMover())
    rclpy.shutdown()
