import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose

# Inset loop so turtle1 keeps moving and stays off the turtlesim walls.
WAYPOINTS = ((2.0, 2.0), (9.0, 2.0), (9.0, 9.0), (2.0, 9.0))


class Leader(Node):
    def __init__(self):
        super().__init__('leader')
        self.pose = None
        self.waypoint = 0
        self.create_subscription(Pose, '/turtle1/pose', self.on_pose, 10)
        self.cmd = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        self.create_timer(0.1, self.step)

    def on_pose(self, msg):
        self.pose = msg

    def step(self):
        cmd = Twist()
        if self.pose is None:
            self.cmd.publish(cmd)
            return
        target_x, target_y = WAYPOINTS[self.waypoint]
        dx = target_x - self.pose.x
        dy = target_y - self.pose.y
        if math.hypot(dx, dy) < 0.4:
            self.waypoint = (self.waypoint + 1) % len(WAYPOINTS)
            target_x, target_y = WAYPOINTS[self.waypoint]
            dx = target_x - self.pose.x
            dy = target_y - self.pose.y
        target_angle = math.atan2(dy, dx)
        angle_error = math.atan2(
            math.sin(target_angle - self.pose.theta),
            math.cos(target_angle - self.pose.theta),
        )
        # Keep a forward speed even while turning so the leader never stops.
        cmd.linear.x = 1.6
        cmd.angular.z = 3.0 * angle_error
        self.cmd.publish(cmd)


def main():
    rclpy.init()
    node = Leader()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
