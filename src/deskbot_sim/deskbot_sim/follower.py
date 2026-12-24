import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose


# Stay this far behind turtle1 so turtle2 never reaches it.
STANDOFF = 1.5


class Follower(Node):
    def __init__(self):
        super().__init__('follower')
        self.leader = None
        self.me = None
        self.create_subscription(Pose, '/turtle1/pose', self.on_leader, 10)
        self.create_subscription(Pose, '/turtle2/pose', self.on_me, 10)
        self.cmd = self.create_publisher(Twist, '/turtle2/cmd_vel', 10)
        self.create_timer(0.1, self.step)

    def on_leader(self, msg):
        self.leader = msg

    def on_me(self, msg):
        self.me = msg

    def step(self):
        if self.leader is None or self.me is None:
            return
        # Aim at a point behind the leader, and refuse to close inside STANDOFF.
        goal_x = self.leader.x - math.cos(self.leader.theta) * STANDOFF
        goal_y = self.leader.y - math.sin(self.leader.theta) * STANDOFF
        dx = goal_x - self.me.x
        dy = goal_y - self.me.y
        goal_distance = math.hypot(dx, dy)
        leader_distance = math.hypot(
            self.leader.x - self.me.x,
            self.leader.y - self.me.y,
        )
        target_angle = math.atan2(dy, dx)
        angle_error = math.atan2(
            math.sin(target_angle - self.me.theta),
            math.cos(target_angle - self.me.theta),
        )
        cmd = Twist()
        cmd.angular.z = 4.0 * angle_error
        # Slower than the leader, and zero inside the standoff, so it cannot catch up.
        if leader_distance > STANDOFF and goal_distance > 0.05:
            cmd.linear.x = min(1.0, 1.2 * goal_distance)
        self.cmd.publish(cmd)


def main():
    rclpy.init()
    node = Follower()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
