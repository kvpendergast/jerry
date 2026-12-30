"""Pi-side bringup for deskbot: camera + servo driver.

Usage (manual start):
  ros2 launch deskbot_bringup pi.launch.py

Starts camera_ros camera_node and deskbot_hw servo_node. The old boot service
(deskbot-servo.service) must be disabled, or two servo drivers will fight over
the PCA9685 board.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # Same settings as: ros2 run camera_ros camera_node --ros-args -p width:=640 -p height:=480 -p format:=BGR888
        Node(
            package='camera_ros',
            executable='camera_node',
            name='camera',
            output='screen',
            parameters=[{'width': 640, 'height': 480, 'format': 'BGR888',
                         'AfMode': 2}],  # 2 = continuous autofocus
        ),
        # Pan-tilt servo driver (PCA9685 over I2C)
        Node(
            package='deskbot_hw',
            executable='servo_node',
            name='servo_node',
            output='screen',
        ),
    ])
