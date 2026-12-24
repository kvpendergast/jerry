"""Publish one JPEG file as a stand-in for the Pi camera.

``face_node`` subscribes with sensor-data QoS (best effort, depth 1). A
reliable publisher would not connect to that subscription, so this node
publishes with the same QoS.

    source ~/projects/ros2_ws/.venv/bin/activate
    source /opt/ros/jazzy/setup.bash
    source ~/projects/ros2_ws/install/setup.bash
    ros2 run deskbot_face image_publisher --ros-args -p image_path:=/path/to/photo.jpg
"""

from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class ImagePublisher(Node):
    def __init__(self) -> None:
        super().__init__('image_publisher')
        self.declare_parameter('image_path', '')
        self.declare_parameter('topic', '/camera/image_raw/compressed')
        self.declare_parameter('rate_hz', 2.0)
        path = self.get_parameter('image_path').get_parameter_value().string_value
        topic = self.get_parameter('topic').get_parameter_value().string_value
        rate = self.get_parameter('rate_hz').get_parameter_value().double_value
        self._jpeg = b''
        if not path:
            self.get_logger().error('image_path is empty; not publishing')
        else:
            file_path = Path(path).expanduser()
            if not file_path.is_file():
                self.get_logger().error(f'image not found: {file_path}')
            else:
                self._jpeg = file_path.read_bytes()
                self.get_logger().info(
                    f'publishing {file_path} ({len(self._jpeg)} bytes) on {topic} at {rate:.1f} Hz')
        self._pub = self.create_publisher(CompressedImage, topic, SENSOR_QOS)
        if rate <= 0.0:
            raise ValueError('rate_hz must be positive')
        self.create_timer(1.0 / rate, self._on_timer)

    def _on_timer(self) -> None:
        if not self._jpeg:
            return
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        msg.format = 'jpeg'
        msg.data = self._jpeg
        self._pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ImagePublisher()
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
