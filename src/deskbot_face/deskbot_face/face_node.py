"""Detect faces and publish embeddings.

Run this with the workspace venv on PATH. The console script uses
``/usr/bin/env python3``, so ``python3`` must be ``~/projects/ros2_ws/.venv``.

Activate, build, and run:

    python3 -m venv --system-site-packages ~/projects/ros2_ws/.venv
    source ~/projects/ros2_ws/.venv/bin/activate
    pip install -r ~/projects/ros2_ws/src/deskbot_face/requirements.txt
    pip install --no-deps insightface==2.1
    source /opt/ros/jazzy/setup.bash
    cd ~/projects/ros2_ws && colcon build --packages-select deskbot_face
    source ~/projects/ros2_ws/install/setup.bash
    ros2 run deskbot_face face_node

NumPy stays on 1.26. The venv is created with ``--system-site-packages`` so
``rclpy`` is the ROS one, and a NumPy 2 install would break that binary.
"""

import time
import warnings

import rclpy
from cv2 import FONT_HERSHEY_SIMPLEX, imdecode, imencode, putText, rectangle
from numpy import frombuffer, uint8
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from deskbot_interfaces.msg import Face, FaceArray
from insightface.app import FaceAnalysis

# Best effort, keep only the newest image. A reliable subscriber would not
# connect to the Pi camera, and a deeper queue would make us process stale frames.
SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class FaceNode(Node):
    def __init__(self) -> None:
        super().__init__('face_node')
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('min_score', 0.5)
        self.declare_parameter('model_name', 'buffalo_l')
        self.declare_parameter('det_size', 640)

        self._image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self._rate_hz = self.get_parameter('rate_hz').get_parameter_value().double_value
        self._min_score = self.get_parameter('min_score').get_parameter_value().double_value
        self._model_name = self.get_parameter('model_name').get_parameter_value().string_value
        self._det_size = self.get_parameter('det_size').get_parameter_value().integer_value
        if self._rate_hz <= 0.0:
            raise ValueError('rate_hz must be positive')

        started = time.perf_counter()
        # insightface still calls a NumPy API that warns on every face.
        warnings.filterwarnings('ignore', category=FutureWarning, module='insightface')
        # ctx_id < 0 selects CPU. providers keeps onnxruntime off the GPU.
        self._app = FaceAnalysis(
            name=self._model_name, providers=['CPUExecutionProvider'])
        self._app.prepare(ctx_id=-1, det_size=(self._det_size, self._det_size))
        load_s = time.perf_counter() - started
        self.get_logger().info(f'loaded {self._model_name} in {load_s:.2f} s')

        self._latest: CompressedImage | None = None
        self._frames = 0
        self._process_s = 0.0
        self._window_start = time.perf_counter()

        # /faces stays on the default reliable QoS so `ros2 topic echo` can see it.
        self._faces_pub = self.create_publisher(FaceArray, '/faces', 10)
        self._debug_pub = self.create_publisher(
            CompressedImage, '/faces/debug_image/compressed', SENSOR_QOS)
        # Callback only stores the message. The timer does the slow work, like
        # keeping a blocking call off the event that receives the next frame.
        self.create_subscription(
            CompressedImage, self._image_topic, self._on_image, SENSOR_QOS)
        self.create_timer(1.0 / self._rate_hz, self._on_timer)

    def _on_image(self, msg: CompressedImage) -> None:
        # Depth 1 already drops older frames. Replacing this reference drops
        # any frame the timer has not started yet.
        self._latest = msg

    def _on_timer(self) -> None:
        msg = self._latest
        if msg is None:
            self._maybe_log_rate()
            return
        # Single-threaded spin runs this to completion, so take the current
        # frame and let later callbacks replace _latest while we are busy.
        self._latest = None
        started = time.perf_counter()
        try:
            self._process(msg)
        except Exception as exc:  # noqa: BLE001 — keep the timer alive
            self.get_logger().error(f'frame failed: {exc}')
        elapsed = time.perf_counter() - started
        self._frames += 1
        self._process_s += elapsed
        self._maybe_log_rate()

    def _process(self, msg: CompressedImage) -> None:
        # cv_bridge is not used. The JPEG bytes are already in the message.
        encoded = frombuffer(msg.data, dtype=uint8)
        image = imdecode(encoded, 1)
        faces_msg = FaceArray()
        faces_msg.header = msg.header
        if image is None:
            self._faces_pub.publish(faces_msg)
            self.get_logger().warning('could not decode JPEG')
            return

        height, width = image.shape[:2]
        for detected in self._app.get(image):
            score = float(detected.det_score)
            if score < self._min_score:
                continue
            embedding = detected.normed_embedding
            if embedding is None or len(embedding) != 512:
                self.get_logger().warning('skipping a face with no 512-d embedding')
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in detected.bbox)
            x1 = min(max(x1, 0), width)
            x2 = min(max(x2, 0), width)
            y1 = min(max(y1, 0), height)
            y2 = min(max(y2, 0), height)
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0 or box_h <= 0:
                continue
            face = Face()
            face.x = x1
            face.y = y1
            face.width = box_w
            face.height = box_h
            face.score = score
            face.embedding = [float(value) for value in embedding]
            faces_msg.faces.append(face)
            rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            putText(
                image, f'{score:.2f}', (x1, max(y1 - 8, 12)),
                FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, 16)

        self._faces_pub.publish(faces_msg)
        ok, jpeg = imencode('.jpg', image)
        if not ok:
            self.get_logger().warning('could not encode debug JPEG')
            return
        debug = CompressedImage()
        debug.header = msg.header
        debug.format = 'jpeg'
        debug.data = jpeg.tobytes()
        self._debug_pub.publish(debug)

    def _maybe_log_rate(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._window_start
        if elapsed < 10.0:
            return
        fps = self._frames / elapsed
        mean_ms = (self._process_s / self._frames * 1000.0) if self._frames else 0.0
        self.get_logger().info(f'{fps:.2f} frames/s, {mean_ms:.1f} ms per frame')
        self._frames = 0
        self._process_s = 0.0
        self._window_start = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FaceNode()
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
