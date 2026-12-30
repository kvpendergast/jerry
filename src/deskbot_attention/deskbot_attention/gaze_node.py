"""Aim the camera head at one look target.

/look_at is a geometry_msgs/PointStamped. Two frames are accepted.
"camera_normalized": x and y are -1..1 in the image, center 0, 0.
The header stamp is when that picture was taken. Gaze reads the head
pose at that time from a short /servo/pan and /servo/tilt history,
adds the angle offset for the point, and moves there.
"head": x is absolute pan in radians and y is absolute tilt, the same
convention as /servo/pan and /servo/tilt. Any other frame is logged
once and ignored. There is no TF yet.

Gaze holds one target. A new /look_at replaces it. A stamp is stale
only against the previous stamp of the same frame, so a camera capture
stamp can be older than a head target and still be accepted.

A 50 Hz timer moves each axis toward its goal with a velocity and
acceleration limit. Camera targets use a hysteresis deadband so a still
face does not twitch the head. Head targets (search) use the same
trajectory and no deadband. /pan_cmd and /tilt_cmd are published only
when the command actually changes.

Every camera_normalized conversion also publishes /gaze/target_angle.
That point is the raw pan and tilt, before smoothing and before the
deadband decides to hold the goal. frame_id is "head". The stamp is
the photo's capture stamp. Head-frame search targets are not republished
there. Attention reads it to see where the person went while the head
was still inside the deadband.

/servo/pan and /servo/tilt are the head's current angles from the Pi.
The Pi servo_node clamps and rate-limits commands; this file does not
talk to the hardware.

Nothing is published until both servo positions have arrived. A pan
reading alone is not enough, because a tilt command of 0 would move
the head before we know where it is.

    source /opt/ros/jazzy/setup.bash
    source ~/projects/ros2_ws/install/setup.bash
    ros2 run deskbot_attention gaze_node
"""

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Float64

from deskbot_attention.control import (
    CAMERA_FRAME,
    HEAD_FRAME,
    GazeConfig,
    GazeMemory,
    GazeMotion,
    accept_look_frame,
    advance_motion,
    camera_target_angle,
    command_return_home,
    consider_look,
    interpolate_pose,
    record_pose,
    seed_motion,
    should_return_home,
    update_look_goal,
)


class GazeNode(Node):
    def __init__(self) -> None:
        super().__init__('gaze_node')
        # Estimated imx708 field of view at 640x480. Calibrate on the real camera.
        self.declare_parameter('hfov_deg', 52.0)
        self.declare_parameter('vfov_deg', 41.0)
        self.declare_parameter('deadband_enter', 0.15)
        self.declare_parameter('deadband_exit', 0.05)
        self.declare_parameter('goal_smoothing', 0.5)
        self.declare_parameter('control_rate_hz', 50.0)
        self.declare_parameter('track_max_vel', 1.5)
        self.declare_parameter('head_max_vel', 1.0)
        self.declare_parameter('max_accel', 6.0)
        self.declare_parameter('pan_limit', 0.5)
        self.declare_parameter('tilt_limit', 0.35)
        # Matches the real deskbot's pan servo mounting. Flip if the head turns away from faces.
        self.declare_parameter('pan_sign', -1.0)
        self.declare_parameter('tilt_sign', 1.0)
        self.declare_parameter('lost_timeout_s', 5.0)
        self.declare_parameter('return_to_center', False)
        self.declare_parameter('enabled', True)

        # None until the Pi has reported that joint. Do not assume 0.
        self._pan = None
        self._tilt = None
        self._pose_history: list = []
        self._memory = GazeMemory()
        self._motion = GazeMotion()
        self._pending = False
        self._started_s = self.get_clock().now().nanoseconds * 1e-9
        # Camera looks only. A head target is absolute and is not "silence".
        self._last_camera_s = None
        self._last_tick_s = None
        self._warned_frames: set[str] = set()
        self._pose_fallback_warned = False

        self._pan_pub = self.create_publisher(Float64, '/pan_cmd', 10)
        self._tilt_pub = self.create_publisher(Float64, '/tilt_cmd', 10)
        # Raw aim, unsmoothed. Attention uses this for exit direction.
        self._target_pub = self.create_publisher(PointStamped, '/gaze/target_angle', 10)
        # Depth 10 is the default reliable queue.
        self.create_subscription(PointStamped, '/look_at', self._on_look_at, 10)
        self.create_subscription(Float64, '/servo/pan', self._on_pan, 10)
        self.create_subscription(Float64, '/servo/tilt', self._on_tilt, 10)
        rate = self._float_param('control_rate_hz')
        if rate <= 0.0:
            rate = 50.0
        self.create_timer(1.0 / rate, self._on_control)
        self.get_logger().info(
            f'gaze node started, accepting /look_at frames '
            f'{CAMERA_FRAME} and {HEAD_FRAME}')

    def _float_param(self, name: str) -> float:
        return self.get_parameter(name).get_parameter_value().double_value

    def _bool_param(self, name: str) -> bool:
        return self.get_parameter(name).get_parameter_value().bool_value

    def _config(self) -> GazeConfig:
        # Read on each update so `ros2 param set` can flip a sign without a restart.
        return GazeConfig(
            hfov_deg=self._float_param('hfov_deg'),
            vfov_deg=self._float_param('vfov_deg'),
            deadband_enter=self._float_param('deadband_enter'),
            deadband_exit=self._float_param('deadband_exit'),
            goal_smoothing=self._float_param('goal_smoothing'),
            control_rate_hz=self._float_param('control_rate_hz'),
            track_max_vel=self._float_param('track_max_vel'),
            head_max_vel=self._float_param('head_max_vel'),
            max_accel=self._float_param('max_accel'),
            pan_limit=self._float_param('pan_limit'),
            tilt_limit=self._float_param('tilt_limit'),
            pan_sign=self._float_param('pan_sign'),
            tilt_sign=self._float_param('tilt_sign'),
            lost_timeout_s=self._float_param('lost_timeout_s'),
            return_to_center=self._bool_param('return_to_center'),
            enabled=self._bool_param('enabled'),
        )

    def _stamp_ns(self, stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pan(self, msg: Float64) -> None:
        self._pan = float(msg.data)
        self._note_servo()

    def _on_tilt(self, msg: Float64) -> None:
        self._tilt = float(msg.data)
        self._note_servo()

    def _note_servo(self) -> None:
        if self._pan is None or self._tilt is None:
            return
        config = self._config()
        now_s = self._now_s()
        record_pose(self._pose_history, now_s, self._pan, self._tilt)
        seed_motion(self._motion, self._pan, self._tilt, config)

    def _ready(self, config: GazeConfig) -> bool:
        if not config.enabled:
            self.get_logger().info('gaze disabled', throttle_duration_sec=5.0)
            return False
        if self._pan is None or self._tilt is None:
            self.get_logger().info(
                'waiting for /servo/pan and /servo/tilt before publishing',
                throttle_duration_sec=5.0)
            return False
        return True

    def _on_look_at(self, msg: PointStamped) -> None:
        frame_id = msg.header.frame_id
        warning = accept_look_frame(frame_id, self._warned_frames)
        if warning is not None:
            self.get_logger().warning(warning)
        if frame_id != CAMERA_FRAME and frame_id != HEAD_FRAME:
            return

        now_s = self._now_s()
        # Accept before the ready check so a stamp is consumed once, and a
        # goal is waiting when the first servo sample arrives.
        accepted = consider_look(
            self._memory, frame_id, float(msg.point.x), float(msg.point.y),
            self._stamp_ns(msg.header.stamp))
        if not accepted:
            self.get_logger().info(
                f'ignoring stale /look_at frame {frame_id}',
                throttle_duration_sec=5.0)
            return
        if frame_id == CAMERA_FRAME:
            self._last_camera_s = now_s
        self._pending = True
        config = self._config()
        if not self._ready(config):
            return
        self._apply_stored(config)

    def _apply_stored(self, config: GazeConfig) -> None:
        memory = self._memory
        if not memory.has_target:
            self._pending = False
            return
        frame_id = memory.target_frame
        if frame_id == CAMERA_FRAME:
            stamp_s = memory.target_stamp_ns * 1e-9
            capture_pan, capture_tilt, fell_back = interpolate_pose(
                self._pose_history, stamp_s)
            self._warn_pose_fallback(fell_back)
            # Publish the measurement itself. The smoothed goal below can
            # stay put when the face is inside the deadband.
            raw_pan, raw_tilt = camera_target_angle(
                memory.target_x, memory.target_y, capture_pan, capture_tilt, config)
            self._publish_target_angle(raw_pan, raw_tilt, memory.target_stamp_ns)
        else:
            # Head x, y are already radians. The capture pose is not added.
            capture_pan = 0.0
            capture_tilt = 0.0
        update_look_goal(
            self._motion,
            frame=frame_id,
            x=memory.target_x,
            y=memory.target_y,
            capture_pan=capture_pan,
            capture_tilt=capture_tilt,
            config=config,
        )
        self._pending = False
        pan_goal = self._motion.pan.goal
        tilt_goal = self._motion.tilt.goal
        if pan_goal is None or tilt_goal is None:
            return
        self.get_logger().info(
            f'aim {frame_id} ({memory.target_x:.2f},{memory.target_y:.2f}) '
            f'goal pan={pan_goal:.3f} tilt={tilt_goal:.3f}',
            throttle_duration_sec=1.0)

    def _publish_target_angle(self, pan: float, tilt: float, stamp_ns: int) -> None:
        msg = PointStamped()
        msg.header.frame_id = HEAD_FRAME
        msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
        msg.point.x = float(pan)
        msg.point.y = float(tilt)
        msg.point.z = 0.0
        self._target_pub.publish(msg)

    def _warn_pose_fallback(self, fell_back: bool) -> None:
        # One warning per skew episode. A later in-range stamp arms it again.
        if not fell_back:
            self._pose_fallback_warned = False
            return
        if self._pose_fallback_warned:
            return
        self._pose_fallback_warned = True
        self.get_logger().warning(
            'look_at stamp is outside the servo history; using the latest head pose')

    def _on_control(self) -> None:
        config = self._config()
        if not self._ready(config):
            return
        if self._pending:
            self._apply_stored(config)
        now_s = self._now_s()
        # A stored head target is the search pose. It is not silence, and it
        # is held until a newer /look_at replaces it. Camera silence is what
        # lost_timeout measures, same as before the trajectory change.
        holding_head = (
            self._memory.has_target and self._memory.target_frame == HEAD_FRAME)
        if not holding_head:
            anchor = self._last_camera_s if self._last_camera_s is not None else self._started_s
            if should_return_home(now_s - anchor, config):
                if command_return_home(self._motion):
                    self.get_logger().info('no look point, returning home')
        if self._last_tick_s is None:
            dt = 1.0 / config.control_rate_hz if config.control_rate_hz > 0.0 else 0.02
        else:
            dt = now_s - self._last_tick_s
        self._last_tick_s = now_s
        # A stalled executor must not spend the whole gap in one jump.
        if dt < 0.0:
            dt = 0.0
        elif dt > 0.1:
            dt = 0.1
        command = advance_motion(self._motion, dt, config)
        if command is None:
            return
        pan_cmd, tilt_cmd = command
        if pan_cmd is not None:
            self._pan_pub.publish(Float64(data=float(pan_cmd)))
        if tilt_cmd is not None:
            self._tilt_pub.publish(Float64(data=float(tilt_cmd)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GazeNode()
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
