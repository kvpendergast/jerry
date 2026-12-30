"""
Hardware servo node for deskbot's pan-tilt head.

Same interface as the simulation's servo_node:
  subscribes  /pan_cmd, /tilt_cmd   (std_msgs/Float64, radians, 0 = straight ahead)
  publishes   /servo/pan, /servo/tilt (where the head actually is, radians)
Instead of feeding Gazebo, it drives a PCA9685 servo board over I2C.
"""
import math
import time

import rclpy
from rclpy.node import Node
from smbus import SMBus
from std_msgs.msg import Float64

# PCA9685 registers
MODE1 = 0x00
PRESCALE = 0xFE
LED0_ON_L = 0x06
PRESCALE_50HZ = 121  # 25 MHz / (4096 * (121 + 1)) is about 50 Hz
PERIOD_US = 20000    # one 50 Hz frame


class Pca9685:
    """Tiny driver: set the board to 50 Hz, then write pulse widths."""

    def __init__(self, bus_num, address):
        self.addr = address
        self.bus = SMBus(bus_num)
        self.bus.write_byte_data(self.addr, MODE1, 0x10)   # sleep so prescale can change
        self.bus.write_byte_data(self.addr, PRESCALE, PRESCALE_50HZ)
        self.bus.write_byte_data(self.addr, MODE1, 0x00)   # wake up
        time.sleep(0.005)
        self.bus.write_byte_data(self.addr, MODE1, 0xA0)   # restart + auto-increment

    def set_pulse_us(self, channel, us):
        ticks = int(us * 4096 / PERIOD_US)
        reg = LED0_ON_L + 4 * channel
        self.bus.write_i2c_block_data(self.addr, reg, [0, 0, ticks & 0xFF, ticks >> 8])


class Axis:
    """One joint (pan or tilt): target, current angle, and calibration."""

    def __init__(self, node, name, channel, center_us, sign, limit_rad, min_us, max_us):
        self.node = node
        self.name = name
        self.channel = channel
        self.center_us = center_us
        self.sign = sign
        self.limit = limit_rad
        self.min_us = min_us
        self.max_us = max_us
        self.target = 0.0
        self.current = 0.0
        self.last_us = None

    def set_target(self, rad):
        if not math.isfinite(rad):
            self.node.get_logger().warn(f'{self.name}: ignoring non-finite command {rad}')
            return
        self.target = max(-self.limit, min(self.limit, rad))

    def step(self, max_delta):
        """Move current toward target by at most max_delta radians."""
        error = self.target - self.current
        self.current += max(-max_delta, min(max_delta, error))

    def pulse_us(self, us_per_rad):
        us = self.center_us + self.sign * self.current * us_per_rad
        return int(round(max(self.min_us, min(self.max_us, us))))


class ServoNode(Node):
    def __init__(self):
        super().__init__('servo_node')

        # Parameters: config values you can override at launch without editing code.
        p = self.declare_parameter
        bus_num = p('i2c_bus', 1).value
        address = p('i2c_address', 0x40).value
        self.rate_hz = p('rate_hz', 50.0).value
        self.max_speed = p('max_speed', 2.0).value       # rad/s
        self.us_per_rad = p('us_per_rad', 2000.0 / math.pi).value  # 500-2500us over 180 deg

        self.pan = Axis(
            self, 'pan',
            channel=p('pan_channel', 1).value,
            center_us=p('pan_center_us', 1500).value,
            # ROS +pan = left; our servo goes right on higher pulse
            sign=p('pan_sign', -1.0).value,
            # about 43 deg; pulse limits below stop it at 40 left, 30 right (riser, Dec 30)
            limit_rad=p('pan_limit', 0.75).value,
            min_us=p('pan_min_us', 1050).value,
            max_us=p('pan_max_us', 1850).value,
        )
        self.tilt = Axis(
            self, 'tilt',
            channel=p('tilt_channel', 0).value,
            center_us=p('tilt_center_us', 1680).value,
            # ROS +tilt = down; our servo goes up on higher pulse
            sign=p('tilt_sign', -1.0).value,
            # about 60 deg; pulse limits below stop it at 20 down, 60 up (riser, Dec 30)
            limit_rad=p('tilt_limit', 1.05).value,
            min_us=p('tilt_min_us', 1430).value,
            max_us=p('tilt_max_us', 2350).value,
        )

        self.board = Pca9685(bus_num, address)

        # Subscriptions: like emitter.on('/pan_cmd', handler)
        self.create_subscription(Float64, '/pan_cmd', lambda m: self.pan.set_target(m.data), 10)
        self.create_subscription(Float64, '/tilt_cmd', lambda m: self.tilt.set_target(m.data), 10)

        # Publishers: where the head actually is right now
        self.pan_pub = self.create_publisher(Float64, '/servo/pan', 10)
        self.tilt_pub = self.create_publisher(Float64, '/servo/tilt', 10)

        # The control loop: like setInterval(tick, 20)
        self.create_timer(1.0 / self.rate_hz, self.tick)
        self.get_logger().info(
            f'servo_node ready: pan ch{self.pan.channel} @ {self.pan.center_us}us, '
            f'tilt ch{self.tilt.channel} @ {self.tilt.center_us}us'
        )

    def tick(self):
        max_delta = self.max_speed / self.rate_hz
        for axis, pub in ((self.pan, self.pan_pub), (self.tilt, self.tilt_pub)):
            axis.step(max_delta)
            us = axis.pulse_us(self.us_per_rad)
            if us != axis.last_us:  # only talk to the board when something changed
                self.board.set_pulse_us(axis.channel, us)
                self.get_logger().debug(f'{axis.name}: {axis.current:+.3f} rad -> {us}us')
                axis.last_us = us
            pub.publish(Float64(data=axis.current))


def main(args=None):
    rclpy.init(args=args)
    node = ServoNode()
    try:
        rclpy.spin(node)  # hand control to ROS's event loop, like Node's own event loop
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
