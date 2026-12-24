"""Interactive stand-in for the future mic and speaker nodes."""

import sys
import threading

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


class TerminalNode(Node):
    def __init__(self) -> None:
        super().__init__('terminal_node')
        # Publish what the person typed. Same topic a speech-to-text node will use.
        self._text_in = self.create_publisher(String, '/text_in', 10)
        # Print whatever the brain says. Same topic a text-to-speech node will use.
        self.create_subscription(String, '/text_out', self.on_text_out, 10)
        # stdin reading and spin() callbacks are different threads. Both print.
        self._print_lock = threading.Lock()

    def on_text_out(self, msg: String) -> None:
        # Runs on the spin() thread while the other thread is blocked in readline().
        with self._print_lock:
            # \r\033[K clears the current prompt line, then we print the reply
            # and draw a fresh prompt. Works both after Enter and while waiting.
            sys.stdout.write('\r\033[K')
            sys.stdout.write(f'deskbot> {msg.data}\n')
            self._write_prompt()

    def read_stdin(self) -> None:
        # Like moving a blocking fs.read onto worker_threads so the event loop
        # can still run I/O callbacks. This thread is a daemon: process exit
        # does not wait on a readline() that is still blocked.
        self._show_prompt()
        try:
            while rclpy.ok():
                line = sys.stdin.readline()
                if line == '':
                    # Ctrl+D (EOF). readline() returns '' instead of raising.
                    break
                text = line.strip()
                if text == '':
                    self._show_prompt()
                    continue
                if text == '/quit':
                    break
                msg = String()
                msg.data = text
                self._text_in.publish(msg)
        finally:
            # Unblocks rclpy.spin() on the main thread. Same idea as
            # process.exit() from a worker, except ROS shuts the context down.
            if rclpy.ok():
                rclpy.shutdown()

    def _show_prompt(self) -> None:
        with self._print_lock:
            self._write_prompt()

    def _write_prompt(self) -> None:
        # Caller holds _print_lock.
        sys.stdout.write('you> ')
        sys.stdout.flush()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TerminalNode()
    reader = threading.Thread(target=node.read_stdin, name='stdin', daemon=True)
    reader.start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        # Ctrl+C, or the reader thread called shutdown() after /quit or Ctrl+D.
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
