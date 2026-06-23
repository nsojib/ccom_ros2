import threading

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class ViewerNode(Node):
    def __init__(self):
        super().__init__('viewer')

        self.declare_parameter('topic', 'image_raw')
        self.declare_parameter('window', 'viewer')

        topic = self.get_parameter('topic').value
        self._window = self.get_parameter('window').value

        self._bridge = CvBridge()
        self._lock = threading.Lock()
        self._frame = None

        self.create_subscription(Image, topic, self._cb, qos_profile_sensor_data)
        self.get_logger().info(f'Viewing /{topic}')

    def _cb(self, msg: Image):
        frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        with self._lock:
            self._frame = frame

    def show(self):
        """Call from the main thread — blocks until the window is closed."""
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
        while rclpy.ok():
            with self._lock:
                frame = self._frame
            if frame is not None:
                cv2.imshow(self._window, frame)
            key = cv2.waitKey(30)
            if key == ord('q') or key == 27 or cv2.getWindowProperty(self._window, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = ViewerNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
