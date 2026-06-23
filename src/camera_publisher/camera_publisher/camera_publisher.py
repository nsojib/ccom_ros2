import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')

        # Parameters (override at runtime, no code edits needed)
        self.declare_parameter('source', '0')          # '0','/dev/video0', rtsp url, file path, or 'csi'
        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 720)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('frame_id', 'camera')
        self.declare_parameter('topic', 'image_raw')
        self.declare_parameter('csi_sensor_id', 0)

        self.source = self.get_parameter('source').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.fps = self.get_parameter('fps').value
        self.frame_id = self.get_parameter('frame_id').value
        topic = self.get_parameter('topic').value

        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, topic, qos_profile_sensor_data)

        self.cap = self._open_capture()
        if self.cap is None or not self.cap.isOpened():
            self.get_logger().error(f'Failed to open source: {self.source}')
            raise RuntimeError('camera open failed')

        self.get_logger().info(f'Publishing {self.source} -> /{topic} at ~{self.fps} fps')
        self.timer = self.create_timer(1.0 / self.fps, self.tick)

    def _csi_pipeline(self, sensor_id):
        return (
            f'nvarguscamerasrc sensor-id={sensor_id} ! '
            f'video/x-raw(memory:NVMM), width={self.width}, height={self.height}, '
            f'framerate={int(self.fps)}/1 ! '
            f'nvvidconv ! video/x-raw, format=BGRx ! '
            f'videoconvert ! video/x-raw, format=BGR ! appsink drop=1 max-buffers=1'
        )

    def _open_capture(self):
        src = self.source
        if src == 'csi':
            sid = self.get_parameter('csi_sensor_id').value
            return cv2.VideoCapture(self._csi_pipeline(sid), cv2.CAP_GSTREAMER)
        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
        else:
            cap = cv2.VideoCapture(src)   # /dev/videoX, rtsp://..., or file path
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            # End of file — rewind and retry once (live cameras just warn)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('frame grab failed', throttle_duration_sec=2.0)
            return
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.pub.publish(msg)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CameraPublisher()
        rclpy.spin(node)
    except (KeyboardInterrupt, RuntimeError):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
