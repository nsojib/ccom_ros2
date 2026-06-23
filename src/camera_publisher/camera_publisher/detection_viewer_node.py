import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from cv_bridge import CvBridge
import message_filters

_PALETTE = [
    ( 80,  80, 255), (255, 160,  80), ( 80, 255, 140), (255, 200,  50),
    (200,  80, 255), (255, 140,  80), ( 80, 230, 230), (255,  80, 160),
    (160, 255,  80), ( 80, 140, 255), (255, 255,  80), ( 80, 255, 255),
    (255,  80, 255), (140,  80, 255), ( 80, 255, 200), (255, 120, 120),
    (120, 255, 120), (120, 120, 255), (255, 200, 120), (200, 120, 255),
]

# Stable colour per class name so colours don't shift as new classes appear.
_class_color_cache: dict[str, tuple] = {}

def _color(class_id: str) -> tuple:
    if class_id not in _class_color_cache:
        _class_color_cache[class_id] = _PALETTE[len(_class_color_cache) % len(_PALETTE)]
    return _class_color_cache[class_id]


def draw_detections(bgr: np.ndarray, detections) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    lw         = max(2, round(min(h, w) / 350))
    font_scale = max(0.4, min(h, w) / 1800)
    thickness  = max(1, lw // 2)

    for det in detections:
        if not det.results:
            continue
        hyp   = det.results[0].hypothesis
        label = f"{hyp.class_id}  {hyp.score:.2f}"
        color = _color(hyp.class_id)

        cx = det.bbox.center.position.x
        cy = det.bbox.center.position.y
        x1 = int(cx - det.bbox.size_x / 2)
        y1 = int(cy - det.bbox.size_y / 2)
        x2 = int(cx + det.bbox.size_x / 2)
        y2 = int(cy + det.bbox.size_y / 2)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, lw)

        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(0, y1 - th - bl - 4)
        cv2.rectangle(img, (x1, top), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, max(th, y1 - bl - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return img


class DetectionViewerNode(Node):
    def __init__(self):
        super().__init__('detection_viewer')

        self.declare_parameter('image_topic',      'image_raw')
        self.declare_parameter('detections_topic', 'detections')
        self.declare_parameter('window',           'detections')
        self.declare_parameter('sync_slop',        0.1)

        image_topic      = self.get_parameter('image_topic').value
        detections_topic = self.get_parameter('detections_topic').value
        self._window     = self.get_parameter('window').value
        sync_slop        = self.get_parameter('sync_slop').value

        self._bridge = CvBridge()
        self._lock   = threading.Lock()
        self._frame  = None

        # Use a Best-Effort QoS to match the camera publisher.
        sensor_qos = qos_profile_sensor_data
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        img_sub  = message_filters.Subscriber(self, Image,            image_topic,      qos_profile=sensor_qos)
        det_sub  = message_filters.Subscriber(self, Detection2DArray, detections_topic, qos_profile=reliable_qos)

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [img_sub, det_sub], queue_size=10, slop=sync_slop)
        self._sync.registerCallback(self._cb)

        self.get_logger().info(
            f'Overlaying /{detections_topic} on /{image_topic}  (slop={sync_slop}s)')

    def _cb(self, img_msg: Image, det_msg: Detection2DArray):
        bgr    = self._bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        result = draw_detections(bgr, det_msg.detections)
        with self._lock:
            self._frame = result

    def show(self):
        """Call from the main thread — blocks until the window is closed."""
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
        while rclpy.ok():
            with self._lock:
                frame = self._frame
            if frame is not None:
                cv2.imshow(self._window, frame)
            key = cv2.waitKey(30)
            if key in (ord('q'), 27) or cv2.getWindowProperty(self._window, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = DetectionViewerNode()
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
