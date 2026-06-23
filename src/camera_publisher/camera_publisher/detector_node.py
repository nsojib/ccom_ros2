import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from vision_msgs.msg import (
    Detection2DArray, Detection2D, ObjectHypothesisWithPose,
)

YOLO_ROOT = os.environ.get('YOLO_ROOT', '/home/field/ns/yolov5')
if YOLO_ROOT not in sys.path:
    sys.path.insert(0, YOLO_ROOT)

import torch

# PyTorch >=2.6 defaults weights_only=True; keep old behaviour for trusted local files.
_orig_torch_load = torch.load
torch.load = lambda *a, **kw: _orig_torch_load(*a, **{'weights_only': False, **kw})

from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes

DEFAULT_WEIGHTS = os.environ.get('WEIGHTS', '/home/field/ns/best.engine')
IMGSZ = 640

CLASS_NAMES = {
    0: 'boat',
    1: 'boat - sailboat under sail',
    2: 'ship',
    3: 'floating_nav_aid',
    4: 'buoy',
    5: 'structure',
    6: 'lighthouse',
}


class DetectorNode(Node):
    def __init__(self):
        super().__init__('detector')

        self.declare_parameter('weights', DEFAULT_WEIGHTS)
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('iou', 0.45)
        self.declare_parameter('image_topic', 'image_raw')
        self.declare_parameter('detections_topic', 'detections')

        weights = self.get_parameter('weights').value
        self.conf = self.get_parameter('conf').value
        self.iou = self.get_parameter('iou').value
        image_topic = self.get_parameter('image_topic').value
        detections_topic = self.get_parameter('detections_topic').value

        self.get_logger().info(f'Loading TensorRT engine: {weights}')
        self.device = torch.device('cuda:0')
        self.model = DetectMultiBackend(weights, device=self.device, fp16=True)
        self.stride = self.model.stride
        self.names = self.model.names
        if any(str(n).startswith('class') for n in self.names.values()):
            self.names = CLASS_NAMES

        self.get_logger().info('Warming up model...')
        self.model.warmup(imgsz=(1, 3, IMGSZ, IMGSZ))

        self.bridge = CvBridge()

        # Inference runs in a dedicated thread; only the latest frame is kept.
        self._lock = threading.Lock()
        self._pending = None
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._infer_loop, daemon=True)
        self._worker.start()

        self.pub = self.create_publisher(Detection2DArray, detections_topic, 10)
        self.sub = self.create_subscription(
            Image, image_topic, self._image_cb, qos_profile_sensor_data)

        self.get_logger().info(
            f'Detector ready: /{image_topic} -> /{detections_topic}')

    def _image_cb(self, msg: Image):
        with self._lock:
            self._pending = msg  # drop stale frames; keep only the latest

    def _infer_loop(self):
        while not self._stop.is_set():
            with self._lock:
                msg = self._pending
                self._pending = None
            if msg is None:
                time.sleep(0.005)
                continue
            try:
                self._process(msg)
            except Exception as exc:
                self.get_logger().error(f'Inference error: {exc}')

    def _process(self, msg: Image):
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]

        # Letterbox resize → CHW → normalised FP16 tensor
        img = letterbox(rgb, IMGSZ, stride=self.stride, auto=False)[0]
        img = np.ascontiguousarray(img.transpose(2, 0, 1))
        tensor = torch.from_numpy(img).to(self.device).half() / 255.0
        if tensor.ndim == 3:
            tensor = tensor[None]

        pred = self.model(tensor)
        pred = non_max_suppression(pred, conf_thres=self.conf, iou_thres=self.iou)[0]

        out = Detection2DArray()
        out.header = msg.header

        if len(pred):
            pred[:, :4] = scale_boxes(
                tensor.shape[2:], pred[:, :4], rgb.shape).round()

            for x1, y1, x2, y2, conf, cls_id in pred.cpu().numpy():
                det = Detection2D()
                det.header = msg.header

                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = self.names[int(cls_id)]
                hyp.hypothesis.score = float(conf)
                det.results.append(hyp)

                det.bbox.center.position.x = float((x1 + x2) / 2.0)
                det.bbox.center.position.y = float((y1 + y2) / 2.0)
                det.bbox.size_x = float(x2 - x1)
                det.bbox.size_y = float(y2 - y1)

                out.detections.append(det)

        self.pub.publish(out)
        self.get_logger().info(
            f'{len(out.detections)} detection(s)', throttle_duration_sec=1.0)

    def destroy_node(self):
        self._stop.set()
        self._worker.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DetectorNode()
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
