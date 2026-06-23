# camera_publisher

ROS 2 Humble package for publishing camera/video frames and running YOLOv5 TensorRT object detection.

## Prerequisites

```bash
sudo apt-get install -y ros-humble-cv-bridge ros-humble-vision-msgs

# NumPy must be <2 (cv_bridge is compiled against NumPy 1.x)
/usr/bin/python3 -m pip install "numpy<2"
```

## Build

```bash
cd ~/ros2_ws
colcon build --packages-select camera_publisher
source install/setup.bash
```

## Nodes

### camera_publisher

Publishes frames from a camera, video file, or RTSP stream as `sensor_msgs/Image`.

```bash
# Video file
ros2 run camera_publisher camera_publisher --ros-args -p source:=/home/field/sc_sample1.mp4

# USB camera
ros2 run camera_publisher camera_publisher --ros-args -p source:=0

# RTSP stream
ros2 run camera_publisher camera_publisher --ros-args -p source:=rtsp://...

# CSI camera
ros2 run camera_publisher camera_publisher --ros-args -p source:=csi
```

| Parameter      | Default      | Description                              |
|----------------|--------------|------------------------------------------|
| `source`       | `0`          | Device index, file path, RTSP URL, `csi` |
| `width`        | `1280`       | Capture width (pixels)                   |
| `height`       | `720`        | Capture height (pixels)                  |
| `fps`          | `30.0`       | Publish rate                             |
| `frame_id`     | `camera`     | TF frame id in message header            |
| `topic`        | `image_raw`  | Output topic name                        |
| `csi_sensor_id`| `0`          | CSI sensor index (CSI source only)       |

---

### detector

Subscribes to `/image_raw`, runs YOLOv5 TensorRT inference, and publishes detections as `vision_msgs/Detection2DArray`.

#### One-time setup — rebuild the TensorRT engine

The `.engine` file must be built on this device against the installed TensorRT version. Run once (takes ~20 min on Jetson Orin NX):

```bash
sudo chown $USER /home/field/ns/best.engine   # if owned by root
trtexec \
  --onnx=/home/field/ns/best.onnx \
  --saveEngine=/home/field/ns/best.engine \
  --fp16 \
  --shapes=images:1x3x640x640
```

#### Run

```bash
ros2 run camera_publisher detector
```

With parameter overrides:

```bash
ros2 run camera_publisher detector --ros-args \
  -p weights:=/home/field/ns/best.engine \
  -p conf:=0.4 \
  -p iou:=0.45 \
  -p detections_topic:=maritime/detections
```

| Parameter          | Default                       | Description                        |
|--------------------|-------------------------------|------------------------------------|
| `weights`          | `/home/field/ns/best.engine`  | Path to TensorRT `.engine` file    |
| `conf`             | `0.25`                        | Confidence threshold               |
| `iou`              | `0.45`                        | NMS IoU threshold                  |
| `image_topic`      | `image_raw`                   | Input image topic                  |
| `detections_topic` | `detections`                  | Output detections topic            |

### detection_viewer

Subscribes to both the image and detections topics, overlays bounding boxes, and displays the result in a window.

```bash
ros2 run camera_publisher detection_viewer
```

With overrides:

```bash
ros2 run camera_publisher detection_viewer --ros-args \
  -p image_topic:=image_raw \
  -p detections_topic:=detections \
  -p window:=detections \
  -p sync_slop:=0.1
```

| Parameter          | Default      | Description                                  |
|--------------------|--------------|----------------------------------------------|
| `image_topic`      | `image_raw`  | Input image topic                            |
| `detections_topic` | `detections` | Input detections topic                       |
| `window`           | `detections` | Window title                                 |
| `sync_slop`        | `0.1`        | Max timestamp difference (s) for sync        |

Press **Q** or **Esc** to close.

---

## Running all nodes together

Open three terminals (source `install/setup.bash` in each):

```bash
# Terminal 1 — publish frames
ros2 run camera_publisher camera_publisher --ros-args -p source:=/home/field/sc_sample1.mp4

# Terminal 2 — run detector
ros2 run camera_publisher detector

# Terminal 3 — view annotated output
ros2 run camera_publisher detection_viewer
```

Inspect raw detections:

```bash
ros2 topic echo /detections
```

## Detected classes

| ID | Class |
|----|-------|
| 0  | boat |
| 1  | boat - sailboat under sail |
| 2  | ship |
| 3  | floating_nav_aid |
| 4  | buoy |
| 5  | structure |
| 6  | lighthouse |
