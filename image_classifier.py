"""Open-vocabulary detection on a single image with YOLOE.

YOLOE is prompted with free-text class names (no retraining needed): it finds the
objects described by CLASS_CONFIG's keys, then we redraw the detections with our own
display labels and colours. Output is written to IMAGE_OUT.

Run:  python image_classifier.py
The weights file (yoloe-11s-seg.pt) is downloaded automatically by ultralytics on
first run, so no manual setup is required.
"""

import cv2
import numpy as np
from ultralytics.models.yolo.model import YOLOE

IMAGE_IN  = "images/drone-test-shot.jpg"   # input image to run detection on
IMAGE_OUT = "images/drone-test-shot-labeled.jpg"  # annotated image written here

# Maps the text prompt fed to YOLOE  ->  (label drawn on the image, BGR colour).
# Edit the keys to detect different objects; no model retraining is needed.
CLASS_CONFIG = {
    "person on bicycle": ("cyclist",      (0, 200,  50)),
    "scooter rider":     ("scooter rider", (0, 100, 255)),
}
CONF  = 0.02   # min confidence to keep a detection (low: drone subjects are small)
IOU   = 0.40   # IoU threshold for non-max suppression

# Load YOLOE and tell it which (open-vocabulary) classes to look for.
model = YOLOE("yoloe-11s-seg.pt")
model.set_classes(list(CLASS_CONFIG.keys()))

results = model.predict(IMAGE_IN, conf=CONF, iou=IOU, verbose=False)

frame = cv2.imread(IMAGE_IN)   # re-read original to draw on at full resolution
total = 0

for result in results:
    # Segmentation masks (drawn first so boxes sit on top)
    if result.masks is not None:
        for seg, box in zip(result.masks.xy, result.boxes):
            cls_id     = int(box.cls[0].item())
            raw_label  = result.names[cls_id]
            _, color   = CLASS_CONFIG.get(raw_label, (raw_label, (255, 255, 0)))
            pts        = np.array(seg, dtype=np.int32)
            overlay    = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id     = int(box.cls[0].item())
        conf       = box.conf[0].item()
        raw_label  = result.names[cls_id]
        disp_label, color = CLASS_CONFIG.get(raw_label, (raw_label, (255, 255, 0)))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        caption = f"{disp_label} {conf:.2f}"
        font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        (tw, th), baseline  = cv2.getTextSize(caption, font, fscale, thick)
        tag_y = max(y1 - 4, th + 4)
        cv2.rectangle(frame, (x1, tag_y - th - baseline - 2), (x1 + tw + 4, tag_y + 2), color, -1)
        cv2.putText(frame, caption, (x1 + 2, tag_y - baseline), font, fscale, (255, 255, 255), thick)

        total += 1
        print(f"  {disp_label:15s}  conf={conf:.2f}  bbox=({x1},{y1})->({x2},{y2})")

cv2.imwrite(IMAGE_OUT, frame)
print(f"\nTotal detected: {total}")
print(f"Output: {IMAGE_OUT}")
