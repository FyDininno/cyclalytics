"""Detect motorbikes/scooters in a drone video and draw labelled boxes.

Runs a VisDrone-trained YOLOv11s detector frame-by-frame, keeps only the "motor"
class, and writes an annotated copy of the video to OUTPUT_VIDEO.

Run:  python mp4_identifier.py
"""

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

INPUT_VIDEO  = "mp4/ffcut2.mp4"          # supply your own drone clip here
OUTPUT_VIDEO = "mp4/ffcut2_labeled.mp4"  # annotated video written here

# VisDrone-trained YOLOv11s weights. Downloaded (and then cached) from the Hugging
# Face Hub on first run, so there is no machine-specific path to configure.
MODEL_PATH   = hf_hub_download(repo_id="erbayat/yolov11s-visdrone",
                              filename="yolo11s-visdrone.pt")
CONF         = 0.2            # min detection confidence
COLOR        = (0, 60, 220)   # box colour (BGR)
MOTOR_CLS    = 9              # class index for "motor" in the VisDrone label set

model = YOLO(MODEL_PATH)

# Open the input video and read its properties so the output matches it.
cap    = cv2.VideoCapture(INPUT_VIDEO)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Writer for the annotated output video (same size/fps as the input).
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=CONF, verbose=False)

    for result in results:
        for box in result.boxes:
            if int(box.cls[0].item()) != MOTOR_CLS:   # skip everything but motors
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf_val = box.conf[0].item()

            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, 2)

            caption = f"motor {conf_val:.2f}"
            font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            (tw, th), baseline = cv2.getTextSize(caption, font, fscale, thick)
            tag_y = max(y1 - 4, th + 4)
            cv2.rectangle(frame, (x1, tag_y - th - baseline - 2), (x1 + tw + 4, tag_y + 2), COLOR, -1)
            cv2.putText(frame, caption, (x1 + 2, tag_y - baseline), font, fscale, (255, 255, 255), thick)

    out.write(frame)
    frame_idx += 1
    if frame_idx % 30 == 0:
        print(f"  {frame_idx}/{total} frames processed")

cap.release()
out.release()
print(f"Done. Output saved to {OUTPUT_VIDEO}")
