"""Track motorbikes in a drone video and overlay each one's speed.

Uses the VisDrone-trained YOLOv11s detector with ByteTrack to give every motor a
stable ID across frames, then estimates speed from how far its centre moves between
frames. Speed is reported in pixels/second (not real-world units, since that would
need camera calibration / a ground-plane scale).

Usage:  python mp4_velocity.py [input_video]    # defaults to mp4/ffcut2.mp4
Output: mp4/<input_stem>_velocity.mp4
"""

import sys
import cv2
import math
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

INPUT_VIDEO  = sys.argv[1] if len(sys.argv) > 1 else "mp4/ffcut2.mp4"
stem         = Path(INPUT_VIDEO).stem
OUTPUT_VIDEO = f"mp4/{stem}_velocity.mp4"

# VisDrone-trained YOLOv11s weights, auto-downloaded & cached from the Hugging Face Hub.
MODEL_PATH = hf_hub_download(repo_id="erbayat/yolov11s-visdrone",
                            filename="yolo11s-visdrone.pt")
CONF      = 0.2            # min detection confidence
MOTOR_CLS = 9             # "motor" class index in VisDrone
COLOR     = (0, 60, 220)  # box colour (BGR)

model = YOLO(MODEL_PATH)

cap    = cv2.VideoCapture(INPUT_VIDEO)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

last_seen  = {}   # track_id -> (last centre x, last centre y, frame index)
velocities = {}   # track_id -> latest speed estimate in pixels/second

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # track() keeps IDs stable across frames via ByteTrack (persist=True).
    results = model.track(frame, conf=CONF, persist=True, tracker="bytetrack.yaml", verbose=False)

    for result in results:
        if result.boxes.id is None:   # no tracked objects in this frame
            continue
        for box in result.boxes:
            if int(box.cls[0].item()) != MOTOR_CLS:
                continue

            track_id = int(box.id[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) / 2.0   # box centre, used as the object's position
            cy = (y1 + y2) / 2.0

            # Speed = distance moved since this ID was last seen / elapsed time.
            if track_id in last_seen:
                lx, ly, lf = last_seen[track_id]
                dt = (frame_idx - lf) / fps
                if dt > 0:
                    velocities[track_id] = math.hypot(cx - lx, cy - ly) / dt

            last_seen[track_id] = (cx, cy, frame_idx)

            vel     = velocities.get(track_id)
            vel_str = f"{vel:.1f} px/s" if vel is not None else "..."

            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, 2)

            caption = f"#{track_id} {vel_str}"
            font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            (tw, th), baseline  = cv2.getTextSize(caption, font, fscale, thick)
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
