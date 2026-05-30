"""Build a spatial heatmap of motorbike speed across a drone video.

For every frame, tracked motors contribute their speed to the pixel at their centre.
Those per-pixel speeds are accumulated over the whole clip, smoothed with a large
Gaussian blur, and rendered as a blue heatmap (dark = slow, light = fast) with a
legend. The result shows *where* in the scene traffic tends to move fast or slow.

Usage:  python velocity_heatmap.py [input_video]   # defaults to mp4/ffcut2.mp4
Output: images/<input_stem>_heatmap.png
"""

import sys
import cv2
import math
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

INPUT_VIDEO = sys.argv[1] if len(sys.argv) > 1 else "mp4/ffcut2.mp4"
stem        = Path(INPUT_VIDEO).stem
OUTPUT_IMAGE = f"images/{stem}_heatmap.png"

# VisDrone-trained YOLOv11s weights, auto-downloaded & cached from the Hugging Face Hub.
MODEL_PATH = hf_hub_download(repo_id="erbayat/yolov11s-visdrone",
                            filename="yolo11s-visdrone.pt")
CONF      = 0.2     # min detection confidence
MOTOR_CLS = 9      # "motor" class index in VisDrone
SIGMA     = 180    # Gaussian blur radius (px) that spreads sparse points into a smooth map

model = YOLO(MODEL_PATH)

cap    = cv2.VideoCapture(INPUT_VIDEO)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Per-pixel accumulators: summed speed, and how many samples landed on each pixel.
# avg speed per pixel = vel_acc / wgt_acc (computed after blurring, below).
vel_acc = np.zeros((height, width), dtype=np.float64)
wgt_acc = np.zeros((height, width), dtype=np.float64)

last_seen  = {}   # track_id -> (last centre x, last centre y, frame index)
velocities = {}   # track_id -> latest speed estimate in pixels/second

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, conf=CONF, persist=True, tracker="bytetrack.yaml", verbose=False)

    for result in results:
        if result.boxes.id is None:
            continue
        for box in result.boxes:
            if int(box.cls[0].item()) != MOTOR_CLS:
                continue

            track_id = int(box.id[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            if track_id in last_seen:
                lx, ly, lf = last_seen[track_id]
                dt = (frame_idx - lf) / fps
                if dt > 0:
                    velocities[track_id] = math.hypot(cx - lx, cy - ly) / dt

            last_seen[track_id] = (cx, cy, frame_idx)

            # Deposit this motor's speed at its current pixel for the heatmap.
            vel = velocities.get(track_id)
            if vel is not None:
                ix, iy = int(round(cx)), int(round(cy))
                if 0 <= iy < height and 0 <= ix < width:
                    vel_acc[iy, ix] += vel
                    wgt_acc[iy, ix] += 1.0

    frame_idx += 1
    if frame_idx % 30 == 0:
        print(f"  {frame_idx}/{total} frames")

cap.release()
print("Applying gaussian blur...")

# Blur both accumulators, then divide to get a smooth average speed per pixel.
# Blurring the weights too means areas with few samples don't dominate.
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    vel_blur = gaussian_filter(vel_acc, sigma=SIGMA)
    wgt_blur = gaussian_filter(wgt_acc, sigma=SIGMA)
    avg_vel  = np.where(wgt_blur > 1e-9, vel_blur / wgt_blur, 0.0)

# Normalise to 0..1 using the 95th percentile as "max" so a few outliers
# don't wash out the colour scale. data_mask marks pixels that saw any motion.
data_mask = wgt_blur > 1e-9
vmax = float(np.percentile(avg_vel[data_mask], 95)) if data_mask.any() else 1.0
vmax = vmax if vmax > 0 else 1.0
avg_norm = np.clip(avg_vel / vmax, 0.0, 1.0)

slow_c = np.array([15,  40,  120], dtype=np.float32)   # dark blue  (RGB)
fast_c = np.array([160, 220, 255], dtype=np.float32)   # light blue (RGB)

heatmap = np.ones((height, width, 3), dtype=np.uint8) * 255
v   = avg_norm[data_mask].astype(np.float32)
rgb = (slow_c * (1.0 - v[:, None]) + fast_c * v[:, None]).astype(np.uint8)
heatmap[data_mask] = rgb[:, ::-1]   # RGB -> BGR

# ── Legend ────────────────────────────────────────────────────────────────────
# Dimensions scaled to image size
pad      = int(height * 0.05)
bar_w    = int(width  * 0.018)
bar_h    = int(height * 0.35)
lx0      = width  - pad - bar_w
ly0      = height - pad - bar_h
lx1      = lx0 + bar_w
ly1      = ly0 + bar_h
fscale   = height / 1400.0
thick    = max(2, int(height / 700))

# gradient bar (fast=light blue at top, slow=dark blue at bottom)
for row in range(bar_h):
    t     = 1.0 - row / (bar_h - 1)          # 1 at top (fast), 0 at bottom (slow)
    color = (slow_c * (1 - t) + fast_c * t).astype(np.uint8)
    bgr   = (int(color[2]), int(color[1]), int(color[0]))
    cv2.line(heatmap, (lx0, ly0 + row), (lx1, ly0 + row), bgr, 1)

# bar border
cv2.rectangle(heatmap, (lx0, ly0), (lx1, ly1), (80, 80, 80), thick)

font = cv2.FONT_HERSHEY_SIMPLEX

# title above bar
title = "Velocity (px/s)"
(tw, th), _ = cv2.getTextSize(title, font, fscale * 0.7, thick)
cv2.putText(heatmap, title,
            (lx0 + (bar_w - tw) // 2, ly0 - int(th * 0.6)),
            font, fscale * 0.7, (40, 40, 40), thick)

# tick labels: top (fast = vmax), mid, bottom (slow = 0)
ticks = [(0, vmax), (bar_h // 2, vmax / 2), (bar_h - 1, 0.0)]
for row_off, val in ticks:
    label = f"{val:.0f}"
    (tw, th), _ = cv2.getTextSize(label, font, fscale * 0.65, thick)
    tx = lx1 + int(bar_w * 0.3)
    ty = ly0 + row_off + th // 2
    cv2.putText(heatmap, label, (tx, ty), font, fscale * 0.65, (40, 40, 40), thick)
    cv2.line(heatmap, (lx1, ly0 + row_off), (lx1 + int(bar_w * 0.25), ly0 + row_off),
             (80, 80, 80), thick)

# "Fast" / "Slow" annotations
cv2.putText(heatmap, "Fast", (lx0 - int(bar_w * 0.1), ly0 - int(th * 2.2)),
            font, fscale * 0.6, (40, 40, 40), thick)
cv2.putText(heatmap, "Slow", (lx0 - int(bar_w * 0.1), ly1 + int(th * 1.8)),
            font, fscale * 0.6, (40, 40, 40), thick)

cv2.imwrite(OUTPUT_IMAGE, heatmap)
print(f"Saved: {OUTPUT_IMAGE}")
