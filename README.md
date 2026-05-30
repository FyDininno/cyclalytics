# Cyclalytics

Computer-vision tools for analysing **cyclists, scooters and motorbikes in aerial /
drone footage**. The scripts detect riders, track them across frames, estimate their
speed, and produce annotated videos and a speed heatmap.

Two detection models are used, both downloaded automatically on first run:

| Model | Used by | Source |
|-------|---------|--------|
| `yolo11s-visdrone.pt` | the three video scripts | Hugging Face: [`erbayat/yolov11s-visdrone`](https://huggingface.co/erbayat/yolov11s-visdrone) — YOLOv11s fine-tuned on the VisDrone aerial dataset |
| `yoloe-11s-seg.pt` | `image_classifier.py` | bundled with [Ultralytics](https://docs.ultralytics.com/models/yoloe/) — open-vocabulary YOLOE |

---

## What each script does

| Script | Description | Output |
|--------|-------------|--------|
| `image_classifier.py` | Open-vocabulary detection on a **single image** using YOLOE. Finds objects from free-text prompts (e.g. `"person on bicycle"`) with no retraining, and draws labelled boxes + segmentation masks. | `images/drone-test-shot-labeled.jpg` |
| `mp4_identifier.py` | Detects **motorbikes/scooters** in a video frame-by-frame and draws labelled boxes. | `mp4/<name>_labeled.mp4` |
| `mp4_velocity.py` | **Tracks** each motorbike (ByteTrack) and overlays its speed in pixels/second. | `mp4/<name>_velocity.mp4` |
| `velocity_heatmap.py` | Accumulates tracked speeds over the whole clip into a smoothed **speed heatmap** (dark = slow, light = fast). | `images/<name>_heatmap.png` |

---

## Setup

These instructions assume **conda is already installed**. The model weights download
automatically the first time you run a script (internet required on first run only),
so there is nothing to download by hand.

### 1. Create the environment

**Option A — one command (recommended):**

```bash
conda env create -f environment.yml
conda activate cyclalytics
```

**Option B — manual:**

```bash
conda create -n cyclalytics python=3.12 -y
conda activate cyclalytics
pip install -r requirements.txt
```

Installing `ultralytics` also pulls in PyTorch, torchvision and NumPy.

### 2. GPU vs CPU

Everything runs on **CPU out of the box** — no extra steps. If you have an NVIDIA GPU,
the pip-installed PyTorch will use CUDA automatically and run much faster. Verify with:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

(If you need a PyTorch build matched to a specific CUDA version, follow the selector at
<https://pytorch.org/get-started/locally/> after creating the environment.)

---

## Usage

### Single image

`image_classifier.py` reads `images/drone-test-shot.jpg` and writes a labelled copy.
A sample input image is included in the repo.

```bash
python image_classifier.py
```

### Video scripts

The video scripts default to `mp4/ffcut2.mp4`. **You must supply your own drone video**
— the large sample clips are not included in this repository. Either drop a file at
`mp4/ffcut2.mp4`, or pass a path:

```bash
mkdir -p mp4                                 # if it doesn't exist

python mp4_identifier.py                      # uses mp4/ffcut2.mp4
python mp4_velocity.py   path/to/your.mp4     # or pass your own clip
python velocity_heatmap.py path/to/your.mp4
```

> **Note on units:** speeds are reported in **pixels/second**, not real-world units.
> Converting to km/h would require camera calibration and a known ground-plane scale.

### Tuning

Each script has constants near the top you can edit:

- `CONF` — detection confidence threshold.
- `MOTOR_CLS = 9` — the VisDrone class index for "motor"; change it to track a different class.
- `image_classifier.py`'s `CLASS_CONFIG` — the open-vocabulary prompts and their labels/colours.
- `velocity_heatmap.py`'s `SIGMA` — heatmap smoothing radius (px).

---

## Project structure

```
cyclalytics/
├── image_classifier.py     # single-image open-vocabulary detection (YOLOE)
├── mp4_identifier.py        # detect & label motorbikes in a video
├── mp4_velocity.py          # track motorbikes and overlay speed
├── velocity_heatmap.py      # build a speed heatmap over a whole clip
├── images/                  # sample input image + example outputs
├── mp4/                     # input/output videos (you provide inputs)
├── environment.yml          # conda environment definition
├── requirements.txt         # pip dependencies
└── README.md
```

`mp4/` contents and model weights (`*.pt`) are git-ignored — videos are large and
weights re-download automatically.
