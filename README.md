
# Roadwatch — Helmet & Number Plate Detection

A YOLOv8-based computer vision application that detects motorcycles, riders wearing or not wearing helmets, and number plates across images and videos — deployed as an interactive **Streamlit** web app with an in-session violation gallery and ZIP evidence export.

[![Live Demo](<https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white>)](https://helmet-and-numberplate-detection.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Model-YOLOv8n-00FFFF?style=for-the-badge&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](<https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white>)](https://opencv.org/)

**Live App:** [helmet-and-numberplate-detection.streamlit.app](https://helmet-and-numberplate-detection.streamlit.app)

---

## Overview

**Roadwatch** uses a custom-trained **YOLOv8n** object detection model (`runs/detect/train/weights/best.pt`, `6.2 MB`) trained on four classes:

- `bike`
- `helmet`
- `no-helmet`
- `number-plate`

The repository includes both:

1. **A Streamlit Web App (`app.py`)** for live browser-based testing, visual inspection, and downloadable violation evidence.
2. **A Local Desktop Script (`main.py`)** using OpenCV for direct local detection and saving violation snapshots to disk.

---

## Key Features

- **Image & Camera Detection:** Upload images (`.jpg`, `.jpeg`, `.png`, `.webp`) or capture a photo directly via webcam.
- **Video Processing:** Process uploaded videos (`.mp4`, `.avi`, `.mov`, `.mkv`) frame-by-frame with configurable **frame step** and **violation cooldown** sliders to balance speed and reduce near-duplicate captures.
- **Number Plate Cropping:** Automatically extracts and displays cropped bounding-box regions of detected number plates for easy review.
- **Interactive Controls:** Adjust **Confidence** (default `0.40`, aligned with the model's peak F1 threshold) and **IoU** (default `0.45`) thresholds from the sidebar, and verify loaded class mappings with **Check model**.
- **Violations Gallery & ZIP Export:** Stores detected `no-helmet` violation snapshots in `st.session_state` (ephemeral per user session — no data leaks across visitors) with **single PNG download** and one-click **`Violations_Evidence.zip`** export.
- **Structured Detection Table:** Inspect class labels, mapped categories, confidence scores, and bounding-box coordinates (`x1, y1, x2, y2`) in an expandable table.

---

## Model Performance

From the F1-Confidence evaluation curve (`FYP_Graphs/BoxF1_curve.png`), the model achieves:

- **Peak F1-Score (All Classes):** `0.90` at confidence threshold `0.403`
- **Strongest Class:** `number-plate` (stays near `~0.94–0.95` across a broad confidence plateau from roughly `0.25` to `0.65`)
- **`bike` & `helmet`:** Stable around `~0.89–0.90` near the optimal threshold
- **`no-helmet`:** Peaks near `~0.87` around `0.40`, dropping off earlier than the other classes above `~0.65` (so lowering the threshold slightly toward `0.25–0.35` can help in blurry footage at the cost of extra false positives)

### Evaluation Graphs

|              Training Results              |                F1-Confidence Curve                |
| :-----------------------------------------: | :------------------------------------------------: |
| ![Training Results](FYP_Graphs/results.png) | ![F1-Confidence Curve](FYP_Graphs/BoxF1_curve.png) |

|                Precision-Recall Curve                |                   Confusion Matrix                   |
| :---------------------------------------------------: | :--------------------------------------------------: |
| ![Precision-Recall Curve](FYP_Graphs/BoxPR_curve.png) | ![Confusion Matrix](FYP_Graphs/confusion_matrix.png) |

---

## Project Structure

```text
helmet_and_numberplate_dection/
├── .streamlit/
│   └── config.toml                  # Streamlit theme/UI configuration
├── FYP_Graphs/
│   ├── BoxF1_curve.png              # F1 vs confidence curve
│   ├── BoxPR_curve.png              # Precision-Recall curve
│   ├── confusion_matrix.png         # Class confusion matrix
│   └── results.png                  # Training & validation metrics per epoch
├── runs/
│   └── detect/
│       └── train/
│           └── weights/
│               └── best.pt          # Trained YOLOv8n weights (6.2 MB)
├── app.py                           # Streamlit web application (Roadwatch)
├── main.py                          # Local OpenCV detection script
├── train.py                         # Model training script
├── requirements.txt                 # Python dependencies (Streamlit Cloud ready)
├── packages.txt                     # Linux system libraries (libgl1, libglib2.0-0)
├── .gitignore                       # Excludes datasets, caches, local evidence & temp weights
└── README.md
```

---

## Run Locally

### 1. Clone the repository

```bash
git clone [https://github.com/RafayTheAIEngineer/helmet_and_numberplate_dection.git](https://github.com/RafayTheAIEngineer/helmet_and_numberplate_dection.git)
cd helmet_and_numberplate_dection
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Launch the Streamlit app

```bash
streamlit run app.py
```

The default model path in the sidebar points to `runs/detect/train/weights/best.pt`.

> **Note for `main.py` (local OpenCV window):** `requirements.txt` uses `opencv-python-headless` for cloud deployment. If you run `main.py` locally with GUI display windows (`cv2.imshow`), install `opencv-python` instead in your local environment.

---

## Known Limitations & Roadmap

- **Motion blur & lighting shifts:** Fast-moving motorcycles, night scenes, or camera angles very different from the training set can lower recall on small `number-plate` and `no-helmet` regions.
- **Frame-level video inference:** Standard per-frame prediction has no temporal memory, which can cause bounding-box flickering and repeated violation captures across consecutive frames.
- **Planned upgrades:**
  - Integrate **ByteTrack** multi-object tracking (`model.track(..., persist=True)`) to assign unique IDs per violator and save only one snapshot per rider.
  - Add **OCR** to extract alphanumeric text from cropped number plates.
  - Add a **FastAPI** inference endpoint for decoupled backend/mobile integration.

---

## Educational Notice

This project is built for **educational and demonstration purposes only**. Object detection models can produce false positives or missed detections, so violation snapshots must be reviewed by a human before any real-world action.

---

## Author

**Abdul Rafay** — [@RafayTheAIEngineer](https://github.com/RafayTheAIEngineer)
