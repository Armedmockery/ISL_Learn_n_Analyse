# Part B — Numbers Computer-Vision Module (Member 2)

This module implements the Computer Vision, Machine Learning, Temporal Sequence Recognition, Number Composition integration, and Live Webcam Demonstration pipeline for the **ISL_Learn_n_Analyse** Numbers scope.

It builds directly on Member 1's manifests (`data/metadata/numbers_manifest.csv`, `dataset_manifest.csv`, `active_windows.csv`, `number_segments.csv`) and reuses `src/numbers/composition_rules.py` without modifying any existing Member 1 files.

---

## 1. Module Architecture

```text
src/numbers/
├── __init__.py               # Public exports (predict_sign, NumberSequenceRecognizer, compose, ...)
├── composition_rules.py      # [Member 1 - PRESERVED] 14 canonical signs & compose()
├── config.py                 # Configurable paths (ISL_DATA_ROOT) & hyperparameters
├── video_reader.py           # OpenCV video inspection & failure recording
├── frame_sampler.py          # Time-based reproducible sampling & active-window/segment loading
├── hand_landmarks.py         # MediaPipe Hands extraction (Tasks API & legacy Solutions API)
├── feature_extraction.py     # Wrist/scale normalization, palm normal, curl, motion & DTW sequences
├── dataset_builder.py        # Reproducible, deduplicated dataset generation -> data/processed/numbers/
├── sequence_recognition.py   # DTW sequence classifier & multi-sign state machine
├── train_model.py            # Video-grouped KNN, Random Forest & DTW training -> models/numbers/
├── evaluate_model.py         # Video-level evaluation, confusion matrices & reports -> reports/numbers/
├── predict.py                # Reusable predict_sign(...) & NumberSequenceRecognizer API
├── webcam_demo.py            # Optional live OpenCV webcam demonstration
└── README.md                 # This guide
```

---

## 2. Dataset Convention & Known Limitations

Per Member 1's verified findings (`reports/findings.md` & `README.md`):
- There are **no `"00"` or `"000"` signs** in the ISLRTC Numbers videos.
- Numbers are signed digit-by-digit (`0`–`9`) plus Indian place-value signs (`Hundred`, `Thousand`, `Lakh`, `Crore`) — **14 canonical sign classes** (`SIGN_CLASSES` in `src/numbers/composition_rules.py`).
- `"Zero"` is located in `Z/Zero.mp4` (`dataset_manifest.csv`), not in `Numbers/`.
- **Critical data limitation:** The raw `Numbers/` folder has **only 1 video per single number sign** and **no signer identity metadata**.
  - Because splitting frames from the same video across train/test causes data leakage, `train_model.py` enforces **video-level grouping** (`video_id`) and **refuses to fabricate evaluation splits** when a class has fewer than 2 unique videos.
  - To enable valid train/val/test evaluation, populate `data/metadata/number_segments.csv` with segmented tokens from `Numbers_(0-1_Crore).mp4` and the 4 regional `1-10` compilations, or add permitted multi-signer recordings.

---

## 3. Installation & Dependencies

Tested locally on Python 3.12 (Windows) using:

```bash
python -m pip install -r requirements.txt
```

Core dependencies: `opencv-python`, `mediapipe`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `pytest`.

### MediaPipe HandLandmarker Asset (`mediapipe >= 1.0`)
- If `mediapipe.solutions.hands` is present (MediaPipe `<= 0.10.21`), it is used automatically.
- On MediaPipe `1.x` (Tasks API), place `hand_landmarker.task` at `models/numbers/hand_landmarker.task`, set `MEDIAPIPE_HAND_LANDMARKER_MODEL`, or pass `--download-landmarker` to `dataset_builder.py` / `webcam_demo.py`.

---

## 4. Dataset Path Configuration

Raw videos are **not** stored in Git. Download the ISLRTC dataset from the Google Drive link in the root `README.md` and point `ISL_DATA_ROOT` to the extracted folder (or place it in `data/raw/`).

**PowerShell:**
```powershell
$env:ISL_DATA_ROOT = "D:\Datasets\ISL_Dataset"
```

**macOS/Linux:**
```bash
export ISL_DATA_ROOT="/path/to/ISL_Dataset"
```

---

## 5. Execution Commands

Run all commands from the repository root (`ISL_Learn_n_Analyse/`):

### Step 1: Feature & Sequence Dataset Extraction
Outputs to `data/processed/numbers/` (`numbers_features.csv`, `numbers_sequences.npz`, `extraction_failures.csv`, `dataset_summary.json`):
```bash
python -m src.numbers.dataset_builder --label-mode canonical14 --sample-fps 10.0 --download-landmarker
```

### Step 2: Model Training (KNN, Random Forest, DTW)
Outputs saved to `models/numbers/` (`knn_pipeline.joblib`, `random_forest_pipeline.joblib`, `dtw_model.joblib`, `best_model.joblib`, `model_metadata.json`, `split_indices.json`):
```bash
python -m src.numbers.train_model
```
*(If working only with the base 1-video-per-sign clips for a non-evaluated prototype demo, pass `--allow-single-video-prototype`.)*

### Step 3: Model Evaluation (Video-Level Untouched Test Split)
Outputs saved to `reports/numbers/` (`evaluation_summary.json`, `model_comparison.csv`, `classification_report.txt`, `confusion_matrix_*.png`):
```bash
python -m src.numbers.evaluate_model
```

### Step 4: Live Webcam Demo (Optional Practical Demo)
Controls: `[C]` or `Enter` = complete & compose number, `[R]` = reset sequence, `[Q]` / `Esc` = quit.
```bash
python -m src.numbers.webcam_demo --camera 0
```
*Note: Live webcam recognition is a practical demonstration and is not equivalent to offline benchmark evaluation.*

### Step 5: Run Automated Tests
```bash
pytest tests/numbers -v
```

---

## 6. Prediction Interface & Member 3 Integration Guide

Member 3 (Application / UI / Dashboard) does not need to call internal feature extraction or OpenCV helpers directly. Import the stable public interface from `src.numbers`:

### Single-Sign Prediction (`predict_sign`)
Accepts a video path (`str | Path`), list of RGB frames, `SampledClip`, `LandmarkSequence`, `ClipFeatures`, or pre-extracted NumPy feature vector (`(452,)` or `(T, 128)` for DTW).

```python
from src.numbers import predict_sign

result = predict_sign("path/to/sign_clip.mp4")
print(result)
```

**Output Format (`dict`):**
```python
{
    "status": "success",          # "success" | "uncertain" | "no_hand" | "model_missing" | "error"
    "predicted_sign": "1",        # Predicted canonical token or None
    "confidence": 0.92,           # Prediction probability [0.0, 1.0]
    "recognized_sequence": [],    # Accumulated tokens when using sequential mode
    "composed_number": None,      # Always None until sequence is validated & complete
    "sequence_complete": False,
    "message": "Prediction confident."
}
```

### Multi-Sign Sequential Recognition & Number Composition (`NumberSequenceRecognizer`)
```python
from src.numbers import NumberSequenceRecognizer

recognizer = NumberSequenceRecognizer()  # loads models/numbers/best_model.joblib

# Feed consecutive sign clips or rolling webcam/frame windows
for idx, clip_frames in enumerate(sign_clips):
    step = recognizer.predict(clip_frames, timestamp_s=idx * 1.0, update_sequence=True)
    print(step["predicted_sign"], step["recognized_sequence"])

# Compose only after the full sequence is completed and validated
final_result = recognizer.complete_sequence()
if final_result["sequence_complete"]:
    print("Tokens:", final_result["recognized_sequence"])
    print("Composed Value:", final_result["composed_number"])

recognizer.reset_sequence()
recognizer.close()
```

### Model Storage Locations
- `models/numbers/best_model.joblib` — Best tabular Scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler` + classifier)
- `models/numbers/knn_pipeline.joblib` — Baseline KNN pipeline
- `models/numbers/random_forest_pipeline.joblib` — Baseline Random Forest pipeline
- `models/numbers/dtw_model.joblib` — Temporal DTW sequence classifier
- `models/numbers/model_metadata.json` — Expected `class_labels`, feature names, validation scores, and data-split feasibility notes
