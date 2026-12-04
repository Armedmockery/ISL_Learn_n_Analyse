# ISL Data Explorer & Interactive Number Learning System — Technical Report

**Repository:** `ISL_Learn_n_Analyse` (Branch: `feature/part-d-final-integration`)
**Dataset Source:** Indian Sign Language Research and Training Centre (ISLRTC), Government of India

---

## 1. Problem Statement & System Scope

People learning Indian Sign Language (ISL) need accessible ways to view reference signs, practice with visual feedback, and verify multi-sign number expressions. At the same time, the full ISLRTC dictionary video archive provides a rich Data Science subject for reproducibility, video-format standardization, duplicate detection, and metadata quality analysis.

### Scope Boundary
- **Whole-dataset scope (Part A):** Descriptive exploration and quality auditing across the complete ISLRTC video collection.
- **Focused CV scope (Part B):** Recognition of the **14 canonical ISL number tokens** (`0`–`9`, `Hundred`, `Thousand`, `Lakh`, `Crore`) and Indian place-value composition.
- **Not claimed:** Continuous unrestricted ISL conversation translation or certified ISL proficiency assessment.

---

## 2. Modular Architecture & Team Integration

| Layer | Owner | Key Modules & Outputs | Interface Contract |
|---|---|---|---|
| **Part A — Data & EDA** | Member 1 | `notebooks/01–03`, `data/metadata/*.csv`, `reports/tables/tables/*.csv`, `reports/figures/figures/*.png`, `reports/findings.md` | Stable `item_id` manifests + reproducible summary tables/figures |
| **Part B — CV & ML** | Member 2 | `src/numbers/{video_reader,frame_sampler,hand_landmarks,feature_extraction,dataset_builder,sequence_recognition,train_model,evaluate_model,predict,webcam_demo}.py` | `predict_sign(...)`, `NumberSequenceRecognizer`, `compose()`, artifacts in `data/processed/numbers/`, `models/numbers/`, `reports/numbers/` |
| **Part C — Learning App** | Member 3 | `src/app/Home.py`, `src/app/pages/1_Learn.py`–`5_Progress.py`, `src/app/components/{data_loader,event_logger,inference_ui,ui_theme}.py` | Consumes `src.numbers` API; logs opt-in events to `data/analytics/learning_events.csv` |
| **Part D — Dashboard & Integration** | Member 4 | `src/analytics/{dataset_metrics,model_metrics,composition_metrics,learning_metrics,charts}.py`, `src/app/pages/6_Dashboard.py`, `tests/analytics/`, `tests/integration/`, `docs/` | Reads saved EDA/evaluation outputs and normalized app events into 5 isolated analytical tabs |

---

## 3. Methodology by Component

### 3.1 Whole-Dataset EDA Findings (Member 1)
- **Scale & Integrity:** 15,393 total video files (`15,184` unique after flagging `209` MD5-exact duplicates across A–Z and New 2500), covering `13,410` distinct labels (`84.6` hours), with `0` unreadable files.
- **Technical Heterogeneity:** 5 frame rates (`24`, `25`, `30`, `50`, `60` fps) and 6 resolutions (`88%` at `1920x1080`, plus `1280x720`, `3840x2160`, `960x540`, `720x576`, `720x480`). This directly motivates Member 2's time-based sampling and target frame resizing.
- **Numbers Subset (`43` clips):** `32` single-number clips, `5` multi-sign compilations, and `6` non-number words (`3G`, `4G`, `5G`, `120 Volt`, `240 Volt`, `404 error`). `"Zero"` resides in `Z/Zero.mp4` (`dataset_manifest.csv`).

### 3.2 Numbers Computer-Vision & ML Pipeline (Member 2)
- **Frame Sampling & Trimming:** Samples clips by timestamp (`sample_fps=10.0`), resizing to `(640, 360)` and optionally trimming to `active_windows.csv`.
- **Landmark Feature Engineering:** Extracts 21-point 3D MediaPipe hand landmarks (supporting both legacy Solutions API and MediaPipe `1.x` Tasks API), normalizes relative to wrist and palm scale, computes curl cosines, fingertip spreads, palm normals, two-hand wrist deltas, and inter-frame velocities (`SUMMARY_DIM=452`, `DTW_FRAME_DIM=128`). Undetected hands stay `NaN` and are imputed inside the Scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler`).
- **Leakage-Safe Splitting & Baselines:** Trains KNN, Random Forest, and DTW Sequence Classifier using strict `video_id`-grouped splits. Refuses to fabricate train/val/test evaluation when any class has `< 2` unique videos (unless `--allow-single-video-prototype` is explicitly requested).

### 3.3 Number Composition Convention
Verified from ISLRTC videos in `data/metadata/composition_tests.csv`:
- Digits (`0`–`9`) accumulate left-to-right; `Hundred` multiplies the pending value by `100`; `Thousand`, `Lakh`, and `Crore` bank the current section (`compose()` in `src/numbers/composition_rules.py`).
- All 9 cases in `composition_tests.csv` (6 video-verified, 3 assumed multi-unit cases) pass live verification (`100%` exact match).

### 3.4 Learning Studio & Event Tracking (Members 3 & 4)
- **Learning Modules:** `1_Learn` (reference playback), `2_Practice` (2s webcam burst or clip upload), `3_Build_Number` (keypad + sequential CV recognition), `4_Quiz` (4 modes with separate recording of model prediction vs. learner answer), and `5_Progress` (session summary).
- **Analytics Integration (`src/analytics/` & `6_Dashboard.py`):**
  - Strictly separates Whole-Dataset EDA, Numbers Dataset, Model Evaluation, Number Composition, and Learning Analytics into five dedicated tabs with explicit data-source banners.
  - Handles absent runtime artifacts (`data/processed/numbers/`, `models/numbers/`, `reports/numbers/`, `data/analytics/learning_events.csv`) gracefully with clear instructional empty states instead of exceptions or fabricated metrics.

---

## 4. Limitations, Ethics & Reproducibility

1. **Single-Video-Per-Sign Bottleneck:** Raw ISLRTC `Numbers/` contains only 1 clip per standalone number sign and no signer IDs. Valid held-out evaluation requires populating `data/metadata/number_segments.csv` with segmented tokens from the 5 compilation videos or adding permitted multi-signer recordings.
2. **Domain Shift & Non-Manual Cues:** Hand-landmark models trained on studio dictionary clips can degrade under different webcam lighting, angles, or backgrounds, and do not capture facial/body grammar.
3. **Privacy & Attribution:** Progress logging is strictly opt-in (`save_progress=False` by default), stores only anonymised tokens/outcomes (never raw video), and credits ISLRTC (Government of India). Raw videos are never redistributed in the repository.

---

## 5. Verification & Testing

- **Unit & Module Tests:**
  - `tests/numbers/`: Composition rules, OpenCV reading/sampling, landmark normalization, dataset deduplication, video-level split enforcement, DTW & sequence state machine, missing model/camera handling.
  - `tests/app/`: Canonical 14-class lesson coverage, composition examples, consent-gated event logger, retry counter tracking.
  - `tests/analytics/`: Exact parity with Member 1 CSV KPIs/totals, Numbers coverage, model evaluation state handling, composition error classification, and safe boolean parsing.
- **Integration & UI Smoke Tests (`tests/integration/`):**
  - Cross-module synthetic pipeline (`train_baseline_models` → `evaluate_models` → `predict_sign` → `compose` → `log_learning_event` → `compute_learning_analytics`).
  - `streamlit.testing.v1.AppTest` execution across `Home.py` and all 6 pages (`1_Learn.py` through `6_Dashboard.py`).
