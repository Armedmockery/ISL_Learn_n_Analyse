# Learning Event Tracking Schema & Privacy Specification

**Owner:** Member 4 (Dashboard & Integration), integrated with Member 3 (`src/app/components/event_logger.py`)

## 1. Storage & Consent Model

- **File path:** `data/analytics/learning_events.csv` (local-only; not committed to Git).
- **Consent gate:** Events are only appended when the sidebar toggle **Save anonymised progress** (`st.session_state["save_progress"]`) is enabled (defaults to `False`).
- **Privacy boundary:** No raw webcam frames, video uploads, names, emails, or IP addresses are stored. Each browser session receives a random 10-character hex `session_id`.

## 2. CSV Column Schema

| Column | Type | Description | Source / Producer |
|---|---|---|---|
| `event_id` | `str` (12-char hex) | Unique identifier per logged event | `event_logger.log_learning_event` |
| `timestamp_utc` | ISO-8601 UTC string | Event creation timestamp | `datetime.now(timezone.utc)` |
| `session_id` | `str` (10-char hex) | Random anonymised browser session ID | `get_or_create_session_id` |
| `event_type` | `str` | `"practice"` \| `"composition"` \| `"quiz"` | Pages 2, 3, 4 |
| `question_type` | `str` | `"single_sign"`, `"number_builder"`, `"video_to_label"`, `"label_to_video"`, `"composition_quiz"`, `"webcam_challenge"` | Pages 2, 3, 4 |
| `expected_answer` | `str` | Target canonical sign token or expected integer value | Pages 2, 3, 4 |
| `learner_answer` | `str` | Learner selection, comma-joined tokens, or webcam self-check (`"Yes"`/`"No"`/`"Unsure"`) | Pages 2, 3, 4 |
| `model_prediction` | `str` | Predicted sign from `predict_sign()` or composed output | `src.numbers.predict_sign` / `compose` |
| `model_confidence` | `float` or empty | Prediction probability `[0.0, 1.0]` when CV model ran | `src.numbers.predict_sign` |
| `model_status` | `str` | `"success"`, `"uncertain"`, `"no_hand"`, `"model_missing"`, `"error"`, or `""` | `src.numbers.predict_sign` |
| `is_correct` | `bool` or empty | Evaluation against ground-truth key (`pd.NA` for unconfident/no-hand CV steps) | Pages 2, 3, 4 |
| `attempt_number` | `int` (>= 1) | 1-based retry counter per target/question in session | `next_attempt_number` |

## 3. Safe Normalization Rules (`src/analytics/learning_metrics.py`)

When `learning_events.csv` mixes `True`, `False`, and empty `""` values (for example, unconfident webcam attempts), pandas may load `is_correct` as string/object dtype. `parse_optional_bool()` maps `"true"`/`"1"`/`"yes"` → `True`, `"false"`/`"0"`/`"no"` → `False`, and empty/unknown values → `pd.NA` so `"False"` is never miscounted as `True`.
