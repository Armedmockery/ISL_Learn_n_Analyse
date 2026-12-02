# Dataset Findings: ISLRTC ISL Dictionary (Member 1: Data & EDA)

Source: ISLRTC Indian Sign Language Dictionary, Google Drive (accessed Dec 2026).
Raw videos are not redistributed. See README for the access guide.

## 1. Size and integrity
- 15,393 video files; **15,184 unique** after removing exact copies, covering **13,410 distinct labels** (84.6 hours).
- **0 unreadable files.** Every video opened and returned frames.
- **209 exact duplicate copies (1.4%)**, found by MD5 fingerprinting. About 203 are shared between the A–Z folders
  and "New 2500 ISL Dictionary Videos", concentrated in letters A–I.
- Source labelling error: `Body.mp4` and `Body_(Sign_2).mp4` are byte-identical despite being labelled as different signs.
- Duplicates are flagged (`quality_flag`), not deleted.

## 2. Collections
| Collection | Unique videos | Median duration |
|---|---|---|
| A–Z dictionary | 10,738 | 13.0 s |
| New 2500 | 3,986 | 18.4 s |
| MHSL 259 (mental health) | 259 | 31.0 s |
| NCERT 156 (academic concepts) | 156 | 65.6 s |
| Numbers | 43 | 4.0 s |

A–Z folders reflect alphabetical indexing, not topic categories.

## 3. Duration
- Durations are **right-skewed**: the mean exceeds the median in every collection (A–Z: 19.0 s vs 13.0 s), so medians are reported.
- All 71 duration outliers (beyond 3×IQR) are valid long-form content, such as concept explanations
  (Commutative Property, 269 s; Urbanization, 218 s) or compilations. None are corrupt.

## 4. Video format
- 88% are 1920×1080. There are 6 resolutions in total, including about 70 older, squarer TV-format videos (720×576, 720×480).
- 5 frame rates: 25 fps (61%), 24, 30, 50, 60.
- **Implication:** the vision pipeline must standardise frame size and sample frames by time, not by frame count.

## 5. Variants, meanings and regions
- 1,116 videos are alternative signs for the same word (`Sign_2`… or numbered only). Example: Pencil has 7.
- 1,020 videos separate different meanings of one English word. Example: Degree (Certificate, Math, Range).
- Only **24 videos (0.16%)** are marked as regional forms. **No signer identity is recorded.**
- 70 variants are numbered without saying which meaning they show (e.g. `Interest (1).mp4`).
- **Implication:** English word ≠ ISL sign. Labels must keep their qualifiers, and signer-independent evaluation isn't possible.

## 6. Numbers subset
- 43 videos: **32 single number signs**, 5 multi-sign compilations (0–1 Crore and 4 regional 1–10), and 6 non-number words (3G, 240 Volt…).
- **Only 1 video per number sign.**
- **How numbers are composed (verified by watching the videos):** digits are signed one after another, followed by a place-value sign.
  30 = `3, 0`; 10000 = `1, 0, Thousand`; 1 Lakh = `1, Lakh`. There are no "00/000" or "Ten" signs, and the 0 matches `Z/Zero.mp4`.
- The recognition task reduces to **14 signs**: 0–9, Hundred, Thousand, Lakh, Crore.
  This removes the gaps for 40/80/90 and adds examples per sign, since place-value signs appear in many videos.
- Rule and tests: `composition_tests.csv` (6 video-verified cases pass). Manual sign timestamps: `number_segments.csv`.

## 7. Motion analysis (frame-difference method)
- Numbers: signing fills about 64% of each clip, with about 1.4 s of stillness at the start and end, so trimming is recommended.
- Automatic boundaries compared with manual timing: starts are accurate to about 0.1 s; ends run about 0.5 s late, because lowering the hands back to rest is also movement.
- A–Z sample (150 videos): about 88% of moments contain movement, with no long pauses mid-video.
  Manual viewing of some videos showed long still periods: [fill in after checking the motion charts].
- Output: `active_windows.csv`.

## 8. Limitations
- No signer IDs and almost no regional metadata.
- One example per number sign, so more examples must come from cutting compilations into single signs or recording permitted new videos.
- Duplicate detection only finds exact copies, not re-encoded versions of the same video.
- Meaning tags in filenames are inconsistent, and some variants are unlabelled.

## 9. Hand-offs
- **Member 2:** `numbers_manifest.csv`, `number_segments.csv`, `active_windows.csv`, the 14-sign class list,
  and the format notes in Section 4.
- **Member 4:** `tables/` (KPIs, counts, durations, formats, tags) and `figures/`, ready for the Dataset Explorer tab.
