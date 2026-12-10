# ISL_Learn_n_Analyse
Use the complete available ISLRTC dictionary dataset for dataset exploration and EDA, while using the Numbers subset for a focused computer-vision module. Build an interactive learning experience around reference videos, webcam practice, number composition and quizzes. Bring the analytical outputs together in a dashboard.

Notes by Member 1 (Dnyaneshwari):
dataset_manifest.csv is ready. item_id stays the same on every run, and rel_path is relative to the dataset folder.
numbers_manifest.csv is ready for Member 2, with number_value and number_word filled in.
Numbers folder checked: 43 videos.
32 single number signs: 1–21, 30, 50, 60, 70, 100, 500, 1000, 2000, 10000, 1 Lakh, 1 Crore. There is only 1 video per sign.
5 long videos with many signs each: 0–1 Crore, plus regional 1–10 from Mumbai, AP/Telangana, Odisha and Kerala.
6 are not number signs: Volt, 3G/4G/5G, 404.
There are no 00/000 signs, so the composition rule needs rethinking. 0, 22–29, 40, 80 and 90 are missing, and Zero is in the Z folder.
numbers_manifest.csv has a number_role column so you can filter by group.

```
Dataset Link : https://drive.google.com/drive/folders/1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco?usp=drive_link
```
## How ISL numbers are composed (verified from ISLRTC Numbers videos)

Numbers are signed digit by digit, followed by a place-value sign where needed.

- **Digits (0–9):** 30 = `3, 0`; 10000 = `1, 0, Thousand`
- **Place-value signs:** Hundred, Thousand, Lakh, Crore (Indian numbering system)
- There are **no** separate "00" or "000" signs, and no separate "Ten" sign.
  The "0" in 30 is the same sign as `Z/Zero.mp4`.

**Signs the recognition model needs: 14** → 0–9, Hundred, Thousand, Lakh, Crore

**Rule** (`compose()` in `src/numbers/composition_rules.py`):
digits stick together → Hundred multiplies → Thousand/Lakh/Crore bank the section.

| Video | Signs | Value |
|---|---|---|
| 30_Thirty | 3, 0 | 30 |
| 500_Five_Hundred | 5, Hundred | 500 |
| 2000_Two_Thousand | 2, Thousand | 2000 |
| 10000_Ten_Thousand | 1, 0, Thousand | 10000 |
| 100000_One_Lakh | 1, Lakh | 1,00,000 |
| 10000000_One_Crore | 1, Crore | 1,00,00,000 |

Test cases: `data/metadata/composition_tests.csv`
Sign timestamps: `data/metadata/number_segments.csv`
Not yet verified: numbers like 45 (assumed `4, 5`); 11–21 may be separate signs.

## Dataset access

Source: ISLRTC Indian Sign Language Dictionary (Government of India).
Google Drive: https://drive.google.com/drive/folders/1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco

Raw videos are **not** included in this repository.

To reproduce the notebooks:
1. Open the Drive link → right-click the folder → **Organize → Add shortcut** → My Drive.
2. Rename the shortcut to `ISL_Dataset`.
3. Open the notebooks in Google Colab and run them in order (01 → 02 → 03).
   Paths are set in the first cells (`DATA_ROOT`, `OUT_DIR`).

Outputs: `data/metadata/` (manifests), `reports/tables/` and `reports/figures/`.
Findings: `reports/findings.md`.

## Running the Learning App & Analytics Dashboard (Parts C & D)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional)* Connect your downloaded ISLRTC dataset folder:
   ```powershell
   $env:ISL_DATA_ROOT = "D:\Datasets\ISL_Dataset"
   ```
3. *(Optional)* To enable live CV predictions & Model Evaluation charts, run Member 2's pipeline:
   ```bash
   python -m src.numbers.dataset_builder --label-mode canonical14 --sample-fps 10.0 --download-landmarker
   python -m src.numbers.train_model
   python -m src.numbers.evaluate_model
   ```
4. Launch the integrated Streamlit application:
   ```bash
   python -m streamlit run src/app/Home.py 
   ```
   Open **6_Dashboard** in the sidebar (or from the Home card) to view the 5 analytical tabs: **Dataset Explorer**, **Numbers Dataset**, **Model Evaluation**, **Number Composition**, and **Learning Analytics**.

5. Run the automated test suite:
   ```bash
   pytest -v
   ```

Additional technical documentation is available in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [docs/EVENT_SCHEMA.md](docs/EVENT_SCHEMA.md).
