# Signova

Signova is a real-time desktop recogniser for the **Unified Arabic one-handed manual alphabet** (30 static letter classes) plus the **digits `0` to `9`** (40 classes total). It extracts 21 MediaPipe hand landmarks per frame, scores them with a trained `StandardScaler + LogisticRegression` pipeline using real `predict_proba` probabilities, and smooths output through a 10-frame `DecisionStabilizer` so committed signs hold steady without flicker. It is a **static-sign recogniser** for fingerspelled letters and single digits, not a continuous sentence or grammar translator.

> **Scope Note — Unified One-Handed Alphabet (Gulf Signers), Not Egyptian Body-Anchored Alphabet**
> The letter classifier was trained on **ArSL21L**, which was recorded by **50 Gulf signers**. It recognises the **unified Arabic one-handed in-air manual alphabet** and is **NOT** the Egyptian body-anchored alphabet (which uses torso, face, and two-handed placements). Accuracy on Egyptian signers has **not** been validated.

---

## Application & Sign Reference Sheets

### Desktop App
![Signova desktop interface showing committed letter, top-3 candidates, and transcript](docs/app_screenshot.png)

### Letters (30 classes)
![Reference sheet of the 30 Unified Arabic one-handed alphabet letter signs](docs/signs_letters.png)

### Digits `0`–`9` (10 classes)
![Reference sheet of the 10 Arabic sign language digit signs (0 to 9)](docs/signs_numbers.png)

*Reference sheet attribution: Letter images are from [ArSL21L](https://data.mendeley.com/datasets/8hrn3bvdvk/1) (CC BY 4.0, Batnasan et al.). Digit images (`0`–`9`) are from [Arabic Sign Language (ArSL) for Numbers](https://www.kaggle.com/datasets/eslamezzat/arabic-sign-language-arsl-for-numbers) (CC0, Eslam Ezzat).*

---

## Install and Run

Requirements: Python 3.11+ and a webcam. Install dependencies:

```bash
pip install -r requirements.txt
```

1. **Prepare the landmark & geometry CSV** (after downloading ArSL21L and the numbers dataset):
   ```bash
   python prepare_dataset.py --arsl21l path/to/ArSL21L --numbers path/to/Numbers --out data/arsl_and_numbers_features.csv
   ```
2. **Train the classifier** (with participant-grouped splits):
   ```bash
   python train_classifier.py --csv data/arsl_and_numbers_features.csv --out models/arsl_classifier.joblib --cv-folds 5
   ```
3. **Pre-warm the Egyptian Arabic TTS cache** (recommended once after install so the first utterance of each letter plays without network delay):
   ```bash
   python app.py --warm-tts
   ```
4. **Run the app:**
   ```bash
   python app.py
   ```

---

## Supported Classes (40)

Indices match `bundle["classes"]` inside `models/arsl_classifier.joblib`.

| Index | Label | Transliteration | Hand Shape |
|------:|:-----:|:----------------|:-----------|
| 0 | `0` | `0` | Closed fist with thumb tucked over curled fingers |
| 1 | `1` | `1` | Index finger extended upward, remaining fingers curled |
| 2 | `2` | `2` | Index and middle fingers extended in a V, others curled |
| 3 | `3` | `3` | Index, middle, and ring fingers extended upward, pinky curled |
| 4 | `4` | `4` | Four fingers extended and spread, thumb folded across palm |
| 5 | `5` | `5` | All five fingers open and spread |
| 6 | `6` | `6` | Index pointing downward with thumb extended sideways |
| 7 | `7` | `7` | Index and middle fingers spread upward in a V facing camera |
| 8 | `8` | `8` | Index and middle fingers pointing downward |
| 9 | `9` | `9` | Thumb and index curled into a hook/ring, wrist angled |
| 10 | `ا` | `alif` | Closed fist with thumb extended straight upward |
| 11 | `ب` | `baa` | Index finger extended straight up, thumb and other fingers closed |
| 12 | `ة` | `taa marbuta` | Thumb, index, and middle fingers raised in a three-way spread |
| 13 | `ت` | `taa` | Index and middle fingers extended upward together |
| 14 | `ث` | `thaa` | Index, middle, and ring fingers extended upward |
| 15 | `ج` | `jiim` | Fingers curved into a C-shape facing sideways |
| 16 | `ح` | `haa` | Index and middle fingers curved/hooked, thumb open |
| 17 | `خ` | `khaa` | Four fingers extended horizontally together, thumb tucked |
| 18 | `د` | `daal` | Index finger curved/hooked forward, other fingers curled |
| 19 | `ذ` | `dhaal` | Thumb and index open in an L/C pinch shape, others curled |
| 20 | `ر` | `raa` | Index finger extended upward and slightly angled |
| 21 | `ز` | `zaay` | Index and middle fingers crossed/hooked together |
| 22 | `س` | `siin` | Four fingers extended upward and held together, thumb tucked |
| 23 | `ش` | `shiin` | All five fingers extended and spread wide |
| 24 | `ص` | `saad` | Tightly closed fist with thumb across curled fingers |
| 25 | `ض` | `daad` | Thumb extended sideways from a closed fist |
| 26 | `ط` | `taa'` | Index pointing forward/downward with thumb touching middle |
| 27 | `ظ` | `dhaa'` | Thumb up and index extended horizontally (L-shape sideways) |
| 28 | `ع` | `ayn` | Index and middle fingers extended horizontally together |
| 29 | `غ` | `ghayn` | Four fingers extended horizontally with thumb raised |
| 30 | `ف` | `faa` | Thumb and index pinched into a loop, remaining fingers curled |
| 31 | `ق` | `qaaf` | Thumb, index, and middle fingertips pinched together |
| 32 | `ك` | `kaaf` | Open flat palm facing camera with fingers together |
| 33 | `ل` | `laam` | Thumb and index extended at a right angle (L-shape) |
| 34 | `لا` | `laam alif` | Thumb, index, and pinky extended (ILY-style shape) |
| 35 | `م` | `miim` | All fingertips pinched/gathered together at the thumb |
| 36 | `ن` | `nuun` | Closed fist with thumb tucked between curled index and middle |
| 37 | `ه` | `haa'` | Thumb and fingertips gathered in a compact O-fist |
| 38 | `و` | `waaw` | Thumb and index forming a closed O-ring, other fingers curled |
| 39 | `ي` | `yaa` | Thumb and pinky extended outward, middle three fingers curled |

---

## Use the Model in Your Own Code

```python
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from signova_hog import extract_combined_features

bundle = joblib.load("models/arsl_classifier.joblib")
pipeline = bundle["pipeline"]
classes = bundle["classes"]

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="mediapipe/hand_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)
with vision.HandLandmarker.create_from_options(options) as detector:
    rgb = cv2.cvtColor(cv2.imread("hand.jpg"), cv2.COLOR_BGR2RGB)
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if res.hand_landmarks:
        lms = [[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]]
        handed = res.handedness[0][0].category_name if res.handedness else "Right"
        feat = extract_combined_features(lms, label=handed, include_hog=bundle["use_hog"])
        probs = pipeline.predict_proba(feat.reshape(1, -1))[0]
        top_idx = int(probs.argmax())
        print(f"Predicted: {classes[top_idx]} ({probs[top_idx] * 100:.1f}%)")
```

---

## Model Card

- **Model:** `StandardScaler -> LogisticRegression` (`models/arsl_classifier.joblib`, 56 input features: 14-D invariant hand geometry + 42-D wrist-centered normalized landmarks, `HOG=False`).
- **Training Data (15,093 usable samples across 40 classes):**
  - **ArSL21L:** `13,223` samples across `30` letter classes (`529` skipped with no hand detected; `450` samples of `al -> ال` dropped; `ya` + `yaa` merged into `ي`), recorded by **50 distinct participants**.
  - **Arabic Sign Language Numbers:** `1,870` samples across digits `0`–`9` (`0` skipped; `122` samples of `10` dropped).
- **Split Method:**
  - `GroupShuffleSplit` (80/20 on `participant_id`: `12,815` train / `2,278` validation) and `5-fold GroupKFold`.
  - ArSL21L has 50 explicit participant IDs (`arsl21l:p1001` etc.), so no signer appears in both train and validation. The Kaggle numbers dataset does not provide participant IDs, so each number image is its own group (`numbers:<digit>:<idx>`).
- **Measured Accuracy:**
  - **Combined 40-class `GroupShuffleSplit` validation (`n=2,278`):** **`97.06%`** (`5-fold GroupKFold`: **`95.26% ± 0.86%`**).
  - **ArSL21L-only 30-letter `GroupShuffleSplit` validation (`n=2,699`, 10 unseen signers):** **`95.33%`** (`5-fold GroupKFold`: **`94.57% ± 0.96%`**).
- **Per-Class Recall (40-class `GroupShuffleSplit` validation, `n=2,278`):**
  - **100.00%:** `0` (62), `1` (36), `2` (39), `3` (27), `4` (37), `5` (31), `6` (44), `7` (37), `8` (31), `9` (33), `ة` (62), `ج` (58), `ر` (63), `غ` (58), `لا` (62), `م` (63), `ي` (126).
  - **95%–99%:** `ت` `98.41%` (63), `ث` `98.41%` (63), `ش` `98.41%` (63), `ط` `98.41%` (63), `ك` `98.41%` (63), `ب` `98.39%` (62), `ص` `98.39%` (62), `ض` `98.36%` (61), `ه` `98.33%` (60), `ظ` `98.28%` (58), `ع` `98.28%` (58), `س` `96.83%` (63), `و` `96.83%` (63), `ا` `96.67%` (60), `خ` `95.16%` (62).
  - **83%–94%:** `ذ` `93.65%` (63), `ل` `93.55%` (62), `د` `93.44%` (61), `ح` `92.59%` (54), `ن` `92.06%` (63), `ز` `88.71%` (62), `ف` `84.75%` (59), `ق` `83.61%` (61).
- **Known Failure Modes (Top Confused Pairs on `GroupShuffleSplit`):**
  - `ف` -> `ه` (`8` samples lost), `ق` -> `ف` (`4`), `ق` -> `ه` (`4`), `ح` -> `خ` (`3`), `ذ` -> `ق` (`3`). Closed-loop/pinch shapes (`ف`, `ق`, `ه`) look similar in 2D landmark projections when viewed straight-on.
- **What Data Would Improve It:**
  - Additional multi-signer samples of `ق`, `ف`, `ز`, and `ه` from varied wrist yaw/pitch angles, participant-labelled number recordings, and enabling `--include-hog` in `prepare_dataset.py` to capture finger-overlap texture.

---

## Licensing & Attribution

- **Code:** Licensed under the [MIT License](LICENSE).
- **ArSL21L (Letters):** [Mendeley Data `8hrn3bvdvk/1`](https://data.mendeley.com/datasets/8hrn3bvdvk/1) — **CC BY 4.0**.
- **ArASL / ArSL2018 (Optional Alphabet):** [Mendeley Data `y7pckrw6z2/1`](https://data.mendeley.com/datasets/y7pckrw6z2/1) — **CC BY 4.0**.
- **Arabic Sign Language (ArSL) for Numbers:** [Kaggle `eslamezzat/arabic-sign-language-arsl-for-numbers`](https://www.kaggle.com/datasets/eslamezzat/arabic-sign-language-arsl-for-numbers) — **CC0 (Public Domain)**.

---

## Troubleshooting

- **`Bootstrap mode · hand-written defaults (not trained)` chip in the top bar:** `models/arsl_classifier.joblib` was not found, so the app fell back to 21 hand-written default specs. Run `prepare_dataset.py` and `train_classifier.py` (or restore `models/arsl_classifier.joblib`) to switch to the trained model.
- **Sign keeps flickering or not committing:** Check that the Mode dropdown is set to **`Static Letters & Numbers`**. The 10-frame `DecisionStabilizer` (7/10 votes + `0.10` top-2 margin to commit, 5 consecutive frames to switch) only runs in **`Static Letters & Numbers`** mode.
- **Delay on the first spoken letter:** The first utterance of an uncached label makes a network call to Microsoft Edge TTS (`~2.8–3.7s`). Run `python app.py --warm-tts` once to pre-populate `.tts_cache/` so cached playback starts immediately.
