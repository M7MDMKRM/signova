# Signova — Unified Arabic One-Handed Alphabet & Numbers

Real-time Arabic Sign Language (Unified Arabic one-handed alphabet + digits `0`–`9`) desktop recognizer built with MediaPipe HandLandmarker, a 14-dim invariant hand geometry vector, 42-dim normalized landmarks, optional hand HOG, a `DecisionStabilizer` temporal layer, and a Tkinter UI.

---

## 1. Download the Datasets

1. **Alphabet — ArSL21L (Recommended first, varied backgrounds, 14,202 images, 32 classes, 50 people, CC BY 4.0)**
   - Download from Mendeley Data: https://data.mendeley.com/datasets/8hrn3bvdvk/1
   - Extract to a local folder, e.g. `datasets/ArSL21L/`.

2. **Alphabet (Optional additional data) — ArASL / ArSL2018 (54,049 images, 32 classes, 40+ people, CC BY 4.0)**
   - Download from Mendeley Data: https://data.mendeley.com/datasets/y7pckrw6z2/1
   - Extract to e.g. `datasets/ArASL/`.

3. **Numbers — Arabic Sign Language Numbers (CC0)**
   - Download from Kaggle: https://www.kaggle.com/datasets/eslamezzat/arabic-sign-language-arsl-for-numbers
   - Or via Kaggle CLI:
     ```bash
     kaggle datasets download -d eslamezzat/arabic-sign-language-arsl-for-numbers -p datasets/numbers --unzip
     ```

---

## 2. Build the Landmark & Feature CSV

Run `prepare_dataset.py` to process every image with MediaPipe `HandLandmarker` (skipping images where no hand is detected) and write a grouped CSV (`label, source, participant_id, geom_0..13, lm_0..41`):

```bash
python prepare_dataset.py --arsl21l datasets/ArSL21L --numbers datasets/numbers --out data/arsl_features.csv
```

Optional flags:
- `--arasl datasets/ArASL`: include ArASL images as well.
- `--include-hog`: also extract and save 1764-dim background-suppressed hand HOG features.
- `--keep-al`: keep the two-letter definite article `ال` (`al`) instead of dropping it.

### Dataset Notes (Dropped / Merged Classes)
- **Dropped by default:** `ال` (`al`, a two-letter definite article ligature rather than a single alphabet letter) and multi-digit/dynamic number `10` if present in the numbers dataset.
- **Merged variants:** `أ` / `إ` / `آ` / `aleff` -> `ا`, `ى` / `ئ` -> `ي`, and folder aliases (`toot`/`teh_marbuta` -> `ة`, `laa`/`la` -> `لا`).
- **Kept non-28-letter static alphabet forms:** `لا` (`laam alif`) and `ة` (`taa marbuta`), which are standard one-handed manual forms in ArSL21L/ArASL.

---

## 3. Train the Classifier

Train with participant-grouped splitting (`GroupShuffleSplit` / `GroupKFold` on `participant_id` so frames of the same person never leak between train and validation):

```bash
python train_classifier.py --csv data/arsl_features.csv --out models/arsl_classifier.joblib
```

- Fits `StandardScaler -> LogisticRegression` first.
- Automatically moves to `MLPClassifier(128, 64)` only if `LogisticRegression` plateaus below `--mlp-threshold` (default `0.90`).
- Optional `--cv-folds 5` runs 5-fold `GroupKFold` cross-validation.
- Saves the trained pipeline to `models/arsl_classifier.joblib`.

---

## 4. How to Read the Confusion Matrix

After training, `train_classifier.py` prints:
1. **Per-Class Recall:** Percentage of validation samples for each true letter/number that were predicted correctly (`TP / (TP + FN)`). Low recall on a class means that sign is often missed or confused with another.
2. **Full Confusion Matrix:**
   - **Rows** = true label, **Columns** = predicted label.
   - **Diagonal** (`row == col`) = correct predictions.
   - **Off-diagonal** (`row != col`) = misclassifications (e.g., row `س` column `ش` = how many true `س` samples were predicted as `ش`).
3. **Top 5 Most Confused Pairs:** Lists the 5 largest off-diagonal counts ranked by samples lost, telling you immediately which handshapes overlap (for example, `ت` vs `3` or `ب` vs `د`) and may need more diverse training samples or `--include-hog`.

---

## 5. Run the App

```bash
pip install -r requirements.txt
python app.py
```

- When `models/arsl_classifier.joblib` exists, the top banner shows **TRAINED MODEL: Unified Arabic one-handed alphabet** and uses real `predict_proba()` confidence + `DecisionStabilizer` (10-frame rolling buffer, 7/10 agreement + `0.10` top-2 margin to commit, holds steady while hand is still, 5 consecutive frames to switch, resets when hand drops).
- If no trained model is found, the app starts in **BOOTSTRAP MODE** (hand-written defaults) and displays an amber warning banner at the top.
