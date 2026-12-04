<div style="background-color: #fff0f5; padding: 25px; border-radius: 12px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #2d2d2d; border: 1px solid #f8bbd0;">

# Breast Cancer Detection & Classification Model

Live Demo: [https://breast-cancer-detection-model-srinivasan.vercel.app/](https://breast-cancer-detection-model-srinivasan.vercel.app/)

An XGBoost classifier on the Wisconsin Diagnostic Breast Cancer dataset, evaluated with 5-fold
stratified cross-validation, and a web demo that runs the **actual trained model in the
browser** so you can move the measurements and watch the prediction and the dataset charts
update.

---

## Research Background & Clinical Domain

Breast cancer diagnosis relies heavily on **Fine Needle Aspiration (FNA)** biopsy, a minimally invasive procedure where a thin needle extracts cell samples directly from suspicious breast tissue masses. The extracted cell nuclei are digitized via high-resolution microscopic imaging and analyzed morphometrically.

Quantitative features derived from digital images of cell nuclei capture subtle structural and texture changes:
- **Benign Lesions** (non-cancerous, e.g., fibroadenomas or cysts) consist of uniform, smooth, round or oval nuclei with consistent chromatin distribution and regular nuclear envelopes.
- **Malignant Carcinomas** exhibit marked pleomorphism — enlarged nuclei, irregular and notched nuclear contours, variable surface texture, and increased nuclear density due to aggressive cellular proliferation.

Based upon the [UCI Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)): 569 samples (357 benign, 212 malignant), 30 measurements per sample.

---

## Model

- **Algorithm:** `XGBClassifier` (gradient-boosted trees, binary logistic objective), with
  class weighting through `scale_pos_weight`.
- **Inputs:** the 30 measurements plus 5 engineered features computed from them: area to
  perimeter ratio, circularity, radius growth (worst vs. mean), texture variance and concavity
  density. They are defined once in `features.py` and reimplemented in `js/features.js`, with
  a test that both agree.
- **Protocol:** 5-fold stratified cross-validation with a fixed seed (10). The cross-validation
  is deterministic with the pinned package versions, and a test checks the exact mean metrics.

## Performance

Mean over the 5 folds (± standard deviation across folds):

| Metric | Mean | Std |
|---|---|---|
| Accuracy | **0.9772** (97.72%) | 0.0163 |
| ROC-AUC | **0.9940** (99.40%) | 0.0098 |
| Precision | 0.9762 | 0.0144 |
| Recall | 0.9622 | 0.0442 |
| F1 | 0.9686 | 0.0235 |

Per fold, accuracy is 0.991, 0.974, 0.991, 0.947 and 0.982. Fold 4 is the weakest and is
shown as it is.

These numbers come from Linux (GitHub Actions and a second Linux machine give identical results,
for any thread count). On Windows the same pinned versions give accuracy 0.9789 and ROC-AUC 0.9944:
one sample lands on the other side of the 0.5 threshold. The tests and `model/metrics.json` follow
the Linux run, because that is what anyone re-running the repository gets.

**How robust is that number?** These checks are all in `model/metrics.json` (the demo page
shows the pooled and repeated-CV rows):

| Check | Accuracy | ROC-AUC |
|---|---|---|
| Pooled out-of-fold predictions | 0.9772 | 0.9940 |
| Repeated CV, 10 different split seeds | 0.9742 ± 0.0043 | 0.9956 ± 0.0010 |
| Nested CV (hyperparameters re-searched inside each training fold) | 0.9789 ± 0.0172 | 0.9933 ± 0.0113 |
| `scale_pos_weight` computed per fold instead of on all rows | 0.9772 | 0.9940 |
| Baseline: logistic regression on the 10 mean features | 0.9350 | 0.9863 |

The hyperparameters were not tuned inside the cross-validation, so the headline could be
optimistic. Nested CV, which re-searches them inside every training fold, lands within one
standard deviation of it (0.9789 accuracy, 0.9933 ROC-AUC), so tuning outside
the folds does not inflate the result measurably. The nested search space is defined in
`nested_cv.py`. Computing `scale_pos_weight` on all rows only leaks the class ratio, and doing it
per fold changes nothing measurable.

The out-of-fold confusion matrix is [[352, 5], [8, 204]] (rows = true benign/malignant), and
the Brier score is 0.019. ROC and calibration curves are in `charts/` and on the demo page;
the precision-recall curve data is in `metrics.json`.

## Which measurements matter

Three importance methods, all computed from the real model:

| Rank | XGBoost gain | Permutation (AUC drop on held-out folds) | SHAP (mean abs. value) |
|---|---|---|---|
| 1 | perimeter_worst | radius_growth | radius_growth |
| 2 | concave points_mean | concave points_worst | concave points_mean |
| 3 | radius_worst | concave points_mean | perimeter_worst |
| 4 | radius_growth | perimeter_worst | texture_mean |
| 5 | area_worst | texture_mean | concave points_worst |

The methods disagree on the top feature. Gain favours the "worst" size measurements, while
permutation and SHAP favour the engineered radius growth (how much larger the worst nucleus
is than the average one). **Concave points** (notches in the nuclear boundary) are in the top
5 for all three, alongside nuclear size and texture. Beyond rank 1, the permutation scores
are within their fold-to-fold noise, so their order there should not be over-read.

---

## Web demo

The demo is a static site (no server). It loads `model/browser_model.json`, the 746 trees of
the trained booster (about 130 KB), and evaluates them in JavaScript:

- **Same model as Python.** Split comparisons use float32 like XGBoost, and missing values
  follow each split's default direction. A test runs all 569 dataset rows through the JS code
  starting from the raw measurements, and requires every probability to match XGBoost within
  1e-6 and every predicted class to match. A mutation test checks that changing a leaf
  value, shifting the split thresholds or flipping the missing-value directions breaks that
  match, so the test cannot pass trivially. The tests fail, rather than skip, if the model
  files are missing.
- **Inputs:** the 10 mean measurements are shown as sliders. The standard-error and worst
  measurements are under "All features", and the 5 engineered features are computed live.
  Presets load real dataset rows (a clear benign row, a clear malignant row, and the row the
  model is least certain about, p = 0.75), and the page shows each row's true label.
- **Charts**, drawn as SVG with no chart library.
  - These update as the sliders move:
    - a probability gauge;
    - where the current sample falls on each feature's benign and malignant distributions;
    - a scatter plot of the dataset with the sample marked;
    - the features that pushed this prediction toward malignant or benign.
  - These show the cross-validation results from `metrics.json`:
    - importance bars (gain, permutation or SHAP);
    - the ROC curve, confusion matrix and calibration curve;
    - the per-fold metrics table.

The demo uses a model refit on all 569 rows, so a dataset row's probability is an in-sample
prediction. The metrics above come from the cross-validation folds.

---

## Repository structure

```
.
├── features.py            # the 5 engineered features (single definition)
├── evaluate.py            # cross-validation, robustness checks, importances -> model/metrics.json
├── nested_cv.py           # nested cross-validation used by evaluate.py
├── export_model.py        # refit on all rows, export browser model, parity fixture, presets
├── generate_charts.py     # regenerates every PNG in charts/ from data and metrics
├── main.py                # quick 5-fold CV report (about 25 s)
├── index.html, app.js, styles.css
├── js/                    # feature engineering, tree evaluator, data loading, SVG charts, UI helpers
├── model/                 # metrics.json, browser_model.json, xgb_model.json, presets.json, parity_fixture.json
├── charts/                # 14 generated figures
├── tests/py/              # pytest: reproducible metrics, export parity, charts, data integrity
├── tests/js/              # node --test: JS/XGBoost parity, features, charts, UI helpers
├── data.csv
└── vercel.json
```

## Running it

```bash
git clone https://github.com/S-Srinivasan-06/Breast-Cancer-Detection-model.git
cd Breast-Cancer-Detection-model
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt               # pinned versions that reproduce the numbers above

python main.py               # 5-fold CV report
python evaluate.py           # full metrics.json (about 15 min, includes repeated and nested CV)
python export_model.py       # browser model, parity fixture and presets
python generate_charts.py    # charts/
python -m http.server 8000   # demo at http://localhost:8000 (must be served over HTTP)
```

Tests (both run in CI on every push):

```bash
pytest -q                          # includes a test that the mean CV metrics are exactly 0.977162 / 0.993989 (Linux)
node --test "tests/js/*.test.js"
```

---

## License & Acknowledgments

- **Dataset**: UCI Machine Learning Repository, Wisconsin Breast Cancer Diagnostic (also shipped with scikit-learn; a test checks `data.csv` matches it).
- **Disclaimer**: For educational & demonstration purposes only. Not a medical device and not intended for clinical diagnostic use.

</div>
