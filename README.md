# Explainability and Verifiability of AI in ICU Mortality Prediction

Code and trained-model artifacts for the paper:

> **Explainability and Verifiability of Artificial Intelligence in ICU Mortality Prediction**
> Chen Yuqi and Kovásznai Gergely — Department of Computational Science, Eszterházy Károly Catholic University, Eger, Hungary
> *The 2026 IEEE 4th Conference on Information Technology and Data Science (CITDS 2026), Debrecen, Hungary.*

The paper argues that a high AUROC alone is not enough to trust an ICU mortality
model, and pairs a soft-voting **XGBoost + MLP** ensemble with a verification and
explainability pipeline: five baseline verifiability experiments, a five-segment
**A/B/C monotonicity diagnosis**, component-level **Platt calibration**, external
validation on **eICU-CRD**, and a Streamlit decision-support (CDSS) prototype.

---

## Repository layout

```
.
├── notebooks/
│   ├── 01_Mimic.ipynb                  MIMIC-IV cohort + 7 vital signs (24 h aggregates)
│   ├── 02_Lab_Feature_Extraction.ipynb 12 laboratory markers -> 58-feature matrix
│   ├── 03_Enhanced_Evaluation.ipynb    model architecture, 5-fold CV, SHAP, trains the ensemble
│   ├── 04_Verifiability_Experiments.ipynb  the five baseline verifiability experiments
│   ├── 05_diagnose_violations.ipynb    5-segment risk + A/B/C diagnosis + per-model calibration
│   └── 06_eicu_validation.ipynb        eICU external validation + component-level Platt scaling
├── cdss/
│   ├── app.py                          Streamlit CDSS prototype (A/B/C caution notes)
│   └── ensemble_mortality_newModel.pkl the fixed 58-feature soft-voting ensemble (see "Reproducibility")
└── README.md
```

---

## Data (not included)

This repository contains **no patient data**. The study uses two PhysioNet
credentialed datasets, which may **not** be redistributed under their Data Use
Agreements:

- **MIMIC-IV v2.2** — https://physionet.org/content/mimiciv/2.2/ (notebooks 01–05)
- **eICU-CRD v2.0** — https://physionet.org/content/eicu-crd/2.0/ (notebook 06)

You must complete PhysioNet credentialing and download the data yourself. All
derived feature matrices (e.g. `icu_mortality_features_enriched.csv`) are also
patient-level MIMIC data and are intentionally excluded (see `.gitignore`).

### Cohorts
| Dataset | n | In-hospital mortality | Role |
|---|---|---|---|
| MIMIC-IV v2.2 | 50,920 (test 10,184) | 10.23 % | development + internal test |
| eICU-CRD v2.0 | 138,868 | 9.46 % | external validation |

Each patient is a **58-dimensional** vector: Age + 7 vital signs and 12 laboratory
markers, each summarized by mean / min / max over the first 24 h after ICU
admission. Split: stratified 80/20, `random_state=42`.

---

## Environment

The notebooks were developed and run on **Google Colab** (Python 3.10+). Core
dependencies:

```
pandas  numpy  scikit-learn  xgboost  shap  matplotlib  streamlit
```

> **Pin your versions.** XGBoost's multithreaded training is not bit-reproducible
> across versions/machines, which is exactly why the model is shipped pre-trained
> (see below). Generate an exact `requirements.txt` from your environment with
> `pip freeze`, and in particular record your `xgboost` and `scikit-learn` versions.

---

## Reproducibility: the model is fixed, not retrained

We found that re-training the ensemble from scratch is **not** bit-reproducible:
XGBoost's histogram method produces slightly different trees on each run, which is
harmless for aggregate metrics (AUROC/ECE) but flips the near-zero Spearman ρ of
weak-signal features and can change their A/B/C label. To make every table in the
paper exactly reproducible, the trained model is **saved once and loaded**, never
retrained during analysis:

| Artifact | What it is | Used by |
|---|---|---|
| `ensemble_mortality_newModel.pkl` | the exact 58-feature soft-voting ensemble (XGBoost + MLP) | 05, 06, CDSS |
| `calibrated_xgb_58feat.pkl` | the Platt-calibrated XGBoost branch | 06 |

Notebooks **05** and **06** call `joblib.load(...)` on these files instead of
fitting. Reproduce the paper by loading them.

> ⚠️ `03_Enhanced_Evaluation.ipynb` is the notebook that *originally trained* the
> ensemble. **Do not re-run its training / save cells if you want to reproduce the
> paper** — doing so would create a new (drifted) model. The provided
> `.pkl` files are the canonical artifacts behind every reported number.

The model files are expected on Drive at
`/content/drive/MyDrive/mimic_iv_database/`. Place the provided `.pkl` files (and
your downloaded data) there, or edit the `DATA_PATH` / model paths at the top of
each notebook.

---

## How to run

1. Obtain PhysioNet access and download MIMIC-IV v2.2 and eICU-CRD v2.0.
2. In Google Drive, create `MyDrive/mimic_iv_database/` and place the data plus the
   provided `.pkl` model files there.
3. Open the notebooks in Colab and run them in order **01 → 06**. Notebooks 01–02
   build the feature matrix; 03 documents training (see the warning above); 04–06
   produce the verification, diagnosis, calibration and external-validation results.

---

## Results (as reported in the paper)

| Metric | MIMIC-IV test | eICU-CRD (external) |
|---|---|---|
| AUROC | 0.888 | 0.856 |
| ECE (raw ensemble) | 0.090 | 0.167 |
| ECE (after component-level Platt) | **0.006** | **0.045** |

Additional findings: of the 16 clinically monotone-prior features, the A/B/C
diagnosis flags 5 `A_candidate`, 1 `B`, 1 `C-moderate`, 3 `investigate`, 6 `pass`;
perturbing all seven diagnostic cutoffs by ±20 % (128 combinations) leaves 12/16
labels unchanged and moves none of the `A_candidate` / `B` assignments.

---

## Where each part of the paper draws its numbers

| Paper section | Notebook |
|---|---|
| §III Data and cohorts | 01, 02 |
| §IV-A Ensemble model | 03 |
| §IV-B Five verifiability experiments / §V-B | 04 |
| §IV-C CDSS interface | `cdss/app.py` |
| §IV-D A/B/C monotonicity diagnosis / §V-C | 05 |
| §IV-E Calibration & Platt / §V-D | 05 (per-model calibration), 06 (Platt) |
| §IV-F External validation / §V-E | 06 |

---

## Decision-support prototype

`cdss/app.py` is a Streamlit app that surfaces, per patient, the predicted
mortality probability, cross-model agreement, perturbation stability, and
category-aware caution notes for A/B/C features among the top SHAP drivers. Run
with `streamlit run cdss/app.py` (requires the model `.pkl` and a feature row).

---

## Citation

```bibtex
@inproceedings{chen2026icu,
  title     = {Explainability and Verifiability of Artificial Intelligence in ICU Mortality Prediction},
  author    = {Chen, Yuqi and Kov{\'a}sznai, Gergely},
  booktitle = {2026 IEEE 4th Conference on Information Technology and Data Science (CITDS)},
  year      = {2026},
  address   = {Debrecen, Hungary}
}
```

---

## License

Code is released under the MIT License (see `LICENSE`). The MIMIC-IV and eICU-CRD
datasets are **not** covered by this license and remain governed by their
respective PhysioNet Data Use Agreements.

## Acknowledgment

We thank the maintainers of MIMIC-IV, eICU-CRD, scikit-learn, XGBoost, and SHAP.
