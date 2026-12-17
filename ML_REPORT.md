# PetFinder.my AI Fur Good — ML Core & Evaluation Report

**Branch:** `feat/ml-core` | **Seed:** `42` | **Runtime:** `520.6 s` (CPU-only, `N_JOBS = 2`)  
**Reproducibility:** `scripts/train_and_eval.py` and `notebooks/train_and_eval.ipynb`

---

## 1. Architecture & Strict Data Separation

No row-level join is fabricated between the two datasets (`petfinder-adoption-prediction` and `petfinder-pawpularity-contest`). Both models operate independently on live user inputs:

1. **Model A — Adoption Friction & Long-Stay Risk (`data/raw/adoption/`, `n = 14,993`):**
   - Predicts ordinal `AdoptionSpeed` (`0..4`) and calibrated long-stay probability `P(AdoptionSpeed == 4)` (`>100 days`).
   - Primary CV: 5-fold `StratifiedGroupKFold` grouped strictly on `RescuerID` (0 train/val rescuer overlap, matching the `0` overlap between `train.csv` and `test.csv`).
   - Leakage sensitivity check: 5-fold `StratifiedGroupKFold` grouped by connected components of `RescuerID + exact Description MD5` (`fold_cc_rescuer_md5`).
2. **Model B — Photo Appeal / Pawpularity (`data/raw/pawpularity/`, `n = 9,912`):**
   - Primary CV: 5-fold `StratifiedKFold` binned on `Pawpularity` (`1..100`).
   - **Honest Fallback:** Kaggle unauthenticated `train.zip` image download returned HTTP 404 without credentials, so offline Model B is trained strictly on the 12 binary metadata flags (`Subject Focus` .. `Blur`) to explicitly quantify the 12-flag collision ceiling, paired with deterministic CPU-only live-upload `Pillow` + `NumPy` image heuristics (`blur_laplacian_var`, `brightness_mean`, `contrast_std`, `saturation_mean`, `aspect_ratio`, `center_vs_border_sharpness`, `edge_density`, `color_warmth`, `64-bit dHash`).
3. **Model C — TrustShield Anti-Abuse & Hygiene:**
   - CPU-only, zero LLM calls: exact MD5 + TF-IDF char/word cosine similarity distinguishing **same-rescuer boilerplate** (benign shelter template reuse) vs. **cross-rescuer clone risk**, tabular contradiction rules + `IsolationForest`, and `64-bit dHash` + blur/text-overlay checks.
4. **Module D — Milestone Match Budget Allocator:**
   - Deterministic greedy/knapsack optimizer over eligible milestones (`vaccination`, `deworming`, `sterilization`, `photo_retake`) gated by TrustShield verdicts.
   - **Associational Uplift Caveat:** All estimated `Delta P(AdoptionSpeed == 4)` shifts reflect historical observational associations in PetFinder.my listings (confounded by `RescuerID` and shelter quality), **not** causal guarantees.

---

## 2. Model A Benchmarks, Ablations & Calibration

### 2.1 5-Fold Out-of-Fold (OOF) Performance (`StratifiedGroupKFold` on `RescuerID`)

| Model / Configuration | QWK | MAE | AUC (`Speed==4`) | LogLoss (`Speed==4`) | Brier (`Speed==4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (Prior) | 0.0000 | 1.0408 | 0.4997 | 0.5929 | 0.2016 |
| Logistic + TF-IDF SVD | 0.2155 | 0.9347 | 0.7258 | 0.5279 | 0.1756 |
| LGBM (Base Tabular 19) | 0.2710 | 0.9086 | 0.7425 | 0.5185 | 0.1720 |
| LGBM (+ Engineered 38) | 0.2662 | 0.9103 | 0.7475 | 0.5158 | 0.1706 |
| LGBM (+ TF-IDF SVD, Live) | 0.2709 | 0.9071 | 0.7511 | 0.5121 | 0.1696 |
| XGBoost (Live) | 0.2623 | 0.9103 | 0.7558 | 0.5070 | 0.1677 |
| CatBoost (Live) | 0.2508 | 0.9159 | 0.7525 | 0.5091 | 0.1685 |
| Blend (40L/30C/20X/10R, Raw) | 0.2597 | 0.9095 | **0.7571** | **0.5060** | **0.1673** |
| **Blend + OOF Thresholds + Cal P4 (Deployed)** | **0.3633** | 0.9095 | 0.7532 | 0.5098 | 0.1680 |
| Ablation: LGBM (+ Offline `RescuerID`) | 0.2756 | 0.9030 | 0.7669 | 0.5010 | 0.1654 |
| Sensitivity: LGBM (`CC Rescuer+MD5` CV) | 0.2623 | 0.9103 | 0.7478 | 0.5141 | 0.1707 |

- **Training/Serving Skew Control:** Adding offline `RescuerID` count lifts `AUC` from `0.7511` to `0.7669`, but `RescuerID` has `0` overlap in `test.csv` and is unknown/unreliable for new rescuers in production — therefore it is **excluded** from the live feature set (`62` live features: `19` base + `19` engineered + `24` TF-IDF SVD).
- **Boilerplate Leakage Check:** Grouping by connected components of `RescuerID + Description MD5` changes LGBM QWK from `0.2709` to `0.2623` (`AUC 0.7511 -> 0.7478`), confirming minimal boilerplate memorization.

### 2.2 10-Bin OOF Calibration Curve (`P(AdoptionSpeed == 4)`)

| Probability Bin | Count | Mean Predicted | Fraction Positive |
| --- | ---: | ---: | ---: |
| `0.0-0.1` | 2,582 | 0.0585 | 0.0616 |
| `0.1-0.2` | 4,034 | 0.1530 | 0.1584 |
| `0.2-0.3` | 2,310 | 0.2480 | 0.2494 |
| `0.3-0.4` | 2,226 | 0.3453 | 0.3347 |
| `0.4-0.5` | 2,021 | 0.4539 | 0.4537 |
| `0.5-0.6` | 686 | 0.5676 | 0.5641 |
| `0.6-0.7` | 801 | 0.6547 | 0.6517 |
| `0.7-0.8` | 173 | 0.7423 | 0.7399 |
| `0.8-0.9` | 158 | 0.8244 | 0.7785 |
| `0.9-1.0` | 2 | 1.0000 | 0.5000 |

---

## 3. Model A Error Analysis & Weak-Slice Fallback Flags

| Dimension | Slice | N | Long-Stay Rate | QWK | AUC (`Speed==4`) | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Species** | Cat | 6,861 | 0.2599 | 0.3187 | 0.7392 | 0.1656 |
| | Dog | 8,132 | 0.2969 | 0.3851 | 0.7626 | 0.1700 |
| **Age** | `<=3m` | 7,952 | 0.1846 | 0.2451 | 0.7168 | 0.1356 |
| | `4-12m` | 4,259 | 0.3808 | 0.2961 | 0.6989 | 0.2084 |
| | `13-36m` | 1,824 | 0.4282 | 0.3937 | 0.7313 | 0.2064 |
| | `37m+` | 958 | 0.3403 | 0.3608 | 0.7528 | 0.1839 |
| **State** | Selangor | 8,714 | 0.2470 | 0.3554 | 0.7536 | 0.1569 |
| | Kuala Lumpur | 3,845 | 0.3100 | 0.3673 | 0.7510 | 0.1774 |
| | Pulau Pinang | 843 | 0.3559 | 0.3704 | 0.7459 | 0.1898 |
| | Other | 664 | 0.4217 | 0.4240 | 0.7779 | 0.1973 |
| | Johor | 507 | 0.2604 | 0.3176 | 0.7228 | 0.1727 |
| | **Perak (Weak)** | 420 | 0.3357 | **0.1651** | **0.6357** | 0.2155 |
| **Quantity** | Single (`1`) | 11,565 | 0.2663 | 0.3666 | 0.7582 | 0.1622 |
| | Multi (`2+`) | 3,428 | 0.3258 | 0.3401 | 0.7315 | 0.1874 |
| **Fee** | Free (`0`) | 12,663 | 0.2745 | 0.3570 | 0.7513 | 0.1671 |
| | Paid (`>0`) | 2,330 | 0.3094 | 0.3938 | 0.7603 | 0.1728 |
| **Rescuer Size** | `1-pet` | 3,783 | 0.4367 | 0.3477 | 0.7202 | 0.2207 |
| | `2-10 pets` | 5,478 | 0.2793 | 0.3345 | 0.7236 | 0.1755 |
| | `11+ pets` | 5,732 | 0.1771 | 0.3824 | 0.7813 | 0.1260 |
| **Confidence Gate** | `low_conf_flag = False` | 11,746 | 0.2353 | 0.3380 | 0.7457 | 0.1504 |
| | **`low_conf_flag = True`** | 3,247 | 0.4413 | **0.2010** | **0.6112** | **0.2318** |

- **Safe Fallback Policy:** Listings triggering `low_conf_flag = True` (e.g., short/empty description, rare state like Perak, or missing/unknown medical flags) exhibit degraded `AUC = 0.6112` and `Brier = 0.2318`. In the UI, these trigger an explicit **"Low Confidence — Manual Shelter Review Recommended"** badge rather than overconfident risk scores.

---

## 4. Model B Benchmarks & 12-Flag Collision Ceiling (`n = 9,912`)

| Model (12 Binary Flags Only) | RMSE | MAE | R² | Spearman |
| --- | ---: | ---: | ---: | ---: |
| DummyMean | 20.5912 | 15.4260 | -0.00002 | -0.0016 |
| Ridge | 20.5929 | 15.4234 | -0.00019 | 0.0184 |
| LightGBM | 20.5888 | 15.4027 | 0.00021 | 0.0396 |
| **CatBoost** | **20.5821** | **15.4003** | **0.00086** | 0.0395 |

- **Collision Ceiling:** `9,640 / 9,912` rows (**97.26%**) share duplicate 12-flag binary vectors, and `288` rows (**2.91%**) hit the ceiling `Pawpularity = 100`. Binary flags alone carry near-zero predictive signal (`R² = 0.00086`).
- **Live-Upload CPU Image Heuristics:** Verified on synthetic sharp, blurry, and dark test images (`320x240`):
  - Sharp: `blur_laplacian_var = 44.13`, `center_vs_border_sharpness = 17.41`, `brightness_mean = 0.5357`, `all flags False`.
  - Blurry: `blur_laplacian_var = 0.0494`, `edge_density = 0.0`, `too_blurry = True`.
  - Dark: `brightness_mean = 0.0807`, `contrast_std = 0.0`, `too_blurry = True`, `too_dark = True`, `low_contrast = True`, `off_center_subject = True`.

---

## 5. Model C (TrustShield) Synthetic Adversarial Evaluation

Real fraud labels do not exist in the PetFinder.my starter data. TrustShield was evaluated against `150` synthetic adversarial listings (cross-rescuer cloned descriptions, impossible age/fee/vaccination contradictions, contact-off-platform spam) plus `50` real same-rescuer boilerplate controls:

| Metric | Value |
| --- | ---: |
| Adversarial Injections (`TP / FN`) | `150 / 0` |
| Real Same-Rescuer Boilerplate (`TN / FP`) | `49 / 1` |
| **Precision** | **0.9934** |
| **Recall** | **1.0000** |
| **F1 Score** | **0.9967** |
| **Same-Rescuer Boilerplate FPR** | **2.00%** |

---

## 6. Module D (Milestone Match Allocator) Holdout Demo

On a `$100.00` sponsor budget over sample holdout candidates:
- **Allocated:** `$4.00` (`$96.00` remaining) across `2` `photo_retake` milestones (`$2.00` each: `1bf24d8be` with associational `Delta P4 = 0.1666`, `b38a74866` with `0.0338`).
- **Total Associational `Delta P(AdoptionSpeed==4)` Shift:** `0.2004` (`0` blocked by TrustShield; `is_associational_not_causal = True`).

---

## 7. Artifact Footprint, RAM & CPU Latency

| Artifact | Size (MB) |
| --- | ---: |
| `artifacts/model_c_trustshield.joblib` | 7.887 |
| `artifacts/model_a_bundle.joblib` | 5.946 |
| `artifacts/folds_adoption.parquet` | 0.384 |
| `artifacts/folds_pawpularity.parquet` | 0.326 |
| `artifacts/model_b_bundle.joblib` | 0.074 |
| `artifacts/lookup_tables.json` | 0.029 |
| **Total Artifacts on Disk** | **14.646 MB** |

- **Peak Inference `tracemalloc` RAM:** `19.834 MB`
- **Single-Request CPU Latency (100 runs):** `p50 = 242.67 ms`, `p95 = 274.24 ms`
- **Estimated Monthly Hosting / Inference Cost (per 1,000 active users):** `$0.00` (CPU-only free tier: Streamlit Community Cloud / Hugging Face Spaces).

---

## 8. Honest Limitations

1. **No Raw Pawpularity Images Locally:** Without Kaggle image downloads, offline Model B is constrained to the 12 binary flags (`R² = 0.00086`); live photo quality scoring relies on deterministic Pillow/NumPy heuristics rather than fine-tuned CNN/ViT features.
2. **Observational vs. Causal Uplift:** Milestone Match uplift estimates are associational comparisons conditioned on historical listings and cannot isolate causal intervention effects from rescuer/shelter quality.
3. **Synthetic Fraud Validation:** TrustShield's `0.9967` F1 is measured on synthetic adversarial injections and real boilerplate controls rather than ground-truth labeled scam listings.
4. **Regional & Low-Information Slices:** Perak (`AUC 0.6357`) and `low_conf_flag = True` listings (`AUC 0.6112`) require manual review safeguards in the UI.
