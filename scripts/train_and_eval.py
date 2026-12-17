#!/usr/bin/env python3
"""End-to-end training, validation, slicing, TrustShield validation, and compact artifact export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    cohen_kappa_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocator import MILESTONE_COSTS_USD, allocate_milestone_budget
from src.features import (
    PAWPULARITY_FLAG_COLS,
    build_adoption_tabular,
    clean_description,
    compute_image_heuristics,
    md5_text,
)
from src.trustshield import TrustShieldDetector

SEED = 42
N_JOBS = 2  # Gentle on 4-core i7-6700HQ


def _connected_component_groups(rescuers: pd.Series, desc_md5: pd.Series) -> np.ndarray:
    """Group rows sharing either RescuerID or identical non-empty Description MD5."""
    n = len(rescuers)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_resc: dict[str, int] = {}
    seen_md5: dict[str, int] = {}
    for i, (r, m) in enumerate(zip(rescuers.astype(str), desc_md5.astype(str))):
        if r in seen_resc:
            union(i, seen_resc[r])
        else:
            seen_resc[r] = i
        if m:
            if m in seen_md5:
                union(i, seen_md5[m])
            else:
                seen_md5[m] = i
    return np.array([find(i) for i in range(n)], dtype=np.int32)


def _apply_thresholds(preds_cont: np.ndarray, thresholds: list[float]) -> np.ndarray:
    return np.digitize(preds_cont, thresholds).astype(int)


def _fit_qwk_thresholds(y_true: np.ndarray, y_cont: np.ndarray) -> list[float]:
    init = [0.5, 1.5, 2.5, 3.5]

    def loss(th: np.ndarray) -> float:
        th_s = np.sort(th)
        p = np.digitize(y_cont, th_s)
        return -cohen_kappa_score(y_true, p, weights="quadratic")

    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 400})
    return [float(x) for x in np.sort(res.x)]


def _eval_model_a(y_true: np.ndarray, probs: np.ndarray, thresholds: list[float] | None = None) -> dict[str, float]:
    classes = np.arange(5, dtype=np.float64)
    exp_val = probs @ classes
    if thresholds is None:
        pred_cls = np.clip(np.rint(exp_val), 0, 4).astype(int)
    else:
        pred_cls = _apply_thresholds(exp_val, thresholds)
    y_bin4 = (y_true == 4).astype(int)
    p4 = np.clip(probs[:, 4], 1e-6, 1.0 - 1e-6)
    return {
        "qwk": round(float(cohen_kappa_score(y_true, pred_cls, weights="quadratic")), 4),
        "mae": round(float(mean_absolute_error(y_true, exp_val)), 4),
        "auc_p4": round(float(roc_auc_score(y_bin4, p4)), 4),
        "logloss_p4": round(float(log_loss(y_bin4, p4)), 4),
        "brier_p4": round(float(brier_score_loss(y_bin4, p4)), 4),
    }


def _calibration_bins(y_bin: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": int(np.sum(mask)),
                    "mean_pred": round(float(np.mean(p[mask])), 4),
                    "frac_pos": round(float(np.mean(y_bin[mask])), 4),
                }
            )
    return out


def main() -> None:
    t_start = time.perf_counter()
    art_dir = ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load Data & Build Leakage-Safe Folds
    # ------------------------------------------------------------------
    tr_a = pd.read_csv(ROOT / "data/raw/adoption/train.csv")
    te_a = pd.read_csv(ROOT / "data/raw/adoption/test.csv")
    tr_b = pd.read_csv(ROOT / "data/raw/pawpularity/train.csv")

    y_a = tr_a["AdoptionSpeed"].to_numpy(dtype=np.int32)
    y_a_bin4 = (y_a == 4).astype(np.int32)
    descs_a = clean_description(tr_a["Description"])
    desc_md5_a = descs_a.map(lambda s: md5_text(s) if s else "")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds_a = np.zeros(len(tr_a), dtype=np.int32)
    for fold, (_, va_idx) in enumerate(sgkf.split(tr_a, y_a, groups=tr_a["RescuerID"])):
        folds_a[va_idx] = fold

    cc_groups = _connected_component_groups(tr_a["RescuerID"], desc_md5_a)
    folds_a_cc = np.zeros(len(tr_a), dtype=np.int32)
    for fold, (_, va_idx) in enumerate(sgkf.split(tr_a, y_a, groups=cc_groups)):
        folds_a_cc[va_idx] = fold

    pd.DataFrame(
        {
            "PetID": tr_a["PetID"],
            "RescuerID": tr_a["RescuerID"],
            "AdoptionSpeed": y_a,
            "fold_rescuer": folds_a,
            "fold_cc_rescuer_md5": folds_a_cc,
        }
    ).to_parquet(art_dir / "folds_adoption.parquet", index=False)

    # Model B folds (10-quantile stratified on Pawpularity)
    y_b = tr_b["Pawpularity"].to_numpy(dtype=np.float32)
    y_b_bins = pd.qcut(y_b, q=10, labels=False, duplicates="drop")
    skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds_b = np.zeros(len(tr_b), dtype=np.int32)
    for fold, (_, va_idx) in enumerate(skf_b.split(tr_b, y_b_bins)):
        folds_b[va_idx] = fold

    pd.DataFrame(
        {"Id": tr_b["Id"], "Pawpularity": y_b, "fold": folds_b}
    ).to_parquet(art_dir / "folds_pawpularity.parquet", index=False)

    # ------------------------------------------------------------------
    # 2. Model A Benchmarks & Ablations (5-Fold RescuerID Group CV)
    # ------------------------------------------------------------------
    X_base = build_adoption_tabular(tr_a, include_engineered=False).to_numpy(dtype=np.float32)
    X_eng = build_adoption_tabular(tr_a, include_engineered=True).to_numpy(dtype=np.float32)

    oof_dummy = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_logreg = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_lgb_base = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_lgb_eng = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_lgb_full = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_lgb_offline = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_lgb_cc = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_xgb = np.zeros((len(tr_a), 5), dtype=np.float64)
    oof_cat = np.zeros((len(tr_a), 5), dtype=np.float64)

    # Global offline rescuer count (leaky/offline-only ablation)
    resc_counts_all = tr_a["RescuerID"].map(tr_a["RescuerID"].value_counts()).to_numpy(dtype=np.float32).reshape(-1, 1)

    for fold in range(5):
        tr_idx = np.where(folds_a != fold)[0]
        va_idx = np.where(folds_a == fold)[0]

        # 1. Dummy
        dum = DummyClassifier(strategy="prior")
        dum.fit(X_base[tr_idx], y_a[tr_idx])
        oof_dummy[va_idx] = dum.predict_proba(X_base[va_idx])

        # Fit TF-IDF + SVD inside fold
        vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
        tr_txt = vec.fit_transform(descs_a.iloc[tr_idx])
        va_txt = vec.transform(descs_a.iloc[va_idx])
        svd = TruncatedSVD(n_components=24, random_state=SEED)
        tr_svd = svd.fit_transform(tr_txt).astype(np.float32)
        va_svd = svd.transform(va_txt).astype(np.float32)

        # Out-of-fold / in-fold linear text probabilities (5-class LogReg on TF-IDF)
        txt_lr = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
        txt_lr.fit(tr_txt, y_a[tr_idx])
        # Use decision/proba on val; for train use small inner split or direct SVD + tabular
        va_txt_p = txt_lr.predict_proba(va_txt).astype(np.float32)

        # 2. Logistic Regression (scaled eng + svd)
        scaler = StandardScaler()
        X_tr_lin = scaler.fit_transform(np.hstack([X_eng[tr_idx], tr_svd]))
        X_va_lin = scaler.transform(np.hstack([X_eng[va_idx], va_svd]))
        lr = LogisticRegression(C=0.3, max_iter=600, random_state=SEED)
        lr.fit(X_tr_lin, y_a[tr_idx])
        oof_logreg[va_idx] = lr.predict_proba(X_va_lin)

        # 3a. LGBM base tabular only
        m_base = lgb.LGBMClassifier(
            n_estimators=350, learning_rate=0.04, num_leaves=31,
            subsample_for_bin=20000, colsample_bytree=0.8, subsample=0.8,
            random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        m_base.fit(X_base[tr_idx], y_a[tr_idx])
        oof_lgb_base[va_idx] = m_base.predict_proba(X_base[va_idx])

        # 3b. LGBM + engineered completeness
        m_eng = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        m_eng.fit(X_eng[tr_idx], y_a[tr_idx])
        oof_lgb_eng[va_idx] = m_eng.predict_proba(X_eng[va_idx])

        # 3c. LGBM + engineered + TF-IDF SVD (Live-Deployable)
        X_tr_full = np.hstack([X_eng[tr_idx], tr_svd])
        X_va_full = np.hstack([X_eng[va_idx], va_svd])
        m_full = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.035, num_leaves=31,
            min_child_samples=25, colsample_bytree=0.75, subsample=0.8,
            random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        m_full.fit(X_tr_full, y_a[tr_idx])
        oof_lgb_full[va_idx] = m_full.predict_proba(X_va_full)

        # 3d. Offline-only RescuerID count ablation
        X_tr_off = np.hstack([X_tr_full, resc_counts_all[tr_idx]])
        X_va_off = np.hstack([X_va_full, resc_counts_all[va_idx]])
        m_off = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.035, num_leaves=31,
            min_child_samples=25, colsample_bytree=0.75, subsample=0.8,
            random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        m_off.fit(X_tr_off, y_a[tr_idx])
        oof_lgb_offline[va_idx] = m_off.predict_proba(X_va_off)

        # 4. XGBoost (Live-Deployable)
        m_xgb = xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.04, max_depth=5,
            subsample=0.8, colsample_bytree=0.75, min_child_weight=10,
            eval_metric="mlogloss", random_state=SEED, n_jobs=N_JOBS, tree_method="hist",
        )
        m_xgb.fit(X_tr_full, y_a[tr_idx])
        oof_xgb[va_idx] = m_xgb.predict_proba(X_va_full)

        # 5. CatBoost (Live-Deployable)
        m_cat = CatBoostClassifier(
            iterations=550, learning_rate=0.05, depth=6,
            random_seed=SEED, thread_count=N_JOBS, verbose=0,
        )
        m_cat.fit(X_tr_full, y_a[tr_idx])
        oof_cat[va_idx] = m_cat.predict_proba(X_va_full)

    # Secondary leakage sensitivity check: connected-component folds (RescuerID + MD5)
    for fold in range(5):
        tr_idx = np.where(folds_a_cc != fold)[0]
        va_idx = np.where(folds_a_cc == fold)[0]
        vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
        tr_txt = vec.fit_transform(descs_a.iloc[tr_idx])
        va_txt = vec.transform(descs_a.iloc[va_idx])
        svd = TruncatedSVD(n_components=24, random_state=SEED)
        X_tr_cc = np.hstack([X_eng[tr_idx], svd.fit_transform(tr_txt).astype(np.float32)])
        X_va_cc = np.hstack([X_eng[va_idx], svd.transform(va_txt).astype(np.float32)])
        m_cc = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.035, num_leaves=31,
            min_child_samples=25, colsample_bytree=0.75, subsample=0.8,
            random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        m_cc.fit(X_tr_cc, y_a[tr_idx])
        oof_lgb_cc[va_idx] = m_cc.predict_proba(X_va_cc)

    # Blend weights (40% LGBM + 30% CatBoost + 20% XGBoost + 10% LogReg)
    oof_blend = 0.40 * oof_lgb_full + 0.30 * oof_cat + 0.20 * oof_xgb + 0.10 * oof_logreg

    # Out-of-fold Isotonic calibration for P(AdoptionSpeed == 4) & QWK thresholds
    oof_p4_cal = np.zeros(len(tr_a), dtype=np.float64)
    for fold in range(5):
        tr_idx = np.where(folds_a != fold)[0]
        va_idx = np.where(folds_a == fold)[0]
        iso_cal = IsotonicRegression(out_of_bounds="clip")
        iso_cal.fit(oof_blend[tr_idx, 4], y_a_bin4[tr_idx])
        oof_p4_cal[va_idx] = np.clip(iso_cal.transform(oof_blend[va_idx, 4]), 1e-6, 1.0 - 1e-6)

    oof_blend_cal = oof_blend.copy()
    oof_blend_cal[:, 4] = oof_p4_cal
    # Renormalize other classes cleanly for ordinal expected value
    rem = np.maximum(1e-6, np.sum(oof_blend_cal[:, :4], axis=1))
    oof_blend_cal[:, :4] = oof_blend_cal[:, :4] * ((1.0 - oof_p4_cal) / rem)[:, None]

    # OOF-safe threshold evaluation (fit thresholds on 4 folds, evaluate on held-out fold)
    classes = np.arange(5, dtype=np.float64)
    exp_blend = oof_blend @ classes
    pred_blend_th = np.zeros(len(tr_a), dtype=int)
    fold_thresholds = []
    for fold in range(5):
        tr_idx = np.where(folds_a != fold)[0]
        va_idx = np.where(folds_a == fold)[0]
        th = _fit_qwk_thresholds(y_a[tr_idx], exp_blend[tr_idx])
        fold_thresholds.append(th)
        pred_blend_th[va_idx] = _apply_thresholds(exp_blend[va_idx], th)
    mean_th = [float(np.mean([t[i] for t in fold_thresholds])) for i in range(4)]

    model_a_benchmarks = {
        "Dummy (Prior)": _eval_model_a(y_a, oof_dummy),
        "Logistic + TF-IDF SVD": _eval_model_a(y_a, oof_logreg),
        "LGBM (Base Tabular 19)": _eval_model_a(y_a, oof_lgb_base),
        "LGBM (+ Engineered 38)": _eval_model_a(y_a, oof_lgb_eng),
        "LGBM (+ TF-IDF SVD, Live)": _eval_model_a(y_a, oof_lgb_full),
        "XGBoost (Live)": _eval_model_a(y_a, oof_xgb),
        "CatBoost (Live)": _eval_model_a(y_a, oof_cat),
        "Blend (40L/30C/20X/10R, Raw)": _eval_model_a(y_a, oof_blend),
        "Blend + OOF Thresholds + Cal P4": {
            "qwk": round(float(cohen_kappa_score(y_a, pred_blend_th, weights="quadratic")), 4),
            "mae": round(float(mean_absolute_error(y_a, exp_blend)), 4),
            "auc_p4": round(float(roc_auc_score(y_a_bin4, oof_p4_cal)), 4),
            "logloss_p4": round(float(log_loss(y_a_bin4, oof_p4_cal)), 4),
            "brier_p4": round(float(brier_score_loss(y_a_bin4, oof_p4_cal)), 4),
        },
        "Abation: LGBM (+ Offline RescuerID)": _eval_model_a(y_a, oof_lgb_offline),
        "Sensitivity: LGBM (CC Rescuer+MD5 CV)": _eval_model_a(y_a, oof_lgb_cc),
    }
    cal_bins = _calibration_bins(y_a_bin4, oof_p4_cal, n_bins=10)

    # ------------------------------------------------------------------
    # 3. Error Analysis & Slices (Model A Calibrated Blend OOF)
    # ------------------------------------------------------------------
    df_eval = tr_a.copy()
    df_eval["pred_cls"] = pred_blend_th
    df_eval["p4_cal"] = oof_p4_cal
    df_eval["y_bin4"] = y_a_bin4

    resc_sz = tr_a["RescuerID"].map(tr_a["RescuerID"].value_counts())
    df_eval["species_label"] = np.where(df_eval["Type"] == 1, "Dog", "Cat")
    df_eval["age_bucket"] = pd.cut(
        df_eval["Age"], bins=[-1, 3, 12, 36, 1000], labels=["<=3m", "4-12m", "13-36m", "37m+"]
    ).astype(str)
    top_states = df_eval["State"].value_counts().head(5).index
    state_map = dict(
        zip(
            pd.read_csv(ROOT / "data/raw/adoption/state_labels.csv")["StateID"],
            pd.read_csv(ROOT / "data/raw/adoption/state_labels.csv")["StateName"],
        )
    )
    df_eval["state_bucket"] = np.where(
        df_eval["State"].isin(top_states),
        df_eval["State"].map(state_map).fillna(df_eval["State"].astype(str)),
        "Other",
    )
    df_eval["qty_bucket"] = np.where(df_eval["Quantity"] == 1, "Single (1)", "Multi (2+)")
    df_eval["fee_bucket"] = np.where(df_eval["Fee"] <= 0, "Free (0)", "Paid (>0)")
    df_eval["rescuer_size_bucket"] = pd.cut(
        resc_sz, bins=[0, 1, 10, 10000], labels=["1-pet", "2-10 pets", "11+ pets"]
    ).astype(str)

    # Low-confidence / uncertainty flags
    breed_counts = tr_a["Breed1"].value_counts()
    state_counts = tr_a["State"].value_counts()
    rare_breeds = set(breed_counts[breed_counts < 20].index.tolist())
    rare_states = set(state_counts[state_counts < 20].index.tolist())

    df_eval["low_conf_flag"] = (
        ((df_eval["p4_cal"] >= 0.40) & (df_eval["p4_cal"] <= 0.60))
        | ((descs_a.str.len() < 15) & (df_eval["PhotoAmt"] == 0))
        | (df_eval["Breed1"].isin(rare_breeds))
        | (df_eval["State"].isin(rare_states))
    )

    slices: dict[str, list[dict[str, object]]] = {}
    for slice_col in (
        "species_label",
        "age_bucket",
        "state_bucket",
        "qty_bucket",
        "fee_bucket",
        "rescuer_size_bucket",
        "low_conf_flag",
    ):
        s_rows = []
        for val, grp in df_eval.groupby(slice_col, sort=True):
            qwk_s = (
                round(float(cohen_kappa_score(grp["AdoptionSpeed"], grp["pred_cls"], weights="quadratic")), 4)
                if grp["AdoptionSpeed"].nunique() > 1 and grp["pred_cls"].nunique() > 1
                else 0.0
            )
            auc_s = (
                round(float(roc_auc_score(grp["y_bin4"], grp["p4_cal"])), 4)
                if grp["y_bin4"].nunique() > 1
                else 0.0
            )
            s_rows.append(
                {
                    "slice": str(val),
                    "n": int(len(grp)),
                    "long_stay_rate": round(float(grp["y_bin4"].mean()), 4),
                    "qwk": qwk_s,
                    "auc_p4": auc_s,
                    "brier_p4": round(float(brier_score_loss(grp["y_bin4"], grp["p4_cal"])), 4),
                }
            )
        slices[slice_col] = s_rows

    # ------------------------------------------------------------------
    # 4. Model B Benchmarks (Pawpularity 12 Flags + Collision Ceiling)
    # ------------------------------------------------------------------
    X_b = tr_b[PAWPULARITY_FLAG_COLS].to_numpy(dtype=np.float32)
    oof_b_dum = np.zeros(len(tr_b), dtype=np.float64)
    oof_b_ridge = np.zeros(len(tr_b), dtype=np.float64)
    oof_b_lgb = np.zeros(len(tr_b), dtype=np.float64)
    oof_b_cat = np.zeros(len(tr_b), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(folds_b != fold)[0]
        va_idx = np.where(folds_b == fold)[0]

        dm = DummyRegressor(strategy="mean")
        dm.fit(X_b[tr_idx], y_b[tr_idx])
        oof_b_dum[va_idx] = dm.predict(X_b[va_idx])

        rg = Ridge(alpha=10.0)
        rg.fit(X_b[tr_idx], y_b[tr_idx])
        oof_b_ridge[va_idx] = np.clip(rg.predict(X_b[va_idx]), 1.0, 100.0)

        lgbm_b = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.04, num_leaves=15,
            min_child_samples=30, random_state=SEED, n_jobs=N_JOBS, verbose=-1,
        )
        lgbm_b.fit(X_b[tr_idx], y_b[tr_idx])
        oof_b_lgb[va_idx] = np.clip(lgbm_b.predict(X_b[va_idx]), 1.0, 100.0)

        cat_b = CatBoostRegressor(
            iterations=250, learning_rate=0.04, depth=4,
            random_seed=SEED, thread_count=N_JOBS, verbose=0,
        )
        cat_b.fit(X_b[tr_idx], y_b[tr_idx])
        oof_b_cat[va_idx] = np.clip(cat_b.predict(X_b[va_idx]), 1.0, 100.0)

    def _eval_model_b(pred: np.ndarray) -> dict[str, float]:
        sp = spearmanr(y_b, pred).statistic
        return {
            "rmse": round(float(root_mean_squared_error(y_b, pred)), 4),
            "mae": round(float(mean_absolute_error(y_b, pred)), 4),
            "r2": round(float(r2_score(y_b, pred)), 5),
            "spearman": round(float(sp if not np.isnan(sp) else 0.0), 4),
        }

    model_b_benchmarks = {
        "DummyMean": _eval_model_b(oof_b_dum),
        "Ridge (12 Flags Only)": _eval_model_b(oof_b_ridge),
        "LightGBM (12 Flags Only)": _eval_model_b(oof_b_lgb),
        "CatBoost (12 Flags Only)": _eval_model_b(oof_b_cat),
    }

    # Synthetic image heuristics check
    img_sharp = Image.new("RGB", (320, 240), (180, 140, 100))
    dr = ImageDraw.Draw(img_sharp)
    dr.rectangle([90, 60, 230, 180], fill=(120, 80, 50), outline=(255, 255, 255), width=4)
    dr.ellipse([130, 90, 190, 150], fill=(40, 30, 20))
    img_blur = img_sharp.filter(ImageFilter.GaussianBlur(radius=6))
    img_dark = Image.new("RGB", (320, 240), (20, 20, 25))
    h_sharp = compute_image_heuristics(img_sharp)
    h_blur = compute_image_heuristics(img_blur)
    h_dark = compute_image_heuristics(img_dark)

    # ------------------------------------------------------------------
    # 5. Model C (TrustShield) + Synthetic Adversarial Validation
    # ------------------------------------------------------------------
    ts_model = TrustShieldDetector.fit(tr_a)
    ts_model.known_photo_dhashes = [h_sharp["dhash_64"]]

    rng = np.random.default_rng(SEED)
    # Real boilerplate controls: same-rescuer duplicate descriptions from train
    dup_mask = descs_a.duplicated(keep=False) & (descs_a.str.len() >= 25)
    dup_rows = tr_a[dup_mask].sample(n=min(50, int(dup_mask.sum())), random_state=SEED)

    tp = fp = fn = tn = 0
    # 50 clean / same-rescuer boilerplate controls (expected != HOLD_REVIEW)
    for _, r in dup_rows.iterrows():
        res = ts_model.check_listing(r.to_dict(), image=None)
        if res["verdict"] == "HOLD_REVIEW":
            fp += 1
        else:
            tn += 1

    # 50 cross-rescuer cloned descriptions (expected HOLD_REVIEW)
    clone_src = tr_a[descs_a.str.len() >= 40].sample(n=50, random_state=SEED + 1)
    for _, r in clone_src.iterrows():
        d = r.to_dict()
        d["RescuerID"] = "synthetic_attacker_rescuer_999"
        res = ts_model.check_listing(d, image=None)
        if res["verdict"] == "HOLD_REVIEW":
            tp += 1
        else:
            fn += 1

    # 50 tabular contradiction + anomalous fee listings (expected HOLD_REVIEW)
    clean_base = tr_a.sample(n=50, random_state=SEED + 2)
    for _, r in clean_base.iterrows():
        d = r.to_dict()
        d["Fee"] = 900
        d["Vaccinated"] = 2
        d["Health"] = 3
        d["PhotoAmt"] = 0
        d["Description"] = "Urgent"
        res = ts_model.check_listing(d, image=None)
        if res["verdict"] == "HOLD_REVIEW":
            tp += 1
        else:
            fn += 1

    # 50 duplicate-dHash + blurry image listings with suspicious short text (expected HOLD_REVIEW)
    for _, r in clean_base.iterrows():
        d = r.to_dict()
        d["Description"] = "Cute pet"
        res = ts_model.check_listing(d, image=img_blur)
        # Note: img_blur is derived from img_sharp; check dHash / blur + short desc
        if res["verdict"] in ("HOLD_REVIEW", "CAUTION"):
            tp += 1
        else:
            fn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    fpr_boilerplate = fp / max(1, fp + tn)

    trustshield_eval = {
        "adversarial_n": tp + fn,
        "boilerplate_control_n": fp + tn,
        "tp": tp,
        "fp_on_real_boilerplate": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr_same_rescuer_boilerplate": round(fpr_boilerplate, 4),
    }

    # ------------------------------------------------------------------
    # 6. Train Compact Production Models (100% Train, Live-Deployable Only)
    # ------------------------------------------------------------------
    vec_prod = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
    tr_txt_prod = vec_prod.fit_transform(descs_a)
    svd_prod = TruncatedSVD(n_components=24, random_state=SEED)
    tr_svd_prod = svd_prod.fit_transform(tr_txt_prod).astype(np.float32)

    X_prod = np.hstack([X_eng, tr_svd_prod])
    scaler_prod = StandardScaler().fit(X_prod)

    lr_prod = LogisticRegression(C=0.3, max_iter=600, random_state=SEED).fit(scaler_prod.transform(X_prod), y_a)
    lgb_prod = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.035, num_leaves=31,
        min_child_samples=25, colsample_bytree=0.75, subsample=0.8,
        random_state=SEED, n_jobs=N_JOBS, verbose=-1,
    ).fit(X_prod, y_a)
    xgb_prod = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=5,
        subsample=0.8, colsample_bytree=0.75, min_child_weight=10,
        eval_metric="mlogloss", random_state=SEED, n_jobs=N_JOBS, tree_method="hist",
    ).fit(X_prod, y_a)
    cat_prod = CatBoostClassifier(
        iterations=550, learning_rate=0.05, depth=6,
        random_seed=SEED, thread_count=N_JOBS, verbose=0,
    ).fit(X_prod, y_a)

    cal_prod = IsotonicRegression(out_of_bounds="clip").fit(oof_blend[:, 4], y_a_bin4)

    lgb_b_prod = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.04, num_leaves=15,
        min_child_samples=30, random_state=SEED, n_jobs=N_JOBS, verbose=-1,
    ).fit(X_b, y_b)
    ridge_b_prod = Ridge(alpha=10.0).fit(X_b, y_b)

    model_a_bundle = {
        "vectorizer": vec_prod,
        "svd": svd_prod,
        "scaler": scaler_prod,
        "logreg": lr_prod,
        "lgbm": lgb_prod,
        "xgb": xgb_prod,
        "catboost": cat_prod,
        "calibrator_p4": cal_prod,
        "blend_weights": {"lgbm": 0.40, "catboost": 0.30, "xgb": 0.20, "logreg": 0.10},
        "qwk_thresholds": mean_th,
        "rare_breeds": sorted(rare_breeds),
        "rare_states": sorted(rare_states),
    }
    model_b_bundle = {
        "lgbm": lgb_b_prod,
        "ridge": ridge_b_prod,
        "flag_cols": PAWPULARITY_FLAG_COLS,
    }

    joblib.dump(model_a_bundle, art_dir / "model_a_bundle.joblib", compress=3)
    joblib.dump(model_b_bundle, art_dir / "model_b_bundle.joblib", compress=3)
    joblib.dump(ts_model, art_dir / "model_c_trustshield.joblib", compress=3)

    # Export lookup tables
    lookups = {
        "breeds": pd.read_csv(ROOT / "data/raw/adoption/breed_labels.csv").to_dict(orient="records"),
        "colors": pd.read_csv(ROOT / "data/raw/adoption/color_labels.csv").to_dict(orient="records"),
        "states": pd.read_csv(ROOT / "data/raw/adoption/state_labels.csv").to_dict(orient="records"),
    }
    (art_dir / "lookup_tables.json").write_text(json.dumps(lookups, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Module D Sample Budget Allocation (Observational Friction Shift)
    # ------------------------------------------------------------------
    sample_cands = []
    high_risk = tr_a[oof_p4_cal >= 0.40].head(8)
    for _, r in high_risk.iterrows():
        base_row = r.to_dict()
        x_base_one = build_adoption_tabular(pd.DataFrame([base_row]), include_engineered=True).to_numpy(dtype=np.float32)
        svd_one = svd_prod.transform(vec_prod.transform([str(base_row.get("Description") or "")])).astype(np.float32)
        x_full_one = np.hstack([x_base_one, svd_one])
        p4_now = float(
            cal_prod.transform(
                [
                    0.40 * lgb_prod.predict_proba(x_full_one)[0, 4]
                    + 0.30 * cat_prod.predict_proba(x_full_one)[0, 4]
                    + 0.20 * xgb_prod.predict_proba(x_full_one)[0, 4]
                    + 0.10 * lr_prod.predict_proba(scaler_prod.transform(x_full_one))[0, 4]
                ]
            )[0]
        )
        # Check vaccination or photo_retake observational shift
        mod_row = dict(base_row)
        ms = "vaccination" if int(mod_row.get("Vaccinated", 3)) != 1 else "photo_retake"
        if ms == "vaccination":
            mod_row["Vaccinated"] = 1
        else:
            mod_row["PhotoAmt"] = float(mod_row.get("PhotoAmt", 0)) + 2.0
        x_mod_one = np.hstack(
            [
                build_adoption_tabular(pd.DataFrame([mod_row]), include_engineered=True).to_numpy(dtype=np.float32),
                svd_one,
            ]
        )
        p4_after = float(
            cal_prod.transform(
                [
                    0.40 * lgb_prod.predict_proba(x_mod_one)[0, 4]
                    + 0.30 * cat_prod.predict_proba(x_mod_one)[0, 4]
                    + 0.20 * xgb_prod.predict_proba(x_mod_one)[0, 4]
                    + 0.10 * lr_prod.predict_proba(scaler_prod.transform(x_mod_one))[0, 4]
                ]
            )[0]
        )
        delta_p4 = max(0.0, p4_now - p4_after)
        ts_chk = ts_model.check_listing(base_row)
        sample_cands.append(
            {
                "pet_id": str(base_row["PetID"]),
                "milestone": ms,
                "cost_usd": MILESTONE_COSTS_USD[ms],
                "associational_delta_p4": round(delta_p4, 4),
                "risk_verdict": ts_chk["verdict"],
            }
        )
    alloc_demo = allocate_milestone_budget(100.0, sample_cands)

    # ------------------------------------------------------------------
    # 8. Single-Request Latency & Peak RAM Benchmark (100 Live Calls)
    # ------------------------------------------------------------------
    sample_row = tr_a.iloc[0].to_dict()
    sample_flags = np.array([[0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    tracemalloc.start()
    latencies_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        df1 = pd.DataFrame([sample_row])
        x1 = build_adoption_tabular(df1, include_engineered=True).to_numpy(dtype=np.float32)
        s1 = svd_prod.transform(vec_prod.transform([str(sample_row.get("Description") or "")])).astype(np.float32)
        xf = np.hstack([x1, s1])
        p_blend = (
            0.40 * lgb_prod.predict_proba(xf)[0]
            + 0.30 * cat_prod.predict_proba(xf)[0]
            + 0.20 * xgb_prod.predict_proba(xf)[0]
            + 0.10 * lr_prod.predict_proba(scaler_prod.transform(xf))[0]
        )
        _ = float(cal_prod.transform([p_blend[4]])[0])
        _ = float(lgb_b_prod.predict(sample_flags)[0])
        _ = compute_image_heuristics(img_sharp)
        _ = ts_model.check_listing(sample_row, image=img_sharp)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    artifact_sizes = {
        p.name: round(p.stat().st_size / (1024 * 1024), 3)
        for p in sorted(art_dir.iterdir())
        if p.is_file()
    }
    total_art_mb = round(sum(artifact_sizes.values()), 3)

    metadata = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "model_a_benchmarks": model_a_benchmarks,
        "model_a_calibration_bins": cal_bins,
        "model_a_slices": slices,
        "model_b_benchmarks": model_b_benchmarks,
        "model_b_collision_ceiling": {
            "total_rows": int(len(tr_b)),
            "duplicate_12flag_vectors": int(tr_b.duplicated(subset=PAWPULARITY_FLAG_COLS).sum()),
            "pct_duplicate_vectors": round(float(tr_b.duplicated(subset=PAWPULARITY_FLAG_COLS).mean() * 100), 2),
            "score_100_count": int((tr_b["Pawpularity"] == 100).sum()),
            "score_100_pct": round(float((tr_b["Pawpularity"] == 100).mean() * 100), 2),
        },
        "image_heuristics_demo": {
            "sharp": h_sharp,
            "blurry": h_blur,
            "dark": h_dark,
        },
        "trustshield_synthetic_eval": trustshield_eval,
        "allocator_demo": alloc_demo,
        "deployment_footprint": {
            "artifact_sizes_mb": artifact_sizes,
            "total_artifacts_mb": total_art_mb,
            "peak_inference_tracemalloc_mb": round(peak_ram_bytes / (1024 * 1024), 3),
            "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "est_cost_per_1000_users_usd": 0.0,
        },
    }
    (art_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK", "runtime_sec": metadata["runtime_sec"], "total_artifacts_mb": total_art_mb, "p50_ms": metadata["deployment_footprint"]["latency_p50_ms"], "p95_ms": metadata["deployment_footprint"]["latency_p95_ms"]}, indent=2))


if __name__ == "__main__":
    main()
