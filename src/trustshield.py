"""Model C: TrustShield CPU-only anti-abuse, duplicate, and hygiene detector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.features import (
    build_adoption_tabular,
    clean_description,
    compute_image_heuristics,
    hamming_hex64,
    md5_text,
)


@dataclass
class TrustShieldDetector:
    vectorizer: TfidfVectorizer
    ref_tfidf: Any
    ref_hashes: np.ndarray
    ref_rescuers: np.ndarray
    iso_forest: IsolationForest
    iso_cols: list[str]
    known_photo_dhashes: list[str]

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "TrustShieldDetector":
        descs = clean_description(train_df["Description"])
        hashes = descs.map(lambda s: md5_text(s) if s else "").to_numpy()
        rescuers = train_df["RescuerID"].fillna("").astype(str).to_numpy()

        vec = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )
        nonempty = descs != ""
        vec.fit(descs[nonempty])
        ref_tfidf = vec.transform(descs)

        tab = build_adoption_tabular(train_df, include_engineered=True)
        iso_cols = [
            "Age",
            "Quantity",
            "Fee",
            "fee_per_pet",
            "Vaccinated",
            "Dewormed",
            "Sterilized",
            "Health",
            "PhotoAmt",
            "VideoAmt",
            "desc_len",
            "medical_ready_count",
        ]
        iso = IsolationForest(
            n_estimators=100,
            contamination=0.03,
            random_state=42,
            n_jobs=2,
        )
        iso.fit(tab[iso_cols].to_numpy(dtype=np.float32))

        return cls(
            vectorizer=vec,
            ref_tfidf=ref_tfidf,
            ref_hashes=hashes,
            ref_rescuers=rescuers,
            iso_forest=iso,
            iso_cols=iso_cols,
            known_photo_dhashes=[],
        )

    def check_listing(
        self,
        row: dict[str, Any],
        image: Image.Image | None = None,
        cosine_threshold: float = 0.85,
        dhash_threshold: int = 6,
    ) -> dict[str, Any]:
        desc = str(row.get("Description") or "").strip()
        rescuer = str(row.get("RescuerID") or "").strip()

        same_rescuer_dup = False
        cross_rescuer_clone = False
        max_cross_sim = 0.0
        max_same_sim = 0.0

        if len(desc) >= 20:
            h = md5_text(desc)
            exact_idx = np.where(self.ref_hashes == h)[0]
            if len(exact_idx) > 0:
                matched_rescuers = self.ref_rescuers[exact_idx]
                if rescuer and np.any(matched_rescuers == rescuer):
                    same_rescuer_dup = True
                    max_same_sim = 1.0
                if np.any(matched_rescuers != rescuer):
                    cross_rescuer_clone = True
                    max_cross_sim = 1.0

            if not cross_rescuer_clone:
                q_vec = self.vectorizer.transform([desc])
                sims = cosine_similarity(q_vec, self.ref_tfidf)[0]
                if rescuer:
                    same_mask = self.ref_rescuers == rescuer
                    if np.any(same_mask):
                        max_same_sim = float(np.max(sims[same_mask]))
                        if max_same_sim >= cosine_threshold:
                            same_rescuer_dup = True
                    cross_mask = ~same_mask
                    if np.any(cross_mask):
                        max_cross_sim = float(np.max(sims[cross_mask]))
                        if max_cross_sim >= cosine_threshold:
                            cross_rescuer_clone = True
                else:
                    max_cross_sim = float(np.max(sims)) if sims.size else 0.0
                    if max_cross_sim >= cosine_threshold:
                        cross_rescuer_clone = True

        # Tabular rule contradictions + IsolationForest
        age = float(row.get("Age", 0) or 0)
        qty = float(row.get("Quantity", 1) or 1)
        fee = float(row.get("Fee", 0) or 0)
        vacc = int(row.get("Vaccinated", 3) or 3)
        ster = int(row.get("Sterilized", 3) or 3)
        health = int(row.get("Health", 1) or 1)
        photo_amt = float(row.get("PhotoAmt", 0) or 0)

        contradictions: list[str] = []
        if fee > 500 and vacc == 2 and health >= 2:
            contradictions.append("High fee on unvaccinated/unhealthy pet")
        if qty >= 10 and fee > 200 and age <= 2:
            contradictions.append("Bulk infant litter with high commercial fee")
        if ster == 1 and age <= 1:
            contradictions.append("Sterilized flagged on <=1 month neonate")
        if fee > 150 and len(desc) < 20:
            contradictions.append("High fee with missing/minimal description")
        if fee > 100 and photo_amt == 0:
            contradictions.append("Paid adoption listing with zero photos")

        df_one = pd.DataFrame([row])
        for col in ("Name", "Description"):
            if col not in df_one:
                df_one[col] = ""
        tab_one = build_adoption_tabular(df_one, include_engineered=True)
        iso_score = float(
            -self.iso_forest.decision_function(tab_one[self.iso_cols].to_numpy(dtype=np.float32))[0]
        )
        iso_anomaly = iso_score > 0.08

        photo_dup = False
        photo_issues: list[str] = []
        img_stats = None
        if image is not None:
            img_stats = compute_image_heuristics(image)
            for ref_h in self.known_photo_dhashes:
                if hamming_hex64(img_stats["dhash_64"], ref_h) <= dhash_threshold:
                    photo_dup = True
                    break
            for k, flag in img_stats["flags"].items():
                if flag:
                    photo_issues.append(k)

        risk_points = 0
        if cross_rescuer_clone:
            risk_points += 55
        if photo_dup:
            risk_points += 40
        risk_points += 25 * len(contradictions)
        if iso_anomaly:
            risk_points += 15
        if len(desc) < 15:
            risk_points += 10
        if "too_blurry" in photo_issues or "likely_text_overlay" in photo_issues:
            risk_points += 10

        risk_score = min(100, risk_points)
        verdict = "HOLD_REVIEW" if risk_score >= 50 else ("CAUTION" if risk_score >= 25 else "PASS")

        return {
            "verdict": verdict,
            "risk_score": risk_score,
            "same_rescuer_boilerplate": same_rescuer_dup,
            "cross_rescuer_clone": cross_rescuer_clone,
            "max_cross_cosine": round(max_cross_sim, 4),
            "max_same_cosine": round(max_same_sim, 4),
            "contradictions": contradictions,
            "iso_anomaly": iso_anomaly,
            "iso_score": round(iso_score, 4),
            "photo_duplicate": photo_dup,
            "photo_issues": photo_issues,
            "image_heuristics": img_stats,
        }
