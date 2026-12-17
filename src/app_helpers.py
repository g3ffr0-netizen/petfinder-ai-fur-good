"""Pure-Python/CPU helpers for FurMatch Shield (inference, security guards, and Rescue Card studio)."""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from src.features import build_adoption_tabular_dict, compute_image_heuristics

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB hard cap
MAX_DESC_CHARS = 3000
MAX_NAME_CHARS = 80
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

SAMPLE_LISTINGS: dict[str, dict[str, Any]] = {
    "Clean Urgent Dog": {
        "Name": "Toby (Senior Kampung)",
        "Type": 1,
        "Age": 78,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 1,
        "Color2": 2,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 2,
        "Dewormed": 1,
        "Sterilized": 2,
        "Health": 1,
        "Quantity": 1,
        "Fee": 0,
        "State": 41326,
        "VideoAmt": 0,
        "PhotoAmt": 1,
        "RescuerID": "SYN_RESCUER_KL_01",
        "Description": (
            "Gentle 6.5-year-old kampung dog rescued near Subang Jaya. Calm on leash, "
            "gets along with other dogs, and needs vaccination sponsorship before rehoming."
        ),
    },
    "Same-Rescuer Littermate Boilerplate": {
        "Name": "Kopi-B (Littermate)",
        "Type": 1,
        "Age": 48,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 2,
        "Color1": 1,
        "Color2": 2,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 1,
        "Health": 1,
        "Quantity": 1,
        "Fee": 0,
        "State": 41326,
        "VideoAmt": 0,
        "PhotoAmt": 2,
        "RescuerID": "SYN_SHELTER_41326",
        "Description": (
            "Gentle adult mixed-breed dog rescued near Klang Valley, house-trained and calm on leash."
        ),
    },
    "Cross-Rescuer Leetspeak & Contradiction Clone": {
        "Name": "Urgent Pup",
        "Type": 1,
        "Age": 2,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 2,
        "Color2": 0,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 2,
        "Dewormed": 2,
        "Sterilized": 1,
        "Health": 3,
        "Quantity": 12,
        "Fee": 750,
        "State": 41326,
        "VideoAmt": 0,
        "PhotoAmt": 0,
        "RescuerID": "SYN_UNKNOWN_999",
        "Description": "URGENT ADOPTION DEAL!!! WHATSAPP 012-3456789 NOW!!! FIRST COME FIRST SERVED!!!",
    },
}


def load_artifacts(root_dir: Path) -> dict[str, Any]:
    art = root_dir / "artifacts"
    return {
        "model_a": joblib.load(art / "model_a_bundle.joblib"),
        "model_b": joblib.load(art / "model_b_bundle.joblib"),
        "trustshield": joblib.load(art / "model_c_trustshield.joblib"),
        "lookups": json.loads((art / "lookup_tables.json").read_text(encoding="utf-8")),
        "metadata": json.loads((art / "model_metadata.json").read_text(encoding="utf-8")),
        "shelter_batch": json.loads((art / "demo_shelter_batch.json").read_text(encoding="utf-8")),
    }


def check_rate_limit(
    timestamps: list[float],
    now_ts: float | None = None,
    max_per_min: int = 15,
) -> tuple[bool, int, list[float]]:
    now = time.time() if now_ts is None else now_ts
    recent = [t for t in timestamps if now - t < 60.0]
    if len(recent) >= max_per_min:
        wait_sec = max(1, int(math.ceil(60.0 - (now - recent[0]))))
        return False, wait_sec, recent
    recent.append(now)
    return True, 0, recent


def validate_pledge(amount: Any, honeypot: str = "") -> tuple[bool, float, str]:
    if str(honeypot or "").strip():
        return False, 0.0, "Automated submission blocked by anti-bot check."
    try:
        val = float(amount)
    except (TypeError, ValueError):
        return False, 0.0, "Enter a valid numeric USD pledge amount."
    if not math.isfinite(val) or val <= 0.0:
        return False, 0.0, "Pledge amount must be greater than $0.00."
    if val > 10000.0:
        return False, 0.0, "Sandbox pledge cap is $10,000.00 per simulated receipt."
    return True, round(val, 2), "OK"


def sanitize_image_upload(
    file_bytes: bytes,
    filename: str = "upload.jpg",
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[Image.Image | None, str | None]:
    if not file_bytes:
        return None, "Uploaded file is empty."
    if len(file_bytes) > max_bytes:
        return None, f"Image exceeds {max_bytes // (1024 * 1024)} MB upload cap."
    try:
        with Image.open(io.BytesIO(file_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                return None, f"Unsupported image format '{fmt}'. Allowed: JPEG, PNG, WEBP."
            probe.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            clean = ImageOps.exif_transpose(img).convert("RGB")
            # Re-copy pixels into a fresh Image to strip all EXIF/ICC/metadata chunks
            stripped = Image.new("RGB", clean.size)
            stripped.putdata(list(clean.getdata()))
            stripped.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            return stripped, None
    except Exception:
        return None, f"Could not decode '{filename[:40]}' as a valid JPEG/PNG/WEBP image."


def score_single_listing(
    artifacts: dict[str, Any],
    row_dict: dict[str, Any],
    image: Image.Image | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ba = artifacts["model_a"]
    ts = artifacts["trustshield"]

    clean_row = dict(row_dict)
    clean_row["Name"] = str(clean_row.get("Name") or "")[:MAX_NAME_CHARS]
    clean_row["Description"] = str(clean_row.get("Description") or "")[:MAX_DESC_CHARS]

    x1 = build_adoption_tabular_dict(clean_row, include_engineered=True)
    s1 = ba["svd"].transform(ba["vectorizer"].transform([clean_row["Description"]])).astype(np.float32)
    xf = np.hstack([x1, s1])

    probs = (
        0.40 * ba["lgbm"].predict_proba(xf)[0]
        + 0.30 * ba["catboost"].predict_proba(xf)[0]
        + 0.20 * ba["xgb"].predict_proba(xf)[0]
        + 0.10 * ba["logreg"].predict_proba(ba["scaler"].transform(xf))[0]
    )
    probs = np.clip(probs, 1e-6, 1.0)
    probs = probs / np.sum(probs)
    p4 = float(probs[4])

    exp_val = float(probs @ np.arange(5, dtype=np.float64))
    pred_speed = int(np.digitize([exp_val], ba["qwk_thresholds"])[0])

    low_conf_reasons: list[str] = []
    if 0.40 <= p4 <= 0.60:
        low_conf_reasons.append("Borderline long-stay probability (0.40–0.60)")
    if len(clean_row["Description"].strip()) < 15 and float(clean_row.get("PhotoAmt", 0) or 0) == 0:
        low_conf_reasons.append("Minimal description (<15 chars) with 0 photos")
    if int(clean_row.get("Breed1", 0) or 0) in set(ba["rare_breeds"]):
        low_conf_reasons.append("Rare breed code (<20 historical examples)")
    state_id = int(clean_row.get("State", 0) or 0)
    if state_id in set(ba["rare_states"]) or state_id == 41332:
        low_conf_reasons.append("Weak regional slice (Perak / rare state)")

    hygiene = compute_image_heuristics(image) if image is not None else None
    trust = ts.check_listing(clean_row, image=image)
    # Also recognize same-rescuer boilerplate within the active shelter batch
    resc_id = str(clean_row.get("RescuerID") or "").strip()
    desc_norm = clean_row["Description"].strip().lower()
    if resc_id and len(desc_norm) >= 20 and not trust["same_rescuer_boilerplate"]:
        for item in artifacts.get("shelter_batch", []):
            r_row = item.get("row", {})
            if str(r_row.get("RescuerID") or "").strip() == resc_id and str(r_row.get("Description") or "").strip().lower() == desc_norm:
                trust["same_rescuer_boilerplate"] = True
                trust["max_same_cosine"] = 1.0
                break
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "p4": round(p4, 4),
        "pred_speed": pred_speed,
        "probs": [round(float(x), 4) for x in probs],
        "low_conf_flag": len(low_conf_reasons) > 0,
        "low_conf_reasons": low_conf_reasons,
        "hygiene": hygiene,
        "trustshield": trust,
        "inference_ms": elapsed_ms,
    }


def generate_synthetic_pet_card_photo(
    name: str = "Toby",
    species: str = "Dog",
    age_months: int = 48,
) -> Image.Image:
    """Create a clean, non-redistributed synthetic illustration card (never real competition photos)."""
    w, h = 480, 360
    bg = (232, 240, 246) if species == "Dog" else (244, 236, 246)
    img = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(img)

    # Soft studio backdrop & floor
    dr.rectangle([0, 255, w, h], fill=(214, 224, 232))
    # Pet silhouette (warm amber/slate stylized illustration)
    body_col = (186, 122, 64) if species == "Dog" else (214, 134, 68)
    ear_col = (132, 82, 42) if species == "Dog" else (178, 96, 44)
    dr.ellipse([155, 135, 325, 290], fill=body_col, outline=(70, 50, 35), width=3)
    dr.ellipse([180, 75, 300, 185], fill=body_col, outline=(70, 50, 35), width=3)
    if species == "Dog":
        dr.ellipse([162, 92, 198, 165], fill=ear_col)
        dr.ellipse([282, 92, 318, 165], fill=ear_col)
    else:
        dr.polygon([(185, 98), (195, 50), (225, 84)], fill=ear_col)
        dr.polygon([(295, 98), (285, 50), (255, 84)], fill=ear_col)
    # Eyes & nose
    dr.ellipse([212, 114, 226, 128], fill=(30, 30, 35))
    dr.ellipse([254, 114, 268, 128], fill=(30, 30, 35))
    dr.polygon([(232, 136), (248, 136), (240, 148)], fill=(45, 35, 35))
    # Collar badge
    dr.rectangle([205, 180, 275, 196], fill=(16, 185, 129))
    dr.text((16, 14), f"SYNTHETIC DEMO CARD • {species.upper()} • {age_months}M", fill=(51, 65, 85))
    dr.text((16, 330), f"{name[:28]} (No competition photo redistributed)", fill=(71, 85, 105))
    return img


def build_rescue_card_makeover(
    img: Image.Image,
    name: str,
    species: str,
    age_months: int,
    state_name: str,
    p4_risk: float,
    milestone_label: str,
    sponsor_name: str = "FurMatch Community Pool",
) -> tuple[Image.Image, Image.Image, bytes]:
    """Pure CPU Pillow studio: auto-enhance + center crop + bilingual EN/BM shareable PNG card."""
    before_img = ImageOps.fit(img.convert("RGB"), (400, 340), method=Image.Resampling.LANCZOS)

    # Auto-enhance pipeline: autocontrast + gentle brightness/sharpness boost
    enhanced = ImageOps.autocontrast(before_img, cutoff=1)
    enhanced = ImageEnhance.Color(enhanced).enhance(1.12)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.25)

    card_w, card_h = 900, 520
    card = Image.new("RGB", (card_w, card_h), (15, 23, 42))
    dr = ImageDraw.Draw(card)

    # Header bar
    dr.rectangle([0, 0, card_w, 56], fill=(16, 185, 129))
    dr.text((24, 18), "FURMATCH SHIELD • RESCUE CARE CARD (SANDBOX DEMO)", fill=(15, 23, 42))

    # Enhanced photo frame
    card.paste(enhanced, (28, 80))
    dr.rectangle([28, 80, 428, 420], outline=(56, 189, 248), width=3)

    # Bilingual EN / BM details panel
    safe_name = (name or "Unnamed Pet")[:28]
    dr.text((456, 84), f"{safe_name} ({species}, {age_months} mos)", fill=(248, 250, 252))
    dr.text((456, 114), f"Lokasi / Location: {state_name[:28]}", fill=(148, 163, 184))

    dr.rectangle([456, 148, 868, 224], fill=(30, 41, 59), outline=(71, 85, 105), width=1)
    dr.text((472, 160), f"Long-Stay Risk (>100d): {p4_risk * 100:.1f}%", fill=(251, 191, 36))
    dr.text((472, 188), f"Priority Care: {milestone_label[:32]}", fill=(52, 211, 153))

    dr.text((456, 244), "EN: Help fund verified shelter care so this pet", fill=(226, 232, 240))
    dr.text((456, 264), "    reaches a loving family faster.", fill=(226, 232, 240))
    dr.text((456, 294), "BM: Bantu taja penjagaan haiwan yang disahkan", fill=(203, 213, 225))
    dr.text((456, 314), "    untuk peluang keluarga baharu lebih cepat.", fill=(203, 213, 225))

    # Deterministic QR-placeholder fundraising tag
    qr_box = [756, 344, 868, 456]
    dr.rectangle(qr_box, fill=(255, 255, 255))
    seed_bytes = hashlib.sha256(f"{safe_name}:{milestone_label}".encode("utf-8")).digest()
    for r in range(7):
        for c in range(7):
            if (seed_bytes[(r * 7 + c) % len(seed_bytes)] & 1) or (r in (0, 6) or c in (0, 6)):
                x0 = 766 + c * 13
                y0 = 354 + r * 13
                dr.rectangle([x0, y0, x0 + 10, y0 + 10], fill=(15, 23, 42))
    dr.text((756, 462), "SANDBOX QR", fill=(148, 163, 184))

    # Sponsor Logo Strip
    dr.rectangle([28, 444, 730, 492], fill=(30, 41, 59), outline=(16, 185, 129), width=1)
    dr.text((44, 460), f"SPONSORED BY: {sponsor_name[:34]}  |  $2 DIGITAL CARD", fill=(248, 250, 252))

    buf = io.BytesIO()
    card.save(buf, format="PNG", optimize=True)
    return before_img, card, buf.getvalue()
