"""Shared feature engineering for Model A (Adoption) and Model B (Pawpularity + live image heuristics)."""
from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BASE_TABULAR_COLS = [
    "Type",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "Fee",
    "State",
    "VideoAmt",
    "PhotoAmt",
]

ENGINEERED_COLS = [
    "has_name",
    "name_len",
    "desc_len",
    "desc_word_count",
    "desc_excl_count",
    "desc_upper_ratio",
    "desc_digit_count",
    "has_contact_cue",
    "is_free",
    "fee_per_pet",
    "is_multi_pet",
    "is_puppy_kitten",
    "is_senior",
    "has_secondary_breed",
    "is_mixed_breed",
    "medical_ready_count",
    "medical_unknown_count",
    "photo_plus_video",
    "has_photo",
]

PAWPULARITY_FLAG_COLS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

_CONTACT_RE = re.compile(r"(?:01\d[-\s]?\d{7,8}|whatsapp|wechat|call|sms|pm\s+me|contact)", re.I)


def clean_description(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def md5_text(text: str) -> str:
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def build_adoption_tabular(
    df: pd.DataFrame,
    include_engineered: bool = True,
) -> pd.DataFrame:
    """Build strictly live-deployable tabular + engineered completeness features."""
    out = pd.DataFrame(index=df.index)
    for col in BASE_TABULAR_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.float32)

    if not include_engineered:
        return out

    names = df["Name"].fillna("").astype(str).str.strip()
    descs = clean_description(df["Description"])

    out["has_name"] = (names.str.len() > 0).astype(np.float32)
    out["name_len"] = names.str.len().clip(0, 80).astype(np.float32)
    out["desc_len"] = descs.str.len().clip(0, 5000).astype(np.float32)
    out["desc_word_count"] = descs.str.split().str.len().clip(0, 1000).astype(np.float32)
    out["desc_excl_count"] = descs.str.count("!").clip(0, 30).astype(np.float32)

    def _upper_ratio(s: str) -> float:
        letters = [ch for ch in s if ch.isalpha()]
        if not letters:
            return 0.0
        return sum(1 for ch in letters if ch.isupper()) / len(letters)

    out["desc_upper_ratio"] = descs.map(_upper_ratio).astype(np.float32)
    out["desc_digit_count"] = descs.str.count(r"\d").clip(0, 50).astype(np.float32)
    out["has_contact_cue"] = descs.str.contains(_CONTACT_RE).astype(np.float32)

    qty = out["Quantity"].clip(lower=1.0)
    out["is_free"] = (out["Fee"] <= 0).astype(np.float32)
    out["fee_per_pet"] = (out["Fee"] / qty).astype(np.float32)
    out["is_multi_pet"] = (out["Quantity"] > 1).astype(np.float32)
    out["is_puppy_kitten"] = (out["Age"] <= 3).astype(np.float32)
    out["is_senior"] = (out["Age"] >= 72).astype(np.float32)
    out["has_secondary_breed"] = (out["Breed2"] > 0).astype(np.float32)
    out["is_mixed_breed"] = ((out["Breed1"] == 307) | (out["Breed2"] > 0)).astype(np.float32)

    med_ready = (
        (out["Vaccinated"] == 1).astype(np.float32)
        + (out["Dewormed"] == 1).astype(np.float32)
        + (out["Sterilized"] == 1).astype(np.float32)
    )
    med_unk = (
        (out["Vaccinated"] == 3).astype(np.float32)
        + (out["Dewormed"] == 3).astype(np.float32)
        + (out["Sterilized"] == 3).astype(np.float32)
    )
    out["medical_ready_count"] = med_ready
    out["medical_unknown_count"] = med_unk
    out["photo_plus_video"] = (out["PhotoAmt"] + out["VideoAmt"]).astype(np.float32)
    out["has_photo"] = (out["PhotoAmt"] > 0).astype(np.float32)
    return out


def build_adoption_tabular_dict(
    row: dict[str, Any],
    include_engineered: bool = True,
) -> np.ndarray:
    """Fast zero-DataFrame single-row feature builder matching build_adoption_tabular."""
    base = [float(row.get(c, 0) or 0) for c in BASE_TABULAR_COLS]
    if not include_engineered:
        return np.array([base], dtype=np.float32)

    name = str(row.get("Name") or "").strip()
    desc = str(row.get("Description") or "").strip()
    letters = [ch for ch in desc if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    digit_count = min(50, sum(1 for ch in desc if ch.isdigit()))
    excl_count = min(30, desc.count("!"))

    age = base[1]
    breed1 = base[2]
    breed2 = base[3]
    vacc = base[10]
    dew = base[11]
    ster = base[12]
    qty = max(1.0, base[14])
    fee = base[15]
    vid = base[17]
    photo = base[18]

    med_ready = float((vacc == 1) + (dew == 1) + (ster == 1))
    med_unk = float((vacc == 3) + (dew == 3) + (ster == 3))

    eng = [
        1.0 if len(name) > 0 else 0.0,
        float(min(80, len(name))),
        float(min(5000, len(desc))),
        float(min(1000, len(desc.split()))),
        float(excl_count),
        float(upper_ratio),
        float(digit_count),
        1.0 if _CONTACT_RE.search(desc) else 0.0,
        1.0 if fee <= 0 else 0.0,
        float(fee / qty),
        1.0 if base[14] > 1 else 0.0,
        1.0 if age <= 3 else 0.0,
        1.0 if age >= 72 else 0.0,
        1.0 if breed2 > 0 else 0.0,
        1.0 if (breed1 == 307 or breed2 > 0) else 0.0,
        med_ready,
        med_unk,
        float(photo + vid),
        1.0 if photo > 0 else 0.0,
    ]
    return np.array([base + eng], dtype=np.float32)


def compute_dhash64(img: Image.Image) -> str:
    """Compute 64-bit difference hash (dHash) using Pillow + NumPy."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def hamming_hex64(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def compute_image_heuristics(img: Image.Image) -> dict[str, Any]:
    """Deterministic CPU-only image quality & hygiene heuristics for live uploads."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    aspect = float(w) / max(1.0, float(h))

    # Resize working copy to max 256px on long edge for <10ms CPU execution
    work = rgb.copy()
    work.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr_rgb = np.asarray(work, dtype=np.float32) / 255.0
    gray = 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]

    # Discrete 2D Laplacian variance (blur metric)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    blur_var = float(np.var(lap) * 10000.0) if lap.size else 0.0

    # Center vs border sharpness ratio
    gh, gw = lap.shape
    if gh >= 8 and gw >= 8:
        cy0, cy1 = gh // 4, (3 * gh) // 4
        cx0, cx1 = gw // 4, (3 * gw) // 4
        center_lap = lap[cy0:cy1, cx0:cx1]
        mask = np.ones_like(lap, dtype=bool)
        mask[cy0:cy1, cx0:cx1] = False
        border_lap = lap[mask]
        center_sharp = float(np.var(center_lap) * 10000.0)
        border_sharp = float(np.var(border_lap) * 10000.0) + 1e-6
        center_vs_border = center_sharp / border_sharp
    else:
        center_vs_border = 1.0

    # Edge density (fraction of pixels with gradient magnitude > 0.08)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_density = float(np.mean((gx + gy) > 0.10))

    # Brightness, contrast, HSV-style saturation, warmth (R - B)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    mx = np.max(arr_rgb, axis=2)
    mn = np.min(arr_rgb, axis=2)
    sat = np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0.0)
    saturation = float(np.mean(sat))
    warmth = float(np.mean(arr_rgb[:, :, 0] - arr_rgb[:, :, 2]))

    dhash = compute_dhash64(rgb)

    flags = {
        "too_blurry": blur_var < 6.0,
        "too_dark": brightness < 0.22,
        "overexposed": brightness > 0.85,
        "low_contrast": contrast < 0.10,
        "off_center_subject": center_vs_border < 0.75,
        "likely_text_overlay": edge_density > 0.34 and center_vs_border < 1.1,
    }
    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(aspect, 4),
        "blur_laplacian_var": round(blur_var, 4),
        "center_vs_border_sharpness": round(center_vs_border, 4),
        "edge_density": round(edge_density, 4),
        "brightness_mean": round(brightness, 4),
        "contrast_std": round(contrast, 4),
        "saturation_mean": round(saturation, 4),
        "color_warmth": round(warmth, 4),
        "dhash_64": dhash,
        "flags": flags,
    }
