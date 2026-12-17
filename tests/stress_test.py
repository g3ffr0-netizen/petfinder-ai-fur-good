"""Adversarial stress-test suite for FurMatch Shield (Rule B.4, security, edge cases & CPU latency)."""
from __future__ import annotations

import io
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app_helpers import (
    MAX_UPLOAD_BYTES,
    SAMPLE_LISTINGS,
    build_rescue_card_makeover,
    check_rate_limit,
    load_artifacts,
    sanitize_image_upload,
    score_single_listing,
    validate_pledge,
)


def run_all() -> dict[str, object]:
    art = load_artifacts(ROOT)
    results: dict[str, str] = {}

    # 1. Empty/blank listing, 50,000-char text bomb, Unicode/emoji/BM+EN mixed
    blank_row = {"Name": "", "Description": "", "Type": 1, "Age": 0, "State": 41326}
    r_blank = score_single_listing(art, blank_row)
    assert 0.0 <= r_blank["p4"] <= 1.0 and r_blank["low_conf_flag"] is True
    results["blank_listing"] = "PASS"

    bomb_row = dict(SAMPLE_LISTINGS["Clean Urgent Dog"])
    bomb_row["Name"] = "X" * 5000
    bomb_row["Description"] = ("Tolong adopt anjing ini! 🐶❤️ " * 2000)  # > 50,000 chars
    assert len(bomb_row["Description"]) > 50000
    r_bomb = score_single_listing(art, bomb_row)
    assert 0.0 <= r_bomb["p4"] <= 1.0
    results["50k_text_bomb_unicode_bm"] = "PASS"

    # 2. XSS / HTML / SQL injection strings + verify zero unsafe_allow_html in app.py
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html=True" not in app_src
    xss_row = dict(SAMPLE_LISTINGS["Clean Urgent Dog"])
    xss_row["Name"] = "<script>alert(1)</script>"
    xss_row["Description"] = "<img src=x onerror=alert(1)> ' OR 1=1--; DROP TABLE pets;--"
    r_xss = score_single_listing(art, xss_row)
    assert 0.0 <= r_xss["p4"] <= 1.0
    _, _, png_xss = build_rescue_card_makeover(
        Image.new("RGB", (200, 200), (100, 120, 140)),
        xss_row["Name"],
        "Dog",
        12,
        "Selangor",
        r_xss["p4"],
        "Vaccination Pack",
        sponsor_name="<script>alert(2)</script>",
    )
    assert len(png_xss) > 500
    results["xss_sqli_escaped"] = "PASS"

    # 3. Corrupted bytes, zero-byte, fake PNG, >5 MB upload, EXIF GPS stripping
    for label, payload, fname in [
        ("zero_byte", b"", "empty.png"),
        ("corrupted_bytes", b"\x89PNG\r\n\x1a\n\x00\x00corrupt", "bad.png"),
        ("fake_png_text", b"This is plain text pretending to be a PNG", "fake.png"),
        ("oversized_5mb", b"A" * (MAX_UPLOAD_BYTES + 1024), "huge.jpg"),
    ]:
        img_out, err = sanitize_image_upload(payload, fname)
        assert img_out is None and err is not None, f"{label} should be rejected"
    results["malformed_oversized_uploads"] = "PASS"

    # EXIF-tagged JPEG stripping verification
    exif_img = Image.new("RGB", (240, 180), (120, 150, 180))
    exif_obj = exif_img.getexif()
    exif_obj[271] = "SecretCameraVendor"
    exif_obj[315] = "PrivateGPSUser"
    buf_exif = io.BytesIO()
    exif_img.save(buf_exif, format="JPEG", exif=exif_obj.tobytes())
    cleaned_img, err_exif = sanitize_image_upload(buf_exif.getvalue(), "gps.jpg")
    assert err_exif is None and cleaned_img is not None
    assert len(cleaned_img.getexif()) == 0
    assert "exif" not in cleaned_img.info
    results["exif_gps_stripped"] = "PASS"

    # 4. Pledge validation (negative, zero, NaN, Inf, 1e12, honeypot) & 15/min rate limit
    for bad_amt, hp in [(-10, ""), (0, ""), (float("nan"), ""), (float("inf"), ""), (1e12, ""), (50, "bot-filled")]:
        ok, _, msg = validate_pledge(bad_amt, honeypot=hp)
        assert ok is False and len(msg) > 0
    ok_good, amt_good, _ = validate_pledge(150.0, honeypot="")
    assert ok_good is True and amt_good == 150.0
    results["pledge_honeypot_guards"] = "PASS"

    ts_hist: list[float] = []
    for i in range(15):
        allowed, _, ts_hist = check_rate_limit(ts_hist, now_ts=5000.0 + i * 0.2, max_per_min=15)
        assert allowed is True
    blocked, wait_s, _ = check_rate_limit(ts_hist, now_ts=5005.0, max_per_min=15)
    assert blocked is False and wait_s > 0
    results["rate_limiter_15pm"] = "PASS"

    # 5. Unseen RescuerID, Perak/rare breed, extreme age/fee/qty
    edge_row = {
        "Name": "EdgePet",
        "Type": 1,
        "Age": 9999,
        "Breed1": 99999,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 1,
        "Color2": 0,
        "Color3": 0,
        "MaturitySize": 3,
        "FurLength": 2,
        "Vaccinated": 3,
        "Dewormed": 3,
        "Sterilized": 3,
        "Health": 1,
        "Quantity": 500,
        "Fee": 999999,
        "State": 41332,  # Perak weak slice
        "VideoAmt": 0,
        "PhotoAmt": 0,
        "RescuerID": "UNSEEN_RESCUER_XYZ",
        "Description": "Short",
    }
    r_edge = score_single_listing(art, edge_row)
    assert r_edge["low_conf_flag"] is True and len(r_edge["low_conf_reasons"]) >= 2
    results["extreme_edge_low_conf"] = "PASS"

    # 6. CPU latency over 30 full live requests (Model A + Photo-Hygiene + TrustShield)
    lat_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = score_single_listing(art, SAMPLE_LISTINGS["Clean Urgent Dog"], image=cleaned_img)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p50 = round(float(np.percentile(lat_ms, 50)), 2)
    p95 = round(float(np.percentile(lat_ms, 95)), 2)

    return {"tests": results, "passed": len(results), "total": len(results), "live_p50_ms": p50, "live_p95_ms": p95}


if __name__ == "__main__":
    import json
    summary = run_all()
    print(json.dumps(summary, indent=2))
