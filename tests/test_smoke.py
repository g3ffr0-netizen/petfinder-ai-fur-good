"""Automated smoke tests for Module D allocator, live inference, security guards, and Rescue Card studio."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from src.allocator import allocate_milestone_budget
from src.app_helpers import (
    SAMPLE_LISTINGS,
    build_rescue_card_makeover,
    check_rate_limit,
    generate_synthetic_pet_card_photo,
    load_artifacts,
    sanitize_image_upload,
    score_single_listing,
    validate_pledge,
)

ROOT = Path(__file__).resolve().parents[1]


def test_allocator_budget_sweep() -> None:
    art = load_artifacts(ROOT)
    batch = art["shelter_batch"]
    assert len(batch) == 20
    res_50 = allocate_milestone_budget(50.0, batch)
    res_150 = allocate_milestone_budget(150.0, batch)
    res_350 = allocate_milestone_budget(350.0, batch)
    res_500 = allocate_milestone_budget(500.0, batch)

    assert res_50["blocked_by_trustshield"] == 3
    assert res_50["milestones_funded"] < res_150["milestones_funded"] < res_350["milestones_funded"] < res_500["milestones_funded"]
    funded_types = {x["milestone"] for x in res_500["selected"]}
    assert funded_types == {"photo_retake", "deworming", "vaccination", "sterilization"}


def test_live_inference_and_samples() -> None:
    art = load_artifacts(ROOT)
    clean_res = score_single_listing(art, SAMPLE_LISTINGS["Clean Urgent Dog"])
    assert clean_res["trustshield"]["verdict"] == "PASS"
    assert 0.0 <= clean_res["p4"] <= 1.0

    bp_res = score_single_listing(art, SAMPLE_LISTINGS["Same-Rescuer Littermate Boilerplate"])
    assert bp_res["trustshield"]["verdict"] != "HOLD_REVIEW"
    assert bp_res["trustshield"]["same_rescuer_boilerplate"] is True

    scam_res = score_single_listing(art, SAMPLE_LISTINGS["Cross-Rescuer Leetspeak & Contradiction Clone"])
    assert scam_res["trustshield"]["verdict"] == "HOLD_REVIEW"
    assert len(scam_res["trustshield"]["contradictions"]) >= 1


def test_security_guards_and_card_studio() -> None:
    ok, _, _ = validate_pledge(100.0, honeypot="")
    assert ok is True
    ok_bot, _, _ = validate_pledge(100.0, honeypot="spam-bot")
    assert ok_bot is False
    ok_neg, _, _ = validate_pledge(-5.0)
    assert ok_neg is False

    ts_list: list[float] = []
    for i in range(15):
        allowed, _, ts_list = check_rate_limit(ts_list, now_ts=1000.0 + i * 0.1, max_per_min=15)
        assert allowed is True
    blocked, wait_s, _ = check_rate_limit(ts_list, now_ts=1002.0, max_per_min=15)
    assert blocked is False and wait_s >= 1

    synth = generate_synthetic_pet_card_photo("Toby", "Dog", 48)
    buf = io.BytesIO()
    synth.save(buf, format="PNG")
    cleaned, err = sanitize_image_upload(buf.getvalue(), "toby.png")
    assert err is None and cleaned is not None

    _, bad_err = sanitize_image_upload(b"not-an-image", "bad.png")
    assert bad_err is not None

    before, after, png_bytes = build_rescue_card_makeover(
        cleaned, "Toby", "Dog", 48, "Selangor", 0.55, "Vaccination Pack"
    )
    assert before.size == (400, 340)
    assert after.size == (900, 520)
    assert len(png_bytes) > 1000
