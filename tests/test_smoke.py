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


def test_knapsack_bundle_leftover_and_trustshield_invariants() -> None:
    art = load_artifacts(ROOT)
    batch = art["shelter_batch"]
    blocked_ids = {"SYN-018", "SYN-019", "SYN-020"}

    # 1. Greedy vs Exact 0/1 Knapsack DP at $150
    g_all = allocate_milestone_budget(150.0, batch, prioritize_senior_longstay=False, optimizer="greedy")
    k_all = allocate_milestone_budget(150.0, batch, prioritize_senior_longstay=False, optimizer="knapsack")
    assert g_all["total_priority_score"] == 6.5488
    assert k_all["total_priority_score"] == 6.5488
    assert k_all["allocated_usd"] == 143.0

    # Senior / Long-Stay P4 mode: Exact Knapsack strictly beats Greedy by +17.8%!
    g_sr = allocate_milestone_budget(150.0, batch, prioritize_senior_longstay=True, optimizer="greedy")
    k_sr = allocate_milestone_budget(150.0, batch, prioritize_senior_longstay=True, optimizer="knapsack")
    assert g_sr["total_priority_score"] == 6.7858
    assert k_sr["total_priority_score"] == 7.9944
    assert k_sr["milestones_funded"] == 11 and g_sr["milestones_funded"] == 8

    # 2. Full honest stack: Knapsack + Secondary Verified Gaps + 10% Bundle Bonus + $2 Leftover Cards
    full_all = allocate_milestone_budget(
        150.0,
        batch,
        prioritize_senior_longstay=False,
        optimizer="knapsack",
        bundle_bonus_pct=0.10,
        include_secondary_verified_flags=True,
        auto_allocate_leftover=True,
    )
    assert full_all["allocated_usd"] == 149.0
    assert full_all["remaining_usd"] == 1.0
    assert full_all["utilization_pct"] == 99.3
    assert full_all["milestones_funded"] == 11
    assert full_all["leftover_cards_funded"] == 3
    assert full_all["base_priority_score"] == 6.863
    assert full_all["synergy_bonus_total"] == 0.1366
    assert full_all["leftover_boost_score"] == 0.7415
    assert full_all["total_priority_score"] == 7.7411
    assert full_all["blocked_by_trustshield"] == 3
    assert blocked_ids.isdisjoint({x["pet_id"] for x in full_all["selected"]})

    full_sr = allocate_milestone_budget(
        150.0,
        batch,
        prioritize_senior_longstay=True,
        optimizer="knapsack",
        bundle_bonus_pct=0.10,
        include_secondary_verified_flags=True,
        auto_allocate_leftover=True,
    )
    assert full_sr["total_priority_score"] == 9.3917
    assert full_sr["blocked_by_trustshield"] == 3
    assert blocked_ids.isdisjoint({x["pet_id"] for x in full_sr["selected"]})

    # Verify SYN-011 Rocky's verified Dewormed==2 secondary gap was picked up honestly
    rocky_items = [x for x in full_all["selected"] if x["pet_id"] == "SYN-011"]
    assert {x["milestone"] for x in rocky_items} == {"vaccination", "deworming"}
    assert all(x["synergy_bonus"] > 0 for x in rocky_items)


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
