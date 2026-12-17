"""Module D: Milestone Match Budget Allocator + Observational (Associational) Context."""
from __future__ import annotations

from typing import Any

MILESTONE_COSTS_USD = {
    "photo_retake": 5.0,
    "deworming": 12.0,
    "vaccination": 25.0,
    "sterilization": 60.0,
}

MILESTONE_LABELS = {
    "photo_retake": "Photo & Listing Pack",
    "deworming": "Deworming Care",
    "vaccination": "Vaccination Pack",
    "sterilization": "Sterilization / Spay-Neuter",
}


def compute_priority_score(item: dict[str, Any], prioritize_senior_longstay: bool = False) -> float:
    """
    Transparent Care-Milestone Priority Score:
    calibrated P(AdoptionSpeed == 4) long-stay risk * verified milestone eligibility (1.0),
    with an optional 1.25x boost for senior (>=36m) or high-risk (>=0.45) pets.
    """
    p4 = float(item.get("baseline_p4", 0.0) or 0.0)
    age_m = float(item.get("age_months", 0) or 0)
    boost = 1.25 if (prioritize_senior_longstay and (age_m >= 36 or p4 >= 0.45)) else 1.0
    return round(max(0.01, p4) * boost, 4)


def allocate_milestone_budget(
    budget_usd: float,
    candidates: list[dict[str, Any]],
    prioritize_senior_longstay: bool = False,
    species_filter: str = "All",
) -> dict[str, Any]:
    """
    Deterministic greedy marginal-utility allocator using Care-Milestone Priority Score.
    Excludes TrustShield HOLD_REVIEW listings (sent to human review, never silent ban).
    """
    budget = max(0.0, float(budget_usd))
    filtered = [
        c
        for c in candidates
        if species_filter == "All" or str(c.get("species", "")).lower() == species_filter.lower()
    ]

    skipped_hold = [c for c in filtered if c.get("risk_verdict") == "HOLD_REVIEW"]
    eligible = [
        c
        for c in filtered
        if c.get("risk_verdict", "PASS") != "HOLD_REVIEW"
        and float(c.get("cost_usd", 0.0) or 0.0) > 0.0
    ]

    enriched: list[dict[str, Any]] = []
    for c in eligible:
        item = dict(c)
        item["priority_score"] = compute_priority_score(item, prioritize_senior_longstay=prioritize_senior_longstay)
        enriched.append(item)

    if prioritize_senior_longstay:
        ranked = sorted(
            enriched,
            key=lambda x: (x["priority_score"], x["priority_score"] / float(x["cost_usd"])),
            reverse=True,
        )
    else:
        ranked = sorted(
            enriched,
            key=lambda x: (x["priority_score"] / float(x["cost_usd"]), x["priority_score"]),
            reverse=True,
        )

    spent = 0.0
    selected: list[dict[str, Any]] = []
    for item in ranked:
        cost = float(item["cost_usd"])
        if spent + cost <= budget + 1e-9:
            spent += cost
            selected.append(item)

    return {
        "budget_usd": round(budget, 2),
        "allocated_usd": round(spent, 2),
        "remaining_usd": round(budget - spent, 2),
        "milestones_funded": len(selected),
        "total_priority_score": round(sum(float(x["priority_score"]) for x in selected), 4),
        "total_associational_p4_shift": round(
            sum(float(x.get("associational_delta_p4", 0.0) or 0.0) for x in selected), 4
        ),
        "blocked_by_trustshield": len(skipped_hold),
        "blocked_items": skipped_hold,
        "is_associational_not_causal": True,
        "confounding_note": (
            "Allocation ranks verified eligible pets by Care-Milestone Priority Score "
            "(calibrated P(AdoptionSpeed==4) long-stay risk). Observational shifts shown separately "
            "are associational in PetFinder.my data (confounded by RescuerID/shelter quality), NOT causal guarantees."
        ),
        "selected": selected,
    }
