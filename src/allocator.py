"""Module D: Milestone Match Budget Allocator + Observational (Associational) Uplift."""
from __future__ import annotations

from typing import Any

MILESTONE_COSTS_USD = {
    "vaccination": 18.0,
    "deworming": 8.0,
    "sterilization": 35.0,
    "photo_retake": 2.0,
}


def allocate_milestone_budget(
    budget_usd: float,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Deterministic greedy marginal-utility + 0-1 knapsack-style allocator.
    Each candidate item has: pet_id, milestone, cost_usd, associational_delta_p4, risk_verdict.
    Blocked/HOLD_REVIEW pets are excluded from sponsor fund allocation.
    """
    eligible = [
        c
        for c in candidates
        if c.get("risk_verdict", "PASS") != "HOLD_REVIEW"
        and c.get("cost_usd", 0.0) > 0
        and c.get("associational_delta_p4", 0.0) > 0
    ]
    # Rank by observational friction reduction per dollar
    ranked = sorted(
        eligible,
        key=lambda x: (x["associational_delta_p4"] / x["cost_usd"], x["associational_delta_p4"]),
        reverse=True,
    )

    spent = 0.0
    selected: list[dict[str, Any]] = []
    skipped_hold = [c for c in candidates if c.get("risk_verdict") == "HOLD_REVIEW"]

    for item in ranked:
        cost = float(item["cost_usd"])
        if spent + cost <= budget_usd + 1e-9:
            spent += cost
            selected.append(item)

    return {
        "budget_usd": round(budget_usd, 2),
        "allocated_usd": round(spent, 2),
        "remaining_usd": round(budget_usd - spent, 2),
        "milestones_funded": len(selected),
        "total_associational_p4_shift": round(
            sum(float(x["associational_delta_p4"]) for x in selected), 4
        ),
        "blocked_by_trustshield": len(skipped_hold),
        "is_associational_not_causal": True,
        "confounding_note": (
            "Estimated friction shifts reflect observational associations in historical "
            "PetFinder.my listings (confounded by RescuerID/shelter quality), not causal guarantees."
        ),
        "selected": selected,
    }
