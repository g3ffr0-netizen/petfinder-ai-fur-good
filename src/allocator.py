"""Module D: Milestone Match Budget Allocator + Observational (Associational) Context.

Supports:
- Greedy marginal-utility ranking (backward-compatible default)
- Exact 0/1 Multiple-Choice Knapsack DP (integer cents) maximizing exact total score
- Optional calibrated Bundle Completion Bonus (+10% / configurable) on multi-milestone PASS pets
- Optional surfacing of verified secondary care gaps (e.g. Dewormed==2) from existing PASS rows
- Optional Auto-Allocate Leftover routing idle dollars into $2 digital Rescue Card boosts
  weighted conservatively at 0.40 * baseline_p4 ($2 / $5 proportional share of a photo_retake pack).

TrustShield HOLD_REVIEW listings are strictly excluded from all scoring, expansion, and funding.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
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
    "rescue_card_boost": "$2 Rescue Card Boost",
}

RESCUE_CARD_COST_USD = 2.0
RESCUE_CARD_WEIGHT = 0.40  # $2 / $5 proportional cost share of a photo_retake pack

# Conservative within-rescuer empirical anchor tags matching scripts/train_and_eval.py
_WITHIN_RESCUER_TAGS = {
    "photo_retake": 0.024,
    "deworming": -0.0767,
    "vaccination": -0.0944,
    "sterilization": -0.1806,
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


def _expand_secondary_verified_flags(eligible: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Surface unmet care flags already present in verified PASS listing rows.

    Follows scripts/train_and_eval.py eligibility rules strictly:
    - photo_retake: PhotoAmt <= 1
    - deworming:    Dewormed == 2
    - vaccination:  Vaccinated == 2
    Never touches HOLD_REVIEW listings and never duplicates an existing (pet_id, milestone).
    """
    existing_pairs = {(str(c.get("pet_id")), str(c.get("milestone"))) for c in eligible}
    expanded = list(eligible)
    for c in eligible:
        if c.get("risk_verdict", "PASS") == "HOLD_REVIEW":
            continue
        row = c.get("row") or {}
        if not isinstance(row, dict):
            continue
        pid = str(c.get("pet_id"))
        checks: list[tuple[str, bool]] = [
            ("photo_retake", int(row.get("PhotoAmt", 99) or 0) <= 1),
            ("deworming", int(row.get("Dewormed", 1) or 1) == 2),
            ("vaccination", int(row.get("Vaccinated", 1) or 1) == 2),
        ]
        for ms_name, is_unmet in checks:
            if not is_unmet or (pid, ms_name) in existing_pairs:
                continue
            sec = dict(c)
            sec["milestone"] = ms_name
            sec["cost_usd"] = MILESTONE_COSTS_USD[ms_name]
            sec["within_rescuer_obs_shift"] = _WITHIN_RESCUER_TAGS[ms_name]
            sec["associational_delta_p4"] = _WITHIN_RESCUER_TAGS[ms_name] if ms_name == "photo_retake" else 0.0
            sec["is_secondary_flag"] = True
            expanded.append(sec)
            existing_pairs.add((pid, ms_name))
    return expanded


def _solve_knapsack_exact(
    enriched: list[dict[str, Any]],
    budget_usd: float,
    bundle_bonus_pct: float,
) -> list[dict[str, Any]]:
    """Exact 0/1 Multiple-Choice Knapsack DP grouped by pet_id (handles bundle synergy exactly).

    Costs are converted to integer cents so $2, $5, $12, $25, and $60 items optimize cleanly.
    """
    if not enriched or budget_usd <= 0.0:
        return []

    budget_cents = int(round(budget_usd * 100))
    # Use GCD step over item costs and budget so DP table stays tiny & blazing fast
    costs_all = [int(round(float(x["cost_usd"]) * 100)) for x in enriched]
    step = budget_cents
    from math import gcd

    for c in costs_all:
        if c > 0:
            step = gcd(step, c)
    step = max(1, step)
    cap = budget_cents // step

    # Group care milestones by pet_id so multi-milestone bundle bonus is exact inside DP
    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in enriched:
        groups_map[str(item.get("pet_id"))].append(item)
    groups = list(groups_map.values())

    # Precompute valid non-empty subsets for each pet group
    group_options: list[list[tuple[int, float, tuple[int, ...]]]] = []
    for grp in groups:
        opts: list[tuple[int, float, tuple[int, ...]]] = []
        n_g = len(grp)
        for r in range(1, n_g + 1):
            for combo in combinations(range(n_g), r):
                cost_u = sum(int(round(float(grp[j]["cost_usd"]) * 100)) // step for j in combo)
                if cost_u > cap:
                    continue
                base_sum = sum(float(grp[j]["base_score"]) for j in combo)
                bonus = (base_sum * bundle_bonus_pct) if (bundle_bonus_pct > 0.0 and len(combo) >= 2) else 0.0
                total_val = base_sum + bonus
                opts.append((cost_u, total_val, combo))
        group_options.append(opts)

    n_groups = len(groups)
    # dp[w] = best achievable value using budget <= w * step
    dp = [0.0] * (cap + 1)
    # choice[g][w] = None (skip group) or tuple of indices within groups[g]
    choice: list[list[tuple[int, ...] | None]] = [[None] * (cap + 1) for _ in range(n_groups)]

    for g_idx, opts in enumerate(group_options):
        prev = dp
        curr = list(prev)
        row_choice = choice[g_idx]
        for w in range(cap + 1):
            best_val = prev[w]
            best_combo: tuple[int, ...] | None = None
            for cost_u, val, combo in opts:
                if cost_u <= w:
                    cand = prev[w - cost_u] + val
                    if cand > best_val + 1e-12:
                        best_val = cand
                        best_combo = combo
            curr[w] = best_val
            row_choice[w] = best_combo
        dp = curr

    # Pick maximum value; on exact tie, prefer lower spend
    best_val_global = max(dp)
    best_w = next(w for w in range(cap + 1) if dp[w] >= best_val_global - 1e-12)

    selected: list[dict[str, Any]] = []
    w = best_w
    for g_idx in range(n_groups - 1, -1, -1):
        picked = choice[g_idx][w]
        if picked is not None:
            for j in picked:
                item = groups[g_idx][j]
                selected.append(item)
                w -= int(round(float(item["cost_usd"]) * 100)) // step

    # Display in readable priority-per-dollar order
    selected.sort(
        key=lambda x: (x["base_score"] / float(x["cost_usd"]), x["base_score"]),
        reverse=True,
    )
    return selected


def allocate_milestone_budget(
    budget_usd: float,
    candidates: list[dict[str, Any]],
    prioritize_senior_longstay: bool = False,
    species_filter: str = "All",
    optimizer: str = "greedy",
    bundle_bonus_pct: float = 0.0,
    include_secondary_verified_flags: bool = False,
    auto_allocate_leftover: bool = False,
) -> dict[str, Any]:
    """
    Deterministic budget allocator supporting Greedy marginal-utility ranking and
    Exact 0/1 Multiple-Choice Knapsack DP, optional Bundle Completion Bonus, optional
    secondary verified care flags, and optional leftover $2 Rescue Card boosts.

    Excludes TrustShield HOLD_REVIEW listings (sent to human review, never silent ban).
    """
    budget = max(0.0, float(budget_usd))
    bonus_pct = max(0.0, min(0.50, float(bundle_bonus_pct)))
    opt_mode = str(optimizer or "greedy").strip().lower()
    if opt_mode not in {"greedy", "knapsack"}:
        raise ValueError(f"Unknown optimizer '{optimizer}'. Expected 'greedy' or 'knapsack'.")

    filtered = [
        c
        for c in candidates
        if species_filter == "All" or str(c.get("species", "")).lower() == species_filter.lower()
    ]

    skipped_hold = [c for c in filtered if c.get("risk_verdict") == "HOLD_REVIEW"]
    eligible_base = [
        c
        for c in filtered
        if c.get("risk_verdict", "PASS") != "HOLD_REVIEW"
        and float(c.get("cost_usd", 0.0) or 0.0) > 0.0
    ]

    eligible = _expand_secondary_verified_flags(eligible_base) if include_secondary_verified_flags else eligible_base

    enriched: list[dict[str, Any]] = []
    for c in eligible:
        item = dict(c)
        base_sc = compute_priority_score(item, prioritize_senior_longstay=prioritize_senior_longstay)
        item["base_score"] = base_sc
        item["synergy_bonus"] = 0.0
        item["priority_score"] = base_sc
        item["is_leftover_card"] = False
        enriched.append(item)

    if opt_mode == "knapsack":
        selected = _solve_knapsack_exact(enriched, budget_usd=budget, bundle_bonus_pct=bonus_pct)
    else:
        if prioritize_senior_longstay:
            ranked = sorted(
                enriched,
                key=lambda x: (x["base_score"], x["base_score"] / float(x["cost_usd"])),
                reverse=True,
            )
        else:
            ranked = sorted(
                enriched,
                key=lambda x: (x["base_score"] / float(x["cost_usd"]), x["base_score"]),
                reverse=True,
            )
        spent_g = 0.0
        selected = []
        for item in ranked:
            cost = float(item["cost_usd"])
            if spent_g + cost <= budget + 1e-9:
                spent_g += cost
                selected.append(item)

    # Apply calibrated Bundle Completion Bonus cleanly per multi-milestone PASS pet
    pet_counts: dict[str, int] = defaultdict(int)
    for item in selected:
        pet_counts[str(item.get("pet_id"))] += 1

    synergy_bonus_total = 0.0
    base_score_total = 0.0
    for item in selected:
        base_sc = float(item["base_score"])
        base_score_total += base_sc
        if bonus_pct > 0.0 and pet_counts[str(item.get("pet_id"))] >= 2:
            b_val = round(base_sc * bonus_pct, 4)
            item["synergy_bonus"] = b_val
            item["priority_score"] = round(base_sc + b_val, 4)
            synergy_bonus_total += b_val
        else:
            item["synergy_bonus"] = 0.0
            item["priority_score"] = round(base_sc, 4)

    care_milestones_funded = len(selected)
    spent = round(sum(float(x["cost_usd"]) for x in selected), 2)
    remaining = round(max(0.0, budget - spent), 2)

    # Optional Auto-Allocate Leftover -> $2 Rescue Card boosts for top unfunded verified PASS pets
    leftover_cards: list[dict[str, Any]] = []
    leftover_boost_score = 0.0
    if auto_allocate_leftover and remaining >= RESCUE_CARD_COST_USD - 1e-9:
        funded_pet_ids = {str(x.get("pet_id")) for x in selected}
        seen_unfunded: set[str] = set()
        unfunded_pass: list[dict[str, Any]] = []
        for c in sorted(
            eligible_base,
            key=lambda x: (float(x.get("baseline_p4", 0.0) or 0.0), float(x.get("age_months", 0) or 0)),
            reverse=True,
        ):
            pid = str(c.get("pet_id"))
            if pid in funded_pet_ids or pid in seen_unfunded:
                continue
            seen_unfunded.add(pid)
            unfunded_pass.append(c)

        max_cards = int((remaining + 1e-9) // RESCUE_CARD_COST_USD)
        for cand in unfunded_pass[:max_cards]:
            p4 = float(cand.get("baseline_p4", 0.0) or 0.0)
            card_score = round(max(0.01, p4) * RESCUE_CARD_WEIGHT, 4)
            card_item = {
                "pet_id": cand.get("pet_id"),
                "name": cand.get("name"),
                "species": cand.get("species"),
                "age_months": cand.get("age_months"),
                "fee_myr": cand.get("fee_myr", 0.0),
                "milestone": "rescue_card_boost",
                "cost_usd": RESCUE_CARD_COST_USD,
                "baseline_p4": p4,
                "base_score": card_score,
                "synergy_bonus": 0.0,
                "priority_score": card_score,
                "within_rescuer_obs_shift": 0.0,
                "associational_delta_p4": 0.0,
                "risk_verdict": cand.get("risk_verdict", "PASS"),
                "is_secondary_flag": False,
                "is_leftover_card": True,
            }
            leftover_cards.append(card_item)
            leftover_boost_score += card_score
            spent = round(spent + RESCUE_CARD_COST_USD, 2)
            remaining = round(max(0.0, budget - spent), 2)

    all_selected = selected + leftover_cards
    total_priority = round(base_score_total + synergy_bonus_total + leftover_boost_score, 4)

    return {
        "budget_usd": round(budget, 2),
        "allocated_usd": round(spent, 2),
        "remaining_usd": round(remaining, 2),
        "utilization_pct": round((spent / budget) * 100.0, 1) if budget > 0.0 else 0.0,
        "milestones_funded": care_milestones_funded,
        "leftover_cards_funded": len(leftover_cards),
        "total_items_funded": len(all_selected),
        "optimizer": opt_mode,
        "bundle_bonus_pct": bonus_pct,
        "include_secondary_verified_flags": include_secondary_verified_flags,
        "auto_allocate_leftover": auto_allocate_leftover,
        "base_priority_score": round(base_score_total, 4),
        "synergy_bonus_total": round(synergy_bonus_total, 4),
        "leftover_boost_score": round(leftover_boost_score, 4),
        "total_priority_score": total_priority,
        "total_associational_p4_shift": round(
            sum(float(x.get("associational_delta_p4", 0.0) or 0.0) for x in all_selected), 4
        ),
        "blocked_by_trustshield": len(skipped_hold),
        "blocked_items": skipped_hold,
        "is_associational_not_causal": True,
        "confounding_note": (
            "Allocation ranks verified PASS listings by Care-Milestone Priority Score "
            "(calibrated P(AdoptionSpeed==4) long-stay risk). Optional Bundle Completion Bonus "
            "rewards paired care milestones on the same PASS pet; optional $2 Rescue Card boosts "
            "use a conservative 0.40x p4 share ($2/$5 of a Photo Pack). Observational shifts shown "
            "separately are associational in PetFinder.my data (confounded by RescuerID/shelter quality), "
            "NOT causal guarantees."
        ),
        "selected": all_selected,
        "leftover_cards": leftover_cards,
    }
