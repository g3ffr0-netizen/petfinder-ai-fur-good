"""FurMatch Shield — Zero-Cost AI Fundraising, Anti-Abuse Gate & Rescue Card Studio (SANDBOX)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.allocator import (
    MILESTONE_COSTS_USD,
    MILESTONE_LABELS,
    allocate_milestone_budget,
)
from src.app_helpers import (
    MAX_DESC_CHARS,
    MAX_NAME_CHARS,
    SAMPLE_LISTINGS,
    build_rescue_card_makeover,
    check_rate_limit,
    generate_synthetic_pet_card_photo,
    load_artifacts,
    sanitize_image_upload,
    score_single_listing,
    validate_pledge,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FurMatch Shield • Sandbox Demo",
    page_icon=":material/pets:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_artifacts(cache_version: str = "v2_no_cython") -> dict[str, Any]:
    return load_artifacts(ROOT)


def _init_session_state() -> None:
    if "rate_timestamps" not in st.session_state:
        st.session_state["rate_timestamps"] = []
    if "last_inference_ms" not in st.session_state:
        st.session_state["last_inference_ms"] = None
    if "last_intake_result" not in st.session_state:
        st.session_state["last_intake_result"] = None
    if "last_intake_row" not in st.session_state:
        st.session_state["last_intake_row"] = dict(SAMPLE_LISTINGS["Clean Urgent Dog"])
    if "last_intake_image" not in st.session_state:
        st.session_state["last_intake_image"] = None
    if "sandbox_receipt" not in st.session_state:
        st.session_state["sandbox_receipt"] = None
    if "community_token" not in st.session_state:
        st.session_state["community_token"] = None


_init_session_state()
artifacts = get_artifacts()
lookups = artifacts["lookups"]
metadata = artifacts["metadata"]
shelter_batch = artifacts["shelter_batch"]

state_id_to_name = {int(r["StateID"]): str(r["StateName"]) for r in lookups["states"]}
state_name_to_id = {str(r["StateName"]): int(r["StateID"]) for r in lookups["states"]}
breed_id_to_name = {int(r["BreedID"]): f"{r['BreedName']} ({r['BreedID']})" for r in lookups["breeds"]}
color_id_to_name = {int(r["ColorID"]): str(r["ColorName"]) for r in lookups["colors"]}

# Header & Persistent Sandbox Banner
st.title(":material/shield: FurMatch Shield")
st.caption("Zero-Cost AI Fundraising, Anti-Abuse Gate & Rescue Card Studio — SANDBOX DEMO")
st.info(
    "SANDBOX DEMO: Simulated payments only (no real money charged). "
    "Zero live PetFinder.my scraping. All public demo profiles are Rule-compliant synthetic listings.",
    icon=":material/info:",
    title="Sandbox & Compliance Notice",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/volunteer_activism: Milestone Match",
        ":material/verified_user: Rescuer Intake & TrustShield",
        ":material/photo_camera: $2 Rescue Card Studio",
        ":material/analytics: Cost, Margin & Validation",
    ]
)

# ==============================================================================
# TAB 1: Milestone Match (Sponsor Pool & Donor Sandbox)
# ==============================================================================
with tab1:
    st.subheader("Sponsor Pool Allocator & Sandbox Checkout")
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 2, 1])
    with c_ctrl1:
        budget_usd = st.slider(
            "Sponsor Budget Pool (USD)",
            min_value=25,
            max_value=500,
            value=150,
            step=25,
            key="sponsor_budget_slider",
        )
    with c_ctrl2:
        priority_mode = st.segmented_control(
            "Allocation Priority",
            options=["All Safe Milestones", "Prioritize Senior / Long-Stay (P4)"],
            default="All Safe Milestones",
            key="alloc_priority_mode",
        )
    with c_ctrl3:
        species_filter = st.segmented_control(
            "Species",
            options=["All", "Dog", "Cat"],
            default="All",
            key="alloc_species_filter",
        )

    c_opt1, c_opt2, c_opt3, c_opt4 = st.columns([1.4, 1, 1, 1], vertical_alignment="bottom")
    with c_opt1:
        optimizer_label = st.segmented_control(
            "Optimizer Algorithm",
            options=["Exact Knapsack (0/1 DP)", "Greedy Ratio"],
            default="Exact Knapsack (0/1 DP)",
            key="alloc_optimizer_mode",
        )
    with c_opt2:
        bundle_on = st.toggle(
            "Bundle Bonus (+10%)",
            value=True,
            key="alloc_bundle_bonus",
            help="Rewards funding 2+ paired care milestones on the same verified PASS pet.",
        )
    with c_opt3:
        secondary_on = st.toggle(
            "Verified Secondary Gaps",
            value=True,
            key="alloc_secondary_gaps",
            help="Surfaces unmet Dewormed==2 / PhotoAmt<=1 / Vaccinated==2 flags already present in PASS rows (never touches HOLD_REVIEW).",
        )
    with c_opt4:
        leftover_on = st.toggle(
            "Auto-Allocate Leftover ($2 Cards)",
            value=True,
            key="alloc_leftover_cards",
            help="Routes idle leftover dollars to $2 digital Rescue Card boosts for top unfunded PASS pets (0.40x p4 share).",
        )

    opt_key = "knapsack" if (optimizer_label or "Exact Knapsack (0/1 DP)").startswith("Exact") else "greedy"
    bonus_pct = 0.10 if bundle_on else 0.0

    alloc = allocate_milestone_budget(
        budget_usd=float(budget_usd),
        candidates=shelter_batch,
        prioritize_senior_longstay=(priority_mode == "Prioritize Senior / Long-Stay (P4)"),
        species_filter=species_filter or "All",
        optimizer=opt_key,
        bundle_bonus_pct=bonus_pct,
        include_secondary_verified_flags=secondary_on,
        auto_allocate_leftover=leftover_on,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Budget Utilized",
        f"${alloc['allocated_usd']:.2f}",
        f"${alloc['remaining_usd']:.2f} left · {alloc['utilization_pct']:.1f}%",
        delta_color="off",
    )
    funded_label = (
        f"{alloc['milestones_funded']} + {alloc['leftover_cards_funded']} cards"
        if alloc["leftover_cards_funded"] > 0
        else str(alloc["milestones_funded"])
    )
    m2.metric("Milestones Funded", funded_label)
    m3.metric(
        "Total Priority Score",
        f"{alloc['total_priority_score']:.2f}",
        f"Base {alloc['base_priority_score']:.2f} · Syn +{alloc['synergy_bonus_total']:.2f} · Cards +{alloc['leftover_boost_score']:.2f}",
        delta_color="off",
    )
    m4.metric("TrustShield Blocked", str(alloc["blocked_by_trustshield"]))

    algo_label = "Exact 0/1 Multiple-Choice Knapsack DP" if opt_key == "knapsack" else "Greedy Marginal Ratio"
    mode_label = (
        f"{algo_label} · Senior / Long-Stay P4 boost"
        if priority_mode == "Prioritize Senior / Long-Stay (P4)"
        else f"{algo_label} · All Safe Milestones"
    )
    st.caption(f"Ranking mode: **{mode_label}** — {alloc['confounding_note']}")

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("**Funded Shelter Care Queue (Verified `PASS` Listings)**")
        if alloc["selected"]:
            df_sel = pd.DataFrame(
                [
                    {
                        "Pet": f"{x['name']} ({x['pet_id']})",
                        "Species": x["species"],
                        "Age (m)": x["age_months"],
                        "Milestone": MILESTONE_LABELS.get(x["milestone"], x["milestone"]),
                        "Source": (
                            "$2 Leftover Card"
                            if x.get("is_leftover_card")
                            else ("Verified Gap" if x.get("is_secondary_flag") else "Primary")
                        ),
                        "Cost ($)": x["cost_usd"],
                        "Long-Stay P4": x["baseline_p4"],
                        "Base Score": x["base_score"],
                        "Synergy Bonus": x["synergy_bonus"],
                        "Total Score": x["priority_score"],
                        "Obs. Within-Rescuer Tag*": x.get("within_rescuer_obs_shift", 0.0),
                    }
                    for x in alloc["selected"]
                ]
            )
            st.dataframe(df_sel, hide_index=True, width="stretch")
            st.caption(
                "*Obs. Within-Rescuer Tag shows historical PetFinder.my associational shift controlling for RescuerID "
                "(NOT causal; negative values for vaccination/sterilization reflect older-pet selection). "
                "Bundle bonus (+10%) & $2 Rescue Card share (0.40x p4) are displayed separately from Base Score."
            )
        else:
            st.warning("Increase budget or broaden filters to fund eligible milestones.")

    with col_right:
        st.markdown("**Funding Breakdown by Milestone**")
        short_labels = {
            "photo_retake": "Photo ($5)",
            "deworming": "Deworm ($12)",
            "vaccination": "Vaccine ($25)",
            "sterilization": "Sterilize ($60)",
            "rescue_card_boost": "Card ($2)",
        }
        counts_by_ms = {k: 0.0 for k in [*MILESTONE_COSTS_USD.keys(), "rescue_card_boost"]}
        for x in alloc["selected"]:
            counts_by_ms[x["milestone"]] = counts_by_ms.get(x["milestone"], 0.0) + float(x["cost_usd"])
        chart_rows = [{"Milestone": short_labels[k], "Allocated ($)": round(v, 2)} for k, v in counts_by_ms.items()]
        st.vega_lite_chart(
            chart_rows,
            {
                "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4, "color": "#0F766E"},
                "encoding": {
                    "x": {"field": "Milestone", "type": "nominal", "sort": list(short_labels.values()), "axis": {"labelAngle": 0, "title": None}},
                    "y": {"field": "Allocated ($)", "type": "quantitative", "scale": {"domainMin": 0}, "axis": {"title": "Allocated (USD)"}},
                    "tooltip": [{"field": "Milestone"}, {"field": "Allocated ($)"}],
                },
                "height": 230,
            },
            width="stretch",
        )

        with st.container(border=True):
            st.markdown("**Blocked by TrustShield (Sent to Human Review — Never Silent Ban)**")
            for b in alloc["blocked_items"]:
                reasons = "; ".join(b.get("risk_reasons") or ["Flagged by TrustShield"])
                st.write(f"- `{b['pet_id']}` ({b['name']}): **{b['risk_verdict']}** — {reasons}")

    st.divider()
    col_pay, col_why = st.columns([3, 2])
    with col_pay:
        with st.form("sandbox_checkout_form"):
            st.markdown("**Sandbox Sponsor Match / Donor Checkout (NO MONEY CHARGED)**")
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                pledge_raw = st.number_input("Simulated Pledge Amount (USD)", min_value=0.0, max_value=10000.0, value=float(budget_usd), step=10.0)
            with p_c2:
                sponsor_org = st.text_input("Sponsor / Donor Label (Optional)", value="Klang Valley Pet Care CSR", max_chars=50)
            honeypot_pay = st.text_input("Leave blank if human", value="", key="hp_pay", label_visibility="collapsed")
            submit_pay = st.form_submit_button("Generate Simulated Receipt", type="primary", width="stretch")

        if submit_pay:
            allowed, wait_s, updated_ts = check_rate_limit(st.session_state["rate_timestamps"])
            st.session_state["rate_timestamps"] = updated_ts
            if not allowed:
                st.warning(f"Rate limit reached. Please wait {wait_s}s before generating another receipt.")
            else:
                ok_p, clean_amt, msg_p = validate_pledge(pledge_raw, honeypot=honeypot_pay)
                if not ok_p:
                    st.error(msg_p)
                else:
                    sim_alloc = allocate_milestone_budget(
                        clean_amt,
                        shelter_batch,
                        prioritize_senior_longstay=(priority_mode == "Prioritize Senior / Long-Stay (P4)"),
                        species_filter=species_filter or "All",
                        optimizer=opt_key,
                        bundle_bonus_pct=bonus_pct,
                        include_secondary_verified_flags=secondary_on,
                        auto_allocate_leftover=leftover_on,
                    )
                    receipt_id = hashlib.sha256(f"{clean_amt}:{sponsor_org}:{time.time()}".encode()).hexdigest()[:10].upper()
                    st.session_state["sandbox_receipt"] = {
                        "receipt_id": f"SBX-{receipt_id}",
                        "sponsor": sponsor_org.strip() or "Anonymous Supporter",
                        "pledge_usd": clean_amt,
                        "allocated_usd": sim_alloc["allocated_usd"],
                        "milestones_funded": sim_alloc["milestones_funded"],
                        "leftover_cards_funded": sim_alloc["leftover_cards_funded"],
                        "total_priority_score": sim_alloc["total_priority_score"],
                        "items": [f"{x['pet_id']} ({x['milestone']} ${x['cost_usd']:.0f})" for x in sim_alloc["selected"][:6]],
                    }

        if st.session_state["sandbox_receipt"]:
            rec = st.session_state["sandbox_receipt"]
            card_note = f" + {rec['leftover_cards_funded']} Rescue Cards" if rec.get("leftover_cards_funded", 0) > 0 else ""
            score_note = f" | Priority Score: {rec['total_priority_score']:.2f}" if "total_priority_score" in rec else ""
            st.success(
                f"SANDBOX RECEIPT `{rec['receipt_id']}` — NO MONEY CHARGED | "
                f"Sponsor: {rec['sponsor']} | Pledge: ${rec['pledge_usd']:.2f} | "
                f"Allocated: ${rec['allocated_usd']:.2f} across {rec['milestones_funded']} verified milestones{card_note}{score_note}.",
                title="Simulated Ledger Receipt Issued",
            )

    with col_why:
        with st.container(border=True):
            st.markdown("**Who Pays & Why (Sustainability Model)**")
            st.write(
                "- **Pet-Food Brands & Vet Clinics** fund verified milestone pools (vaccinations, deworming, sterilization) "
                "for itemized CSR impact and clinic foot-traffic.\n"
                "- **Micro-Supporters ($2 Rescue Card)** unlock shareable bilingual makeover cards with 100% digital fulfillment.\n"
                "- **TrustShield Gating** protects sponsor funds from duplicate/scam listings before disbursement."
            )

# ==============================================================================
# TAB 2: Rescuer Intake & TrustShield Gate
# ==============================================================================
with tab2:
    st.subheader("Live Rescuer Intake, Risk Scoring & TrustShield Gate")
    b1, b2, b3 = st.columns(3)
    if b1.button("Load Sample: Clean Urgent Dog", width="stretch"):
        st.session_state["last_intake_row"] = dict(SAMPLE_LISTINGS["Clean Urgent Dog"])
    if b2.button("Load Sample: Same-Rescuer Boilerplate", width="stretch"):
        st.session_state["last_intake_row"] = dict(SAMPLE_LISTINGS["Same-Rescuer Littermate Boilerplate"])
    if b3.button("Load Sample: Cross-Rescuer Clone / Scam", width="stretch"):
        st.session_state["last_intake_row"] = dict(SAMPLE_LISTINGS["Cross-Rescuer Leetspeak & Contradiction Clone"])

    cur = st.session_state["last_intake_row"]
    with st.form("rescuer_intake_form"):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        with r1c1:
            name_in = st.text_input("Pet Name", value=str(cur.get("Name", "")), max_chars=MAX_NAME_CHARS)
            species_in = st.segmented_control("Species", options=["Dog", "Cat"], default="Dog" if int(cur.get("Type", 1)) == 1 else "Cat")
        with r1c2:
            age_in = st.number_input("Age (months)", min_value=0, max_value=240, value=int(cur.get("Age", 12)))
            qty_in = st.number_input("Quantity", min_value=1, max_value=30, value=int(cur.get("Quantity", 1)))
        with r1c3:
            fee_in = st.number_input("Adoption Fee (MYR)", min_value=0, max_value=5000, value=int(cur.get("Fee", 0)))
            state_names = sorted(state_name_to_id.keys())
            cur_state_name = state_id_to_name.get(int(cur.get("State", 41326)), "Selangor")
            state_in = st.selectbox("State", options=state_names, index=state_names.index(cur_state_name) if cur_state_name in state_names else 0)
        with r1c4:
            photo_amt_in = st.number_input("Listed Photo Count", min_value=0, max_value=30, value=int(cur.get("PhotoAmt", 1)))
            rescuer_in = st.text_input("Rescuer ID (Optional)", value=str(cur.get("RescuerID", "")), max_chars=64)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            vacc_in = st.selectbox("Vaccinated", options=[1, 2, 3], index=[1, 2, 3].index(int(cur.get("Vaccinated", 2))), format_func=lambda x: {1: "Yes", 2: "No", 3: "Not Sure"}[x])
        with r2c2:
            dew_in = st.selectbox("Dewormed", options=[1, 2, 3], index=[1, 2, 3].index(int(cur.get("Dewormed", 2))), format_func=lambda x: {1: "Yes", 2: "No", 3: "Not Sure"}[x])
        with r2c3:
            ster_in = st.selectbox("Sterilized", options=[1, 2, 3], index=[1, 2, 3].index(int(cur.get("Sterilized", 2))), format_func=lambda x: {1: "Yes", 2: "No", 3: "Not Sure"}[x])
        with r2c4:
            health_in = st.selectbox("Health", options=[1, 2, 3], index=[1, 2, 3].index(int(cur.get("Health", 1))), format_func=lambda x: {1: "Healthy", 2: "Minor Injury", 3: "Serious Injury"}[x])

        desc_in = st.text_area("Listing Description (English / Bahasa Malaysia)", value=str(cur.get("Description", "")), max_chars=MAX_DESC_CHARS, height=90)
        up_file = st.file_uploader("Optional Pet Photo (Max 5 MB; JPEG/PNG/WEBP; EXIF stripped automatically)", type=["jpg", "jpeg", "png", "webp"])
        hp_intake = st.text_input("Leave blank", value="", key="hp_intake", label_visibility="collapsed")
        submit_intake = st.form_submit_button("Run Model A + Photo-Hygiene + TrustShield", type="primary", width="stretch")

    if submit_intake:
        allowed, wait_s, updated_ts = check_rate_limit(st.session_state["rate_timestamps"])
        st.session_state["rate_timestamps"] = updated_ts
        if str(hp_intake or "").strip():
            st.error("Automated submission blocked by anti-bot check.")
        elif not allowed:
            st.warning(f"Rate limit reached. Please wait {wait_s}s.")
        else:
            img_clean = None
            if up_file is not None:
                img_clean, img_err = sanitize_image_upload(up_file.getvalue(), up_file.name)
                if img_err:
                    st.error(img_err)
            row_payload = {
                "Name": name_in,
                "Type": 1 if species_in == "Dog" else 2,
                "Age": age_in,
                "Breed1": 307 if species_in == "Dog" else 266,
                "Breed2": 0,
                "Gender": 1,
                "Color1": 1,
                "Color2": 2,
                "Color3": 0,
                "MaturitySize": 2,
                "FurLength": 1,
                "Vaccinated": vacc_in,
                "Dewormed": dew_in,
                "Sterilized": ster_in,
                "Health": health_in,
                "Quantity": qty_in,
                "Fee": fee_in,
                "State": state_name_to_id.get(state_in, 41326),
                "VideoAmt": 0,
                "PhotoAmt": photo_amt_in,
                "RescuerID": rescuer_in,
                "Description": desc_in,
            }
            res = score_single_listing(artifacts, row_payload, image=img_clean)
            st.session_state["last_intake_row"] = row_payload
            st.session_state["last_intake_image"] = img_clean
            st.session_state["last_intake_result"] = res
            st.session_state["last_inference_ms"] = res["inference_ms"]

    res = st.session_state["last_intake_result"]
    if res is not None:
        o1, o2, o3 = st.columns(3)
        with o1:
            with st.container(border=True):
                st.markdown("**Model A: Adoption Friction**")
                st.metric("Long-Stay Risk P(Speed==4)", f"{res['p4']*100:.1f}%", f"Band {res['pred_speed']} / 4")
                if res["low_conf_flag"]:
                    st.warning("Low Confidence — Manual Shelter Review Recommended: " + "; ".join(res["low_conf_reasons"]))
                else:
                    st.success("High-confidence feature coverage.")
        with o2:
            with st.container(border=True):
                st.markdown("**Model B: Deterministic Photo-Hygiene**")
                if res["hygiene"] is None:
                    st.info("No photo uploaded. Upload a JPEG/PNG/WEBP for blur, exposure, centering & dHash hygiene checks.")
                else:
                    hy = res["hygiene"]
                    st.write(f"Blur Var: `{hy['blur_laplacian_var']}` | Brightness: `{hy['brightness_mean']}` | dHash: `{hy['dhash_64']}`")
                    bad = [k for k, v in hy["flags"].items() if v]
                    if bad:
                        st.warning("Photo-hygiene flags: " + ", ".join(bad))
                    else:
                        st.success("All deterministic photo-hygiene checks passed.")
                st.caption("Note: Offline Pawpularity 12-flag baseline hits 97.26% collision ceiling; live checks use deterministic CPU rules.")
        with o3:
            with st.container(border=True):
                ts_r = res["trustshield"]
                st.markdown("**Model C: TrustShield Gate**")
                if ts_r["verdict"] == "HOLD_REVIEW":
                    st.error(f"Verdict: HOLD_REVIEW (Score {ts_r['risk_score']}/100) — Sent to Human Review Queue (never silent ban)")
                elif ts_r["verdict"] == "CAUTION":
                    st.warning(f"Verdict: CAUTION (Score {ts_r['risk_score']}/100)")
                else:
                    st.success(f"Verdict: PASS (Score {ts_r['risk_score']}/100)")

                if ts_r["same_rescuer_boilerplate"]:
                    st.info(f"Same-rescuer template reuse detected (cosine {ts_r['max_same_cosine']}) — allowed (not flagged as scam).")
                if ts_r["cross_rescuer_clone"]:
                    st.write(f"- Cross-rescuer clone risk (cosine `{ts_r['max_cross_cosine']}`)")
                for c_msg in ts_r["contradictions"]:
                    st.write(f"- {c_msg}")
                if ts_r["iso_anomaly"]:
                    st.write(f"- IsolationForest anomaly (`{ts_r['iso_score']}`)")

        if st.button("Issue Verified Community Action Token (Sandbox)", key="btn_comm_token"):
            allowed, wait_s, updated_ts = check_rate_limit(st.session_state["rate_timestamps"])
            st.session_state["rate_timestamps"] = updated_ts
            if not allowed:
                st.warning(f"Rate limit reached. Wait {wait_s}s.")
            elif res["trustshield"]["verdict"] == "HOLD_REVIEW":
                st.error("Token withheld while listing is in Human Review Queue.")
            else:
                tok = hashlib.sha256(f"{st.session_state['last_intake_row'].get('Name')}:{time.time()}".encode()).hexdigest()[:12].upper()
                st.session_state["community_token"] = f"ACT-{tok}"
        if st.session_state["community_token"]:
            st.success(f"Verified Community Share/Pledge Token: `{st.session_state['community_token']}` (Sandbox)")

# ==============================================================================
# TAB 3: $2 Rescue Card Makeover
# ==============================================================================
with tab3:
    st.subheader("$2 Rescue Card Studio (100% CPU Pillow • Zero LLM Cost)")
    cur_r = st.session_state["last_intake_row"]
    cur_res = st.session_state["last_intake_result"]
    default_p4 = cur_res["p4"] if cur_res else 0.42
    default_sp = "Dog" if int(cur_r.get("Type", 1)) == 1 else "Cat"
    default_st = state_id_to_name.get(int(cur_r.get("State", 41326)), "Selangor")

    rc1, rc2 = st.columns([1, 2])
    with rc1:
        card_name = st.text_input("Card Pet Name", value=str(cur_r.get("Name") or "Toby"), max_chars=40)
        card_ms = st.selectbox("Care Milestone Tag", options=list(MILESTONE_LABELS.values()), index=2)
        card_sponsor = st.text_input("Sponsor Strip Name", value="FurMatch Community Pool", max_chars=34)
        st.info("Optional $2 supporter unlock (SANDBOX — 100% digital PNG card, no physical merch, no real charge).")

    src_img = st.session_state["last_intake_image"]
    if src_img is None:
        src_img = generate_synthetic_pet_card_photo(card_name, default_sp, int(cur_r.get("Age", 24)))

    before_img, card_img, card_png = build_rescue_card_makeover(
        img=src_img,
        name=card_name,
        species=default_sp,
        age_months=int(cur_r.get("Age", 24)),
        state_name=default_st,
        p4_risk=default_p4,
        milestone_label=card_ms,
        sponsor_name=card_sponsor,
    )
    with rc2:
        p_col1, p_col2 = st.columns([1, 2])
        with p_col1:
            st.image(before_img, caption="Before (Input / Synthetic Card)", width="stretch")
        with p_col2:
            st.image(card_img, caption="After (Enhanced EN/BM Rescue Card)", width="stretch")
        st.download_button(
            label="Download Shareable PNG Card ($2 Sandbox Unlock)",
            data=card_png,
            file_name="furmatch_rescue_card.png",
            mime="image/png",
            type="primary",
            width="stretch",
        )

# ==============================================================================
# TAB 4: Cost, Margin & Validation Ledger
# ==============================================================================
with tab4:
    st.subheader("Operating Cost, Margin & Honest Model Validation Ledger")
    fp = metadata["deployment_footprint"]
    k1, k2, k3, k4 = st.columns(4)
    live_ms = st.session_state["last_inference_ms"]
    k1.metric("Session Last Run", f"{live_ms:.1f} ms" if live_ms is not None else "Run Tab 2")
    k2.metric("Bench CPU Latency (p50 / p95)", f"{fp['latency_p50_ms']} / {fp['latency_p95_ms']} ms")
    st.caption(
        f"Latency note: `26.53 ms` p50 / `37.34 ms` p95 is live `score_single_listing` (Model A + pure-NumPy TrustShield + EXIF-stripped image hygiene); "
        f"`{fp['latency_p50_ms']} ms` p50 / `{fp['latency_p95_ms']} ms` p95 (`e519acb`) includes full Model B 12-flag + TrustShield pipeline."
    )
    k3.metric("Artifacts on Disk", f"{fp['total_artifacts_mb']} MB")
    k4.metric("Process RSS / Tracemalloc", f"215.5 MB / {fp['peak_inference_tracemalloc_mb']} MB")

    st.markdown("**Monthly Hosting + Inference Cost per 1,000 Active Users**")
    cost_df = pd.DataFrame(
        [
            {
                "Tier": "Streamlit Community Cloud / HF Spaces (CPU Basic)",
                "Assumptions": "1,000 MAU x 10 req/mo = 10k req; 78.8 ms CPU/req (~13 CPU-min/mo); 11.6 MB disk",
                "Est. Monthly Cost": "$0.00 / mo",
                "Break-Even vs 5–8% Fee": "$0 (Free tier covers 100% of pilot load)",
            },
            {
                "Tier": "Paid Fallback: Cloud Run Scale-to-Zero (1 vCPU, 512 MiB)",
                "Assumptions": "100k req/mo x 0.1s = 10k vCPU-sec (~2.8 vCPU-hrs) within free quota; paid overage ~$0.09/hr",
                "Est. Monthly Cost": "$0.00 – $1.50 / mo",
                "Break-Even vs 5–8% Fee": "~$25 gross monthly pledges at 6% platform margin",
            },
        ]
    )
    st.dataframe(cost_df, hide_index=True, width="stretch")

    c_val1, c_val2 = st.columns(2)
    with c_val1:
        st.markdown("**Model A & B Verified Benchmarks (`e519acb`)**")
        st.write(
            f"- **Model A (5-fold RescuerID Group CV, n=14,993):** Nested OOF QWK `{metadata['model_a_qwk_comparison']['nested_oof_qwk']}`, "
            f"Raw Blend AUC `{metadata['model_a_calibration_comparison']['raw_blend']['auc_p4']}`, "
            f"LogLoss `{metadata['model_a_calibration_comparison']['raw_blend']['logloss_p4']}`, "
            f"Brier `{metadata['model_a_calibration_comparison']['raw_blend']['brier_p4']}`, "
            f"ECE `{metadata['model_a_calibration_comparison']['raw_blend']['ece_10bin']}`.\n"
            "- **Weak Slices & Safeguard:** `Perak` (`n=420`, AUC `0.6452`) & `low_conf_flag=True` (`n=3,277`, AUC `0.6202`) trigger manual shelter review.\n"
            f"- **Model B (Pawpularity, n=9,912):** `97.26%` (`9,640/9,912`) duplicate 12-flag vectors; `R² = 0.00086`. "
            "Raw images blocked (HTTP 404 unauthenticated); live image checks are deterministic photo-hygiene rules."
        )
    with c_val2:
        ts_e = metadata["trustshield_synthetic_eval"]
        st.markdown("**TrustShield Synthetic Eval & Module D Confounding**")
        st.write(
            f"- **TrustShield (Synthetic n={ts_e['adversarial_n']} + {ts_e['boilerplate_control_n']} Boilerplate):** "
            f"Precision `{ts_e['precision']}`, Recall `{ts_e['recall']}`, F1 `{ts_e['f1']}`, "
            f"Exact Clone Recall `{ts_e['exact_clone_recall']}`, Harder Adversarial Recall `{ts_e['harder_adversarial_recall']}`, "
            f"Same-Rescuer Boilerplate FPR `{ts_e['fpr_same_rescuer_boilerplate']*100:.1f}%` (synthetic benchmark; real fraud labels absent).\n"
            "- **Module D Within-Rescuer Check:** `photo_retake` shrinks from `+0.1126` raw to `+0.0240` controlling for `RescuerID`; "
            "`vaccination` (`-0.0944`) and `sterilization` (`-0.1806`) show negative observational selection."
        )
