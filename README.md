# FurMatch Shield — PetFinder.my AI Fur Good

**Zero-Cost AI Fundraising, Anti-Abuse Gate & Rescue Card Studio (SANDBOX DEMO)**

> **Compliance Notice:** Sandbox payments only (zero real money charged), zero live PetFinder.my scraping, and zero redistribution of raw competition data or pet photos (`data/` stays gitignored).

## Quick Local Run (One Command)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Architecture & Key Numbers (`feat/ml-core` -> `feat/app-deploy`)

- **Model A (Adoption Friction, `n=14,993`, 5-fold `RescuerID` Group CV):** Nested OOF QWK `0.3633`, Raw Blend AUC `0.7571`, LogLoss `0.5060`, Brier `0.1673`, ECE `0.01001`, with `low_conf_flag` safeguarding weak slices (`Perak`, borderline `0.40–0.60`).
- **Model B (Pawpularity & Photo-Hygiene):** Quantifies the `97.26%` 12-flag collision ceiling (`R² = 0.00086`); live image checks use deterministic CPU `Pillow` + `NumPy` photo-hygiene rules (blur, brightness, contrast, center sharpness, text-overlay edge density, `64-bit dHash`).
- **Model C (TrustShield):** Distinguishes benign same-rescuer boilerplate (`2.0%` FPR) from cross-rescuer clones, leetspeak/off-platform spam, and tabular contradictions (`1.0000` recall on 180 synthetic adversarial cases, `F1 = 0.9972`).
- **Module D (Milestone Match):** Deterministic greedy allocator ranking verified eligible pets by **Care-Milestone Priority Score** (calibrated `P(Speed==4)` long-stay risk) across `photo_retake` ($5), `deworming` ($12), `vaccination` ($25), and `sterilization` ($60), with within-rescuer observational shifts displayed separately as non-causal context.
- **Footprint & Cost:** `11.587 MB` total artifacts on disk, `3.148 MB` peak inference RAM, `78.78 ms` p50 CPU latency, **$0.00/mo** on Streamlit Community Cloud / Hugging Face Spaces free tier.

## Free-Tier Deployment

1. Push branch `feat/app-deploy` to GitHub (verify `data/` is untracked).
2. Connect the repository to **Streamlit Community Cloud** (or **Hugging Face Spaces** with Streamlit SDK).
3. Select **Python 3.12** (clean Linux wheel compatibility across `lightgbm`, `xgboost`, `catboost`, `scikit-learn`) and set entry point to `app.py` (CPU-only, ~215.5 MB process RSS under ~1 GB free-tier RAM, zero secrets required).
