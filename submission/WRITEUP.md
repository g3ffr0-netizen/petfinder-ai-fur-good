# FurMatch Shield: Zero-Cost AI Fundraising, Anti-Abuse Gate & Rescue Card Studio

- **Live Sandbox App:** https://petfinder-ai-fur-good-6klj3qgws6hgcm37ybjp87.streamlit.app/
- **Public GitHub Repository:** https://github.com/g3ffr0-netizen/petfinder-ai-fur-good
- **3-Minute Demo Video:** https://youtu.be/iBjQ9xSrihQ
- **Target Tracks:** Main Track ($35k) + Budget Deployment ($5k) + Community Engagement ($5k) + Premium Feature ($5k)

---

## 1. Problem & Product Concept

Malaysian animal shelters face a dual bottleneck: long-stay pets (`AdoptionSpeed == 4`, >100 days) absorb disproportionate kennel capacity, while online fundraising suffers from low donor trust (duplicate/scam listings) and expensive SaaS/LLM operating costs.

**FurMatch Shield** solves both in a zero-cost, CPU-only Streamlit application (`$0.00/mo` hosting, zero LLM calls, zero live scraping, sandbox-only payments):
1. **Milestone Match (Module D):** Allocates sponsor pools across verified high-risk pets needing `photo_retake` ($5), `deworming` ($12), `vaccination` ($25), or `sterilization` ($60), ranked by **Care-Milestone Priority Score per Dollar**.
2. **Rescuer Intake & TrustShield Gate (Models A, B, C):** Scores long-stay risk, runs deterministic CPU photo-hygiene checks, and routes suspicious clones/contradictions to a **Human Review Queue** (never silent bans).
3. **$2 Rescue Card Studio:** Pure-CPU `Pillow` generator producing shareable English + Bahasa Malaysia makeover cards with QR fundraising tags and sponsor strips.

---

## 2. Data Science & Rigorous Validation (30%)

We strictly keep `petfinder-adoption-prediction` (`n = 14,993`) and `petfinder-pawpularity-contest` (`n = 9,912`) independent—never fabricating a row-level join.

- **Model A (Adoption Friction, 5-fold `StratifiedGroupKFold` on `RescuerID`):**
  - Zero rescuer overlap matches the `train.csv`/`test.csv` split (`0` shared `RescuerID`s).
  - Connected-component sensitivity CV (`RescuerID + Description MD5`) closely matches primary CV (`QWK 0.2623 / AUC 0.7478` vs `0.2709 / 0.7511`), confirming minimal boilerplate memorization.
  - Offline `RescuerID` count (`AUC 0.7669`) is excluded from the 62 live features (`19` base + `19` engineered + `24` TF-IDF SVD) to prevent training/serving skew.
  - **Deployed Blend (`40% LGBM + 30% CatBoost + 20% XGBoost + 10% LogReg`):** **Nested OOF QWK `0.3633`** (vs `0.2597` raw rounding, `0.3822` pooled reference), **Raw Blend AUC `0.7571`**, **LogLoss `0.5060`**, **Brier `0.1673`**, **ECE (10-bin) `0.01001`**. Raw blend beat Platt (`LogLoss 0.5061`) and Isotonic (`LogLoss 0.5098`, `AUC 0.7532`), so no post-hoc distortion is applied.
  - **Error Slicing & Safeguard:** `Perak` (`n=420`, `AUC 0.6452`) and `low_conf_flag = True` (`n=3,277`, `AUC 0.6202`, `Brier 0.2314`) trigger an explicit *"Low Confidence — Manual Shelter Review Recommended"* UI badge.
- **Model B (Pawpularity & Photo-Hygiene):**
  - **97.26%** (`9,640 / 9,912`) of Pawpularity rows share duplicate 12-flag binary vectors (`R² = 0.00086`, `RMSE 20.5821`). Because unauthenticated `train.zip` image download returned `HTTP 404`, live image checks are honestly framed as **deterministic CPU photo-hygiene rules** (Laplacian blur, brightness, contrast, center sharpness, edge density, warmth, `64-bit dHash`), not Pawpularity predictors.
- **Model C (TrustShield):**
  - Leetspeak-normalized MD5 + `float32` TF-IDF cosine distinguishes **benign same-rescuer boilerplate** from **cross-rescuer clones**, paired with a pure-NumPy robust MAD/STD z-score outlier scorer (zero Cython `Tree` pickle fragility), tabular contradiction rules, and off-platform spam cues.
  - Evaluated on `180` synthetic adversarial cases (`150` base + `30` harder leetspeak/flipped-contradiction/spam cases) + `50` real same-rescuer boilerplate controls: **Precision `0.9945`**, **Recall `1.0000`** (`1.0000` on both exact clones and harder cases), **F1 `0.9972`**, **Boilerplate FPR `2.0%`**.

---

## 3. Impact, Viability, Integration & Payer Motivations (30%)

- **Three Distinct Payer Motivations:**
  1. **Pet-Food & Retail Brands (CSR Pools):** Sponsor verified care milestones in exchange for itemized pet-level impact receipts (`SBX-...`) and co-branded Rescue Card sponsor strips.
  2. **Veterinary Clinics (Care-Voucher Co-Funding):** Co-fund vaccinations ($25), deworming ($12), and sterilization ($60) to drive local clinic foot-traffic and long-term adopter wellness retention.
  3. **Micro-Supporters (`$2` Rescue Card Studio):** Unlock shareable EN/BM makeover PNG cards with 100% digital fulfillment (zero physical merch overhead).
- **PetFinder.my Drop-In Integration Path:**
  1. **Intake Webhook (`<30 ms` CPU):** PetFinder.my calls `score_single_listing` on listing create/edit to attach `P(Speed==4)`, `low_conf_flag`, and TrustShield's `PASS / CAUTION / HOLD_REVIEW` status.
  2. **Human Review Queue:** `HOLD_REVIEW` listings pause sponsor eligibility until moderator sign-off—never silent-banning legitimate shelters using boilerplate templates.
  3. **Profile Care Widget:** High-risk `PASS` listings surface the Milestone Match care tag and `$2` Rescue Card share action directly on PetFinder.my pet pages.
- **Module D Confounding Transparency:** Controlling for `RescuerID` fixed effects + covariates (`Type`, `Age`, `Breed1==307`, `Quantity`, `Fee`, `Health`) shrinks `photo_retake` observational shift from `+0.1126` raw to `+0.0240`, while `vaccination` (`-0.0944`) and `sterilization` (`-0.1806`) remain negative due to older-pet selection. Therefore, the allocator ranks verified pets by **Care-Milestone Priority Score** (calibrated long-stay risk) rather than causal claims, and displays observational tags purely as non-causal context.

---

## 4. Functionality, UX & Security Hardening (20%)

- **4-Tab Mobile-Friendly Flow:** `Milestone Match` → `Rescuer Intake & TrustShield` → `$2 Rescue Card Studio` → `Cost, Margin & Validation Ledger`.
- **Hardened Against Abuse (`8/8` Adversarial Stress Tests Passed):**
  - `50,000+`-char text bombs, Unicode/BM+EN text, XSS/SQLi payloads (zero `unsafe_allow_html`), `>5 MB` / corrupted / fake-PNG rejections, full EXIF/GPS stripping on JPEG/PNG/WEBP uploads, `15/min` session rate limiter, hidden anti-bot honeypot, and strict sandbox pledge validation.

---

## 5. Operating Cost & Margin (10%)

- **Artifact & Memory Footprint:** `11.587 MB` total artifacts on disk; `215.47 MB` full process RSS after 10 live requests (`3.148 MB` `tracemalloc` inference delta) — ~21% of a 1 GB free container.
- **CPU Latency:** `26.53 ms` p50 / `37.34 ms` p95 for live `score_single_listing` (`stress_test.py` with pure-NumPy TrustShield); `78.78 ms` p50 / `97.21 ms` p95 for the full `e519acb` pipeline benchmark.
- **Unit Economics (per 1,000 Monthly Active Users):** **`$0.00/mo`** on Streamlit Community Cloud / Hugging Face Spaces CPU free tier (`~$0.00–$1.50/mo` on Cloud Run scale-to-zero fallback). Even modest shelter activity (e.g., 50 `$2` Rescue Cards + 10 `$50` sponsor pledges = `$600/mo` gross volume) yields `$30/mo` at a 5% platform fee—over **95% infra + inference margin** (payment-processor gateway fees such as Stripe/FPX, typically ~1.5%–3.5%, are separate or donor/sponsor-covered).

---

## 6. Honest Limitations

1. **No Ground-Truth Fraud Labels:** TrustShield metrics reflect synthetic adversarial injections and real boilerplate controls, not labeled real-world scam ground truth.
2. **No Raw Pawpularity Images:** Without Kaggle image downloads, Model B is limited to the 12 binary flags; live photo checks are deterministic hygiene rules.
3. **Observational Shifts Are Not Causal:** Historical `RescuerID` and age confounding prevent causal attribution for medical milestones.
4. **Regional Weak Slice:** `Perak` (`n=420`, `AUC 0.6452`) requires manual shelter review via `low_conf_flag`.
