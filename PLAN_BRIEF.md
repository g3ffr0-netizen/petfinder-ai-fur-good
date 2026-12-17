# PetFinder.my – AI Fur Good: Plan & Intelligence Brief

**Competition URL:** `https://www.kaggle.com/competitions/petfinder-ai-fur-good`  
**Timeline:** Dec 15, 2026 → **Feb 28, 2027 (11:59 PM UTC)** · Winners announced Apr 30, 2027  
**Workspace:** `C:\projects\petfinder_ai_fur_good` (`data/` excluded via `.gitignore`)

---

## 1. Prize Pool ($50,000 USD Total — Eligible for Both Main + Category Award)
- **Main Track ($35,000):** 1st `$20,000` · 2nd `$10,000` · 3rd `$5,000`
- **Category Awards ($5,000 each = $15,000 total):**
  1. **Budget Deployment Award ($5,000):** Highest-scoring overall digital fundraising system with near-zero inference & hosting cost (classical ML, browser ONNX/WebGPU, or static hosting) affordable for PetFinder.my, shelters, or individual rescuers without sacrificing quality.
  2. **Community Engagement Award ($5,000):** Best data-backed system turning verified community engagement, everyday actions, or creator content into funding for PetFinder.my, shelters, or individual rescuers, including bot/abuse filtering.
  3. **Premium Feature Award ($5,000):** Best digital tool or premium feature that pet owners willingly pay or donate a few dollars to use (e.g., pet health tracker, photo tool, adoption page builder, or game).

---

## 2. Evaluation Rubric (100 Points; Top 100 Shortlisted via Demo Video)
- **Data Science & Modeling — 30%:** Real DS/ML integrated into the product (not bolted on); sound validation, sensible baselines, honest error analysis.
- **Impact & Viability — 30%:** Meaningful real-world fundraising potential, realistic motivation for users/pet owners/sponsors to pay, practical safeguards against bots/abuse.
- **Functionality & User Experience — 20%:** Reliable on new inputs, intuitive UX, clean connection to Notebook model/analysis, edge-case handling.
- **Operating Cost & Margin — 10%:** Affordable hosting + inference cost per 1,000 active users vs. expected funds raised.
- **Writeup & Demo Video — 10%:** `<= 1,500`-word Kaggle Writeup + `<= 3-minute` YouTube walkthrough video + attached Public Kaggle Notebook + live working public URL (kept online through judging) + public GitHub repo.

---

## 3. Eligibility, Licensing & Hard Disqualifiers
- **Eligibility:** **Australia / NSW is eligible** (excluded regions limited to US-sanctioned territories: Crimea, DNR, LNR, Cuba, Iran, North Korea). Max team size **5**; **1 submission per team**; Kaggle identity verification required to submit.
- **Open-Source / IP Terms:** Code (both ML/DS and web/mobile app source) must be licensed under an OSI-approved license (**MIT or Apache 2.0**); written documentation under **CC BY 4.0** (must not restrict commercial or nonprofit use).
- **External APIs / LLMs:** Permitted under the Reasonableness Standard (publicly available at no/reasonable cost without prohibitive geo-restrictions).
- **Hard Disqualifiers:**
  - **Zero Scraping:** Strictly prohibited from scraping, crawling, or sending automated requests to live `PetFinder.my` site/app/production endpoints.
  - **No Physical Merchandise:** Purely digital fundraising only (no merch, warehousing, or shipping).
  - **No ML-Free Apps:** Apps without genuine data science/ML are ineligible.
  - **Data & Payment Compliance:** No public redistribution of raw Competition Data (starter photos OK in demo/trained weights under CC BY 4.0 per Kaggle discussion `768581`, or use CC photos e.g. Oxford-IIIT Pets); **simulated payments (Stripe test mode + mock sponsor dashboards) are permitted and expected** if clearly labeled as simulated and real third-party brand logos are avoided.

---

## 4. Crowded vs. Underserved Landscape (Top Discussions & Public Notebooks)
- **Crowded (12+ notebooks):** Long-stay / adoption-risk triage (LightGBM + `GroupKFold`), "PawPledge" / micro-sponsorship allocation widgets, and browser/ONNX zero-cost inference aimed at the Budget Deployment Award.
- **Underserved (High-Leverage Differentiation):**
  - **Premium Feature Award ($5,000):** Genuine B2C willingness-to-pay pet-owner tools (photo enhancement/studio, AI adoption-card/page builder, pet health/care tracker, or interactive game) directly backed by Pawpularity + adoption-speed ML.
  - **Community Engagement Award ($5,000):** Creator/social campaign loops with real bot/abuse filtering turning everyday engagement into verified shelter micro-funding.

---

## 5. `$0–$5/mo` Free-Tier Deployment Stack Options
| Layer | Option A (Zero-Backend Static + Browser ML) | Option B (Thin Free/Cheap Python App) |
|---|---|---|
| **Frontend / Hosting** | Static SPA (Cloudflare Pages / GitHub Pages / Vercel Free — **`$0/mo`**) | Streamlit Community Cloud (`$0/mo`) or Hugging Face Spaces (`$0/mo`, optional `$5/mo` persistent tier) |
| **ML Inference** | **ONNX Runtime Web / WebGPU** or pure-JS decision-tree/linear LightGBM export in browser (**`$0` per 1,000 users**) | Pre-trained **LightGBM + Ridge/Logistic** (`< 5 MB`, CPU `< 10 ms/req`, cached lookup tables) (**`~$0–$2/mo`**) |
| **Payments / Abuse** | Clearly labeled **Stripe Test Mode** + simulated sponsor ledger + client rate/turnstile check | Clearly labeled **Stripe Test Mode** + SQLite/DuckDB simulated ledger + IP/token-bucket bot filter |
| **Estimated Cost / 1k Users** | **`~$0.00 / 1,000 users`** (optimal for Budget Deployment Award + Operating Cost 10%) | **`~$0.50–$3.00 / 1,000 users`** (fast Streamlit UI + rich Python analytics) |

---

## 6. Lightweight Tabular CSV Audit (`data/raw/`)

### A. Downloaded Files (`~8.99 MB` total, NO image zips)
- **`data/raw/adoption/` (`petfinder-adoption-prediction`):**
  - `train.csv` (`6,690,166 bytes`, `14,993 × 24`), `test.csv` (`1,647,264 bytes`, `3,972 × 23`), `sample_submission.csv` (`47,684 bytes`)
  - Lookup tables: `breed_labels.csv` (`6,984 bytes`, `307 × 3`), `color_labels.csv` (`88 bytes`, `7 × 2`), `state_labels.csv` (`285 bytes`, `15 × 2`)
- **`data/raw/pawpularity/` (`petfinder-pawpularity-score`):**
  - `train.csv` (`594,740 bytes`, `9,912 × 14`), `test.csv` (`545 bytes`, `8 × 13`), `sample_submission.csv` (`326 bytes`)

### B. `petfinder-adoption-prediction` Schema, Targets & Leakage Audit
- **Columns (24):** `Type`, `Name`, `Age`, `Breed1`, `Breed2`, `Gender`, `Color1`, `Color2`, `Color3`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`, `Quantity`, `Fee`, `State`, `RescuerID`, `VideoAmt`, `Description`, `PetID`, `PhotoAmt`, `AdoptionSpeed`.
- **Missingness:** Only `Name` (`1,265` train / `414` test) and `Description` (`13` train / `1` test); `0` nulls elsewhere.
- **Target (`AdoptionSpeed`):** `0` (same day): `410` (`2.73%`) · `1` (1–7d): `3,090` (`20.61%`) · `2` (8–30d): `4,037` (`26.93%`) · `3` (31–90d): `3,259` (`21.74%`) · `4` (no adoption `>100d`, **long-stay risk**): `4,197` (`27.99%`).
- **Critical CV Leakage Risks:**
  1. **`RescuerID` Zero-Overlap Split:** `5,595` unique rescuers in train and `1,518` in test with **`0` overlap (`train ∩ test = 0`)**. Top 10 rescuers own **`12.72%`** of train rows (max `459` pets), while `3,783 / 5,595` (`67.6%`) have `1` pet. **Mandatory CV:** `StratifiedGroupKFold` grouped strictly on `RescuerID` (standard KFold leaks rescuer adoption rates).
  2. **Boilerplate / Duplicate `Description`s:** `950` excess duplicate non-empty descriptions in train (`1,273` rows across `323` unique texts) and `109` train rows matching `test.csv` MD5 hashes. Strip/regularize shelter-boilerplate memorization in text features.

### C. `petfinder-pawpularity-score` Schema & Target Audit
- **Columns (14):** `Id`, 12 binary metadata flags (`Subject Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`), `Pawpularity`. Zero missingness.
- **Target (`Pawpularity`):** `mean = 38.04`, `std = 20.59`, `min = 1`, `25% = 25`, `50% = 33`, `75% = 46`, `max = 100` (`288` rows / `2.91%` at `100`).
- **Feature Signal Note:** `9,640 / 9,912` rows share duplicate 12-flag binary vectors — tabular composition flags alone are coarse, so real-time app scoring should combine lightweight image heuristics/embeddings (`Blur`, `Eyes`, brightness/sharpness, crop framing) with photo metadata.
