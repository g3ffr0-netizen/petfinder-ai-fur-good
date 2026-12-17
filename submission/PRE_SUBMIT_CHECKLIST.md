# Pre-Submit Checklist — PetFinder.my AI Fur Good

**Hard Deadline:** **February 28, 2027 (11:59 PM UTC)**  
**Target Tracks:** Main Track ($35k) + Budget Deployment ($5k) + Community Engagement ($5k) + Premium Feature ($5k)

---

## 1. Local & Rule B.4 Verification (Complete Before Pushing)
- [x] `git status` is clean; `data/` and `catboost_info/` are gitignored (zero raw competition CSVs, zero real pet photos, zero secrets).
- [x] `tests/test_smoke.py` (`3/3`) and `tests/stress_test.py` (`8/8`) pass 100%.
- [x] `streamlit run app.py` boots cleanly with zero tracebacks.
- [x] `submission/WRITEUP.md` is strictly `< 1,500` words and matches `ML_REPORT.md` + `model_metadata.json` + Tab 4 of `app.py`.

## 2. Public GitHub & Free-Tier App Deploy
- [ ] Create public GitHub repository (e.g., `petfinder-ai-fur-good`) under MIT License.
- [ ] Push branch `feat/app-deploy` (or merge to `main` and push): `git push -u origin main`.
- [ ] Deploy on **Streamlit Community Cloud** (`https://share.streamlit.io`) — select **Python 3.12**, entry point `app.py`, CPU-only, zero secrets needed.
- [ ] Smoke-test the live `[LIVE_URL]` across all 4 tabs (slider `$50 -> $350`, sample intake, PNG card download, Tab 4 metrics).

## 3. Public Kaggle Notebook Upload
- [ ] Create/upload `notebooks/train_and_eval.ipynb` as a public Kaggle Notebook.
- [ ] Mount both datasets under Input: `petfinder-adoption-prediction` and `petfinder-pawpularity-score`.
- [ ] Click **Run All** / **Save & Run All (Commit)** on Kaggle CPU and verify `artifacts/model_metadata.json` generates cleanly.

## 4. 3-Minute Demo Video (YouTube)
- [ ] Record screen + voiceover following `submission/DEMO_SCRIPT_3MIN.md` (strictly `<= 2:55`, max `3:00`).
- [ ] Upload to YouTube as **Unlisted** or **Public** and copy `[VIDEO_URL]`.

## 5. Final Kaggle Writeup & Identity Check
- [ ] Replace `[LIVE_URL]`, `[GITHUB_URL]`, and `[VIDEO_URL]` in `submission/WRITEUP.md`.
- [ ] Paste Writeup into Kaggle Competition Writeup, attach GitHub repo + public Kaggle Notebook under **Project Files**, and link YouTube video.
- [ ] Confirm Kaggle account identity verification is complete and submit **at least 24 hours before Feb 28, 2027 11:59 PM UTC**.
