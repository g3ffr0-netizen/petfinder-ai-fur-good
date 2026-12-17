# FurMatch Shield — 3-Minute Demo Video Script (Target: 2:45 / Max: 2:55)

**Setup:** Browser open to `[LIVE_URL]` (`FurMatch Shield • SANDBOX DEMO`) at 1280×720 or 1440×900, clean zoom (100%).

---

### [0:00 – 0:25] Hook & Compliance Banner (25s)
- **Visual:** Show top header + Sandbox & Compliance Notice banner.
- **Voiceover:** "Malaysian shelters face two problems: long-stay pets over 100 days fill up kennels, and donors worry about duplicate or scam listings. Meet **FurMatch Shield** — a zero-cost, CPU-only fundraising, anti-abuse, and Rescue Card platform. Everything runs locally on `11.6 MB` of artifacts with `$0` LLM calls, zero live scraping, and sandbox-only payments."

### [0:25 – 1:15] Tab 1: Milestone Match & Sandbox Checkout (50s)
- **Visual:**
  1. Start with Sponsor Budget Slider at **`$50`** -> show `photo_retake` + `deworming` funded and `3` listings blocked in the TrustShield Human Review box.
  2. Drag slider to **`$350`** -> watch funded milestones expand across **all 4 categories** (`photo_retake`, `deworming`, `vaccination`, `sterilization`) in the bar chart.
  3. Toggle **"Prioritize Senior / Long-Stay (P4)"** at `$150` to show senior/high-risk pets moving to the front.
  4. Scroll to Sandbox Checkout, enter `$150`, click **"Generate Simulated Receipt"** -> show `SBX-...` receipt ("NO MONEY CHARGED").
- **Voiceover:** "Sponsors fund verified care milestones ranked by Care-Milestone Priority Score per dollar — calibrated long-stay risk, not fake causal claims. Watch the pool expand from `$50` to `$350` across photo packs, deworming, vaccinations, and sterilization, while 3 suspicious listings are routed to Human Review — never silently banned."

### [1:15 – 2:00] Tab 2: Rescuer Intake & TrustShield Gate (45s)
- **Visual:**
  1. Click **"Load Sample: Same-Rescuer Littermate Boilerplate"** -> click **Run** -> show `PASS` + blue info notice (`same_rescuer_boilerplate` allowed).
  2. Click **"Load Sample: Cross-Rescuer Clone / Scam"** -> click **Run** -> show `HOLD_REVIEW` + exact contradiction flags.
  3. Switch State to **Perak** -> click **Run** -> show `low_conf_flag` warning recommending manual shelter review.
- **Voiceover:** "On live intake, Model A predicts long-stay risk, Model B runs deterministic CPU photo-hygiene rules, and TrustShield separates benign shelter boilerplate from cross-rescuer clones and fee/health contradictions — flagging weak regional slices like Perak for human review."

### [2:00 – 2:25] Tab 3: $2 Rescue Card Studio (25s)
- **Visual:** Switch to Tab 3 -> show Before/After enhanced **English + Bahasa Malaysia** PNG card with QR tag and Sponsor Strip -> click **Download Shareable PNG Card**.
- **Voiceover:** "With zero LLM cost, our pure-CPU Pillow studio auto-enhances photos into bilingual English and Bahasa Malaysia Rescue Cards for `$2` digital micro-donations."

### [2:25 – 2:50] Tab 4: Cost, Margin & Validation Ledger (25s)
- **Visual:** Switch to Tab 4 -> point to **Session Last Run (`~35–79 ms`)**, **Process RSS (`215.5 MB`)**, **`$0.00/mo` cost table**, and Model A/B/C metrics.
- **Voiceover:** "Total footprint: `11.6 MB` on disk, `215 MB` process RAM, under `80 ms` CPU latency, and `$0.00/month` on free-tier hosting. FurMatch Shield is ready to deploy for real shelters."
