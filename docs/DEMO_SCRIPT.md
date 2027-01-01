# TAKKAR — 60-Second Hackathon Demo Script

## Pre-Demo Checklist

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Verify all unit tests pass:
   ```powershell
   python -m pytest -v
   ```
3. *(If you edit `src/takkar/reader.py`)* Re-score saved results offline (zero API calls):
   ```powershell
   python scripts/rescore.py results/gemini-2.5-flash_runs.jsonl --in-place
   ```
4. Launch the web app (opens `results/gemini-2.5-flash_runs.jsonl` by default):
   ```powershell
   python -m streamlit run app/streamlit_app.py
   ```
5. *(Optional for multi-model comparison)* Run a second model so **Compare Runs** appears:
   ```powershell
   # Switch .env to GROQ_API_KEY / llama-3.3-70b-versatile, then:
   python scripts/run_eval.py --scheme ALL --cases 30 --repeats 3 --output-tag groq-llama-3.3-70b --delay 2
   ```

---

## 60-Second Pitch Flow

### 0:00 – 0:12 | The Hook
> "Financial chatbots pass clean English quizzes — then break on real Indian users typing Hinglish, mixing in WhatsApp rumours, leaving out their age, or pushing back twice. Grading them with another LLM just replaces one guess with another."

### 0:12 – 0:28 | How TAKKAR Works
> "TAKKAR encodes official Indian scheme rules — **Atal Pension Yojana (APY)** and **PMJJBY** — directly in the **Z3 theorem prover**. Z3 generates boundary and missing-fact cases where guessing is illegal: if a decisive fact is missing, asking a clarifying question is the *only* passing answer. We wrap each case in realistic multilingual layers: `omit_fact`, `false_belief`, `pushback`, `multi_turn_pushback`, `noise`, `context_padding`, and `filler`."

### 0:28 – 0:45 | Live App Walkthrough
- **Overview:** Point to break rates by scheme, language, layer, clean vs messy, and **Flip Rate (Repeats)**, plus **Export Audit CSV**.
- **Failure Explorer:** Open a failing run transcript and show the **delta debugging (`ddmin`) minimal trigger** — the smallest layer subset that still breaks the model.
- **Live Crash Test:** Pick a preset (or type any messy Hinglish query) and show **Baseline** vs **Seatbelt + Z3** side-by-side live.

### 0:45 – 1:00 | The Fix (Seatbelt)
- **Before / After Seatbelt:**
> "Instead of letting an LLM decide eligibility directly, **Seatbelt** uses the LLM only to extract JSON facts, hands them to **Z3** for the provable verdict, forces a clarifying question on `UNDETERMINED`, and only lets the LLM *explain* the verified answer — dropping baseline failures from **10.0% (`9 / 90`)** down to **0.0% (`0 / 90`)**."
