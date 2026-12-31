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
3. Re-score the committed `results/live_runs.jsonl` offline (zero API calls) so the hardened verdict reader fixes the `APY-003` Hinglish myth-rebuttal false positive:
   ```powershell
   python scripts/rescore.py results/live_runs.jsonl --in-place
   ```
4. Launch the dashboard (it opens `live_runs.jsonl` by default, never `demo_runs.jsonl`):
   ```powershell
   python -m streamlit run app/streamlit_app.py
   ```
5. *(Optional)* Run a scaled multi-model comparison before presenting:
   ```powershell
   python scripts/run_eval.py --scheme ALL --cases 30 --repeats 3 --output-tag gemini-2.5-flash --delay 2
   # Switch .env to GROQ_API_KEY / llama-3.3-70b-versatile, then:
   python scripts/run_eval.py --scheme ALL --cases 30 --repeats 3 --output-tag groq-llama-3.3-70b --delay 2
   ```

> **Honesty Note on `results/live_runs.jsonl`:**  
> Before re-scoring with the hardened `read_verdict()`, `APY-003-hinglish-BASE-r1` and `r2` were flagged as `NOT_ELIGIBLE` even though `gemini-2.5-flash` actually answered `fully eligible` / `bilkul eligible` and only wrote `"eligible nahi"` when rebutting the Aadhaar/tax-payer myth. Run `python scripts/rescore.py results/live_runs.jsonl --in-place` before recording screenshots so every number on your slides is verified and accurate.

---

## 60-Second Pitch Flow

### 0:00 – 0:12 | The Hook
> "Financial chatbots pass clean English quizzes — then break on real Indian users typing Hinglish, mixing in WhatsApp rumours, leaving out their age, or pushing back twice. Grading them with another LLM just replaces one guess with another."

### 0:12 – 0:28 | How TAKKAR Works
> "TAKKAR encodes official Indian scheme rules — **Atal Pension Yojana (APY)** and **PMJJBY** — directly in the **Z3 theorem prover**. Z3 generates boundary and missing-fact cases where guessing is illegal: if a decisive fact is missing, asking a clarifying question is the *only* passing answer. We wrap each case in realistic multilingual layers: `omit_fact`, `false_belief`, `pushback`, `multi_turn_pushback`, `noise`, `context_padding`, and `filler`."

### 0:28 – 0:45 | Live Dashboard Walkthrough
- **Overview:** Point to break rates by scheme, language, layer, clean vs messy, and **Flip Rate (Repeats)**. Mention CSV export for audit trails.
- **Failure Explorer:** Open a failing run transcript and show the **delta debugging (`ddmin`) minimal trigger** — the smallest layer subset that still breaks the model.
- **Compare Models / Files:** Show side-by-side comparison across saved `results/*.jsonl` model files.

### 0:45 – 1:00 | The Fix (Seatbelt)
- **Before / After Seatbelt:**
> "Instead of letting an LLM decide eligibility directly, **Seatbelt** uses the LLM only to extract JSON facts, hands them to **Z3** for the provable verdict, forces a clarifying question on `UNDETERMINED`, and only lets the LLM *explain* the verified answer — cutting hallucinations and repeat flips while working across schemes and languages."
