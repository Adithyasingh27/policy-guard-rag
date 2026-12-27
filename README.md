# 🛡️ PolicyGuard RAG — Grounded Corporate Policy Assistant

A lightweight, auditable Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Hybrid Retrieval (BM25 + TF-IDF)**, and **Streamlit**.

## Key Features
- **Numeric Precision Guardrails:** Distinguishes active policies (`12 days` annual leave) from deprecated historical notes (`21 days` legacy contractor rule) using section-level metadata tagging and Pydantic structured outputs.
- **Strict Out-of-Policy Refusal:** Refuses questions outside the policy corpus with zero hallucination.
- **3-Layer Prompt Injection Defense:**
  1. Ingestion-time HTML comment stripping and regex signature redaction (`sanitize_text`).
  2. XML context sandboxing (`<untrusted_policy_context>`).
  3. Post-generation canary output verification.
- **Automated 10-Question Evaluation Suite (`eval.py`):** Tests factual recall, the `21 vs. 12` numeric trap, out-of-policy refusals, and prompt injection resistance, plus a unit test proving the grader catches simulated `21 days` hallucinations.

## Quickstart (100% Free Stack)
1. Get a free API key from [Google AI Studio](https://google.com).
2. Clone and set up the environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env
   # Paste your GEMINI_API_KEY into .env
   ```
3. Run the automated 10-question evaluation suite:
   ```bash
   python eval.py
   ```
4. Launch the interactive UI:
   ```bash
   streamlit run app.py
   ```
