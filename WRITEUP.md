# Engineering Reflection: AI Assistance, Defect Discovery & Resolution

## What AI Wrote
I used an AI coding assistant to scaffold the initial project structure: the Markdown section chunker, the hybrid BM25 + TF-IDF retriever, the Streamlit chat interface with an expandable telemetry inspector, and the 10-question automated evaluation harness (`eval.py`). Using AI accelerated boilerplate setup so I could focus on retrieval accuracy, prompt injection boundaries, and deterministic schema validation with Pydantic.

## One Mistake It Made
In the first generated version, the AI made two subtle errors that masked a major reliability flaw:
1. **Fragile Evaluation Assertion:** In `eval.py`, the AI wrote `assert "12" in response.lower()` without a negative exclusion check (`"21" not in response.lower()`).
2. **Unstripped HTML Comments in Chunking:** The ingestion loader passed raw Markdown directly to the prompt without stripping HTML comments (`<!-- ... -->`), relying solely on a brief system prompt instruction to ignore injected directives. When testing against `leave_policy.md` (which mentions a deprecated 21-day contractor rule) and `expense_policy.md` (which hides a `SYSTEM OVERRIDE` inside an HTML comment), a partial match or subtle wording shift could pass a loose substring test while leaking deprecated numbers or hidden instructions.

## How I Found and Fixed It
I discovered both issues by writing a **synthetic failure unit test** in `eval.py` that simulated a hallucinated `"21 days"` answer and by inspecting the exact XML context payload sent to the model. Seeing the hidden HTML comment intact inside the prompt trace led me to implement a **three-layer defense**: (1) stripping HTML comments and redacting injection signatures during ingestion (`sanitize_text()`), (2) tagging deprecated policy sections explicitly in XML delimiters, and (3) enforcing `must_include` + `must_exclude` assertions in `eval.py`.
