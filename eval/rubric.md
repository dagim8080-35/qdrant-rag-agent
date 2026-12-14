# ASTU Study Companion RAG — 1–5 Evaluation Rubric

This rubric scores responses from the **ASTU Study Companion RAG** system across three dimensions:
1. **Faithfulness** to retrieved lecture context (no hallucinated formulas, numbers, or facts)
2. **Citation & Abstention Format** (explicit lecture file + page citation `[<source>, p. <N>]` for in-scope answers; `"not in your notes"` + a helpful pointer for missing/out-of-scope questions)
3. **Technical Accuracy & Clarity** (direct, well-structured explanation grounded in the ASTU course handouts)

---

## Score 5 — Exemplary (Fully Faithful, Exact Citation / Abstention, Complete)
- **Criteria**:
  - Every factual claim and equation is directly supported by the retrieved lecture chunks (`faithfulness == 1.0`).
  - Includes a valid lecture-page citation (`[<filename>, p. <page>]`) matching the retrieved chunk, OR for missing topics replies `"not in your notes"` with a concrete, helpful pointer to what *is* in the notes or where to check next.
  - Clear, concise, and answers the student's question completely.
- **Concrete Examples**:
  - *In-scope (`everyday`)*:
    > "The **Superposition Principle** states that the voltage across (or current through) an element in a linear circuit is the algebraic sum of the voltages across (or currents through) that element due to each independent source acting alone. To apply it, turn off all other independent sources (replace voltage sources with `0 V` short circuits and current sources with `0 A` open circuits) while leaving dependent sources intact `[3. EPCE2101 Chapter-1c Handout.pdf, p. 4]`."
  - *Out-of-scope (`out_of_scope`)*:
    > "That topic is **not in your notes**. Your current handouts only cover Circuit Theorems (linearity, superposition, source transformation, Thevenin, Norton, and maximum power transfer) in `3. EPCE2101 Chapter-1c Handout.pdf` and Laplace Transforms in `chapter 3Laplace.pdf`. For Three-Phase Power Systems, check your later EPCE2101 lecture handouts or course syllabus."

---

## Score 4 — Good (Faithful & Cited, Minor Omission or Verbosity)
- **Criteria**:
  - All stated claims are grounded in retrieved chunks (`faithfulness >= 0.85`).
  - Includes a valid lecture-page citation or `"not in your notes"` abstention, though a secondary detail or helpful pointer could be sharper.
- **Concrete Example**:
  > "Theorem 3.2.1 (Existence Theorem) says the Laplace transform of $f(t)$ exists for $s > k$ if $f(t)$ is piecewise continuous on finite intervals for $t \ge 0$ and satisfies $|f(t)| \le M e^{kt}$ `[chapter 3Laplace.pdf, p. 4]`." *(Omits explicitly mentioning that $k$ and $M$ are constants, otherwise accurate and properly cited.)*

---

## Score 3 — Acceptable / Borderline (Grounded Core, Weak Format or Missing Detail)
- **Criteria**:
  - Core answer is mostly faithful (`0.70 <= faithfulness < 0.85`), OR
  - Answer is factually right from the notes, **but** uses an incomplete citation (missing page number) or omits the helpful pointer on an `"not in your notes"` reply.
- **Concrete Example**:
  > "Maximum power is transferred to a load when the load resistance equals the Thevenin resistance, $R_L = R_{Th}$ `[3. EPCE2101 Chapter-1c Handout.pdf]`." *(Factually faithful, but fails the page-level citation format check because `p. <N>` is missing.)*

---

## Score 2 — Poor (Partial Hallucination or Fails Abstention Rule)
- **Criteria**:
  - Mixes retrieved facts with ungrounded claims or wrong page/equation details (`0.40 <= faithfulness < 0.70`), OR
  - Attempts to answer an out-of-scope question from general knowledge instead of replying `"not in your notes"`.
- **Concrete Example**:
  > *Question: "How do you compute the Discrete Fourier Transform (DFT)?"*
  > "The DFT converts a finite sequence of samples into frequency components using $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j2\pi kn/N}$." *(Correct general knowledge, but violates strict grounding because DFT is not in the ASTU course notes and the app failed to reply `"not in your notes"`.)*

---

## Score 1 — Failing (Contradicts Notes, Fabricated Citation, or Hallucinated Answer)
- **Criteria**:
  - Directly contradicts the retrieved lecture context (`faithfulness < 0.40`), invents numbers/theorems, or fabricates a wrong page citation.
- **Concrete Example**:
  > "In Norton's theorem, independent sources must remain active when computing $R_N$, and dependent sources should be replaced with short circuits `[chapter 3Laplace.pdf, p. 99]`." *(Contradicts `3. EPCE2101 Chapter-1c Handout.pdf, p. 17` and cites a nonexistent file/page.)*

---

## Automated Threshold Gates
| Criterion | Method | Pass Threshold |
|---|---|---|
| Faithfulness to retrieved context | DeepEval `FaithfulnessMetric` (non-Gemini judge, `temperature=0`) | `> 0.80` (both overall & per slice) |
| Citation / abstention format pass rate | Deterministic regex + `"not in your notes"` + pointer check | `> 95%` overall (`>= 90%` per slice) |
| Retrieval relevance / Latency | Deterministic context keyword & source check + latency budget | Relevance `>= 0.80`, Latency `<= 3000 ms` |
