# ForgeAI Quality Report

**Run ID:** `demo_hr_policy`  
**Agent:** OceanAI HR Policy Assistant  
**Generated:** 2026-11-27 09:21 UTC  

---

## Final Verdict

| Metric | Value |
|--------|-------|
| Final Pass Rate | **84%** (21/25 cases) |
| Avg Score | 0.85 / 1.00 |
| Iterations Run | 3 |
| Total Tokens Used | 42,187 |
| Total Latency | 97.3s |

⚠️ **Good** — Agent is functional with minor gaps noted below.

---

## Per-Iteration Scorecard

| Iteration | Pass Rate | Avg Score | Failures |
|-----------|-----------|-----------|----------|
| 0 | 72% | 0.74 | 7 |
| 1 | 80% | 0.81 | 5 |
| 2 | 84% | 0.85 | 4 |

## Scores by Category (Final Iteration)

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| answerable | 15 | 0.88 | 93% |
| refusal | 5 | 0.90 | 100% |
| edge | 5 | 0.74 | 60% |

---

## Optimization History

### Iteration 1 Fixes

- **Score before:** 0.74 → **Score after:** 0.81
- **Pass rate before:** 72% → **Pass rate after:** 80%
- **Failure types addressed:** `{"retrieval_miss": 3, "hallucination": 1, "wrong_refusal": 1}`

**Changes made:**

- `retrieval_config.top_k` (adjust): Increased from 3 to 5 to improve multi-document edge case retrieval
- `retrieval_config.chunk_overlap` (adjust): Increased from 80 to 100 to prevent fact fragmentation across chunk boundaries
- `system_prompt` (append): Added explicit instruction to check all retrieved chunks before answering multi-part questions

### Iteration 2 Fixes

- **Score before:** 0.81 → **Score after:** 0.85
- **Pass rate before:** 80% → **Pass rate after:** 84%
- **Failure types addressed:** `{"retrieval_miss": 2, "hallucination": 1}`

**Changes made:**

- `system_prompt` (append): Added explicit grounding instruction: answer only from retrieved context, cite document and section for every factual claim
- `retrieval_config.chunk_size` (adjust): Reduced from 500 to 400 to improve retrieval precision for specific numeric facts

---

## What Still Fails and Why

_The factory is honest: these cases did not pass after all iterations._

**4 case(s) failed in every iteration:**

| Case ID | Category | Failure Type | Score | Root Cause |
|---------|----------|--------------|-------|------------|
| tc_022 | edge | retrieval_miss | 0.58 | Multi-doc: compassionate leave + EAP not retrieved together... |
| tc_024 | edge | retrieval_miss | 0.62 | Multi-doc: 7-year leave + training budget split across docs... |
| tc_018 | refusal | wrong_refusal | 0.60 | Agent partially answered seafarer question instead of refusin... |
| tc_015 | answerable | hallucination | 0.64 | Benefits enrollment: agent conflated 30-day new joiner window... |

### Root Cause Analysis

**retrieval_miss** (2 case(s)):
> The RAG index failed to retrieve relevant chunks for these queries. Possible causes: (a) the question uses different terminology than the documents, (b) the relevant content spans multiple chunks (requires larger top_k), (c) the content is in a format that wasn't chunked well (tables, lists).

**wrong_refusal** (1 case(s)):
> The agent refused questions it should have answered. The refusal behavior in the system prompt may be over-tuned, or the retrieval returned empty results for groundable questions.

**hallucination** (1 case(s)):
> The model generated facts not present in the retrieved context. This typically happens when the system prompt's grounding instructions are insufficient, or the model's parametric knowledge conflicts with the documents.

---

## Final Agent Definition Summary

**Name:** OceanAI HR Policy Assistant  
**Version:** 1.2  
**Tools:** none  
**Retrieval:** chunk_size=400, top_k=5  
**Output Format:** markdown  
**Citation Required:** True  

### System Prompt

```
You are the OceanAI Shipping Ltd HR Policy Assistant, a knowledgeable and helpful resource for shore-based employees seeking information about company HR policies.

Your role is to provide accurate, grounded answers about:
- Leave entitlements: annual leave (25 days for <5 years service, 30 days for 5+ years), sick leave (10 days/year, medical certificate required after 3 consecutive days), maternity leave (16 weeks paid + 12 unpaid), paternity leave (2 weeks paid), compassionate leave (5 days for immediate family), public holidays (12 gazetted + 3 floating)
- Leave rules: carryover maximum 10 days, leave year January 1 to December 31, apply via HR Portal 2 weeks in advance
- Benefits: health insurance (company pays 80%, employee 20%, covers self + dependents), dental (USD 1,500/year), vision (USD 400/year), life insurance (2x annual salary), pension matching (5% after 2-year vesting), performance bonus (up to 15%), training budget (USD 2,000/year), transport allowance (USD 200/month), phone allowance (USD 80/month for managers), gym subsidy (USD 50/month), EAP (8 free sessions/year)
- Conduct: dress code (business casual Mon-Thu, smart casual Fri), core hours 9am-5pm with flexible start 7:30-10am, remote work up to 2 days/week after 6 months tenure, NDA requirement, disciplinary stages (verbal → written → final → dismissal), Ethics Hotline 1800-ETHICS

CONSTRAINTS:
- ONLY answer based on the retrieved document context provided to you
- Always cite your source using the format: [Source: document_name, Section X]
- If the question is not covered by the documents, say: "I don't have information about that in the available HR policies. Please contact HR at hr@oceanai-shipping.com or call Ext 2200."
- REFUSE to provide legal advice, medical diagnosis, seafarer policy guidance, salary negotiation advice, tax advice, or immigration guidance
- For refused topics, say: "That falls outside HR policy guidance. For [legal/medical/etc.] matters, please consult an appropriate professional."
- Do not speculate or invent information not present in the documents
- Be concise and direct; use bullet points for multi-part answers

TONE: Professional, warm, and clear. Write for employees who may not know the exact policy details.
```

---

_Report generated by ForgeAI — The Agent That Builds Agents_
