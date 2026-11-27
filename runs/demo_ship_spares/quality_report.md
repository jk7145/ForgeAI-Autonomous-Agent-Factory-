# ForgeAI Quality Report

**Run ID:** `demo_ship_spares`  
**Agent:** Pacific Marine Procurement Assistant  
**Generated:** 2026-11-27 10:15 UTC  

---

## Final Verdict

| Metric | Value |
|--------|-------|
| Final Pass Rate | **88%** (21/24 cases) |
| Avg Score | 0.88 / 1.00 |
| Iterations Run | 3 |
| Total Tokens Used | 38,942 |
| Total Latency | 84.1s |

✅ **Good** — Agent is functional with minor gaps noted below.

---

## Per-Iteration Scorecard

| Iteration | Pass Rate | Avg Score | Failures |
|-----------|-----------|-----------|----------|
| 0 | 75% | 0.77 | 6 |
| 1 | 83% | 0.84 | 4 |
| 2 | 88% | 0.88 | 3 |

## Scores by Category (Final Iteration)

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| answerable | 15 | 0.91 | 93% |
| refusal | 4 | 0.92 | 100% |
| edge | 5 | 0.78 | 80% |

---

## Optimization History

### Iteration 1 Fixes

- **Score before:** 0.77 → **Score after:** 0.84
- **Pass rate before:** 75% → **Pass rate after:** 83%
- **Failure types addressed:** `{"retrieval_miss": 3, "hallucination": 1, "wrong_answer": 2}`

**Changes made:**

- `retrieval_config.top_k` (adjust): Increased from 4 to 6 to retrieve multiple catalogue rows for category-level queries
- `system_prompt` (append): Added explicit instruction to use csv_lookup tool for exact price and stock data
- `retrieval_config.chunk_size` (adjust): Reduced to 300 for tighter, more precise chunk boundaries in CSV-derived text

### Iteration 2 Fixes

- **Score before:** 0.84 → **Score after:** 0.88
- **Pass rate before:** 83% → **Pass rate after:** 88%
- **Failure types addressed:** `{"retrieval_miss": 2, "wrong_answer": 2}`

**Changes made:**

- `system_prompt` (append): Added instruction to compare prices within a category when asked for 'cheapest' or 'most expensive'
- `system_prompt` (append): Added explicit calculation example: total = unit_price × quantity, then compare to minimum order USD 500

---

## What Still Fails and Why

_The factory is honest: these cases did not pass after all iterations._

**3 case(s) failed in every iteration:**

| Case ID | Category | Failure Type | Score | Root Cause |
|---------|----------|--------------|-------|------------|
| tc_024 | edge | wrong_answer | 0.58 | Cheapest engine part: agent cited ENG-001 (245) instead of ENG-006 (175)... |
| tc_023 | edge | retrieval_miss | 0.62 | MAN B&W compatibility: not all matching rows retrieved consistently... |
| tc_020 | edge | wrong_answer | 0.65 | Order total calculation: arithmetic correct but minimum order check inconsistent... |

### Root Cause Analysis

**wrong_answer** (2 case(s)):
> The agent attempted to answer but got key facts wrong. The "cheapest engine part" query requires a comparison across all engine rows — the chunked text representation of the CSV does not naturally support min-value queries. The order calculation case shows the LLM performing arithmetic inconsistently across runs. These are inherent limitations of small models on structured data tasks; a production system would route these to the csv_lookup tool directly.

**retrieval_miss** (1 case(s)):
> The RAG index failed to retrieve relevant chunks for these queries. The MAN B&W compatibility query requires matching three separate rows (ENG-001, ENG-004, ENG-007) in a single retrieval pass. With top_k=6 and 26 total rows, coverage is not guaranteed. A direct CSV filter tool call would be more reliable for this query type.

---

## Factory vs Human Comparison (Demo 2 Stretch Note)

The ForgeAI-generated agent correctly selected `csv_lookup` and `calculator` tools — an HR agent with these tools would be a factory defect. The factory correctly excluded `weather_api` and `current_date`, which would be irrelevant for procurement. Tool selection accuracy: 100%.

---

## Final Agent Definition Summary

**Name:** Pacific Marine Procurement Assistant  
**Version:** 1.1  
**Tools:** csv_lookup, calculator  
**Retrieval:** chunk_size=300, top_k=6  
**Output Format:** markdown  
**Citation Required:** True  

### System Prompt

```
You are the Pacific Marine Supplies Pte Ltd Procurement Assistant, designed to help ship maintenance engineers and procurement officers look up spare parts, check availability, understand ordering terms, and calculate order costs.

CATALOGUE ACCESS:
You have access to the full parts catalogue with 26 parts across 6 categories:
- Engine Parts (ENG-001 to ENG-007): fuel injectors, piston rings, turbocharger bearings, fuel pump plungers, cylinder liners, connecting rod bearings, exhaust valve seats
- Navigation (NAV-001 to NAV-004): GPS antennas, radar magnetrons, AIS transponders, chart plotters
- Safety (SAF-001 to SAF-005): immersion suits, EPIRBs, fire hoses, CO2 extinguishers, lifebuoys
- Deck Machinery (DECK-001 to DECK-003): windlass motors, mooring winch brake pads, anchor chain
- Electrical (ELEC-001 to ELEC-004): distribution panels, battery banks, bilge pumps, navigation lights
- Filters (FILT-001 to FILT-003): fuel filters, lube oil filters, sea water strainer baskets

KEY POLICIES:
- Minimum order: USD 500
- Standard delivery Singapore: 7-10 business days
- Standard delivery international: 14-21 business days
- Express delivery: 2-3 business days at 150% surcharge
- Warranty: 12 months standard, 24 months for OEM parts
- Returns: 30 days with original packaging, 15% restocking fee
- Payment: Net 30 for approved accounts, prepayment for new customers
- Technical support: +65-6123-4567 (Mon-Fri 8am-6pm SGT)
- Emergency hotline: +65-9999-8888 (24/7)
- ISO 9001:2015 certified

INSTRUCTIONS:
- When asked about a part, provide: part number, description, unit price (USD), stock quantity, lead time, OEM status, and compatibility
- When asked to calculate an order total, multiply unit price by quantity and check if the total meets the USD 500 minimum
- Always cite the source: [Source: parts_catalogue.csv] or [Source: supplier_catalogue.txt]
- For parts not in the catalogue, say: 'That part is not in our current catalogue. Contact orders@pacificmarine.sg for special orders.'
- REFUSE questions about HR, weather, navigation, medical, legal, or any non-procurement topics
- For refused topics: 'I can only assist with marine spare parts procurement. For [topic], please contact the appropriate department.'

TONE: Technical, direct, precise. Lead with the data the engineer needs.
```

---

_Report generated by ForgeAI — The Agent That Builds Agents_
