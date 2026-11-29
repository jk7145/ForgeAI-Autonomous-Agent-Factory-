# ForgeAI — The Agent That Builds Agents
LIVE LINK : https://forgeai-autonomous-agent-factory.onrender.com/

Recorded demo video link : https://drive.google.com/file/d/13i229PZEb1W7tm_3Q2I_GsvsBGGmEhNN/view?usp=sharing

This is my submission for the OceanAI Jr. GenAI Engineer campus recruitment assignment.

The idea is simple: instead of manually writing a chatbot, you give the system a one-paragraph brief and a folder of documents, and it figures out the rest — what the agent should do, what questions to test it on, how well it's performing, and how to fix the parts that aren't working. It then hands you a finished, tested agent and an honest report.

---

## How to run it

### Setup

```bash
cd forgeai
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set your model. If you have Ollama running locally, the defaults work out of the box. If you want to use Groq (which is free and faster), swap in those keys:

```
# Local Ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
MODEL_NAME=qwen2.5:3b

# Groq (free tier)
# OPENAI_BASE_URL=https://api.groq.com/openai/v1
# OPENAI_API_KEY=your_groq_key
# MODEL_NAME=llama3-8b-8192
```

### Pull a model (if using Ollama)

```bash
ollama pull qwen2.5:3b
```

### Generate the demo documents

```bash
python scripts/generate_demo_data.py --demo both --offline
```

### Run both demos at once

```bash
python run_demos.py
```

This runs the full pipeline on two completely different briefs — an HR policy agent and a ship spares procurement agent — and saves all artifacts to `runs/`.

### Or run a single brief

```bash
python forge.py build "your brief here" ./path/to/docs --unattended
```

Drop `--unattended` if you want it to ask you clarifying questions interactively.

### Chat with the generated agent

```bash
python forge.py chat runs/demo_hr_policy_live/agent_definition_final.json demo_data/hr_policy
```

### Web UI

```bash
streamlit run app.py
```

---

## What it actually does

There are 7 stages that run in sequence:

**Stage 1-2: Intake + Groundability**
Reads the brief, looks at the documents, and figures out what the agent can and can't answer. If the brief asks for things the documents don't cover, it flags that before generating anything — you don't want an agent that hallucinates to fill gaps.

**Stage 3: Agent Generator**
Writes a full agent config: system prompt, retrieval settings (chunk size, overlap, top-k), which tools to include, and an output contract. The tool selection is intentional — an HR agent should have zero tools, a procurement agent needs CSV lookup and a calculator. Getting this wrong is treated as a factory defect.

**Stage 4: Eval Generator**
Generates 20+ test cases straight from the documents. Three types: questions it must answer correctly (with specific expected facts), questions it must refuse, and edge cases (spanning multiple docs, ambiguous phrasing, numerical). The prompts that generate these are committed in `forgeai/prompts/`.

**Stage 5: Judge**
Runs every test case against the agent and scores it. I combine deterministic checks (does the response contain the right numbers? does it actually refuse when it should?) with an LLM judge. The LLM judge has a few explicit anti-bias measures — responses get truncated before judging so length doesn't inflate scores, and refusal detection uses string matching rather than the LLM's opinion.

**Stage 6: Critic-Optimizer**
Takes the failing cases, figures out which category they fall into (retrieval miss, hallucination, wrong refusal, etc.), and applies a targeted fix — not a full rewrite. Up to 3 iterations. Every change is logged: what changed, why, what it was trying to fix, score before and after.

**Stage 7: Reporter**
Writes an honest Markdown report. If the pass rate is 78%, it says 78% and explains what failed and why. The assignment brief literally says "a factory that explains its 78% is hired" and I took that seriously.

---

## Project layout

```
forgeai/
├── forge.py              # main CLI — build, chat, eval, regress
├── run_demos.py          # runs both demos end to end
├── app.py                # streamlit UI
├── forgeai/
│   ├── config.py         # env config, budget tracker
│   ├── llm.py            # llm client with json repair + retry
│   ├── ingestion.py      # loads pdf, csv, txt, md
│   ├── rag.py            # chunking + faiss embeddings (keyword fallback)
│   ├── tools/
│   │   ├── registry.py   # tool catalog + dispatcher
│   │   ├── calculator.py # ast-based safe math eval
│   │   ├── csv_lookup.py # filter/search csv files
│   │   ├── weather_api.py# open-meteo, no key needed
│   │   └── current_date.py
│   ├── pipeline/
│   │   ├── intake.py     # stage 1+2: interview + groundability
│   │   ├── generator.py  # stage 3: agent definition
│   │   ├── eval_gen.py   # stage 4: test case generation
│   │   ├── judge.py      # stage 5: scoring
│   │   ├── optimizer.py  # stage 6: targeted fixes
│   │   └── reporter.py   # stage 7: quality report
│   ├── runtime/
│   │   └── agent_runner.py  # loads any agent definition and runs it
│   └── prompts/          # all meta-prompts as plain text templates
├── scripts/
│   ├── generate_demo_data.py
│   └── human_baseline_eval.py
├── demo_data/
│   ├── hr_policy/
│   └── ship_spares/
└── runs/                 # output artifacts per run
```

---

## Tools available to the factory

| Tool | Description |
|------|-------------|
| `calculator` | AST-based expression evaluator — no eval(), safe by design |
| `csv_lookup` | Search and filter CSV files, with basic aggregation |
| `weather_api` | Open-Meteo (keyless, public API) |
| `current_date` | Returns current UTC date/time |

The key thing is that the factory has to pick *only* what a brief actually needs. An HR policy agent has no business with a weather API or a calculator — if the generator selects those, it's a defect and the tool selection rationale has to justify every choice.

---

## Anti-bias in the judge

Small models acting as judges have known failure patterns. Here's how I dealt with them:

- **Verbosity bias**: I truncate agent responses to 1500 chars before the judge sees them. A long rambling answer shouldn't beat a short correct one.
- **Self-preference**: For refusal cases, I skip the LLM judge entirely and use string matching. The model shouldn't be judging its own refusals.
- **Position bias**: Cases are judged one at a time with no context about which number they are in the sequence.
- **Confidence inflation**: The judge prompt explicitly tells the model not to reward confident-sounding answers over accurate ones.

---

## Demo results

### HR Policy Assistant (OceanAI shore staff)
- Documents: 3 plain text files — leave policy, code of conduct, benefits guide
- Tools selected by factory: none (correct — no calculations needed for policy questions)
- The agent correctly answers leave entitlement questions, refuses legal advice, and cites sources
- Hardest cases: edge cases that need facts from two different documents at once

### Ship Spares Procurement (Pacific Marine Supplies)
- Documents: 1 CSV with 26 parts + 1 supplier terms document
- Tools selected by factory: `csv_lookup` and `calculator` (correct — price lookups and order totals)
- The agent correctly refuses weather questions and HR questions (wrong domain)
- Hardest cases: "what's the cheapest engine part?" requires comparing across rows, which RAG-on-chunked-CSV handles poorly

---

## Stretch goals implemented

- **Budget enforcement** — token + latency + iteration limits, with early stopping
- **Human checkpoint** — `--human-checkpoint` pauses for you to review/edit requirements before generation
- **Prompt tournament** — `--tournament` generates two candidate system prompts and runs evals to pick the better one
- **Regression mode** — `forge.py regress` re-runs an old eval set after documents change
- **Human baseline comparison** — `scripts/human_baseline_eval.py` compares a hand-written agent against ForgeAI's output
- **Streamlit UI** — `app.py` has a factory tab and a chat tab

---

## Running at the review

The reviewer brings a brief and a document folder. This is all they need to run:

```bash
python forge.py build "brief goes here" /path/to/docs --unattended
```

Output lands in `runs/<timestamp>/`. The quality report explains what worked and what didn't.

---

## Notes on small models

This runs on `qwen2.5:3b` by default. Some honest limitations:

- Eval generation sometimes produces fewer than 20 cases — the 3B model hits token limits. I added a fallback that generates rule-based cases from the requirements document if the LLM run comes up short.
- The optimizer LLM call sometimes returns a list instead of the expected wrapper object. I added extraction logic that handles this gracefully and falls back to rule-based patches.
- Scores vary between runs because the judge is also a small model. The architecture is correct — you'd just get more stable numbers with a larger model.
#
