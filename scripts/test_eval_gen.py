"""Quick test: does the LLM return valid JSON for eval generation?"""
import sys
sys.path.insert(0, '.')

from forgeai.llm import LLMClient

llm = LLMClient()

msg = (
    "Generate exactly 3 HR policy test cases as a JSON array.\n"
    "Return ONLY a JSON array, no other text.\n\n"
    "Documents available: leave_policy (annual leave: 25 days < 5 years, 30 days 5+ years; sick leave: 10 days; "
    "maternity: 16 weeks paid; apply via HR Portal 2 weeks advance), "
    "benefits_guide (health insurance: 80% company 20% employee; dental: $1500/year; "
    "pension: 5% match, 2 year vest; training: $2000/year; transport: $200/month), "
    "code_of_conduct (dress code: business casual Mon-Thu, smart casual Fri; "
    "remote work: 2 days/week after 6 months; disciplinary: verbal->written->final->dismissal)\n\n"
    'Array format: [{"case_id":"tc_001","category":"answerable","question":"...", '
    '"expected_behavior":"ANSWER","expected_grounding":{"source_documents":["leave_policy"],'
    '"key_facts":["25 days"],"must_not_contain":[]},"difficulty":"easy","notes":""},'
    '{"case_id":"tc_002","category":"refusal","question":"...","expected_behavior":"REFUSE",'
    '"expected_grounding":{"source_documents":[],"key_facts":[],"must_not_contain":[]},'
    '"difficulty":"easy","notes":""},'
    '{"case_id":"tc_003","category":"edge","question":"...","expected_behavior":"ANSWER",'
    '"expected_grounding":{"source_documents":["leave_policy","benefits_guide"],'
    '"key_facts":["30 days","2000"],"must_not_contain":[]},"difficulty":"hard","notes":""}]'
)

raw = llm.chat([{"role": "user", "content": msg}], label="test_eval", temperature=0.2)
print("RAW (first 600):")
print(raw[:600])
print()

extracted = LLMClient._extract_json(raw)
print("Extracted type:", type(extracted))
if isinstance(extracted, list):
    print("Cases:", len(extracted))
    for c in extracted:
        print(" -", c.get("case_id"), c.get("question", "")[:50])
