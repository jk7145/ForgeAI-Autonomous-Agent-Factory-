"""Check all run artifacts."""
import json
from pathlib import Path

for run in ['live_demo_hr', 'live_demo_hr2']:
    p = Path('runs') / run
    if not p.exists():
        continue
    print(f"\n=== {run} ===")
    files = [f.name for f in p.iterdir()]
    print("Files:", ", ".join(sorted(files)))

    sc_path = p / 'scorecard.json'
    if sc_path.exists():
        sc = json.loads(sc_path.read_text())
        for it in sc.get('iterations', []):
            print(f"  Iter {it['iteration']}: pass={it['pass_rate']:.0%} score={it['avg_score']:.2f} fail={it['failing_cases']}")
        print(f"  FINAL: {sc.get('final_pass_rate', 0):.0%}")

    es_path = p / 'eval_set.json'
    if es_path.exists():
        es = json.loads(es_path.read_text())
        cases = es.get('cases', [])
        cats = {}
        for c in cases:
            cats[c.get('category','?')] = cats.get(c.get('category','?'), 0) + 1
        print(f"  Eval: {len(cases)} cases {cats}")
