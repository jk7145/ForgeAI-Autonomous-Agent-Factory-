"""Verify optimizer fix handles list vs dict responses from small models."""
import json, sys
sys.path.insert(0, '.')
from forgeai.pipeline.optimizer import _extract_optimizer_json
from forgeai.pipeline.generator import AgentDefinition

agent_data = json.loads(open('runs/live_demo_hr2/agent_definition_v1.json').read())
agent = AgentDefinition(**agent_data)

# Case 1: Small model returns a list (wrong)
list_raw = '[{"field": "system_prompt", "change_type": "append", "rationale": "fix", "addresses_cases": ["tc_001"]}]'
r1 = _extract_optimizer_json(list_raw, agent)
assert r1 == {}, f"Expected empty dict, got {r1}"
print("Case 1 PASS: list response -> empty dict (triggers manual fallback)")

# Case 2: Correct full wrapper
wrapper = json.dumps({"updated_agent_definition": agent_data, "changes_made": []})
r2 = _extract_optimizer_json(wrapper, agent)
assert r2.get("agent_name"), f"Expected agent_name, got {r2}"
print("Case 2 PASS: full wrapper -> agent dict extracted")

# Case 3: Direct agent dict
r3 = _extract_optimizer_json(json.dumps(agent_data), agent)
assert r3.get("agent_name"), f"Expected agent_name, got {r3}"
print("Case 3 PASS: direct agent dict -> extracted")

print("\nAll optimizer fix tests PASSED")
