"""Evaluator: decides pass/fail for one conversation.

Two checks, multiplied together (either failing fails the task):
1. Database check: replay the task's expected actions on a fresh database and compare that
   gold end state with the agent's end state. This grades what the agent did, not what it
   said; any path that reaches the same end state passes.
2. Info check: the agent must state each required fact. A fact is a string or a list of
   acceptable phrasings. Matching is by substring; tau2-bench uses an LLM judge instead,
   because substring matching is brittle.

Equivalent in tau2-bench: src/tau2/evaluator/evaluator_env.py and evaluator_communicate.py
"""

from environment import Environment


def _normalize(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def evaluate(task: dict, simulation: dict) -> dict:
    if simulation["termination"] != "user_stop":
        return {"reward": 0.0, "reason": f"conversation did not finish ({simulation['termination']})"}

    gold = Environment.fresh()
    for action in task["expected_actions"]:
        gold.call_tool(action["name"], action["arguments"])
    db_ok = gold.state_hash() == simulation["env"].state_hash()

    agent_said = _normalize(" ".join(t["content"] for t in simulation["trace"] if t["role"] == "agent"))
    missing_info = [
        fact for fact in task["expected_info"]
        if not any(_normalize(alt) in agent_said for alt in (fact if isinstance(fact, list) else [fact]))
    ]
    info_ok = not missing_info

    diff = {
        order_id: {"expected": gold.db["orders"][order_id], "actual": simulation["env"].db["orders"][order_id]}
        for order_id in gold.db["orders"]
        if gold.db["orders"][order_id] != simulation["env"].db["orders"][order_id]
    }

    return {
        "reward": 1.0 if (db_ok and info_ok) else 0.0,
        "db_ok": db_ok,
        "info_ok": info_ok,
        "missing_info": missing_info,
        "db_diff": diff,
    }
