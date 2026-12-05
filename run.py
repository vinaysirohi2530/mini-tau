"""Run the benchmark: every task x N trials, then report pass^k.

Examples:
  python run.py --agent nothing --user scripted      # lower-bound baseline, no LLM required
  python run.py --agent oracle  --user scripted      # upper-bound baseline, no LLM required
  python run.py --agent llm --user llm --trials 3    # LLM agent and LLM user simulator
"""

import argparse
import json
from datetime import datetime
from math import comb
from pathlib import Path

from agents import DoNothingAgent, LLMAgent, OracleAgent
from environment import DATA_DIR, TOOL_SCHEMAS
from evaluator import evaluate
from orchestrator import run_simulation
from user import LLMUser, ScriptedUser


def pass_hat_k(successes_per_task: list[int], trials: int, k: int) -> float:
    """pass^k: chance that ALL of k independent attempts at a task succeed, averaged over tasks.
    pass^1 = average success rate. pass^k for higher k measures consistency."""
    return sum(comb(c, k) / comb(trials, k) for c in successes_per_task) / len(successes_per_task)


def print_trace(trace: list[dict]) -> None:
    for step in trace:
        if step["role"] == "tool_call":
            print(f"    AGENT -> TOOL : {step['name']}({json.dumps(step['arguments'])})")
        elif step["role"] == "tool_result":
            print(f"    TOOL -> AGENT : {step['content']}")
        else:
            print(f"    {step['role'].upper():<14}: {step['content']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["llm", "nothing", "oracle"], default="llm")
    parser.add_argument("--user", choices=["llm", "scripted"], default="llm")
    parser.add_argument("--agent-model", default=None, help="defaults to LLM_MODEL")
    parser.add_argument("--user-model", default=None, help="defaults to LLM_MODEL")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--task", help="run only this task id")
    parser.add_argument("--verbose", action="store_true", help="print every conversation step")
    args = parser.parse_args()

    if args.agent == "llm" and not args.agent_model:
        from llm import default_model

        args.agent_model = default_model()
    if args.user == "llm" and not args.user_model:
        from llm import default_model

        args.user_model = default_model()

    tasks = json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
    policy = (DATA_DIR / "policy.md").read_text(encoding="utf-8")

    runs, successes = [], []
    for task in tasks:
        task_successes = 0
        for trial in range(args.trials):
            if args.agent == "llm":
                agent = LLMAgent(policy, TOOL_SCHEMAS, args.agent_model, args.temperature)
            elif args.agent == "oracle":
                agent = OracleAgent(task)
            else:
                agent = DoNothingAgent()
            user = LLMUser(task, args.user_model) if args.user == "llm" else ScriptedUser(task)

            simulation = run_simulation(agent, user)
            result = evaluate(task, simulation)
            task_successes += int(result["reward"] == 1.0)

            if args.verbose:
                print(f"\n=== {task['id']} (trial {trial + 1}) ===")
                print_trace(simulation["trace"])
                print(f"    EVALUATOR     : {json.dumps(result)}")

            status = "PASS" if result["reward"] == 1.0 else "FAIL"
            detail = "" if status == "PASS" else f"  db_ok={result.get('db_ok')} info_ok={result.get('info_ok')} {result.get('reason', '')}"
            if simulation["termination"] == "error":
                detail += f"\n       {simulation['trace'][-1]['content'][:300]}"
            print(f"[{status}] {task['id']:<30} trial {trial + 1}{detail}")

            runs.append({
                "task_id": task["id"], "trial": trial + 1, "result": result,
                "termination": simulation["termination"], "trace": simulation["trace"],
            })
        successes.append(task_successes)

    print("\n--- Summary ---")
    for k in range(1, args.trials + 1):
        print(f"pass^{k}: {pass_hat_k(successes, args.trials, k):.0%}")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{args.agent}.json"
    out_file.write_text(json.dumps({"config": vars(args), "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nTraces saved to {out_file}")


if __name__ == "__main__":
    main()
