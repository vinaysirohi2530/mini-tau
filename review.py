"""Prepare a results file for error analysis.

Writes two files next to the results file:
  <name>_review.md   every run as a readable transcript, with the task's hidden goal and the evaluator's verdict
  <name>_labels.csv  one row per run; you fill in the label columns while reading

Usage:
  python review.py                         # latest results file
  python review.py results/<file>.json
"""

import csv
import json
import sys
from pathlib import Path

from environment import DATA_DIR

RESULTS_DIR = Path(__file__).parent / "results"
LABEL_COLUMNS = ["run_id", "task_id", "trial", "evaluator", "my_verdict", "first_problem", "failure_mode", "blame"]


def latest_results_file() -> Path:
    files = sorted(p for p in RESULTS_DIR.glob("*.json"))
    if not files:
        raise SystemExit("No results files found. Run run.py first.")
    return files[-1]


def format_step(step: dict) -> str:
    role = step["role"]
    if role == "tool_call":
        return f"- 🔧 **AGENT → TOOL** `{step['name']}({json.dumps(step['arguments'])})`"
    if role == "tool_result":
        return f"- 📦 **TOOL → AGENT** `{step['content']}`"
    if role == "agent":
        return f"- 🤖 **AGENT:** {step['content']}"
    if role == "user":
        return f"- 🧑 **USER:** {step['content']}"
    return f"- ⚠️ **{role.upper()}:** {step['content']}"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_results_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))}
    config = data["config"]

    def who(kind: str) -> str:
        model = config.get(f"{kind}_model")
        return f"`{config.get(kind)}`" + (f" ({model})" if model else "")

    lines = [
        f"# Review: {path.name}",
        "",
        f"Agent: {who('agent')} · User: {who('user')} · Trials: {config.get('trials')}",
        "",
        "For each run, decide your own verdict before reading the evaluator line, then fill in the CSV:",
        "your verdict (GOOD/BAD), the **first** thing that went wrong, and who is to blame.",
        "",
    ]
    rows = []
    for n, run in enumerate(data["runs"], start=1):
        run_id = f"R{n:02d}"
        result = run["result"]
        verdict = "PASS" if result.get("reward") == 1.0 else "FAIL"
        task = tasks.get(run["task_id"], {})

        lines += [
            "---",
            # The verdict is shown only at the end of each run, so it doesn't bias your own judgement.
            f"## {run_id} · {run['task_id']} · trial {run['trial']}",
            "",
            f"> **Hidden goal:** {task.get('user_instructions', '(task not found)')}",
            f"> **Expected actions:** `{json.dumps(task.get('expected_actions'))}`",
            f"> **Expected info:** `{json.dumps(task.get('expected_info'))}`",
            "",
        ]
        lines += [format_step(s) for s in run["trace"]]
        lines += ["", f"**Evaluator: {verdict}** · `{json.dumps(result)}` · termination: `{run['termination']}`", ""]

        rows.append({"run_id": run_id, "task_id": run["task_id"], "trial": run["trial"], "evaluator": verdict})

    review_path = path.with_name(f"{path.stem}_review.md")
    review_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Transcripts: {review_path}")

    labels_path = path.with_name(f"{path.stem}_labels.csv")
    if labels_path.exists():
        print(f"Labels file already exists, not overwritten: {labels_path}")
    else:
        with labels_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Labels:      {labels_path}")


if __name__ == "__main__":
    main()
