# mini-tau

A minimal, from-scratch implementation of the evaluation approach used by [τ²-bench](https://github.com/sierra-research/tau2-bench), for learning how tool-using agents are evaluated.

**Core idea:** a simulated customer chats with an agent. When the conversation ends, the evaluator checks whether the **database** is in the expected state. The agent is graded on what it **did**, not on what it **said**.

## Components

| File | Role | Equivalent in τ²-bench |
|---|---|---|
| `data/db.json`, `environment.py` | **Environment:** a small shop database (users, products with variants, orders) and the tools that read and modify it | `domains/retail/` |
| `data/policy.md` | **Policy:** the rules the agent must follow (its system prompt) | `retail/policy.md` |
| `data/tasks.json` | **Tasks:** the user's hidden goal, the expected actions, and the facts the agent must state | `retail/tasks.json` |
| `agents.py` | **Agents under test:** an LLM agent and two baselines (do-nothing, oracle) | `agent/` |
| `user.py` | **User simulator:** an LLM playing the customer, or a scripted user | `user/` |
| `orchestrator.py` | Runs one conversation between user, agent and environment | `orchestrator/` |
| `evaluator.py` | **Scoring:** database check × required-information check | `evaluator/` |
| `llm.py` | LLM access via LiteLLM | — |
| `run.py` | Runs every task × N trials, reports pass^k, saves traces | `tau2 run` |
| `review.py` | Turns a results file into readable transcripts and a labels sheet, for error analysis | `tau2 view` |

## How it works

```
tasks.json ──► user simulator (hidden goal) ◄──chat──► agent (policy + tools)
                                                          │ tool calls
                                                          ▼
                                                     environment (db)
                                                          │ conversation ends
                                                          ▼
   evaluator: replay the expected actions on a fresh db → compare with the agent's db
              + check that the agent stated the required facts
              → reward = 1 only if both checks pass
```

1. `run.py` loads the tasks and the policy, and creates an agent and a user simulator for each task and trial.
2. `orchestrator.py` loads a fresh copy of `db.json` and runs the conversation. Tool calls go to the environment and their results go back to the agent. Text replies go to the user simulator. The conversation ends when the user sends `###STOP###`.
3. `evaluator.py` builds the expected end state by replaying the task's expected actions on another fresh copy of the database, compares the two databases, and checks the required facts.
4. `run.py` prints pass^k and saves every trace to `results/`.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then edit .env
```

Configuration (`.env` or environment variables):

| Variable | Description |
|---|---|
| `LLM_MODEL` | Default model for the agent and the user simulator, in [LiteLLM format](https://docs.litellm.ai/docs/providers) (e.g. `gpt-4o-mini`, `anthropic/claude-sonnet-4-5`) |
| Provider key, e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | The API key for your model's provider |

## Usage

```bash
# Baselines (no LLM required): validate the evaluator before evaluating an agent
python run.py --agent nothing --user scripted
python run.py --agent oracle  --user scripted

# LLM agent with an LLM user simulator
python run.py --agent llm --user llm --trials 3

# A single task, printing every step of the conversation
python run.py --agent llm --user llm --task ask_price --verbose
```

| Option | Description |
|---|---|
| `--agent {llm,nothing,oracle}` | Agent under test |
| `--user {llm,scripted}` | User simulator |
| `--agent-model`, `--user-model` | Override `LLM_MODEL` |
| `--trials N` | Attempts per task; pass^k is reported for k = 1…N |
| `--task ID` | Run a single task |
| `--temperature T` | Agent sampling temperature |
| `--verbose` | Print each conversation and its evaluation |

Traces are written to `results/<timestamp>_<agent>.json`.

For error analysis, `python review.py [results/<file>.json]` (defaults to the latest file) writes every run as a readable transcript (`<file>_review.md`) and a labels sheet to fill in while reading (`<file>_labels.csv`). Each transcript shows the evaluator's verdict only at the end, so you judge the conversation yourself first. An existing labels file is never overwritten.


## Metrics

**pass^k** is the probability that *all* k independent attempts at a task succeed, averaged over tasks. pass^1 is the average success rate. The gap between pass^1 and pass^k measures how consistent the agent is.

## What the baselines show

| Baseline | Score | Lesson |
|---|---|---|
| Do-nothing agent | 20% | It passes `cancel_delivered_order`, whose correct outcome is "no change". A do-nothing baseline shows how much of a score requires no work. |
| Oracle agent | 100% | It never authenticates the user or asks for confirmation, both required by the policy, yet scores full marks. Outcome-only evaluation cannot detect process violations. |

## Writing tasks

Each task in `data/tasks.json` has:

| Field | Description |
|---|---|
| `id` | Unique task name |
| `user_instructions` | The user's hidden goal and what they know. Include how to respond to confirmation requests. |
| `opening_message` | First message (used by the scripted user) |
| `expected_actions` | Write actions that produce the expected end state. Use `[]` if nothing should change. |
| `expected_info` | Facts the agent must state. Each entry is a string or a list of acceptable phrasings. |

Before attributing a failure to the agent, check that the task is solvable:
- the expected actions succeed on a fresh database;
- every ID in the expected actions can be found with the read tools, starting only from what the user knows;
- every required fact exists in data the agent can reach;
- tool descriptions and the policy contain no real IDs from `db.json`.

## Exercises

1. Run both baselines and read the traces in `results/`.
2. Run the LLM agent with `--trials 3` and compare pass^1 with pass^3.
3. Error analysis: run `python review.py`, then for each run (failed *and* passed) write one sentence describing the first thing that went wrong, then group the sentences into failure modes.
4. Add a task the policy forbids, e.g. exchanging a T-shirt for a mug.
5. Add a process check to `evaluator.py`: did the agent authenticate the user before any write, and did the user confirm each write? The oracle should now fail.
6. Change the user-simulator model and measure how much the score changes.

## Relation to τ²-bench

Each component maps to a part of τ²-bench (see the table above). τ²-bench adds many more tasks per domain, richer databases, an LLM judge for required information, multiple domains, voice, and many robustness fixes.

τ²-bench is developed by Sierra Research and released under the MIT license. mini-tau is an independent, simplified reimplementation for educational purposes and contains no τ²-bench code.

## License

MIT, see [LICENSE](LICENSE).
