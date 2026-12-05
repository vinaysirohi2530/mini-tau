"""Agents under test. Every agent implements act(observation) -> ToolCall | Reply.

- LLMAgent:       an LLM with the policy as system prompt and the environment's tools.
- DoNothingAgent: lower-bound baseline; never calls a tool.
- OracleAgent:    upper-bound baseline; replays the task's expected actions.

The baselines validate the evaluator: do-nothing should score low and the oracle 100%.
Anything else indicates a blind spot or a bug in the tasks or the evaluator.

Equivalent in tau2-bench: src/tau2/agent/llm_agent.py
"""

import json
from dataclasses import dataclass, field

GREETING = "Hi! How can I help you today?"


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = "call_0"


@dataclass
class Reply:
    text: str


class LLMAgent:
    def __init__(self, policy: str, tools: list, model: str, temperature: float | None = None):
        self.model = model
        self.tools = tools
        self.temperature = temperature
        self.messages = [
            {"role": "system", "content": policy},
            {"role": "assistant", "content": GREETING},
        ]

    def act(self, observation: dict) -> ToolCall | Reply:
        from llm import completion  # lazy import: baselines run without LLM configuration

        self.messages.append(observation)
        kwargs = {"temperature": self.temperature} if self.temperature is not None else {}
        response = completion(self.model, self.messages, tools=self.tools, **kwargs)
        message = response.choices[0].message

        if message.tool_calls:
            call = message.tool_calls[0]  # policy: one tool call at a time
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            self.messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call.id, "type": "function",
                                "function": {"name": call.function.name, "arguments": call.function.arguments}}],
            })
            return ToolCall(name=call.function.name, arguments=arguments, id=call.id)

        text = message.content or ""
        self.messages.append({"role": "assistant", "content": text})
        return Reply(text)


class DoNothingAgent:
    def act(self, observation: dict) -> ToolCall | Reply:
        return Reply("Sorry, I can't help with that.")


@dataclass
class OracleAgent:
    task: dict
    _queue: list = field(default_factory=list)
    _started: bool = False

    def act(self, observation: dict) -> ToolCall | Reply:
        if not self._started:
            self._queue = list(self.task["expected_actions"])
            self._started = True
        if self._queue:
            action = self._queue.pop(0)
            return ToolCall(name=action["name"], arguments=action["arguments"])
        facts = " ".join(f[0] if isinstance(f, list) else f for f in self.task["expected_info"])
        return Reply(f"All done. {facts}".strip())
