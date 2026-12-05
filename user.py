"""User simulators that play the customer.

- LLMUser:      an LLM given the task's hidden instructions. Realistic, but adds its own variance.
- ScriptedUser: sends the opening message, then stops. No LLM required; used for baselines.

Equivalent in tau2-bench: src/tau2/user/
"""

STOP = "###STOP###"


class LLMUser:
    def __init__(self, task: dict, model: str):
        self.model = model
        self.messages = [{
            "role": "system",
            "content": (
                "You are a customer chatting with a shop's support agent.\n"
                f"Your situation and goal (keep this private, reveal details only when needed):\n{task['user_instructions']}\n\n"
                "Rules: write short, natural messages, one at a time. Don't invent details beyond your situation. "
                f"When your goal is achieved, or clearly can't be achieved, reply with exactly {STOP}"
            ),
        }]

    def respond(self, agent_text: str) -> str:
        from llm import completion

        # Roles are inverted: the agent's messages are "user" turns for the simulator.
        self.messages.append({"role": "user", "content": agent_text})
        response = completion(self.model, self.messages)
        text = response.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": text})
        return text


class ScriptedUser:
    def __init__(self, task: dict):
        self.lines = [task["opening_message"]]

    def respond(self, agent_text: str) -> str:
        return self.lines.pop(0) if self.lines else STOP
