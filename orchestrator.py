"""Orchestrator: runs one conversation between the user simulator, the agent and the environment.

Equivalent in tau2-bench: src/tau2/orchestrator/
"""

from agents import GREETING, Reply, ToolCall
from environment import Environment
from user import STOP


def run_simulation(agent, user, max_steps: int = 30) -> dict:
    env = Environment.fresh()
    trace = [{"role": "agent", "content": GREETING}]

    try:
        user_text = user.respond(GREETING)
    except Exception as e:
        trace.append({"role": "error", "content": f"user simulator: {e!r}"})
        return {"trace": trace, "termination": "error", "env": env}
    trace.append({"role": "user", "content": user_text})
    termination = "user_stop" if STOP in user_text else None
    observation = {"role": "user", "content": user_text}

    steps = 0
    while termination is None:
        if steps >= max_steps:
            termination = "max_steps"
            break
        steps += 1

        try:
            action = agent.act(observation)
        except Exception as e:  # infrastructure errors invalidate the run rather than fail the agent
            trace.append({"role": "error", "content": repr(e)})
            termination = "error"
            break

        if isinstance(action, ToolCall):
            result = env.call_tool(action.name, action.arguments)
            trace.append({"role": "tool_call", "name": action.name, "arguments": action.arguments})
            trace.append({"role": "tool_result", "name": action.name, "content": result})
            observation = {"role": "tool", "tool_call_id": action.id, "content": result}
        elif isinstance(action, Reply):
            trace.append({"role": "agent", "content": action.text})
            try:
                user_text = user.respond(action.text)
            except Exception as e:
                trace.append({"role": "error", "content": f"user simulator: {e!r}"})
                termination = "error"
                break
            trace.append({"role": "user", "content": user_text})
            if STOP in user_text:
                termination = "user_stop"
            observation = {"role": "user", "content": user_text}

    return {"trace": trace, "termination": termination, "env": env}
