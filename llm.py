"""LLM access via LiteLLM. Configuration is read from environment variables or a local .env file:

  LLM_MODEL         default model for the agent and the user simulator, in LiteLLM format (e.g. gpt-4o-mini)
  <PROVIDER>_KEY    the provider's standard key variable, e.g. OPENAI_API_KEY or ANTHROPIC_API_KEY
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


def default_model() -> str:
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise SystemExit("LLM_MODEL is not set in .env (or pass --agent-model / --user-model).")
    return model


def completion(model: str, messages: list, **kwargs):
    import litellm

    return litellm.completion(model=model, messages=messages, **kwargs)
