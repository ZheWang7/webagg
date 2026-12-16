"""Diagnose the LLM call: which model is configured, what the API answers,
and which similar models this key can use.

    python scripts/probe_llm.py

Touches nothing in the experiment. Never prints the key."""
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webaggs import config                          # noqa: E402 (loads .env)


def main() -> None:
    key = os.environ.get(config.OPENAI_API_KEY_ENV, "")
    h = {"Authorization": f"Bearer {key}"}
    print("configured model:", config.LLM_MODEL)
    print("WEBAGG_LLM_MODEL in the environment:",
          os.environ.get("WEBAGG_LLM_MODEL", "(not set)"))
    r = requests.post(
        "https://api.openai.com/v1/chat/completions", headers=h, timeout=90,
        json={"model": config.LLM_MODEL,
              "messages": [{"role": "user",
                            "content": 'Reply with the JSON {"ok": true}'}],
              "response_format": {"type": "json_object"}})
    print("chat call:", r.status_code, r.text[:500].replace("\n", " "))
    m = requests.get("https://api.openai.com/v1/models", headers=h, timeout=60)
    print("model list:", m.status_code)
    if m.ok:
        ids = sorted(x["id"] for x in m.json().get("data", []))
        print("  models with 'mini' or 'gpt-5':",
              [i for i in ids if "mini" in i or "gpt-5" in i][:60])
    else:
        print(" ", m.text[:300].replace("\n", " "))


if __name__ == "__main__":
    main()
