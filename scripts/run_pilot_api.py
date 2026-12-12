"""Quick smoke test for OpenAI-compatible API reasoning models configured in .env."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))

MODELS = [
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "claude-haiku-4-5-20251001",
    "gpt-5.4-mini",
]

for m in MODELS:
    try:
        resp = client.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": "Does 12+7=19? Answer yes or no."}],
            max_tokens=128,
            temperature=0.0,
        )
        msg = resp.choices[0].message
        extra = getattr(msg, "model_extra", None) or {}
        rc = getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning") or ""
        content = msg.content or ""
        print(f"OK  {m:28s} | content={content[:60]!r} | has_reasoning={bool(rc)} ({len(rc)} chars)")
    except Exception as e:
        print(f"ERR {m:28s} | {str(e)[:120]}")
