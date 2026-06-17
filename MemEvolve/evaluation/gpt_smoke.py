#!/usr/bin/env python
# coding=utf-8

"""Small GPT smoke test using the shared .env configuration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny GPT API smoke test")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    workspace = Path(args.workspace)
    load_dotenv(workspace / ".env", override=True)
    model = os.getenv("DEFAULT_MODEL") or os.getenv("ANALYSIS_MODEL") or os.getenv("GENERATION_MODEL") or "gpt-5"
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE"))
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a concise test responder."},
            {"role": "user", "content": "Reply with exactly: memory-harness-ok"},
        ],
        temperature=0,
        max_tokens=16,
    )
    content = response.choices[0].message.content.strip()
    result = {"model": model, "content": content, "passed": content == "memory-harness-ok"}
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

