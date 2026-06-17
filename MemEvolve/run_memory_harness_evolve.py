#!/usr/bin/env python
# coding=utf-8

"""CLI entry for the MemoryHarnessEvolve MVP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from MemEvolve.core.harness_evolver import MemoryHarnessEvolver


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MemoryHarnessEvolve MVP")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--provider", default="lightweight_memory")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-codex", action="store_true", help="Actually invoke `codex exec` for proposal iterations")
    parser.add_argument("--run-final-test", action="store_true", help="Evaluate the selected best candidate on held-out GAIA Level-3 after evolution")
    args = parser.parse_args()

    load_dotenv(Path(args.workspace) / ".env", override=True)
    evolver = MemoryHarnessEvolver(
        workspace=args.workspace,
        run_id=args.run_id,
        provider_name=args.provider,
        max_iterations=args.max_iterations,
        dry_run=args.dry_run,
    )
    if args.iterations:
        result = evolver.run_loop(
            args.iterations,
            validation_limit=args.validation_limit,
            run_codex=args.run_codex,
            run_final_test=args.run_final_test,
        )
    else:
        result = evolver.run_mvp(validation_limit=args.validation_limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
