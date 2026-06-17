#!/usr/bin/env python
# coding=utf-8
"""Run GAIA Level-1 replay one task at a time with resume support."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--provider", default="lightweight_memory")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--sleep-between", type=float, default=2.0)
    parser.add_argument("--start-level-index", type=int, default=1)
    parser.add_argument("--end-level-index", type=int, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    metadata = root / "data/gaia/validation/metadata.jsonl"
    output_root = root / "runs" / args.run_id / "trajectory_replay" / "l1_by_task"
    output_root.mkdir(parents=True, exist_ok=True)
    logs_root = root / "runs" / args.run_id / "logs" / "l1_by_task"
    logs_root.mkdir(parents=True, exist_ok=True)
    status_path = root / "runs" / args.run_id / "trajectory_replay" / "l1_by_task_status.jsonl"

    level1 = []
    for global_idx, record in enumerate(read_jsonl(metadata), start=1):
        if str(record.get("Level", "")).strip() == "1":
            level1.append((len(level1) + 1, global_idx, record.get("task_id")))

    selected = [row for row in level1 if row[0] >= args.start_level_index]
    if args.end_level_index is not None:
        selected = [row for row in selected if row[0] <= args.end_level_index]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["DEFAULT_MODEL"] = args.model
    env["DEFAULT_JUDGE_MODEL"] = args.judge_model or args.model
    env["CODEX_PROPOSER_MODEL"] = args.model

    print(json.dumps({
        "event": "start",
        "run_id": args.run_id,
        "tasks": len(selected),
        "model": args.model,
        "judge_model": env["DEFAULT_JUDGE_MODEL"],
        "provider": args.provider,
        "started_at": datetime.now().isoformat(),
    }, ensure_ascii=False), flush=True)

    for level_idx, global_idx, task_id in selected:
        task_dir = output_root / f"level1_{level_idx:03d}_global_{global_idx:03d}"
        done_marker = task_dir / "DONE"
        result_jsonl = task_dir / "results.jsonl"
        if done_marker.exists() and result_jsonl.exists() and result_jsonl.stat().st_size > 0:
            print(json.dumps({"event": "skip", "level_index": level_idx, "global_index": global_idx, "task_id": task_id}, ensure_ascii=False), flush=True)
            continue

        task_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = logs_root / f"level1_{level_idx:03d}.stdout.log"
        stderr_path = logs_root / f"level1_{level_idx:03d}.stderr.log"
        cmd = [
            sys.executable,
            "run_flash_searcher_mm_gaia.py",
            "--infile",
            "data/gaia/validation/metadata.jsonl",
            "--outfile",
            str(result_jsonl),
            "--task_indices",
            f"[level1]{level_idx}",
            "--memory_provider",
            args.provider,
            "--concurrency",
            "1",
            "--max_steps",
            str(args.max_steps),
            "--judge_model",
            env["DEFAULT_JUDGE_MODEL"],
            "--direct_output_dir",
            str(task_dir),
        ]
        start = time.time()
        print(json.dumps({"event": "task_start", "level_index": level_idx, "global_index": global_idx, "task_id": task_id, "cmd": cmd}, ensure_ascii=False), flush=True)
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(cmd, cwd=root, env=env, stdout=stdout, stderr=stderr, text=True, check=False)
        elapsed = time.time() - start
        status = {
            "event": "task_done",
            "timestamp": datetime.now().isoformat(),
            "level_index": level_idx,
            "global_index": global_idx,
            "task_id": task_id,
            "returncode": completed.returncode,
            "elapsed_sec": elapsed,
            "task_dir": str(task_dir),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        }
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(status, ensure_ascii=False) + "\n")
        print(json.dumps(status, ensure_ascii=False), flush=True)
        if completed.returncode == 0 and result_jsonl.exists() and result_jsonl.stat().st_size > 0:
            done_marker.write_text(datetime.now().isoformat(), encoding="utf-8")
        else:
            (task_dir / "FAILED").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(args.sleep_between)

    print(json.dumps({"event": "finished", "run_id": args.run_id, "finished_at": datetime.now().isoformat()}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
