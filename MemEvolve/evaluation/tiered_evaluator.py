#!/usr/bin/env python
# coding=utf-8

"""Tiered evaluator for MemoryHarnessEvolve.

It intentionally keeps each gate explicit:

- initial validation baseline
- smoke
- feedback mini-batch comparison against parent
- unified validation
- final held-out test
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from MemEvolve.evaluation.eval_sets import GAIASplitManager


@dataclass(frozen=True)
class EvalResult:
    name: str
    task_ids: List[str]
    score: float
    total: int
    correct: int
    result_path: str
    task_scores: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "task_ids": self.task_ids,
            "score": self.score,
            "total": self.total,
            "correct": self.correct,
            "result_path": self.result_path,
            "task_scores": self.task_scores,
        }


class TieredEvaluator:
    def __init__(
        self,
        workspace: Path | str,
        split_path: Path | str,
        judge_model: Optional[str] = None,
        max_steps: int = 40,
    ):
        self.workspace = Path(workspace)
        self.split_path = Path(split_path)
        self.split = GAIASplitManager.load_split(self.split_path)
        self.manager = GAIASplitManager(self.split.source_metadata)
        self.records = self.manager.records_by_task_id()
        self.judge_model = judge_model or os.getenv("DEFAULT_JUDGE_MODEL", "gpt-4.1-mini")
        self.max_steps = max_steps
        self.task_timeout_sec = int(os.getenv("GAIA_TASK_TIMEOUT_SEC", "1200"))

    def one_based_indices(self, task_ids: Iterable[str]) -> List[int]:
        return [int(self.records[task_id]["_one_based_index"]) for task_id in task_ids]

    def sample_mini_batch(self, iteration: int, size: Optional[int] = None) -> List[str]:
        size = size or self.split.mini_batch_size
        task_ids = self.split.feedback_task_ids
        if not task_ids:
            return []
        start = (iteration * size) % len(task_ids)
        batch = [task_ids[(start + offset) % len(task_ids)] for offset in range(size)]
        return batch

    def run_task_set(
        self,
        provider_name: Optional[str],
        task_ids: List[str],
        output_dir: Path | str,
        name: str,
        dry_run: bool = False,
    ) -> EvalResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if dry_run:
            result_path = output_dir / "result.json"
            task_scores = {task_id: 0.0 for task_id in task_ids}
            result = EvalResult(name, task_ids, 0.0, len(task_ids), 0, str(result_path), task_scores)
            result_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            return result

        runner_logs = output_dir / "runner_logs"
        runner_logs.mkdir(parents=True, exist_ok=True)
        existing = self._existing_task_ids(output_dir)
        for task_id, one_based_index in zip(task_ids, self.one_based_indices(task_ids)):
            if task_id in existing:
                continue
            self._run_single_task(provider_name, task_id, one_based_index, output_dir, runner_logs)
            existing = self._existing_task_ids(output_dir)
        return self.summarize_results(output_dir, task_ids, name)

    def _existing_task_ids(self, output_dir: Path) -> set[str]:
        existing: set[str] = set()
        for path in output_dir.glob("*.json"):
            if path.name == "result.json":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            task_id = data.get("task_id")
            if task_id:
                existing.add(task_id)
        return existing

    def _run_single_task(
        self,
        provider_name: Optional[str],
        task_id: str,
        one_based_index: int,
        output_dir: Path,
        runner_logs: Path,
    ) -> None:
        outfile = output_dir / "results.jsonl"
        cmd = [
            sys.executable,
            str(self.workspace / "run_flash_searcher_mm_gaia.py"),
            "--infile",
            str(self.workspace / self.split.source_metadata),
            "--outfile",
            str(outfile),
            "--task_indices",
            str(one_based_index),
            "--concurrency",
            "1",
            "--max_steps",
            str(self.max_steps),
            "--judge_model",
            self.judge_model,
            "--direct_output_dir",
            str(output_dir),
        ]
        if provider_name:
            cmd.extend(["--memory_provider", provider_name])

        stdout_path = runner_logs / f"{one_based_index}_stdout.log"
        stderr_path = runner_logs / f"{one_based_index}_stderr.log"
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
                completed = subprocess.run(
                    cmd,
                    cwd=self.workspace,
                    text=True,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    check=False,
                    timeout=self.task_timeout_sec,
                    start_new_session=True,
                )
            if completed.returncode != 0 and task_id not in self._existing_task_ids(output_dir):
                self._write_failed_task(output_dir, task_id, one_based_index, "runner_error", f"returncode={completed.returncode}")
        except subprocess.TimeoutExpired as exc:
            stdout_path.write_text(self._decode_timeout_output(exc.stdout), encoding="utf-8")
            stderr_path.write_text(self._decode_timeout_output(exc.stderr), encoding="utf-8")
            self._write_failed_task(
                output_dir,
                task_id,
                one_based_index,
                "timeout",
                f"single task exceeded GAIA_TASK_TIMEOUT_SEC={self.task_timeout_sec}",
            )

    def _write_failed_task(
        self,
        output_dir: Path,
        task_id: str,
        one_based_index: int,
        status: str,
        message: str,
    ) -> None:
        record = self.records[task_id]
        result = {
            "agent_result": None,
            "judgement": "incorrect",
            "task_id": task_id,
            "item_index": record.get("_global_index", one_based_index - 1),
            "level": record.get("Level", "unknown"),
            "question": record.get("Question", ""),
            "full_query": record.get("Question", ""),
            "golden_answer": record.get("Final answer"),
            "status": status,
            "error": message,
            "metrics": {"elapsed_time": self.task_timeout_sec, "timeout": True},
            "created_at": datetime.now().isoformat(),
        }
        index = result["item_index"]
        (output_dir / f"{index}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    def _decode_timeout_output(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def summarize_results(self, output_dir: Path | str, task_ids: List[str], name: str) -> EvalResult:
        output_dir = Path(output_dir)
        result_files = sorted(path for path in output_dir.glob("*.json") if path.name != "result.json")
        rows: List[Dict[str, Any]] = []
        if (output_dir / "results.jsonl").exists():
            with (output_dir / "results.jsonl").open("r", encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
        for path in result_files:
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        by_task: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            task_id = row.get("task_id")
            if task_id:
                by_task[task_id] = row
        task_scores = {}
        correct = 0
        for task_id in task_ids:
            row = by_task.get(task_id, {})
            is_correct = str(row.get("judgement", "")).strip().lower() == "correct"
            task_scores[task_id] = 1.0 if is_correct else 0.0
            correct += 1 if is_correct else 0
        score = float(correct)
        result_path = output_dir / "result.json"
        result = EvalResult(name, task_ids, score, len(task_ids), correct, str(result_path), task_scores)
        result_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def mini_batch_passed(self, parent: EvalResult, candidate: EvalResult) -> bool:
        return candidate.score > parent.score
