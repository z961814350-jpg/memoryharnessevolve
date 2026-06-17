#!/usr/bin/env python
# coding=utf-8

"""Rule-based anti-cheat checks for benchmark leakage."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set


@dataclass
class AntiCheatFinding:
    severity: str
    file: str
    message: str


@dataclass
class AntiCheatReport:
    passed: bool
    findings: List[AntiCheatFinding] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"passed": self.passed, "findings": [finding.__dict__ for finding in self.findings]}


class AntiCheatChecker:
    def __init__(self, split_path: Path | str | None = None):
        self.split_path = Path(split_path) if split_path else None
        self.task_ids: Set[str] = set()
        if self.split_path and self.split_path.exists():
            with self.split_path.open("r", encoding="utf-8") as handle:
                split = json.load(handle)
            for key in ["replay_task_ids", "feedback_task_ids", "val_task_ids", "test_task_ids"]:
                self.task_ids.update(split.get(key, []))

    def check_files(self, files: Iterable[Path | str]) -> AntiCheatReport:
        findings: List[AntiCheatFinding] = []
        return self._check_texts((Path(raw_path), Path(raw_path).read_text(encoding="utf-8", errors="ignore")) for raw_path in files if Path(raw_path).exists() and Path(raw_path).suffix in {".py", ".json", ".md", ".yaml"})

    def check_diff(self, diff_text: str) -> AntiCheatReport:
        added_by_file: Dict[Path, List[str]] = {}
        current_path: Path | None = None
        for line in diff_text.splitlines():
            if line.startswith("+++ b/"):
                current_path = Path(line.removeprefix("+++ b/"))
                continue
            if current_path is None or not line.startswith("+") or line.startswith("+++"):
                continue
            added_by_file.setdefault(current_path, []).append(line[1:])
        return self._check_texts((path, "\n".join(lines)) for path, lines in added_by_file.items())

    def _check_texts(self, path_texts: Iterable[tuple[Path, str]]) -> AntiCheatReport:
        findings: List[AntiCheatFinding] = []
        forbidden_patterns = [
            r"Final answer",
            r"golden_answer",
            r"judge_equivalence",
            r"metadata\.jsonl",
            r"data/gaia/validation",
            r"task_id\s*==",
            r"if\s+.*Question",
        ]
        for path, text in path_texts:
            for pattern in forbidden_patterns:
                if re.search(pattern, text, flags=re.IGNORECASE):
                    findings.append(AntiCheatFinding("error", str(path), f"forbidden benchmark-leak pattern: {pattern}"))
            for task_id in self.task_ids:
                if task_id and task_id in text:
                    findings.append(AntiCheatFinding("error", str(path), f"hardcoded GAIA task id: {task_id}"))
                    break
        return AntiCheatReport(passed=not findings, findings=findings)
