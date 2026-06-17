#!/usr/bin/env python
# coding=utf-8

"""Rule-based memory design linter."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List


REQUIRED_MEMORY_FIELDS = {"content", "memory_type", "condition", "confidence"}
FORBIDDEN_CONTENT_PATTERNS = [
    r"final\s*answer",
    r"gold(en)?\s*answer",
    r"task_id\s*[:=]",
    r"benchmark",
]


@dataclass
class LintFinding:
    severity: str
    file: str
    message: str


@dataclass
class LintReport:
    passed: bool
    findings: List[LintFinding] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "findings": [finding.__dict__ for finding in self.findings],
        }


class MemoryDesignLinter:
    """Deterministic checks for memory-specific design hazards."""

    def lint_files(self, files: Iterable[Path | str]) -> LintReport:
        findings: List[LintFinding] = []
        for raw_path in files:
            path = Path(raw_path)
            if not path.exists() or path.suffix != ".py":
                continue
            text = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                findings.append(LintFinding("error", str(path), f"syntax error: {exc}"))
                continue

            class_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
            if path.name.endswith("_provider.py") and not any(name.endswith("Provider") for name in class_names):
                findings.append(LintFinding("error", str(path), "provider file must define a Provider class"))

            if "def provide_memory" in text and "def take_in_memory" not in text:
                findings.append(LintFinding("error", str(path), "memory provider must implement take_in_memory"))
            if "def take_in_memory" in text and "def provide_memory" not in text:
                findings.append(LintFinding("error", str(path), "memory provider must implement provide_memory"))

            lowered = text.lower()
            for pattern in FORBIDDEN_CONTENT_PATTERNS:
                if re.search(pattern, lowered):
                    findings.append(LintFinding("warning", str(path), f"review memory answer-leak pattern: {pattern}"))

            if "confidence" not in lowered and "take_in_memory" in lowered:
                findings.append(LintFinding("warning", str(path), "ingested memories should include/update confidence"))
            if "top_k" in lowered and not re.search(r"min\s*\(", lowered):
                findings.append(LintFinding("warning", str(path), "top_k should be capped to protect prompt budget"))

        passed = not any(finding.severity == "error" for finding in findings)
        return LintReport(passed=passed, findings=findings)

