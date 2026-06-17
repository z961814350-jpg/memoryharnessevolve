#!/usr/bin/env python
# coding=utf-8

"""Deterministic diff audit for Codex proposer changes."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .policy import CodexPolicy, is_allowed


@dataclass
class AuditFinding:
    severity: str
    message: str


@dataclass
class AuditReport:
    passed: bool
    changed_files: List[str]
    findings: List[AuditFinding] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "changed_files": self.changed_files,
            "findings": [finding.__dict__ for finding in self.findings],
        }


class ChangeAuditor:
    def __init__(self, workspace: Path | str, policy: CodexPolicy):
        self.workspace = Path(workspace)
        self.policy = policy

    @staticmethod
    def is_generated_cache(path: str) -> bool:
        return "__pycache__/" in path or path.endswith((".pyc", ".pyo"))

    def changed_files(self) -> List[str]:
        diff_result = subprocess.run(
            ["git", "diff", "--name-only", "--", "MemEvolve", "EvolveLab"],
            cwd=self.workspace,
            text=True,
            capture_output=True,
            check=False,
        )
        files = [line.strip() for line in diff_result.stdout.splitlines() if line.strip()]

        untracked_result = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "MemEvolve", "EvolveLab"],
            cwd=self.workspace,
            text=True,
            capture_output=True,
            check=False,
        )
        files.extend(line.strip() for line in untracked_result.stdout.splitlines() if line.strip())
        files = [path for path in files if not self.is_generated_cache(path)]
        return sorted(set(files))

    def audit(self) -> AuditReport:
        files = self.changed_files()
        findings: List[AuditFinding] = []
        if len(files) > self.policy.max_files_changed:
            findings.append(AuditFinding("error", f"too many files changed: {len(files)} > {self.policy.max_files_changed}"))
        for file_path in files:
            if not is_allowed(file_path, self.policy.allowed_write_paths, self.policy.forbidden_write_paths):
                findings.append(AuditFinding("error", f"write path is not allowed: {file_path}"))

        diff = subprocess.run(
            ["git", "diff", "--numstat", "--", "MemEvolve", "EvolveLab"],
            cwd=self.workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout
        provider_added = 0
        framework_added = 0
        for line in diff.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            added_text, _, path = parts
            try:
                added = int(added_text)
            except ValueError:
                added = 0
            if path.startswith("EvolveLab/providers/"):
                provider_added += added
            else:
                framework_added += added
        if provider_added > self.policy.max_provider_added_lines:
            findings.append(AuditFinding("error", f"provider added lines exceed budget: {provider_added}"))
        if framework_added > self.policy.max_framework_added_lines:
            findings.append(AuditFinding("error", f"framework added lines exceed budget: {framework_added}"))

        return AuditReport(passed=not any(f.severity == "error" for f in findings), changed_files=files, findings=findings)
