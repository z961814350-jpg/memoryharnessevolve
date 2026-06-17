#!/usr/bin/env python
# coding=utf-8

"""Codex CLI wrapper for bounded memory-system proposal."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from .policy import CodexPolicy


class CodexProposer:
    def __init__(self, workspace: Path | str, model: Optional[str] = None, timeout_sec: int = 1800):
        self.workspace = Path(workspace)
        self.model = model or os.getenv("CODEX_PROPOSER_MODEL", os.getenv("DEFAULT_MODEL", "gpt-5"))
        self.timeout_sec = timeout_sec

    def render_request(self, policy: CodexPolicy, prompt_template_path: Path | str, output_path: Path | str) -> Path:
        prompt_template = Path(prompt_template_path).read_text(encoding="utf-8")
        experience_root = Path(policy.experience_root)
        parent_candidate_dir = experience_root / "candidates" / policy.parent_candidate
        candidate_dir = experience_root / "candidates" / policy.candidate_id
        format_values = {
            "workspace": "the current candidate worktree; do not inspect the original repository root unless explicitly needed",
            "experience_root": policy.experience_root,
            "gaia_split_path": policy.gaia_split_path,
            "parent_library_snapshot": str(parent_candidate_dir / "memory_library"),
            "candidate_id": policy.candidate_id,
            "parent_candidate": policy.parent_candidate,
            "parent_selection_reason": "Pareto-selected current best parent from the validation frontier summary.",
            "pareto_frontier_summary": str(experience_root / "selection" / "pareto_summary.json"),
            "validation_instance_best_tasks_for_parent": str(parent_candidate_dir / "evals" / "validation" / "result.json"),
            "failed_patch_lessons_index": str(experience_root / "failed_lessons" / "failed_patch_index.json"),
            "policy_path": f"{policy.candidate_id}_policy.json",
            "candidate_diagnostics_dir": str(candidate_dir / "diagnostics"),
            "objective": "Improve the memory subsystem with a minimal, auditable, non-cheating patch that can beat the parent on the selected D_feedback mini-batch.",
            "max_self_fix_attempts": policy.max_self_fix_attempts,
        }
        prompt = prompt_template
        for key, value in format_values.items():
            prompt = prompt.replace("{" + key + "}", str(value))
        text = f"""{prompt}

## Exploration Scope Clarification

- Your current working directory is the candidate worktree and should be treated as the code workspace.
- Prefer relative paths inside the candidate worktree for code inspection and edits.
- The original repository root may be large; do not run broad `find`, `rg`, or `ls` over it.
- Read only the explicit experience artifacts listed above plus the current mini-batch result files.
- Do not inspect validation gold answers or test answers.

## Current Candidate Policy

Policy JSON path: `{policy.candidate_id}_policy.json`

```json
{policy.to_json() if hasattr(policy, "to_json") else __import__("json").dumps(policy.to_dict(), ensure_ascii=False, indent=2)}
```

You must write diagnostics under:
`{policy.experience_root}/candidates/{policy.candidate_id}/diagnostics/`
"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        return output_path

    def run(self, request_path: Path | str, worktree: Optional[Path | str] = None) -> subprocess.CompletedProcess:
        request_text = Path(request_path).read_text(encoding="utf-8")
        cwd = Path(worktree) if worktree else self.workspace
        cmd = [
            "codex",
            "exec",
            "--cd",
            str(cwd),
            "--dangerously-bypass-approvals-and-sandbox",
            "--model",
            self.model,
            "-",
        ]
        stdout_path = cwd / ".codex_proposer_stdout.log"
        stderr_path = cwd / ".codex_proposer_stderr.log"
        with tempfile.TemporaryFile("w+", encoding="utf-8") as stdin_file:
            stdin_file.write(request_text)
            stdin_file.seek(0)
            with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
                try:
                    completed = subprocess.run(
                        cmd,
                        stdin=stdin_file,
                        stdout=stdout_handle,
                        stderr=stderr_handle,
                        text=True,
                        timeout=self.timeout_sec,
                        check=False,
                        start_new_session=True,
                    )
                except subprocess.TimeoutExpired as exc:
                    return subprocess.CompletedProcess(cmd, 124, stdout=stdout_path.read_text(encoding="utf-8", errors="replace"), stderr=f"Codex proposer timed out after {self.timeout_sec}s\n{exc}")
        return subprocess.CompletedProcess(
            cmd,
            completed.returncode,
            stdout=stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else "",
            stderr=stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else "",
        )

    def create_candidate_workspace(self, run_root: Path | str, candidate_id: str) -> Path:
        target = Path(run_root) / "workspaces" / candidate_id
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        for name in ["MemEvolve", "EvolveLab", "FlashOAgents", "scripts", "model_eval", "storage"]:
            source = self.workspace / name
            if source.exists():
                shutil.copytree(source, target / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        for name in [
            "run_flash_searcher_mm_gaia.py",
            "run_flash_searcher_mm_xbench.py",
            "base_agent.py",
            "eval_utils.py",
            "lasj.py",
            "utils.py",
            "requirements.txt",
            "README.md",
            ".env",
        ]:
            source = self.workspace / name
            if source.exists() and source.is_file():
                shutil.copy2(source, target / name)
        data_link = target / "data"
        if not data_link.exists():
            data_link.symlink_to(self.workspace / "data", target_is_directory=True)
        subprocess.run(["git", "init"], cwd=target, text=True, capture_output=True, check=False)
        subprocess.run(["git", "config", "user.email", "memory-harness-evolve@example.local"], cwd=target, text=True, capture_output=True, check=False)
        subprocess.run(["git", "config", "user.name", "MemoryHarnessEvolve"], cwd=target, text=True, capture_output=True, check=False)
        subprocess.run(["git", "add", "MemEvolve", "EvolveLab", "FlashOAgents", "scripts", "model_eval", "*.py", "requirements.txt", "README.md"], cwd=target, text=True, capture_output=True, check=False)
        subprocess.run(["git", "commit", "-m", "candidate baseline"], cwd=target, text=True, capture_output=True, check=False)
        return target
