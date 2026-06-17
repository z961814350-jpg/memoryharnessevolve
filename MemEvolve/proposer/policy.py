#!/usr/bin/env python
# coding=utf-8

"""Codex proposer policy model and path checks."""

from __future__ import annotations

import fnmatch
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass
class CodexPolicy:
    candidate_id: str
    parent_candidate: str
    workspace: str
    experience_root: str
    gaia_split_path: str
    mini_batch_size: int = 3
    training_feedback_visible: bool = True
    validation_answers_visible_to_codex: bool = False
    test_answers_visible_to_codex: bool = False
    allowed_read_paths: List[str] = field(default_factory=lambda: [
        "MemEvolve/**",
        "EvolveLab/base_memory.py",
        "EvolveLab/memory_types.py",
        "EvolveLab/config.py",
        "EvolveLab/providers/**",
        "runs/**/experience/**",
        "runs/**/splits/gaia_split.json",
    ])
    allowed_write_paths: List[str] = field(default_factory=lambda: [
        "MemEvolve/**",
        "EvolveLab/providers/*_provider.py",
        "EvolveLab/memory_types.py",
        "EvolveLab/config.py",
        "runs/**/experience/**",
    ])
    forbidden_write_paths: List[str] = field(default_factory=lambda: [
        ".env",
        "data/**",
        "**/*judge*",
        "runs/**/splits/gaia_split.json",
    ])
    max_files_changed: int = 5
    max_provider_added_lines: int = 800
    max_framework_added_lines: int = 300
    max_self_fix_attempts: int = 2

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
        return path


def is_allowed(path: str, allowed: Iterable[str], forbidden: Iterable[str]) -> bool:
    normalized = path.lstrip("./")
    if any(fnmatch.fnmatch(normalized, pattern) for pattern in forbidden):
        return False
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in allowed)

