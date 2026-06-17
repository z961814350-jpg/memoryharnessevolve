#!/usr/bin/env python
# coding=utf-8

"""Filesystem-backed candidate archive for MemoryHarnessEvolve."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .failed_lessons import FailedLessonsStore


@dataclass
class CandidateManifest:
    candidate_id: str
    parent_candidate: Optional[str]
    provider_name: str
    created_at: str
    status: str = "created"
    library_policy: str = "unknown"
    scores: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperienceStore:
    def __init__(self, run_root: Path | str):
        self.run_root = Path(run_root)
        self.experience_root = self.run_root / "experience"
        self.candidates_root = self.experience_root / "candidates"
        self.selection_root = self.experience_root / "selection"
        self.failed_lessons = FailedLessonsStore(self.experience_root / "failed_lessons")
        self.index_path = self.experience_root / "index.json"
        for path in [self.experience_root, self.candidates_root, self.selection_root]:
            path.mkdir(parents=True, exist_ok=True)

    def candidate_dir(self, candidate_id: str) -> Path:
        return self.candidates_root / candidate_id

    def create_candidate(self, candidate_id: str, provider_name: str, parent_candidate: Optional[str] = None) -> Path:
        candidate_dir = self.candidate_dir(candidate_id)
        for child in ["code", "evals", "traces", "diagnostics", "memory_library/snapshot"]:
            (candidate_dir / child).mkdir(parents=True, exist_ok=True)
        manifest = CandidateManifest(
            candidate_id=candidate_id,
            parent_candidate=parent_candidate,
            provider_name=provider_name,
            created_at=datetime.now().isoformat(),
        )
        self.write_candidate_manifest(candidate_id, manifest.to_dict())
        self.rebuild_index()
        return candidate_dir

    def write_candidate_manifest(self, candidate_id: str, manifest: Dict[str, Any]) -> Path:
        path = self.candidate_dir(candidate_id) / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        return path

    def read_candidate_manifest(self, candidate_id: str) -> Dict[str, Any]:
        with (self.candidate_dir(candidate_id) / "manifest.json").open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def update_candidate(self, candidate_id: str, **updates: Any) -> Dict[str, Any]:
        manifest = self.read_candidate_manifest(candidate_id)
        manifest.update(updates)
        self.write_candidate_manifest(candidate_id, manifest)
        self.rebuild_index()
        return manifest

    def write_json(self, candidate_id: str, relative_path: str, payload: Dict[str, Any]) -> Path:
        path = self.candidate_dir(candidate_id) / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        return path

    def write_text(self, candidate_id: str, relative_path: str, text: str) -> Path:
        path = self.candidate_dir(candidate_id) / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def snapshot_files(self, candidate_id: str, workspace: Path | str, files: Iterable[str]) -> List[str]:
        workspace = Path(workspace)
        copied: List[str] = []
        for file_path in files:
            source = workspace / file_path
            if not source.exists() or not source.is_file():
                continue
            target = self.candidate_dir(candidate_id) / "code" / file_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(file_path)
        return copied

    def collect_git_diff(self, candidate_id: str, workspace: Path | str) -> Dict[str, str]:
        workspace = Path(workspace)
        diagnostics = self.candidate_dir(candidate_id) / "diagnostics"
        diagnostics.mkdir(parents=True, exist_ok=True)
        diff = subprocess.run(
            ["git", "diff", "--", "MemEvolve", "EvolveLab"],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout
        names = subprocess.run(
            ["git", "diff", "--name-only", "--", "MemEvolve", "EvolveLab"],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout
        diff_path = diagnostics / "diff.patch"
        files_path = diagnostics / "files_touched.txt"
        diff_path.write_text(diff, encoding="utf-8")
        files_path.write_text(names, encoding="utf-8")
        return {"diff": str(diff_path), "files_touched": str(files_path)}

    def rebuild_index(self) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        for manifest_path in sorted(self.candidates_root.glob("*/manifest.json")):
            with manifest_path.open("r", encoding="utf-8") as handle:
                candidates.append(json.load(handle))
        index = {
            "run_root": str(self.run_root),
            "updated_at": datetime.now().isoformat(),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "failed_lessons_index": str(self.failed_lessons.index_path),
        }
        with self.index_path.open("w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=2)
        return index

