#!/usr/bin/env python
# coding=utf-8

"""Failed patch lesson storage.

Mini-batch failures are first-class training signals.  They are stored in a
deterministic JSONL log and an index that Codex must read before proposing the
next patch.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class FailedPatchLesson:
    lesson_id: str
    candidate_id: str
    parent_candidate: str
    timestamp: str
    mini_batch_task_ids: List[str]
    target_failure_modes: List[str]
    patch_summary: str
    files_changed: List[str]
    parent_score: float
    candidate_score: float
    delta: float
    why_failed: str
    do_not_repeat: str
    possible_next_direction: str
    evidence_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FailedLessonsStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lessons_path = self.root / "failed_patch_lessons.jsonl"
        self.index_path = self.root / "failed_patch_index.json"

    def load_lessons(self) -> List[Dict[str, Any]]:
        if not self.lessons_path.exists():
            return []
        lessons: List[Dict[str, Any]] = []
        with self.lessons_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    lessons.append(json.loads(line))
        return lessons

    def next_lesson_id(self) -> str:
        return f"fail_{len(self.load_lessons()):06d}"

    def append_lesson(
        self,
        candidate_id: str,
        parent_candidate: str,
        mini_batch_task_ids: List[str],
        parent_score: float,
        candidate_score: float,
        patch_summary: str,
        files_changed: List[str],
        target_failure_modes: Optional[List[str]] = None,
        why_failed: Optional[str] = None,
        do_not_repeat: Optional[str] = None,
        possible_next_direction: Optional[str] = None,
        evidence_paths: Optional[List[str]] = None,
    ) -> FailedPatchLesson:
        delta = candidate_score - parent_score
        lesson = FailedPatchLesson(
            lesson_id=self.next_lesson_id(),
            candidate_id=candidate_id,
            parent_candidate=parent_candidate,
            timestamp=datetime.now().isoformat(),
            mini_batch_task_ids=mini_batch_task_ids,
            target_failure_modes=target_failure_modes or ["mini_batch_regression_or_tie"],
            patch_summary=patch_summary,
            files_changed=files_changed,
            parent_score=parent_score,
            candidate_score=candidate_score,
            delta=delta,
            why_failed=why_failed or "Candidate did not strictly outperform the unmodified parent on the same mini-batch.",
            do_not_repeat=do_not_repeat or "Do not repeat this patch direction without a materially different mechanism or evidence.",
            possible_next_direction=possible_next_direction or "Inspect traces for memory-specific failures before proposing another patch.",
            evidence_paths=evidence_paths or [],
        )
        with self.lessons_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(lesson.to_dict(), ensure_ascii=False) + "\n")
        self.rebuild_index()
        return lesson

    def rebuild_index(self) -> Dict[str, Any]:
        lessons = self.load_lessons()
        index: Dict[str, Any] = {
            "count": len(lessons),
            "by_failure_mode": {},
            "by_file": {},
            "by_parent_candidate": {},
            "recent": [lesson.get("lesson_id") for lesson in lessons[-10:]],
        }
        for lesson in lessons:
            for mode in lesson.get("target_failure_modes", []):
                index["by_failure_mode"].setdefault(mode, []).append(lesson["lesson_id"])
            for file_path in lesson.get("files_changed", []):
                index["by_file"].setdefault(file_path, []).append(lesson["lesson_id"])
            index["by_parent_candidate"].setdefault(lesson.get("parent_candidate", "unknown"), []).append(lesson["lesson_id"])
        with self.index_path.open("w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=2)
        return index

