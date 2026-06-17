#!/usr/bin/env python
# coding=utf-8

"""Pareto-style candidate selection on validation score matrices."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


def _task_scores(candidate: Dict[str, Any]) -> Dict[str, float]:
    scores = candidate.get("scores", {})
    validation = scores.get("validation", {})
    if isinstance(validation.get("task_scores"), dict):
        return {str(k): float(v) for k, v in validation["task_scores"].items()}
    return {}


def dominates(left: Dict[str, float], right: Dict[str, float]) -> bool:
    common = sorted(set(left) & set(right))
    if not common:
        return False
    no_worse = all(left[task_id] >= right[task_id] for task_id in common)
    strictly_better = any(left[task_id] > right[task_id] for task_id in common)
    return no_worse and strictly_better


class ParetoSelector:
    def __init__(self, seed: int = 20260615):
        self.random = random.Random(seed)

    def frontier(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scored = [candidate for candidate in candidates if _task_scores(candidate)]
        frontier: List[Dict[str, Any]] = []
        for candidate in scored:
            candidate_scores = _task_scores(candidate)
            if not any(dominates(_task_scores(other), candidate_scores) for other in scored if other is not candidate):
                frontier.append(candidate)
        return frontier

    def instance_wise_best(self, candidates: List[Dict[str, Any]]) -> List[str]:
        best_ids = set()
        all_task_ids = sorted({task_id for candidate in candidates for task_id in _task_scores(candidate)})
        for task_id in all_task_ids:
            best_score = None
            best_candidate = None
            for candidate in candidates:
                score = _task_scores(candidate).get(task_id)
                if score is not None and (best_score is None or score > best_score):
                    best_score = score
                    best_candidate = candidate
            if best_candidate:
                best_ids.add(best_candidate["candidate_id"])
        return sorted(best_ids)

    def select_parent(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        frontier = self.frontier(candidates)
        if frontier:
            return self.random.choice(frontier)
        if not candidates:
            raise ValueError("No candidates available for parent selection")
        return candidates[-1]

    def select_winner(self, candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        scored = [candidate for candidate in candidates if _task_scores(candidate)]
        if not scored:
            return None
        return max(scored, key=lambda candidate: sum(_task_scores(candidate).values()))

    def write_summary(self, candidates: List[Dict[str, Any]], output_path: Path | str) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frontier = self.frontier(candidates)
        winner = self.select_winner(candidates)
        payload = {
            "frontier_candidate_ids": [candidate["candidate_id"] for candidate in frontier],
            "instance_wise_best_candidate_ids": self.instance_wise_best(candidates),
            "winner_candidate_id": winner.get("candidate_id") if winner else None,
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        return output_path

