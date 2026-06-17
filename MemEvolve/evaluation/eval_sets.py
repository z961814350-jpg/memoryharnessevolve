#!/usr/bin/env python
# coding=utf-8

"""GAIA split management for MemoryHarnessEvolve.

The split follows ``MEMORY_HARNESS_OPTIMIZATION_PLAN.md``:

- Level-1 -> replay cold-start corpus.
- Level-2 -> feedback/train and validation.
- Level-3 -> final test.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_GAIA_METADATA = Path("data/gaia/validation/metadata.jsonl")
DEFAULT_SEED = 20260615
DEFAULT_MINI_BATCH_SIZE = 3
DEFAULT_FEEDBACK_L2_COUNT = 60


@dataclass(frozen=True)
class GAIASplit:
    dataset: str
    subset: str
    levels: List[str]
    source_metadata: str
    seed: int
    mini_batch_size: int
    replay_task_ids: List[str]
    feedback_task_ids: List[str]
    val_task_ids: List[str]
    test_task_ids: List[str]
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GAIASplitManager:
    """Create and load deterministic GAIA train/validation/test manifests."""

    def __init__(self, metadata_path: Path | str = DEFAULT_GAIA_METADATA):
        self.metadata_path = Path(metadata_path)

    def load_records(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            for global_index, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                record["_global_index"] = global_index
                record["_one_based_index"] = global_index + 1
                records.append(record)
        return records

    def build_split(
        self,
        seed: int = DEFAULT_SEED,
        feedback_l2_count: int = DEFAULT_FEEDBACK_L2_COUNT,
        mini_batch_size: int = DEFAULT_MINI_BATCH_SIZE,
    ) -> GAIASplit:
        records = self.load_records()
        by_level: Dict[str, List[Dict[str, Any]]] = {"1": [], "2": [], "3": []}
        for record in records:
            level = str(record.get("Level", "")).strip()
            if level in by_level:
                by_level[level].append(record)

        missing = {level: count for level, count in {"1": 53, "2": 86, "3": 26}.items() if len(by_level[level]) != count}
        if missing:
            raise ValueError(f"Unexpected GAIA level counts: {missing}; got {{k: len(v) for k, v in by_level.items()}}")

        level2 = list(by_level["2"])
        random.Random(seed).shuffle(level2)
        if feedback_l2_count >= len(level2):
            raise ValueError("feedback_l2_count must leave at least one Level-2 validation task")

        feedback = level2[:feedback_l2_count]
        validation = level2[feedback_l2_count:]

        return GAIASplit(
            dataset="gaia",
            subset="validation",
            levels=["1", "2", "3"],
            source_metadata=str(self.metadata_path),
            seed=seed,
            mini_batch_size=mini_batch_size,
            replay_task_ids=[record["task_id"] for record in by_level["1"]],
            feedback_task_ids=[record["task_id"] for record in feedback],
            val_task_ids=[record["task_id"] for record in validation],
            test_task_ids=[record["task_id"] for record in by_level["3"]],
            created_at=datetime.now().isoformat(),
        )

    def save_split(self, output_path: Path | str, split: Optional[GAIASplit] = None) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        split = split or self.build_split()
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(split.to_dict(), handle, ensure_ascii=False, indent=2)
        return output_path

    @staticmethod
    def load_split(split_path: Path | str) -> GAIASplit:
        with Path(split_path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return GAIASplit(**data)

    def records_by_task_id(self) -> Dict[str, Dict[str, Any]]:
        return {record["task_id"]: record for record in self.load_records()}

    def materialize_records(self, task_ids: Iterable[str]) -> List[Dict[str, Any]]:
        records = self.records_by_task_id()
        return [records[task_id] for task_id in task_ids]

