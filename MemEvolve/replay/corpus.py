#!/usr/bin/env python
# coding=utf-8

"""Replay corpus construction from GAIA split manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from MemEvolve.evaluation.eval_sets import GAIASplitManager


class ReplayCorpus:
    def __init__(self, split_path: Path | str):
        self.split_path = Path(split_path)
        self.split = GAIASplitManager.load_split(self.split_path)
        self.manager = GAIASplitManager(self.split.source_metadata)

    def records(self) -> List[Dict[str, Any]]:
        return self.manager.materialize_records(self.split.replay_task_ids)

    def write_jsonl(self, output_path: Path | str) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in self.records():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return output_path

