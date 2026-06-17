#!/usr/bin/env python
# coding=utf-8

"""Decide whether a candidate memory library must be rebuilt."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List


REBUILD_PATTERNS = [
    r"def\s+take_in_memory\s*\(",
    r"take_in_memory",
    r"extract.*memor",
    r"memor.*extract",
    r"encod",
    r"embed",
    r"chunk",
    r"segment",
    r"class\s+.*MemoryItem",
    r"dataclass\s*\(",
    r"memory_type",
    r"MemoryType",
    r"MemoryStatus",
    r"confidence",
    r"importance",
    r"dedup",
    r"prun",
    r"compress",
    r"consolidat",
    r"schema",
    r"storage",
    r"save_longterm",
    r"load.*db",
    r"json\.dump",
    r"json\.load",
    r"sqlite",
    r"persist",
    r"garbage",
    r"cleanup",
    r"ttl",
    r"evict",
    r"write",
    r"save",
]

REBUILD_FILE_PATTERNS = [
    r"(^|/)memory_types\.py$",
    r"(^|/)memory/.*\.py$",
    r"(^|/)replay/library_builder\.py$",
]

RETRIEVAL_CONFIG_KEYS = {
    "enable_longterm_provision",
    "top_k_longterm",
    "shortterm_provision_interval",
}

RETRIEVAL_ONLY_FILE_HINTS = [
    r"(^|/)providers/.*\.py$",
]

REUSE_HINT_PATTERNS = [
    r"def\s+provide_memory\s*\(",
    r"top_k",
    r"threshold",
    r"rank",
    r"retriev",
    r"query",
    r"format",
    r"presentation",
]


@dataclass(frozen=True)
class LibraryCompatibilityDecision:
    action: str
    reasons: List[str]

    @property
    def rebuild_required(self) -> bool:
        return self.action == "rebuild"


class LibraryCompatibilityAnalyzer:
    """Rule-based diff classifier for rebuild-vs-reuse decisions.

    The policy is intentionally conservative:

    * changes to encoding, extraction, storage schema, persistence, pruning,
      deduplication, consolidation, or memory management require rebuilding a
      fresh candidate memory library from the immutable replay trace corpus;
    * retrieval/ranking/presentation-only changes may reuse a compatible parent
      library;
    * ambiguous changes default to rebuild.
    """

    def decide(self, diff_text: str, changed_files: Iterable[str]) -> LibraryCompatibilityDecision:
        reasons: List[str] = []
        added_lines = []
        removed_lines = []
        for line in diff_text.splitlines():
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+"):
                added_lines.append(line[1:])
            elif line.startswith("-"):
                removed_lines.append(line[1:])
        lowered_diff = "\n".join(added_lines).lower()
        changed_diff = "\n".join([*added_lines, *removed_lines]).lower()
        changed_files = list(changed_files)

        for file_path in changed_files:
            normalized = file_path.replace("\\", "/")
            for pattern in REBUILD_FILE_PATTERNS:
                if re.search(pattern, normalized):
                    reasons.append(f"memory encoding/storage/management file changed: {file_path}")
                    break

        for pattern in REBUILD_PATTERNS:
            if re.search(pattern, lowered_diff):
                reasons.append(f"ingestion/storage pattern matched: {pattern}")

        if reasons:
            return LibraryCompatibilityDecision("rebuild", reasons)

        reuse_reasons = [f"retrieval-only pattern matched: {pattern}" for pattern in REUSE_HINT_PATTERNS if re.search(pattern, changed_diff)]
        for key in RETRIEVAL_CONFIG_KEYS:
            if key.lower() in changed_diff:
                reuse_reasons.append(f"retrieval config changed: {key}")
        changed_file_text = "\n".join(path.replace("\\", "/") for path in changed_files)
        retrieval_file_hint = any(re.search(pattern, changed_file_text) for pattern in RETRIEVAL_ONLY_FILE_HINTS)
        config_only_hint = all(path.replace("\\", "/").endswith(("config.py", "lightweight_memory_provider.py")) for path in changed_files)
        if reuse_reasons and (retrieval_file_hint or config_only_hint):
            return LibraryCompatibilityDecision("reuse", reuse_reasons)

        return LibraryCompatibilityDecision("rebuild", ["uncertain diff; defaulting to rebuild"])
