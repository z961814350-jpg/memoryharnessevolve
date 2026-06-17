#!/usr/bin/env python
# coding=utf-8

"""Memory library snapshot helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List


def stable_hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def stable_hash_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        if path.exists() and path.is_file():
            digest.update(str(path).encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


class MemoryLibrarySnapshot:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.snapshot_dir = self.root / "snapshot"
        self.manifest_path = self.root / "manifest.json"

    def write_manifest(self, manifest: Dict[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        manifest.setdefault("created_at", datetime.now().isoformat())
        with self.manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        return self.manifest_path

    def copy_storage(self, storage_path: Path | str) -> int:
        storage_path = Path(storage_path)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if not storage_path.exists():
            return 0
        copied_bytes = 0
        if storage_path.is_file():
            target = self.snapshot_dir / storage_path.name
            shutil.copy2(storage_path, target)
            return target.stat().st_size
        for source in storage_path.rglob("*"):
            if source.is_file():
                target = self.snapshot_dir / source.relative_to(storage_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied_bytes += target.stat().st_size
        return copied_bytes

