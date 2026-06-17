#!/usr/bin/env python
# coding=utf-8

"""Build cold-start memory libraries from GAIA replay records."""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from EvolveLab.memory_types import MemoryStatus, MemoryType, PROVIDER_MAPPING, TrajectoryData
from FlashOAgents import OpenAIServerModel

from .corpus import ReplayCorpus
from .snapshot import MemoryLibrarySnapshot, stable_hash_files, stable_hash_text


class ReplayLibraryBuilder:
    TRACE_RUN_ID = "gaia_gpt5mini_l1_full_trace_20260615_173441"

    def __init__(self, workspace: Path | str):
        self.workspace = Path(workspace)
        self._trace_index: Optional[Dict[str, Dict[str, Any]]] = None

    def _load_provider(self, provider_name: str, storage_dir: Path):
        memory_type = MemoryType(provider_name)
        class_name, module_name = PROVIDER_MAPPING[memory_type]
        module = importlib.import_module(f"EvolveLab.providers.{module_name}")
        provider_cls = getattr(module, class_name)
        config = {
            "storage_dir": str(storage_dir),
            "model": self._build_encoder_model(),
            "max_strategic_memories": int(os.getenv("REPLAY_MAX_STRATEGIC_MEMORIES", "120")),
            "max_operational_memories": int(os.getenv("REPLAY_MAX_OPERATIONAL_MEMORIES", "120")),
            "memory_buffer_size": int(os.getenv("REPLAY_MEMORY_BUFFER_SIZE", "80")),
        }
        provider = provider_cls(config=config)
        if not provider.initialize():
            raise RuntimeError(f"Provider failed to initialize: {provider_name}")
        return provider

    def _build_encoder_model(self):
        model_id = os.getenv("MEMORY_ENCODER_MODEL") or os.getenv("DEFAULT_MODEL")
        api_base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
        api_key = os.getenv("OPENAI_API_KEY")
        if not model_id or not api_key:
            return None
        return OpenAIServerModel(model_id=model_id, api_base=api_base, api_key=api_key)

    def _trace_root(self) -> Path:
        return self.workspace / "runs" / self.TRACE_RUN_ID / "trajectory_replay" / "l1_by_task"

    def _trace_corpus_hash(self) -> str:
        trace_root = self._trace_root()
        return stable_hash_files(trace_root.glob("*/results.jsonl")) if trace_root.exists() else "missing"

    def trace_corpus_hash(self) -> str:
        """Return the immutable replay trace corpus hash used for ingestion."""
        return self._trace_corpus_hash()

    def assert_trace_corpus_unchanged(self, expected_hash: str) -> None:
        """Fail fast if evolution modifies the original replay traces."""
        current_hash = self._trace_corpus_hash()
        if current_hash != expected_hash:
            raise RuntimeError(
                "Immutable replay trace corpus changed during memory library build: "
                f"expected={expected_hash}, current={current_hash}, trace_root={self._trace_root()}"
            )

    def _encoder_config(self) -> Dict[str, Any]:
        return {
            "encoder_model": os.getenv("MEMORY_ENCODER_MODEL") or os.getenv("DEFAULT_MODEL"),
            "max_strategic_memories": int(os.getenv("REPLAY_MAX_STRATEGIC_MEMORIES", "120")),
            "max_operational_memories": int(os.getenv("REPLAY_MAX_OPERATIONAL_MEMORIES", "120")),
            "memory_buffer_size": int(os.getenv("REPLAY_MEMORY_BUFFER_SIZE", "80")),
        }

    def _load_trace_index(self) -> Dict[str, Dict[str, Any]]:
        if self._trace_index is not None:
            return self._trace_index

        trace_root = self._trace_root()
        index: Dict[str, Dict[str, Any]] = {}
        if trace_root.exists():
            for result_path in trace_root.glob("*/results.jsonl"):
                for line in result_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    task_id = record.get("task_id")
                    if task_id:
                        index[task_id] = record
        self._trace_index = index
        return index

    def _trace_for_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        task_id = record.get("task_id")
        if not task_id:
            return None
        return self._load_trace_index().get(task_id)

    def _tool_names_from_trajectory(self, trajectory: List[Dict[str, Any]]) -> List[str]:
        names: List[str] = []
        for step in trajectory:
            for tool_call in step.get("tool_calls") or []:
                name = tool_call.get("name")
                if name and name not in names:
                    names.append(name)
        return names

    def _fallback_extract_memories(self, record: Dict[str, Any], trace: Optional[Dict[str, Any]] = None) -> Dict[str, list[str]]:
        """Extract answer-free reusable process hints from GAIA annotations.

        This is used when a provider requires an LLM for ingestion but replay
        bootstrapping is running without a model.  It deliberately excludes the
        final answer and task id, and keeps only transferable tool/process
        patterns.
        """
        metadata = record.get("Annotator Metadata", {}) or {}
        steps = str(metadata.get("Steps", ""))
        tools = str(metadata.get("Tools", ""))
        trajectory = trace.get("agent_trajectory", []) if trace else []
        tool_names = self._tool_names_from_trajectory(trajectory)
        tool_text = " ".join(tool_names).lower()
        strategic: list[str] = []
        operational: list[str] = []

        question = str(record.get("Question", "")).lower()
        if any(word in question for word in ["format", "formatted", "separated", "round"]):
            strategic.append("For tasks with explicit formatting, preserve the requested output format until the final answer and apply formatting only after verification.")
        if any(word in question for word in ["how many", "calculate", "volume", "distance", "hours", "papers"]):
            strategic.append("For numerical GAIA tasks, identify the source value, unit, formula, and rounding rule before doing the final calculation.")
        if "web" in tools.lower() or "search" in steps.lower() or any(name in tool_text for name in ["web_search", "crawl_page"]):
            operational.append("For web research tasks, use targeted search queries, open the authoritative source, then cross-check extracted values against the task constraints.")
        if "calculator" in tools.lower() or "calculator" in tool_text or re.search(r"\d", steps):
            operational.append("For calculation tasks, separate evidence extraction from arithmetic and write down intermediate quantities with units before computing.")
        if "image" in tools.lower() or "image" in tool_text or "figure" in question:
            operational.append("For visual-evidence tasks, inspect the image or figure directly and transcribe labels before using them in downstream search or reasoning.")
        if "audio" in tool_text or "mp3" in question:
            operational.append("For audio GAIA tasks, transcribe first, preserve concrete spoken entities or page numbers, then use the transcript as evidence for downstream lookup.")

        if not strategic:
            strategic.append("Break multi-hop GAIA tasks into source discovery, evidence extraction, verification, and final formatting phases.")
        if not operational:
            operational.append("When a task references a named source or database, navigate to the exact source page rather than relying on generic snippets.")
        return {"strategic": strategic[:2], "operational": operational[:2]}

    def _trajectory_from_record(self, record: Dict[str, Any]) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], str]:
        trace = self._trace_for_record(record)
        if trace and trace.get("agent_trajectory"):
            trajectory: List[Dict[str, Any]] = [
                {"role": "user", "content": trace.get("full_query") or trace.get("question") or record.get("Question", "")},
                *trace.get("agent_trajectory", []),
                {"role": "final", "content": trace.get("agent_result", "")},
                {"role": "judge", "content": trace.get("judgement", "")},
            ]
            return trajectory, trace, "gaia_l1_full_trace"

        trajectory = [
            {"role": "user", "content": record.get("Question", "")},
            {"role": "gold", "content": record.get("Final answer", "")},
            {"role": "annotator_steps", "content": record.get("Annotator Metadata", {}).get("Steps", "")},
        ]
        return trajectory, None, "gaia_metadata_annotation"

    def _count_snapshot_memories(self, snapshot_dir: Path) -> int:
        count = 0
        for path in snapshot_dir.rglob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                for key in ["strategic", "operational", "memories", "items", "tips"]:
                    value = data.get(key)
                    if isinstance(value, list):
                        count += len(value)
            elif isinstance(data, list):
                count += len(data)
        return count

    def build_from_split(
        self,
        provider_name: str,
        split_path: Path | str,
        output_root: Path | str,
        candidate_id: str,
    ) -> Path:
        output_root = Path(output_root)
        if output_root.exists():
            shutil.rmtree(output_root)
        snapshot = MemoryLibrarySnapshot(output_root)
        working_storage = output_root / "working_storage"
        working_storage.mkdir(parents=True, exist_ok=True)

        trace_hash_before = self._trace_corpus_hash()
        corpus = ReplayCorpus(split_path)
        provider = self._load_provider(provider_name, working_storage)
        trace_index = self._load_trace_index()
        encoder_config = self._encoder_config()
        ingested = 0
        failures = []
        trace_backed = 0
        for record in corpus.records():
            trajectory, trace, trajectory_source = self._trajectory_from_record(record)
            if trace:
                trace_backed += 1
            data = TrajectoryData(
                query=record.get("Question", ""),
                trajectory=trajectory,
                result=record.get("Final answer"),
                metadata={
                    "task_id": record.get("task_id"),
                    "level": record.get("Level"),
                    "source": "D_replay_coldstart",
                    "trajectory_source": trajectory_source,
                    "visibility": "training_replay_answer_visible",
                    "is_correct": True,
                    "outcome": "success",
                },
            )
            try:
                success, message = provider.take_in_memory(data)
                if success:
                    ingested += 1
                    if "0 items" in str(message).lower() and hasattr(provider, "_add_strategic_memories"):
                        fallback = self._fallback_extract_memories(record, trace)
                        strategic_added = provider._add_strategic_memories(fallback["strategic"])
                        operational_added = provider._add_operational_memories(fallback["operational"])
                        provider._save_longterm_db()
                        if strategic_added + operational_added == 0:
                            failures.append({"task_id": record.get("task_id"), "message": "fallback produced no new reusable memory"})
                else:
                    failures.append({"task_id": record.get("task_id"), "message": message})
            except Exception as exc:
                failures.append({"task_id": record.get("task_id"), "message": repr(exc)})

        self.assert_trace_corpus_unchanged(trace_hash_before)
        storage_bytes = snapshot.copy_storage(working_storage)
        num_memories = self._count_snapshot_memories(snapshot.snapshot_dir)
        provider_files = list((self.workspace / "EvolveLab" / "providers").glob("*.py"))
        manifest = {
            "candidate_id": candidate_id,
            "built_from": "D_replay_coldstart",
            "trace_corpus_policy": "read_only_do_not_modify",
            "replay_task_ids": corpus.split.replay_task_ids,
            "provider_name": provider_name,
            "trace_run_id": self.TRACE_RUN_ID,
            "trace_root": str(self._trace_root()),
            "trace_corpus_hash": trace_hash_before,
            "trace_records_available": len(trace_index),
            "trace_backed_replay_tasks": trace_backed,
            "encoder_config": encoder_config,
            "architecture_hash": stable_hash_files(provider_files),
            "ingestion_hash": stable_hash_text(
                provider_name
                + json.dumps(corpus.split.replay_task_ids, sort_keys=True)
                + json.dumps(encoder_config, sort_keys=True)
                + trace_hash_before
            ),
            "library_snapshot_path": str(snapshot.snapshot_dir),
            "num_replay_tasks_ingested": ingested,
            "num_memories": num_memories,
            "ingestion_failures": failures[:20],
            "storage_bytes": storage_bytes,
            "created_at": datetime.now().isoformat(),
        }
        snapshot.write_manifest(manifest)
        return snapshot.manifest_path
