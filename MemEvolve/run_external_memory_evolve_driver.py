#!/usr/bin/env python
# coding=utf-8
"""External robust driver for MemoryHarnessEvolve candidates.

This avoids keeping Codex as a child of the long-running evolver process. Each
proposal is launched from the driver, then audited/gated explicitly.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from MemEvolve.core.harness_evolver import MemoryHarnessEvolver
from MemEvolve.evaluation.selection import ParetoSelector
from MemEvolve.guardrails.anti_cheat import AntiCheatChecker
from MemEvolve.guardrails.memory_linter import MemoryDesignLinter
from MemEvolve.proposer.change_auditor import ChangeAuditor
from MemEvolve.proposer.codex_proposer import CodexProposer


def log(run_root: Path, event: str, **payload):
    path = run_root / "logs" / "external_driver.events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **payload}, ensure_ascii=False) + "\n")


def candidate_number(path: Path) -> int:
    try:
        return int(path.name.split("_")[1])
    except Exception:
        return -1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--provider", default="lightweight_memory")
    args = parser.parse_args()

    workspace = Path(args.workspace)
    load_dotenv(workspace / ".env", override=True)
    evolver = MemoryHarnessEvolver(workspace, run_id=args.run_id, provider_name=args.provider)
    split_path = evolver.prepare_split()
    baseline = evolver.initialize_baseline(split_path)
    selector = ParetoSelector()

    for _ in range(args.iterations):
        manifests = []
        for mf in sorted((evolver.run_root / "experience" / "candidates").glob("cand_*/manifest.json")):
            data = json.loads(mf.read_text(encoding="utf-8"))
            if data.get("status") == "validated":
                manifests.append(data)
        if not manifests:
            manifests = [baseline]
        selector.write_summary(manifests, evolver.store.selection_root / "pareto_summary.json")
        parent = selector.select_parent(manifests)
        existing = sorted((evolver.run_root / "experience" / "candidates").glob("cand_*_codex"), key=candidate_number)
        next_num = max([candidate_number(p) for p in existing] + [0]) + 1
        candidate_id = f"cand_{next_num:04d}_codex"
        iteration = next_num - 1
        log(evolver.run_root, "candidate_start", candidate_id=candidate_id, parent=parent["candidate_id"], iteration=iteration)

        request_paths = evolver.proposal_request_only(parent["candidate_id"], candidate_id, split_path)
        policy = evolver.read_policy(request_paths["policy"])
        proposer = CodexProposer(workspace)
        worktree = proposer.create_candidate_workspace(evolver.run_root, candidate_id)
        (evolver.run_root / "active_candidate_state.json").write_text(
            json.dumps(
                {
                    "candidate_id": candidate_id,
                    "parent_candidate": parent["candidate_id"],
                    "iteration": iteration,
                    "request_path": str(request_paths["request"]),
                    "policy_path": str(request_paths["policy"]),
                    "worktree": str(worktree),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        completed = proposer.run(request_paths["request"], worktree=worktree)
        evolver.store.write_text(candidate_id, "diagnostics/codex_stdout.log", completed.stdout or "")
        evolver.store.write_text(candidate_id, "diagnostics/codex_stderr.log", completed.stderr or "")
        log(evolver.run_root, "codex_done", candidate_id=candidate_id, returncode=completed.returncode)

        evolver.collect_candidate_diff(candidate_id, worktree)
        audit = ChangeAuditor(worktree, policy).audit()
        changed_files = audit.changed_files
        lint = MemoryDesignLinter().lint_files([worktree / path for path in changed_files])
        diff_text = (evolver.store.candidate_dir(candidate_id) / "diagnostics" / "diff.patch").read_text(encoding="utf-8")
        anti = AntiCheatChecker(split_path).check_diff(diff_text)
        evolver.store.write_json(candidate_id, "diagnostics/policy_check.json", audit.to_dict())
        evolver.store.write_json(candidate_id, "diagnostics/lint_report.json", lint.to_dict())
        evolver.store.write_json(candidate_id, "diagnostics/anti_cheat_report.json", anti.to_dict())
        manifest = evolver.store.read_candidate_manifest(candidate_id)
        if completed.returncode != 0:
            manifest["status"] = "codex_failed"
            evolver.store.write_candidate_manifest(candidate_id, manifest)
            log(evolver.run_root, "candidate_failed", candidate_id=candidate_id, reason="codex_failed")
            continue
        if not (audit.passed and lint.passed and anti.passed):
            manifest["status"] = "rule_audit_failed"
            evolver.store.write_candidate_manifest(candidate_id, manifest)
            log(evolver.run_root, "candidate_failed", candidate_id=candidate_id, reason="rule_audit_failed")
            continue

        library_policy = evolver.classify_library_policy(candidate_id)
        parent_library = evolver.store.candidate_dir(parent["candidate_id"]) / "memory_library"
        candidate_library = evolver.store.candidate_dir(candidate_id) / "memory_library"
        if candidate_library.exists():
            shutil.rmtree(candidate_library)
        if library_policy["action"] == "rebuild":
            from MemEvolve.replay.library_builder import ReplayLibraryBuilder
            ReplayLibraryBuilder(worktree).build_from_split(args.provider, split_path, candidate_library, candidate_id)
        else:
            shutil.copytree(parent_library, candidate_library)

        result = evolver.evaluate_candidate_gate(
            candidate_id,
            parent["candidate_id"],
            split_path,
            iteration,
            None,
            candidate_workspace=worktree,
            parent_workspace=workspace,
        )
        log(evolver.run_root, "gate_done", candidate_id=candidate_id, result=result.get("reason"), passed=bool(result.get("passed")))
        if result.get("passed"):
            evolver.sync_workspace_changes(worktree, changed_files)

    manifests = []
    for mf in sorted((evolver.run_root / "experience" / "candidates").glob("cand_*/manifest.json")):
        data = json.loads(mf.read_text(encoding="utf-8"))
        if data.get("status") == "validated":
            manifests.append(data)
    selector.write_summary(manifests, evolver.store.selection_root / "pareto_summary.json")
    final_test = evolver.run_final_test(split_path, manifests or [baseline])
    result = {"run_id": args.run_id, "final_test": final_test, "validated_candidates": [m["candidate_id"] for m in manifests]}
    (evolver.run_root / "loop_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
