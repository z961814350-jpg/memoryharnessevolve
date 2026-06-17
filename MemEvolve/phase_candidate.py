#!/usr/bin/env python
# coding=utf-8
"""Phase helpers for robust external MemoryHarnessEvolve runs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from MemEvolve.core.harness_evolver import MemoryHarnessEvolver
from MemEvolve.evaluation.selection import ParetoSelector
from MemEvolve.guardrails.anti_cheat import AntiCheatChecker
from MemEvolve.guardrails.memory_linter import MemoryDesignLinter
from MemEvolve.proposer.change_auditor import ChangeAuditor
from MemEvolve.proposer.codex_proposer import CodexProposer


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_event(run_root: Path, event: str, **payload) -> None:
    path = run_root / "logs" / "phase_candidate.events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    import time
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **payload}, ensure_ascii=False) + "\n")


def candidate_number(path: Path) -> int:
    try:
        return int(path.name.split("_")[1])
    except Exception:
        return -1


def select_parent_and_candidate(evolver: MemoryHarnessEvolver) -> tuple[dict, str, int]:
    manifests = []
    for mf in sorted((evolver.run_root / "experience" / "candidates").glob("cand_*/manifest.json")):
        data = json.loads(mf.read_text(encoding="utf-8"))
        if data.get("status") == "validated":
            manifests.append(data)
    if not manifests:
        baseline = evolver.initialize_baseline(evolver.prepare_split())
        manifests = [baseline]
    selector = ParetoSelector()
    selector.write_summary(manifests, evolver.store.selection_root / "pareto_summary.json")
    parent = selector.select_parent(manifests)
    existing = sorted((evolver.run_root / "experience" / "candidates").glob("cand_*_codex"), key=candidate_number)
    next_num = max([candidate_number(p) for p in existing] + [0]) + 1
    return parent, f"cand_{next_num:04d}_codex", next_num - 1


def start(args: argparse.Namespace) -> None:
    workspace = Path(args.workspace)
    load_dotenv(workspace / ".env", override=True)
    evolver = MemoryHarnessEvolver(workspace, run_id=args.run_id, provider_name=args.provider)
    split_path = evolver.prepare_split()
    evolver.initialize_baseline(split_path)
    parent, candidate_id, iteration = select_parent_and_candidate(evolver)
    request_paths = evolver.proposal_request_only(parent["candidate_id"], candidate_id, split_path)
    proposer = CodexProposer(workspace)
    worktree = proposer.create_candidate_workspace(evolver.run_root, candidate_id)
    state = {
        "candidate_id": candidate_id,
        "parent_candidate": parent["candidate_id"],
        "iteration": iteration,
        "request_path": str(request_paths["request"]),
        "policy_path": str(request_paths["policy"]),
        "worktree": str(worktree),
    }
    write_json(evolver.run_root / "active_candidate_state.json", state)
    append_event(evolver.run_root, "candidate_start", **state)
    cmd = [
        "codex",
        "exec",
        "--cd",
        str(worktree),
        "--dangerously-bypass-approvals-and-sandbox",
        "--model",
        os.getenv("CODEX_PROPOSER_MODEL", "GPT-5.5"),
        "-",
    ]
    request_text = Path(request_paths["request"]).read_text(encoding="utf-8")
    stdout_path = worktree / ".codex_proposer_stdout.log"
    stderr_path = worktree / ".codex_proposer_stderr.log"
    with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
        completed = subprocess.run(cmd, input=request_text, text=True, stdout=out, stderr=err, check=False, start_new_session=True)
    write_json(evolver.run_root / "active_candidate_codex_result.json", {"returncode": completed.returncode})
    append_event(evolver.run_root, "codex_done", candidate_id=candidate_id, returncode=completed.returncode)


def gate(args: argparse.Namespace) -> None:
    workspace = Path(args.workspace)
    load_dotenv(workspace / ".env", override=True)
    evolver = MemoryHarnessEvolver(workspace, run_id=args.run_id, provider_name=args.provider)
    split_path = evolver.prepare_split()
    state = json.loads((evolver.run_root / "active_candidate_state.json").read_text(encoding="utf-8"))
    candidate_id = state["candidate_id"]
    parent_candidate = state["parent_candidate"]
    iteration = int(state["iteration"])
    worktree = Path(state["worktree"])
    result_path = evolver.run_root / "active_candidate_codex_result.json"
    if result_path.exists():
        returncode = json.loads(result_path.read_text(encoding="utf-8")).get("returncode", 1)
    else:
        stdout_log = worktree / ".codex_proposer_stdout.log"
        stderr_log = worktree / ".codex_proposer_stderr.log"
        final_text = ""
        if stdout_log.exists():
            final_text += stdout_log.read_text(encoding="utf-8", errors="replace")
        if stderr_log.exists():
            final_text += stderr_log.read_text(encoding="utf-8", errors="replace")[-20000:]
        required_outputs = [
            evolver.store.candidate_dir(candidate_id) / "diagnostics" / "proposer_notes.md",
            evolver.store.candidate_dir(candidate_id) / "diagnostics" / "feedback_report.json",
            evolver.store.candidate_dir(candidate_id) / "diagnostics" / "change_summary.json",
        ]
        returncode = 0 if "Files Changed" in final_text and all(path.exists() for path in required_outputs) else 1
        write_json(result_path, {"returncode": returncode, "inferred_from_logs": True})
    evolver.store.write_text(candidate_id, "diagnostics/codex_stdout.log", (worktree / ".codex_proposer_stdout.log").read_text(encoding="utf-8", errors="replace") if (worktree / ".codex_proposer_stdout.log").exists() else "")
    evolver.store.write_text(candidate_id, "diagnostics/codex_stderr.log", (worktree / ".codex_proposer_stderr.log").read_text(encoding="utf-8", errors="replace") if (worktree / ".codex_proposer_stderr.log").exists() else "")
    evolver.collect_candidate_diff(candidate_id, worktree)
    policy = evolver.read_policy(state["policy_path"])
    audit = ChangeAuditor(worktree, policy).audit()
    changed_files = audit.changed_files
    lint = MemoryDesignLinter().lint_files([worktree / path for path in changed_files])
    diff_text = (evolver.store.candidate_dir(candidate_id) / "diagnostics" / "diff.patch").read_text(encoding="utf-8")
    anti = AntiCheatChecker(split_path).check_diff(diff_text)
    evolver.store.write_json(candidate_id, "diagnostics/policy_check.json", audit.to_dict())
    evolver.store.write_json(candidate_id, "diagnostics/lint_report.json", lint.to_dict())
    evolver.store.write_json(candidate_id, "diagnostics/anti_cheat_report.json", anti.to_dict())
    manifest = evolver.store.read_candidate_manifest(candidate_id)
    if returncode != 0:
        manifest["status"] = "codex_failed"
        evolver.store.write_candidate_manifest(candidate_id, manifest)
        evolver.store.rebuild_index()
        append_event(evolver.run_root, "candidate_failed", candidate_id=candidate_id, reason="codex_failed")
        return
    if not (audit.passed and lint.passed and anti.passed):
        manifest["status"] = "rule_audit_failed"
        evolver.store.write_candidate_manifest(candidate_id, manifest)
        evolver.store.rebuild_index()
        append_event(evolver.run_root, "candidate_failed", candidate_id=candidate_id, reason="rule_audit_failed")
        return
    library_policy = evolver.classify_library_policy(candidate_id)
    parent_library = evolver.store.candidate_dir(parent_candidate) / "memory_library"
    candidate_library = evolver.store.candidate_dir(candidate_id) / "memory_library"
    if candidate_library.exists():
        shutil.rmtree(candidate_library)
    if library_policy["action"] == "rebuild":
        from MemEvolve.replay.library_builder import ReplayLibraryBuilder
        ReplayLibraryBuilder(worktree).build_from_split(args.provider, split_path, candidate_library, candidate_id)
    else:
        shutil.copytree(parent_library, candidate_library)
    result = evolver.evaluate_candidate_gate(candidate_id, parent_candidate, split_path, iteration, None, candidate_workspace=worktree, parent_workspace=workspace)
    append_event(evolver.run_root, "gate_done", candidate_id=candidate_id, passed=bool(result.get("passed")), reason=result.get("reason"))
    if result.get("passed"):
        evolver.sync_workspace_changes(worktree, changed_files)


def final(args: argparse.Namespace) -> None:
    workspace = Path(args.workspace)
    load_dotenv(workspace / ".env", override=True)
    evolver = MemoryHarnessEvolver(workspace, run_id=args.run_id, provider_name=args.provider)
    split_path = evolver.prepare_split()
    manifests = []
    for mf in sorted((evolver.run_root / "experience" / "candidates").glob("cand_*/manifest.json")):
        data = json.loads(mf.read_text(encoding="utf-8"))
        if data.get("status") == "validated":
            manifests.append(data)
    if not manifests:
        manifests = [evolver.initialize_baseline(split_path)]
    ParetoSelector().write_summary(manifests, evolver.store.selection_root / "pareto_summary.json")
    final_test = evolver.run_final_test(split_path, manifests)
    result = {"run_id": args.run_id, "validated_candidates": [m["candidate_id"] for m in manifests], "final_test": final_test}
    write_json(evolver.run_root / "loop_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["start", "gate", "final"])
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--provider", default="lightweight_memory")
    args = parser.parse_args()
    {"start": start, "gate": gate, "final": final}[args.phase](args)


if __name__ == "__main__":
    main()
