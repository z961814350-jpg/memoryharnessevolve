#!/usr/bin/env python
# coding=utf-8

"""MVP orchestration for the MemoryHarnessEvolve plan."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from MemEvolve.evaluation.eval_sets import GAIASplitManager
from MemEvolve.evaluation.selection import ParetoSelector
from MemEvolve.evaluation.tiered_evaluator import TieredEvaluator
from MemEvolve.experience.store import ExperienceStore
from MemEvolve.guardrails.anti_cheat import AntiCheatChecker
from MemEvolve.guardrails.memory_linter import MemoryDesignLinter
from MemEvolve.proposer.change_auditor import ChangeAuditor
from MemEvolve.proposer.codex_proposer import CodexProposer
from MemEvolve.proposer.policy import CodexPolicy
from MemEvolve.replay.compatibility import LibraryCompatibilityAnalyzer
from MemEvolve.replay.library_builder import ReplayLibraryBuilder


class MemoryHarnessEvolver:
    def __init__(
        self,
        workspace: Path | str,
        run_id: Optional[str] = None,
        provider_name: str = "lightweight_memory",
        max_iterations: int = 20,
        dry_run: bool = False,
    ):
        self.workspace = Path(workspace)
        self.run_id = run_id or datetime.now().strftime("memory_harness_%Y%m%d_%H%M%S")
        self.run_root = self.workspace / "runs" / self.run_id
        self.provider_name = provider_name
        self.max_iterations = max_iterations
        self.dry_run = dry_run
        self.store = ExperienceStore(self.run_root)
        self.selector = ParetoSelector()

    def log_event(self, event: str, **payload: Any) -> None:
        logs = self.run_root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        record = {"time": datetime.now().isoformat(), "event": event, **payload}
        with (logs / "evolve.events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def prepare_split(self) -> Path:
        split_path = self.run_root / "splits" / "gaia_split.json"
        if not split_path.exists():
            GAIASplitManager(self.workspace / "data/gaia/validation/metadata.jsonl").save_split(split_path)
        return split_path

    def initialize_baseline(self, split_path: Path, validation_limit: Optional[int] = None) -> Dict[str, Any]:
        candidate_id = "cand_0000_baseline"
        if not (self.store.candidate_dir(candidate_id) / "manifest.json").exists():
            self.store.create_candidate(candidate_id, self.provider_name, None)
        library_manifest = self.store.candidate_dir(candidate_id) / "memory_library" / "manifest.json"
        if not library_manifest.exists():
            library_manifest = ReplayLibraryBuilder(self.workspace).build_from_split(
                self.provider_name,
                split_path,
                self.store.candidate_dir(candidate_id) / "memory_library",
                candidate_id,
            )
        split = GAIASplitManager.load_split(split_path)
        val_task_ids = split.val_task_ids[:validation_limit] if validation_limit else split.val_task_ids
        evaluator = TieredEvaluator(self.workspace, split_path)
        self.activate_candidate_library(candidate_id, self.workspace)
        validation = evaluator.run_task_set(
            self.provider_name,
            val_task_ids,
            self.store.candidate_dir(candidate_id) / "evals" / "validation",
            "initial_validation_baseline",
            dry_run=self.dry_run,
        )
        manifest = self.store.read_candidate_manifest(candidate_id)
        manifest["status"] = "validated"
        manifest["library_policy"] = "rebuild"
        manifest.setdefault("diagnostics", {})["library_manifest"] = str(library_manifest)
        manifest.setdefault("scores", {})["validation"] = validation.to_dict()
        self.store.write_candidate_manifest(candidate_id, manifest)
        self.store.rebuild_index()
        return manifest

    def provider_storage_dir(self, workspace: Path | str) -> Path:
        """Return the default storage directory used by runner-loaded providers."""
        workspace = Path(workspace)
        if self.provider_name == "lightweight_memory":
            return workspace / "storage" / "lightweight_memory"
        return workspace / "storage" / self.provider_name

    def activate_candidate_library(self, candidate_id: str, workspace: Path | str) -> None:
        """Mount a candidate's memory snapshot into the evaluation workspace."""
        snapshot_dir = self.store.candidate_dir(candidate_id) / "memory_library" / "snapshot"
        target_dir = self.provider_storage_dir(workspace)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        if not snapshot_dir.exists():
            return
        for source in snapshot_dir.rglob("*"):
            if source.is_file():
                target = target_dir / source.relative_to(snapshot_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)

    def run_guardrails(self, policy: CodexPolicy, split_path: Path, candidate_id: str) -> Dict[str, Any]:
        audit = ChangeAuditor(self.workspace, policy).audit()
        changed_paths = [self.workspace / file_path for file_path in audit.changed_files]
        lint = MemoryDesignLinter().lint_files(changed_paths)
        anti_cheat = AntiCheatChecker(split_path).check_files(changed_paths)
        self.store.write_json(candidate_id, "diagnostics/policy_check.json", audit.to_dict())
        self.store.write_json(candidate_id, "diagnostics/lint_report.json", lint.to_dict())
        self.store.write_json(candidate_id, "diagnostics/anti_cheat_report.json", anti_cheat.to_dict())
        return {"audit": audit, "lint": lint, "anti_cheat": anti_cheat}

    def evaluate_candidate_gate(
        self,
        candidate_id: str,
        parent_candidate: str,
        split_path: Path,
        iteration: int,
        validation_limit: Optional[int] = None,
        candidate_workspace: Optional[Path] = None,
        parent_workspace: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run smoke, mini-batch, validation and archive the gate result.

        Mini-batch pass is strictly ``candidate_score > parent_score`` on the
        same D_feedback tasks, exactly as specified in the plan.
        """
        candidate_workspace = candidate_workspace or self.workspace
        parent_workspace = parent_workspace or self.workspace
        candidate_evaluator = TieredEvaluator(candidate_workspace, split_path)
        parent_evaluator = TieredEvaluator(parent_workspace, split_path)
        split = GAIASplitManager.load_split(split_path)
        candidate_dir = self.store.candidate_dir(candidate_id)
        parent_dir = self.store.candidate_dir(parent_candidate)

        smoke_task_ids = split.feedback_task_ids[:1]
        self.activate_candidate_library(candidate_id, candidate_workspace)
        smoke = candidate_evaluator.run_task_set(
            self.provider_name,
            smoke_task_ids,
            candidate_dir / "evals" / "smoke",
            "smoke",
            dry_run=self.dry_run,
        )

        mini_batch_task_ids = candidate_evaluator.sample_mini_batch(iteration, split.mini_batch_size)
        self.activate_candidate_library(parent_candidate, parent_workspace)
        parent_mini = parent_evaluator.run_task_set(
            self.provider_name,
            mini_batch_task_ids,
            parent_dir / "evals" / f"feedback_minibatch_iter_{iteration:03d}",
            "parent_feedback_minibatch",
            dry_run=self.dry_run,
        )

        if parent_mini.score >= parent_mini.total:
            manifest = self.store.read_candidate_manifest(candidate_id)
            manifest.setdefault("scores", {})["smoke"] = smoke.to_dict()
            manifest["scores"]["parent_feedback_minibatch"] = parent_mini.to_dict()
            manifest["status"] = "mini_batch_failed"
            self.store.write_candidate_manifest(candidate_id, manifest)
            self.store.failed_lessons.append_lesson(
                candidate_id=candidate_id,
                parent_candidate=parent_candidate,
                mini_batch_task_ids=mini_batch_task_ids,
                parent_score=parent_mini.score,
                candidate_score=-1.0,
                patch_summary="Candidate skipped because parent already achieved a perfect mini-batch score.",
                files_changed=[],
                target_failure_modes=["parent_mini_batch_ceiling"],
                why_failed="The strict mini-batch gate requires candidate_score > parent_score, which is impossible when the parent is perfect.",
                do_not_repeat="Do not spend candidate evaluation budget on a mini-batch where the parent has already scored all tasks correctly.",
                possible_next_direction="Advance to a new mini-batch or change the sampler so the gate can expose parent failures.",
                evidence_paths=[
                    str(parent_dir / "evals" / f"feedback_minibatch_iter_{iteration:03d}" / "result.json"),
                ],
            )
            self.store.rebuild_index()
            return {"passed": False, "reason": "parent_mini_batch_perfect", "candidate": manifest}

        self.activate_candidate_library(candidate_id, candidate_workspace)
        candidate_mini = candidate_evaluator.run_task_set(
            self.provider_name,
            mini_batch_task_ids,
            candidate_dir / "evals" / "feedback_minibatch",
            "candidate_feedback_minibatch",
            dry_run=self.dry_run,
        )

        manifest = self.store.read_candidate_manifest(candidate_id)
        manifest.setdefault("scores", {})["smoke"] = smoke.to_dict()
        manifest["scores"]["feedback_minibatch"] = candidate_mini.to_dict()
        manifest["scores"]["parent_feedback_minibatch"] = parent_mini.to_dict()

        if not candidate_evaluator.mini_batch_passed(parent_mini, candidate_mini):
            manifest["status"] = "mini_batch_failed"
            self.store.write_candidate_manifest(candidate_id, manifest)
            self.store.failed_lessons.append_lesson(
                candidate_id=candidate_id,
                parent_candidate=parent_candidate,
                mini_batch_task_ids=mini_batch_task_ids,
                parent_score=parent_mini.score,
                candidate_score=candidate_mini.score,
                patch_summary="Candidate failed the strict mini-batch improvement gate.",
                files_changed=[],
                evidence_paths=[
                    str(candidate_dir / "evals" / "feedback_minibatch" / "result.json"),
                    str(parent_dir / "evals" / f"feedback_minibatch_iter_{iteration:03d}" / "result.json"),
                ],
            )
            self.store.rebuild_index()
            return {"passed": False, "reason": "mini_batch_not_strictly_better", "candidate": manifest}

        val_task_ids = split.val_task_ids[:validation_limit] if validation_limit else split.val_task_ids
        self.activate_candidate_library(candidate_id, candidate_workspace)
        validation = candidate_evaluator.run_task_set(
            self.provider_name,
            val_task_ids,
            candidate_dir / "evals" / "validation",
            "validation",
            dry_run=self.dry_run,
        )
        manifest["scores"]["validation"] = validation.to_dict()
        manifest["status"] = "validated"
        self.store.write_candidate_manifest(candidate_id, manifest)
        self.store.rebuild_index()
        return {"passed": True, "candidate": manifest}

    def classify_library_policy(self, candidate_id: str) -> Dict[str, Any]:
        diagnostics = self.store.candidate_dir(candidate_id) / "diagnostics"
        diff_path = diagnostics / "diff.patch"
        files_path = diagnostics / "files_touched.txt"
        diff_text = diff_path.read_text(encoding="utf-8") if diff_path.exists() else ""
        changed_files = files_path.read_text(encoding="utf-8").splitlines() if files_path.exists() else []
        decision = LibraryCompatibilityAnalyzer().decide(diff_text, changed_files)
        self.store.write_json(candidate_id, "diagnostics/library_compatibility.json", {
            "action": decision.action,
            "reasons": decision.reasons,
        })
        manifest = self.store.read_candidate_manifest(candidate_id)
        manifest["library_policy"] = decision.action
        self.store.write_candidate_manifest(candidate_id, manifest)
        return {"action": decision.action, "reasons": decision.reasons}

    def proposal_request_only(self, parent_candidate: str, candidate_id: str, split_path: Path) -> Dict[str, Path]:
        self.store.create_candidate(candidate_id, self.provider_name, parent_candidate)
        request_root = self.run_root / "proposer_requests"
        policy = CodexPolicy(
            candidate_id=candidate_id,
            parent_candidate=parent_candidate,
            workspace=str(self.workspace),
            experience_root=str(self.store.experience_root),
            gaia_split_path=str(split_path),
        )
        policy_path = policy.save(request_root / f"{candidate_id}_policy.json")
        request_path = CodexProposer(self.workspace).render_request(
            policy,
            self.workspace / "MemEvolve/proposer/prompts/codex_memory_proposer_skill.md",
            request_root / f"{candidate_id}_request.md",
        )
        return {"policy": policy_path, "request": request_path}

    def read_policy(self, policy_path: Path | str) -> CodexPolicy:
        with Path(policy_path).open("r", encoding="utf-8") as handle:
            return CodexPolicy(**json.load(handle))

    def collect_candidate_diff(self, candidate_id: str, workspace: Path) -> None:
        diagnostics = self.store.candidate_dir(candidate_id) / "diagnostics"
        diagnostics.mkdir(parents=True, exist_ok=True)
        diff = subprocess.run(
            ["git", "diff", "--", "MemEvolve", "EvolveLab"],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout
        changed_names = subprocess.run(
            ["git", "diff", "--name-only", "--", "MemEvolve", "EvolveLab"],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.splitlines()
        untracked_names = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "MemEvolve", "EvolveLab"],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.splitlines()
        (diagnostics / "diff.patch").write_text(diff, encoding="utf-8")
        touched = sorted(
            set(
                line.strip()
                for line in [*changed_names, *untracked_names]
                if line.strip() and not ChangeAuditor.is_generated_cache(line.strip())
            )
        )
        (diagnostics / "files_touched.txt").write_text("\n".join(touched), encoding="utf-8")

    def sync_workspace_changes(self, source_workspace: Path, changed_files: List[str]) -> None:
        for file_path in changed_files:
            source = source_workspace / file_path
            target = self.workspace / file_path
            if source.exists() and source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)

    def run_codex_candidate(
        self,
        parent_candidate: str,
        candidate_id: str,
        split_path: Path,
        iteration: int,
        validation_limit: Optional[int] = None,
        isolated_workspace: bool = True,
    ) -> Dict[str, Any]:
        """Run one bounded Codex proposal and all deterministic gates."""
        request_paths = self.proposal_request_only(parent_candidate, candidate_id, split_path)
        policy = self.read_policy(request_paths["policy"])
        proposer = CodexProposer(self.workspace)
        worktree = proposer.create_candidate_workspace(self.run_root, candidate_id) if isolated_workspace else self.workspace
        self.log_event("codex_start", candidate_id=candidate_id, parent_candidate=parent_candidate, worktree=str(worktree))
        completed = proposer.run(request_paths["request"], worktree=worktree)
        self.log_event("codex_done", candidate_id=candidate_id, returncode=completed.returncode, stdout_chars=len(completed.stdout or ""), stderr_chars=len(completed.stderr or ""))

        self.store.write_text(candidate_id, "diagnostics/codex_stdout.log", completed.stdout)
        self.store.write_text(candidate_id, "diagnostics/codex_stderr.log", completed.stderr)
        self.log_event("codex_logs_written", candidate_id=candidate_id)
        self.collect_candidate_diff(candidate_id, worktree)
        self.log_event("candidate_diff_collected", candidate_id=candidate_id)

        audit = ChangeAuditor(worktree, policy).audit()
        changed_files = audit.changed_files
        lint = MemoryDesignLinter().lint_files([worktree / file_path for file_path in changed_files])
        anti_cheat = AntiCheatChecker(split_path).check_diff((self.store.candidate_dir(candidate_id) / "diagnostics" / "diff.patch").read_text(encoding="utf-8"))
        self.store.write_json(candidate_id, "diagnostics/policy_check.json", audit.to_dict())
        self.store.write_json(candidate_id, "diagnostics/lint_report.json", lint.to_dict())
        self.store.write_json(candidate_id, "diagnostics/anti_cheat_report.json", anti_cheat.to_dict())
        self.log_event("candidate_audited", candidate_id=candidate_id, audit_passed=audit.passed, lint_passed=lint.passed, anti_cheat_passed=anti_cheat.passed)

        manifest = self.store.read_candidate_manifest(candidate_id)
        if completed.returncode != 0:
            manifest["status"] = "codex_failed"
            self.store.write_candidate_manifest(candidate_id, manifest)
            return {"passed": False, "reason": "codex_failed", "returncode": completed.returncode}
        if not (audit.passed and lint.passed and anti_cheat.passed):
            manifest["status"] = "rule_audit_failed"
            self.store.write_candidate_manifest(candidate_id, manifest)
            return {"passed": False, "reason": "rule_audit_failed"}

        library_policy = self.classify_library_policy(candidate_id)
        if library_policy["action"] == "rebuild":
            ReplayLibraryBuilder(worktree).build_from_split(
                self.provider_name,
                split_path,
                self.store.candidate_dir(candidate_id) / "memory_library",
                candidate_id,
            )
        else:
            parent_library = self.store.candidate_dir(parent_candidate) / "memory_library"
            candidate_library = self.store.candidate_dir(candidate_id) / "memory_library"
            if candidate_library.exists():
                shutil.rmtree(candidate_library)
            shutil.copytree(parent_library, candidate_library)

        gate_result = self.evaluate_candidate_gate(
            candidate_id,
            parent_candidate,
            split_path,
            iteration,
            validation_limit,
            candidate_workspace=worktree,
            parent_workspace=self.workspace,
        )
        if isolated_workspace and gate_result.get("passed"):
            self.sync_workspace_changes(worktree, changed_files)
        return gate_result

    def run_loop(
        self,
        iterations: int,
        validation_limit: Optional[int] = None,
        run_codex: bool = False,
        run_final_test: bool = False,
    ) -> Dict[str, Any]:
        split_path = self.prepare_split()
        baseline = self.initialize_baseline(split_path, validation_limit=validation_limit)
        candidates = [baseline]
        results: List[Dict[str, Any]] = []
        for iteration in range(iterations):
            self.log_event("iteration_start", iteration=iteration, candidates=[candidate.get("candidate_id") for candidate in candidates])
            self.selector.write_summary(candidates, self.store.selection_root / "pareto_summary.json")
            parent = self.selector.select_parent(candidates)
            candidate_id = f"cand_{iteration + 1:04d}_codex"
            try:
                if run_codex:
                    result = self.run_codex_candidate(
                        parent["candidate_id"],
                        candidate_id,
                        split_path,
                        iteration,
                        validation_limit=validation_limit,
                    )
                else:
                    request_paths = self.proposal_request_only(parent["candidate_id"], candidate_id, split_path)
                    result = {"passed": False, "reason": "request_only", "request": str(request_paths["request"]), "policy": str(request_paths["policy"])}
            except BaseException as exc:
                self.log_event("iteration_exception", iteration=iteration, candidate_id=candidate_id, error=repr(exc))
                try:
                    manifest = self.store.read_candidate_manifest(candidate_id)
                    manifest["status"] = "iteration_exception"
                    manifest.setdefault("diagnostics", {})["exception"] = repr(exc)
                    self.store.write_candidate_manifest(candidate_id, manifest)
                    self.store.rebuild_index()
                except Exception:
                    pass
                result = {"passed": False, "reason": "iteration_exception", "candidate_id": candidate_id, "error": repr(exc)}
            results.append(result)
            try:
                manifest = self.store.read_candidate_manifest(candidate_id)
            except FileNotFoundError:
                manifest = None
            if manifest and manifest.get("status") == "validated":
                candidates.append(manifest)
        summary_path = self.selector.write_summary(candidates, self.store.selection_root / "pareto_summary.json")
        final_test = None
        if run_final_test:
            final_test = self.run_final_test(split_path, candidates)
        result = {
            "run_id": self.run_id,
            "run_root": str(self.run_root),
            "split_path": str(split_path),
            "baseline_candidate": baseline["candidate_id"],
            "iterations": iterations,
            "run_codex": run_codex,
            "results": results,
            "selection_summary": str(summary_path),
            "final_test": final_test,
        }
        (self.run_root / "loop_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def run_final_test(self, split_path: Path, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        winner = self.selector.select_winner(candidates) or candidates[-1]
        candidate_id = winner["candidate_id"]
        split = GAIASplitManager.load_split(split_path)
        evaluator = TieredEvaluator(self.workspace, split_path)
        self.activate_candidate_library(candidate_id, self.workspace)
        test = evaluator.run_task_set(
            self.provider_name,
            split.test_task_ids,
            self.store.candidate_dir(candidate_id) / "evals" / "level3_test",
            "level3_test",
            dry_run=self.dry_run,
        )
        manifest = self.store.read_candidate_manifest(candidate_id)
        manifest.setdefault("scores", {})["level3_test"] = test.to_dict()
        self.store.write_candidate_manifest(candidate_id, manifest)
        self.store.rebuild_index()
        return {"candidate_id": candidate_id, "result": test.to_dict()}

    def run_mvp(self, validation_limit: Optional[int] = None) -> Dict[str, Any]:
        split_path = self.prepare_split()
        baseline = self.initialize_baseline(split_path, validation_limit=validation_limit)
        selection_summary = self.selector.write_summary([baseline], self.store.selection_root / "pareto_summary.json")
        request_paths = self.proposal_request_only("cand_0000_baseline", "cand_0001_pending_codex", split_path)
        result = {
            "run_id": self.run_id,
            "run_root": str(self.run_root),
            "split_path": str(split_path),
            "baseline_candidate": baseline["candidate_id"],
            "selection_summary": str(selection_summary),
            "codex_request": str(request_paths["request"]),
            "codex_policy": str(request_paths["policy"]),
            "dry_run": self.dry_run,
        }
        (self.run_root / "mvp_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
