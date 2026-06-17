# memoryharnessevolve

MemoryHarnessEvolve is a bounded self-evolution workflow for optimizing the memory subsystem of a tool-using agent harness. It starts from Flash-Searcher plus a memory provider, builds an immutable replay memory library, asks a code agent to propose constrained memory-system patches, evaluates each candidate with a mini-batch gate, promotes only candidates that improve over the parent, and then validates promoted systems on a larger validation split.

This repository contains the runnable code and reproduction commands only. It intentionally does not include experiment reports, paper notes, run artifacts, private datasets, API keys, or generated memory stores.

## Core Idea

The project treats memory meta-evolution as one component of harness self-evolution:

```text
harness self-evolution
  -> run agent
  -> collect traces
  -> build/reuse memory library
  -> propose bounded memory-system edits
  -> audit edits with deterministic rules
  -> evaluate on training mini-batches
  -> validate on D_val
  -> select with Pareto-style comparison
```

The memory subsystem is optimized under two constraints:

1. The code agent may inspect training mini-batch traces and answers for diagnosis.
2. The runtime agent and memory provider must not read gold answers, hard-code task IDs, modify benchmark data, or alter judge/evaluation code.

## Optimization Logic

### 1. Build an immutable replay library

The initial memory library is built from a replay/cold-start split. This library should be treated as immutable for a given candidate lineage.

```text
GAIA Level-1 traces
  -> replay corpus
  -> provider-specific memory snapshot
  -> candidate memory_library/snapshot
```

When a candidate only changes retrieval, ranking, thresholds, top-k, or prompt presentation, it reuses the parent library. When a candidate changes encoding, storage schema, pruning, compression, or management semantics, it must rebuild its library from the immutable replay corpus.

### 2. Split evaluation by cost

The workflow follows a staged evaluation ladder:

```text
mini-batch gate
  -> D_val validation
  -> final Level-3 test
```

The mini-batch gate is cheap and strict. A candidate passes only if it scores strictly higher than its parent on the same mini-batch.

```text
candidate_score > parent_score
```

If the candidate ties or regresses, it is rejected or sent to bounded repair. This avoids spending validation budget on changes that do not show local improvement.

### 3. Use bounded Codex repair/proposal

The proposer is a code agent that edits a constrained set of files. It is expected to inspect:

```text
runs/<run_id>/experience/index.json
runs/<run_id>/splits/gaia_split.json
runs/<run_id>/experience/failed_lessons.jsonl
parent candidate manifest
mini-batch traces
candidate diagnostics
allowed memory provider/config files
```

It should not modify benchmark data, judge logic, split files, `.env`, or unrelated runner code.

### 4. Apply rule-based audits

Before any candidate is evaluated, deterministic audits check the patch:

```text
ChangeAuditor
  -> only allowed files changed
  -> changed file count and line budget respected

MemoryDesignLinter
  -> memory changes follow design constraints
  -> prompt budget and retrieval behavior remain bounded

AntiCheatChecker
  -> runtime code does not read gold-answer fields
  -> no task-id or answer hard-coding
  -> no benchmark or judge modification
```

Training diagnostics may include mini-batch answers, but runtime memory code must not access them.

### 5. Preserve failed lessons

Failed candidates should write reusable lessons:

```json
{
  "candidate_id": "cand_0012",
  "parent_candidate": "cand_0007",
  "mini_batch_task_ids": ["..."],
  "patch_summary": "Raised top_k and inserted more memories.",
  "parent_score": 2.0,
  "candidate_score": 1.0,
  "why_failed": "More memories introduced irrelevant guidance.",
  "do_not_repeat": "Do not increase top_k without relevance filtering and budget caps.",
  "possible_next_direction": "Improve condition matching before increasing recall."
}
```

Future proposer runs should read this file before editing.

### 6. Select candidates with Pareto logic

Validated candidates are compared on D_val. A candidate dominates another candidate if it is no worse on all validation tasks and better on at least one. Non-dominated candidates form a Pareto frontier. The final winner is selected from validated candidates, while future parents can be sampled from the frontier to avoid over-optimizing a single average-score winner.

## Repository Layout

```text
MemEvolve/
  core/                       # orchestration logic
  evaluation/                 # GAIA split and tiered evaluator
  experience/                 # candidate manifests and failed lessons helpers
  guardrails/                 # rule-based audits
  proposer/                   # Codex proposer and policy
  replay/                     # replay library construction
  run_external_memory_evolve_driver.py
  run_memory_harness_evolve.py
  phase_candidate.py

EvolveLab/
  providers/                  # memory providers, including lightweight_memory
  config.py                   # provider configuration

run_flash_searcher_mm_gaia.py # GAIA runner
run_flash_searcher_mm_xbench.py
requirements.txt
```

## Setup

```bash
git clone https://github.com/z961814350-jpg/memoryharnessevolve.git
cd memoryharnessevolve
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then fill `.env` with your model/search provider credentials. `.env.example` contains variable names only; do not commit `.env`.

## Data Preparation

Place GAIA validation metadata and attachments under:

```text
data/gaia/validation/metadata.jsonl
data/gaia/validation/<attachments>
```

The split manager expects GAIA validation records with Level-1, Level-2, and Level-3 items. Level-1 is used for replay memory construction, Level-2 is split into feedback and validation, and Level-3 is reserved for final testing.

## Reproduction Commands

### 1. Create a run id

```bash
export ROOT="$PWD"
export RUN_ID="gaia_memory_harness_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/runs/$RUN_ID/logs"
echo "$RUN_ID" > "$ROOT/runs/latest_evolve_run_id.txt"
```

### 2. Build baseline and start the external evolution driver

```bash
export CODEX_PROPOSER_MODEL=GPT-5.5
export GAIA_TASK_TIMEOUT_SEC=1200

python -u -m MemEvolve.run_external_memory_evolve_driver \
  --workspace "$ROOT" \
  --run-id "$RUN_ID" \
  --provider lightweight_memory \
  --iterations 20
```

The driver initializes the baseline, prepares the GAIA split, builds or mounts the replay memory library, launches bounded candidate proposals, applies rule audits, runs mini-batch gates, validates passing candidates, and writes candidate manifests under `runs/<run_id>/experience/candidates/`.

### 3. Run one candidate phase manually

If you want to control candidate proposal and gating separately:

```bash
python -m MemEvolve.phase_candidate start \
  --workspace "$ROOT" \
  --run-id "$RUN_ID" \
  --provider lightweight_memory

python -m MemEvolve.phase_candidate gate \
  --workspace "$ROOT" \
  --run-id "$RUN_ID" \
  --provider lightweight_memory
```

### 4. Monitor candidate progress

```bash
RUN_ID=$(cat runs/latest_evolve_run_id.txt)
find "runs/$RUN_ID/experience/candidates" -name manifest.json -maxdepth 3 -print
```

To inspect scores:

```bash
python - <<'PY'
import json, pathlib
run_id = pathlib.Path('runs/latest_evolve_run_id.txt').read_text().strip()
for path in sorted(pathlib.Path('runs', run_id, 'experience/candidates').glob('cand_*/manifest.json')):
    data = json.loads(path.read_text())
    print(path.parent.name, data.get('status'), data.get('scores', {}).keys())
PY
```

## Candidate Repair Loop

A failed candidate can be repaired on the same mini-batch for a bounded number of attempts. The intended rule is:

```text
repair up to 3 rounds
  -> each round uses the same mini-batch
  -> stop early if repaired candidate strictly exceeds parent
  -> otherwise write failed lesson
```

The repair proposer may inspect training mini-batch answers for diagnosis, but the patch must not make runtime code read or embed those answers.

## Publish-Safe Contents

This repository should not include:

```text
.env
.env.*
runs/
downloads/
storage/
data/
experiment reports
paper notes
large model caches
private API logs
```

Only `README.md` should be published as documentation. Other design notes should remain outside the public repository.

## License

See `LICENSE`.
