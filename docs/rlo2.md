# RLO 2.0 — mathematical foundation (pre-learning)

One general optimization agent, trained by its own experience. This package
implements the **deterministic pre-learning foundation**, not a new solver or
a trained agent. The existing `rlo/` package and experiments are unchanged.

## Design decisions

- Strict original constraints. No mandatory unserved variables, artificial slack,
  or automatic repair. GAP and CVRP generators choose feasible capacities using
  a discarded randomized partition, not a stored expert solution.
- One sparse numerical MILP representation, with lower/upper row bounds, binary,
  integer and continuous domains, and canonical minimization. The original
  objective sign is retained for reporting. No family names in the encoder.
- Environment uses float64, conservative numerical tolerances and activity-based
  propagation. "Not proven infeasible" is not "feasible". An independent
  native checker and complete mathematical vector check are required.
- Commitments and trial point values are separate. FIX restricts a domain; SET
  changes a trial point and supports atomic multi-variable edits; RELEASE removes
  a commitment. FINISH checks the point and can fill missing zero-cost
  continuous auxiliaries once all discrete values are present. It checks the
  lower bounds first and optionally solves a feasibility LP (allow_lp=False
  disables it). All supplied values stay fixed. STOP_BINARY explicitly commits free binaries to zero;
  remaining continuous variables may still require completion. After a rejected single binary probe,
  use the returned state even when accepted is false. The opposite value is
  implied in this branch. RELEASE clears conditional deductions and recomputes
  implied values while preserving unrelated explicit trial edits. Rejections
  are visible; no invisible re-selection, and no claim every episode completes.
- No reward, solver demonstration, or training reference in the environment.
  Outcome, assigned objective contribution, candidate and constraints are
  exposed. References are a separate offline evaluation operation.
- No fixed-size neural inputs. Float32 graph features (safe positive scales and
  explicit infinity indicators) are derived from float64 mathematical data.
  Sparse bidirectional edge attention and four graph-local global tokens; no
  full quadratic attention. The default backbone is width 64, 3 blocks, 4 heads.
  Static arrays are cached. Dynamic features and embeddings are rebuilt from
  the present state. The full coefficient matrix is retained in the Model.
- Random node features are optional (default zero); when used, they remain
  fixed within an episode. They are not a guarantee of universal expressiveness.
- The CPU propagation path is deliberately the readable reference engine.
  The encoder is CUDA-capable and supports heterogeneous ragged batches; no
  separate GPU propagation implementation in this first stage. Profile first.
- The stochastic interfaces distinguish the agent view from realized data; no
  stochastic transitions, distribution inference, or risk guarantees are
  implemented yet. Operators/uncertainty node types can extend the graph.

## Initial problem sizes

| Family | Training | Interpolation | Extrapolation |
| --- | --- | --- | --- |
| knapsack | 9,11,13,15,17 | 10,12,14,16 | 20,24 |
| GAP | 5,7,9,11 | 6,8,10 | 14,16 |
| CVRP | 5,7,9,11 | 6,8,10 | 14,16 |

GAP uses 2–3 resources and CVRP at most 2–3 vehicles. Vary capacity tightness,
cost or profit correlations, and spatial clustering. Structural tests add a
second resource, item conflicts, or a route-length bound. Alternative GAP
rows and single-commodity-flow CVRP share native instance data with their
ordinary counterpart. Seen-size validation uses independent seeds. To test
leave-one-family-out later, pass a subset to `train_stream(families=...)`; the
excluded family's validation/test sets already exist by construction. The
default training stream mixes instances, widths and families.

The separate frozen split manifests define held-out instances. Build validation
first; do not build/read the test references for model selection. No reference
file is ever read by the training generator.

## Modules

- `model.py`: validated immutable numerical model, readable formulation builder,
  NPZ serialization.
- `problems.py`: three native generators and formulations, native checkers.
- `propagation.py`, `environment.py`: exact numerical operations, necessary
  feasibility certificates, state snapshot/restore, candidate facts and transitions.
- `encoding.py`, `encoder.py`: cached static features, dynamic graph batch,
  local edge attention and global summaries. Heads are left to the learning stage.
- `data.py`, `evaluation.py`, `rollout.py`: frozen split manifests, evaluation-only
  references (DP or SciPy/HiGHS MILP, no PyVRP dependency), diagnostic policies
  and metrics. Time-limited incumbents/dual bounds are labeled separately.
- `uncertainty.py`: future joint-law, observations, true/agent-view and transition
  protocols. No claim that uncertainty has been solved in this phase.

## Digital Research Alliance of Canada (Narval, Fir, Nibi)

Use a separate virtual environment and keep original RLO jobs/checkpoints intact.
From a login node, load the cluster's available module versions and install
from the Alliance wheelhouse; do not download packages on compute nodes.

```bash
module load StdEnv/2023 python/3.11
python -m venv "$HOME/venvs/rlo2"
source "$HOME/venvs/rlo2/bin/activate"
python -m pip install --no-index numpy scipy torch
python -c 'import numpy, scipy, torch; print(numpy.__version__, scipy.__version__, torch.__version__)'
cd /path/to/RLO
python -m unittest discover -s tests_rlo2 -v
```

If the wheelhouse versions/modules differ on your cluster, use `module spider`
and `avail_wheels`. Existing Alliance-compatible venvs can also be used via
`RLO2_VENV`. The scripts run in the checkout root using Python imports;
no editable installation is required.

Run CPU smoke/tests and CUDA encoder verification independently (substitute
your allocation if necessary):

```bash
sbatch --account=YOUR_ACCOUNT scripts/rlo2_cpu.sbatch
sbatch --account=YOUR_ACCOUNT scripts/rlo2_gpu.sbatch
```

Both scripts record the commit and package versions in Slurm output. GPU
preflight fails rather than silently falling back to CPU. CPU smoke policies
are diagnostic attempts, not RLO solvers; the myopic diagnostic ranks fix-to-one choices.
Missing discrete decisions stay incomplete. A certified dead end applies only
to the current commitments. No reward or automatic backtracking is imposed.

Prepare validation data in scratch (128 instances per cell by default, 32 for the quick example below):

```bash
export RLO2_DATA="$SCRATCH/RLO2_data"
python -m rlo2 build-set --root "$RLO2_DATA" --split validation --count 32
python -m rlo2 references --split-dir "$RLO2_DATA/validation" --index 0
```

Reference jobs can be chunked in reproducible Slurm arrays. For each task,
`RLO2_CHUNK` instances are processed; already-present results are skipped.
For example:

```bash
export RLO2_SPLIT_DIR="$RLO2_DATA/validation" RLO2_CHUNK=16
N=$(python -c 'import json,os; print(len(json.load(open(os.environ["RLO2_SPLIT_DIR"]+"/manifest.json"))))')
sbatch --account=YOUR_ACCOUNT --array="0-$(((N+RLO2_CHUNK-1)/RLO2_CHUNK-1))%4" scripts/rlo2_references.sbatch
```

Every reference records status, verified incumbent and certified dual bound
when supplied by HiGHS. A heuristic/time-limited incumbent is not an optimality
certificate. Build the test split separately only when the evaluation protocol
is frozen. Avoid repeated use of test data for decisions.

For benchmarking increasing sizes without any training:

```bash
python -m rlo2 bench --device env-only --family cvrp --axis extrapolation
python -m rlo2 bench --device cuda --batch 8 --family mixed
```

Run CUDA only on an allocated GPU node. CPU smoke and reference generation
do not require PyTorch. GPU memory/time measurements on actual Alliance
hardware are required before any learning campaign.

Add `--extended` to build-set for 2× and 3× extrapolation cells. Keep the
smaller grid for development. Existing manifests are unchanged.

For replay before FINISH, store `state.replay_inputs()` alongside the instance ID
and use `env.from_assignment(**inputs)` with the same environment settings.
Commitments alone omit probe deductions and trial edits. Use snapshot/restore
for terminal states. Failed binary probes increment `failed_probes` separately
from accepted steps. The environment assigns no reward penalty.
The environment checks both binary values when constructing a state, even
with propagation disabled. A dead end applies only to current commitments.

## Next step

Design and implement the solution/learning paradigms (policy, Q, actor-critic,
exploration, construction vs improvement, feasibility handling). The existing
interfaces intentionally do not choose these. In particular, no generic
continuous completion algorithm, policy head, GVF, planning or training code
is supplied here.
