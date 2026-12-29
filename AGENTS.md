# AGENTS.md

This file provides guidance to every coding agent working in this repository: Claude Code, Codex,
OpenCode, Antigravity and others. It is the only copy. `CLAUDE.md` just imports it, so edit the rules here.

## Hard constraints

These are not stylistic preferences — violating them breaks reproducibility or the publication track.

- **Package-lock barrier.** Python 3.10.20, qiskit 1.2.4, qiskit-aer(-gpu-cu11) 0.15.1, numpy 1.26.4,
  scipy 1.15.3, matplotlib 3.8.4, nvidia-cuda-runtime-cu11 11.8.89. Never change a package version
  without the user explicitly authorizing it. `environment.yml` / `requirements.txt` are exact exports.
- **No pytest, ever.** All 22 test files are plain scripts: bare `assert` inside a `main()`, run via
  `python -m <module.path>`, ending in a printed `STAGE N: PASS` banner. Do not add a test framework,
  do not convert existing tests, do not name fixtures.
- **Git is the user's domain.** Read-only `log`/`show`/`diff`/`status` only. Never commit, stage, push,
  restore, or clean. Report repo state and leave disposition to the user.
- **Scientific integrity.** Never tune a parameter to chase a nicer number. A result that contradicts the
  hypothesis is a finding to investigate and report, not to smooth over. Show raw evidence (full tables),
  not just summaries — a count that matches an expectation is not the same as verifying each case.
- **Ground truth is brute-forced fresh**, per configuration — never carried over, interpolated between
  data points, or assumed to generalize from an anchor case.

## Execution environment (Windows host, WSL2 interpreter)

Files live on the Windows drive at `D:\Projects\Quantum_VLSI`; the only Python that can run them is the
`grover-vlsi` conda env **inside WSL2** (that is where CUDA 11.8 + GPU-enabled qiskit-aer live). The
NVIDIA driver is Windows-side only. Both paths are the same files — `/mnt/d/Projects/Quantum_VLSI` is the same
directory, no syncing.

Run a single test (the standard invocation from a Windows-side shell):

```bash
MSYS_NO_PATHCONV=1 wsl.exe -- bash -c 'cd /mnt/d/Projects/Quantum_VLSI && /home/akash_kishore/miniconda3/envs/grover-vlsi/bin/python -m module1_placement.qaoa.tests.test_one_hot_qubo 2>&1 | tail -30'
```

Two gotchas, both of which have cost time before:

- `MSYS_NO_PATHCONV=1` is required or Git Bash mangles `/mnt/d/...` arguments before `wsl.exe` sees them.
- **Do not use shell variables for the interpreter path** across the `wsl.exe` boundary (`PY=...; "$PY" -m ...`
  fails — Git Bash eats `$VAR` during argument marshalling). Spell out the absolute interpreter path.

`_recon_run.sh` is a batch runner taking module paths as args (redirects to `/tmp/recon_out.txt`, prints
`EXIT=` and a tail per module) — useful for running several tests in one call.

GPU check: `python shared_framework/tests/gpu_test.py`. GPU is optional everywhere; see below.

## Architecture

Two independent VLSI subproblems share one Grover core. Both are simulated (no real hardware).

**`shared_framework/`** — algorithm-agnostic Grover machinery: `oracle.py` (`bitstring_oracle`,
`constraint_oracle`, `_mcz`), `diffusion.py` (`diffusion_operator`), `grover_utils.py`
(`optimal_iterations`, `build_grover_circuit`, `run_circuit`), `visualization.py` (`plot_counts`,
`sweep_iterations`).

**`module1_placement/`** — place 4 logic cells on 7 sites (2×4 grid minus position (1,3)). Two encodings
coexist deliberately:

- *Grover path*: 3-bit-per-cell binary encoding, 27 qubits (`placement_oracle.py`). Code 7 is an invalid
  state needing an explicit validity penalty. Qubit budget is hand-allocated by constant
  (`CELL_QUBITS`, `COLLISION_FLAG_QUBITS`, `VALIDITY_FLAG_QUBITS`, `ADJACENCY_FLAG_QUBITS`).
- *QAOA path* (`qaoa/`): one-hot encoding, 28 qubits — `(cell, site)` → one variable. One-hot
  **cannot represent** an invalid site, so no validity term is needed. Pipeline:
  `one_hot_qubo.build_qubo()` → `qaoa_circuit` (`_qubo_to_ising` via `x=(1-Z)/2`, then `RZ(2γh)` cost
  layer + `RX(2β)` mixer) → `qaoa_objective` (sampled expectation) → `qaoa_optimizer` (COBYLA).
  `qubit_mapping.py` is the single source of truth for `(cell,site) ↔ qubit index`.

`classical_baseline.py` (exhaustive enumeration; the 96-placement ground truth) and
`classical_baselines/` (backtracking, simulated annealing) are the comparison baselines.
`lightweight_boundary_case.py` is a self-contained smaller toy (own QUBO/circuit/decode) for fast
boundary experiments — it does not import the 28-qubit path.

**`module2_atpg/`** — stuck-at fault detection on a full adder: `full_adder.py` (fault-free) and
`faulty_adder.py` (fault-injected) are compared by `atpg_oracle.py`, which flags inputs where outputs
diverge. `generalized_faults/` extends this to an 11-site fault family: `fault_family.py` (the `FaultSite`
model, classical evaluators, detecting-input counts, and embedded correctness proofs), plus a 10-qubit
`generalized_oracle.py` that computes good and faulty `T`/`Cout`/`Sum` into separate qubits and XORs them
into a flag. Some fault sites are provably undetectable (M=0) — that lemma is verified end-to-end, not
assumed.

**QUBO representation** (shared by `one_hot_qubo` / `tightness_qubo`): `dict` keyed by `frozenset` of
`(cell, site)` tuples → `float`. Length-1 keys are linear, length-2 quadratic; nothing higher-order.
Because keys are frozensets, a length-2 key always holds two *distinct* variables — relied on by energy
derivations.

### QUBO cost-term conventions

`H = H_onehot + H_collision + H_adjacency`, weights `PENALTY_A=10`, `PENALTY_B=10`, `PENALTY_C=-2`.

- `H_onehot` = `A(Σ_s x[c,s] − 1)²`, expanded to linear `−A` and quadratic `+2A`; **the `+1` constant is
  dropped**, so a valid placement's base energy is `−4A = −40`, not 0. Energy comparisons must account for this.
- `H_adjacency` has **two inequivalent forms**. `one_hot_qubo.build_qubo()` is *reward* form
  (`C<0` over the 16 adjacent ordered site pairs, rewarding satisfaction). `tightness_qubo.py` is
  *penalty* form (`P>0` over the **26 non-equal, non-adjacent** ordered pairs, penalizing violation).
  On a one-hot placement satisfying `k` of `R` required pairs these are `C·k` vs `P·(R−k)` — affine in
  `k`, so they agree only up to a constant when `P=|C|`, and differ off the one-hot subspace regardless.
  Do not treat them as interchangeable or expect the same ground energy (reward form gives `−44.0` for
  the committed 2-pair case; penalty form gives `−40.0`).
- The `u==v` exclusion in penalty form is load-bearing: including same-site pairs would write `P` onto
  `H_collision`'s existing keys instead of adding new terms, silently corrupting the collision penalty.
- `build_qubo(alpha)` scales all weights **uniformly**, which is inert for QAOA: `exp(-iγαH)` is just a
  reparameterization of `γ`. A uniform-α sweep is not a tightness sweep — only weight *ratios* (e.g. `P/A`)
  change the physics.

### GPU→CPU fallback

`grover_utils.run_circuit()` and `qaoa_objective` both wrap the run in try/except. Two details that look
like bugs but are intentional: constructing `AerSimulator(device="GPU")` **never raises** without a GPU —
the failure surfaces at `.run()`, so the `try` must wrap the run call, not the constructor. And the seed
must be forwarded to *both* the GPU and CPU paths, or results silently depend on which device ran.

**Grover-side tests are unseeded** — `run_circuit` accepts an optional `seed_simulator`, but these
tests pass none, so sampled Grover numbers
and generated plots (e.g. `shared_framework/tests/sweep_trivial_oracle.png`) drift between runs. A changed
PNG in `git status` is usually this, not a real edit.

## Docs and workflow

`docs/` is the project's memory and is unusually load-bearing: phase handoff prompts, roadmaps, and
`walkthrough_*` narrative explainers. Handoff docs are the spec for what to build; roadmaps
(`Publication_Roadmap_Phase8_Onward.md`) track the publication track. Work is organized as numbered
**Phases** split into **Stages**, mirrored in commit messages ("Phase 10 - Module 1 Classical Baselines").
Newer docs supersede older ones — when a design doc conflicts with a newer handoff, the handoff wins, and
stale claims in superseded sections should be flagged rather than silently followed.

Viewers (`module1_placement/viewer/`, `module2_atpg/viewer/`) are Python generators that emit a static
self-contained HTML file; regenerate rather than hand-editing the HTML.

Do not create markdown summaries, READMEs, or docs unless asked.

## Library documentation and changes

- Use Context7 when accurate or current library documentation is needed.
- Prefer Context7 over relying on model memory for library APIs, syntax, and version-specific behavior.
- Verify Qiskit and related library APIs against the project's installed/version-pinned environment before making changes.
- Do not modify research code or dependencies unnecessarily.

## Tooling

`rtk` (installed at `C:\Users\akash\bin\rtk.exe`) is a token-reducing CLI proxy. Prefer it for inspection:
`rtk ls <path>`, `rtk read <file> -l aggressive` (signatures only), `rtk grep "<pattern>" <file>`,
`rtk find`. Fall back to native Read/Grep/Glob when you need byte-exact content — always before editing —
since rtk elides bodies. `rtk grep` needs file arguments, not bare directories.

## graphify

This project can have a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.
The folder does not exist at the moment. Until it is rebuilt, skip the rules below.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
