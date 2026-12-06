# Quantum Algorithms for VLSI Design and Test

A simulation-based investigation of quantum search and optimization methods for toy VLSI problems. The motivation is to understand how hardware-design constraints can be expressed as quantum oracles or optimization objectives, and whether the results compare meaningfully with conventional algorithms.

## Two modules

- [Module 1: Cell placement](module1_placement/): place four logic cells on seven sites while satisfying uniqueness and selected adjacency constraints. Grover search uses binary site encoding and a constraint oracle; QAOA uses a one-hot QUBO formulation. Exhaustive enumeration, backtracking and simulated annealing provide classical comparisons.
- [Module 2: ATPG](module2_atpg/): model stuck-at faults in a full adder, mark inputs that distinguish fault-free and faulty outputs with a Grover oracle, and extend the approach to a generalized fault family including undetectable cases.

## Repository map

- [shared_framework/](shared_framework/) — common oracle, diffusion, Grover and visualization functions.
- [module1_placement/](module1_placement/) — encodings, placement oracle, QAOA pipeline, classical baselines, viewers and tests.
- [module2_atpg/](module2_atpg/) — fault models, ATPG oracle, generalized faults, viewers and tests.
- [docs/](docs/) — design notes, project reports and research handoffs.
- [environment.yml](environment.yml), [requirements.txt](requirements.txt) — pinned software environment.

## Current status

The repository includes both Grover modules, the QAOA placement arm, classical baseline implementations and tightness-QUBO development. The anchor benchmark covers a small enumerated instance, not industrial-scale placement. The broader constraint-tightness study and generalizations are research in progress.

## Reproduction

Use the pinned Python 3.10 / Qiskit 1.2.4 / Aer 0.15.1 environment. The documented GPU route uses WSL2 Ubuntu and CUDA 11.8 runtime; GPU is not required for every test. From the repository root, use the existing plain Python assertion scripts, e.g. `python -m module1_placement.qaoa.tests.test_one_hot_qubo`. Preserve the archived package versions and verify ground truth separately for each configuration.

All experiments described here are simulated. The project does not demonstrate an industrial EDA replacement, physical quantum-device execution, or end-to-end quantum speedup.

## Environment and validation

The [workspace guide](docs/Workspace_Workflow_Guide.md) documents WSL2, the `grover-vlsi` Conda environment and the GPU workflow. In the documented Linux environment, run `conda env create -f environment.yml` and `conda activate grover-vlsi`. The export records Python 3.10.20, Qiskit 1.2.4, Aer GPU for CUDA 11 at 0.15.1, NumPy 1.26.4, SciPy 1.15.3 and Matplotlib 3.8.4. These are snapshot pins. Qiskit and Aer execute the simulated circuits, NumPy and SciPy support numerical objectives, and Matplotlib supports visualization. Jupyter and other workstation tooling are also present in the exported environment. Use the assertion modules under the two research modules for checks. Setup and tests were untested during this review.

## Examples and references

The [placement viewer](module1_placement/viewer/module1_viewer.html) and [ATPG viewer](module2_atpg/viewer/module2_viewer.html) are checked-in demonstrations. See the [placement walkthrough](docs/walkthrough.md), [generalized fault walkthrough](docs/walkthrough_generalized.md), and [project report](docs/Grover_VLSI_Project_Report.docx) for the modeled problems and reporting context. The inputs are encoded toy instances. Consult [the placement oracle](module1_placement/placement_oracle.py) and [full adder](module2_atpg/full_adder.py) for their implementation.

The [shared Grover utilities](shared_framework/grover_utils.py) implement the search loop from [Lov Grover’s original algorithm](https://doi.org/10.1145/237814.237866). The [QAOA circuit](module1_placement/qaoa/qaoa_circuit.py) implements the optimization approach introduced by [Farhi, Goldstone and Gutmann](https://arxiv.org/abs/1411.4028) for the project’s placement objective.
