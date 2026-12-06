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
