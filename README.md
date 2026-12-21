# Sakshi: Witness Constrained Phase Transition Dynamics

Sakshi is a research project on persistent neural memory and Witness-governed learning. Its current PTD experiments study how graph constraints determine which beliefs follow from evidence and which coordinates can store memory.

## Repository structure

| Location | Contents |
|---|---|
| [src/sakshi/block_ptd/](src/sakshi/block_ptd/) | Model layers, parallel scans, baselines, and benchmark tasks |
| [scripts/](scripts/) | Experiment runners and evaluation tools |
| [tests/](tests/) | Tests for scan correctness, model behavior, and experiment utilities |
| [results/raw/](results/raw/) | Archived benchmark results |
| [docs/](docs/) | [Architecture and results](docs/dual_state_phase_memory.md) and [experiment history](docs/experiments_history.md) |

## Setup

Use Python 3.10 or newer. From the repository root, install the project and run the tests.

    python -m pip install -e ".[test]"
    python -m pytest -q -p no:cacheprovider

## Authors

Sujato Dutta
