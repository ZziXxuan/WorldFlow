# WorldFlow

WorldFlow is a Python framework for testing autonomous vehicle planners in closed-loop simulation. It uses a generative world model to create test scenarios that adapt to the planner's response, then uses collision prediction and simulation feedback to explore a range of collision directions. 

## Installation

The evaluation pipeline uses Python 3.10, PyTorch 2.7.1, and MetaDrive 0.4.3. Run it on a machine with an NVIDIA GPU and a driver compatible with the CUDA 12.8 build of PyTorch.

From the WorldFlow repository root, create and activate a clean Conda environment:

```bash
conda create -n worldflow python=3.10 -y
conda activate worldflow
```

Install PyTorch with CUDA support, then install WorldFlow and the dependencies declared in `pyproject.toml`:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

If you need the optional planner dependencies, use `python -m pip install -e '.[public-planners]'` for the second command.

Check the installed dependencies and verify that PyTorch can see the GPU:

```bash
python -m pip check
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

The second command should print `CUDA available: True` on the evaluation machine.

## Usage

Prepare the Waymo scenarios following the [data setup instructions](data/README.md), then run the evaluation. This example uses the Intelligent Driver Model (`idm`) planner on the test split. Supply the model checkpoint paths as arguments.

```bash
bash pipelines/00_prepare_scenarios.sh
bash pipelines/01_evaluate.sh test idm /path/to/world_model.pt /path/to/collision_model.pt
```

The evaluation writes JSON reports under `runs/eval/` with collision direction coverage and simulation step counts for both methods.

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/worldflowtest/` | World model, collision prediction, simulation, and planner interfaces |
| `pipelines/` | Scenario preparation and evaluation entry points |
| `scripts/` | Evaluation utilities and top-down visualization |
| `configs/` | Planner and runtime settings |
| `scenarios/waymo/` | Waymo scenario lists and dataset splits |
