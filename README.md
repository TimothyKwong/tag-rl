# Project Tag

A 1v1 game of tag in Godot where both players can be controlled by reinforcement-learning agents. A chaser tries to tag a runner on a procedurally generated map with obstacles, and the agents are trained against each other in self-play.

<!-- TODO: confirm. The old description mentioned a cooperative element (e.g. pulling a lever so neither player dies). Add it back if it is part of the game. -->


## Table of Contents
* [Overview](#overview)
* [Features](#features)
* [Prerequisites](#prerequisites)
* [Installation & Setup](#installation--setup)
* [Usage](#usage)
* [Model Inference (ONNX)](#model-inference-onnx)
* [Repository Layout](#repository-layout)
* [License](#license)


## Overview
The game runs in Godot, and training runs in Python with PyTorch. The two communicate through a modified version of [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents). Each agent sees its surroundings through partial observations: the states of the agents and obstacles it can see, a 96x96 camera image, and a lidar scan. It moves by choosing one of 16 discrete actions.

Two policies are trained and compared:
* **`baselinePolicy`:** a feed-forward policy.
* **`wmPolicy`:** a world-model policy with LSTM memory.

Trained policies are exported to ONNX and run inside the game, on desktop and in the browser.

> 💡 **Tip:** Place a gameplay screenshot or a demo GIF here.


## Features
* **Tag gameplay:** chaser and runner roles, which can swap between rounds, on procedurally generated obstacle layouts.
* **Partial observability:** each agent only knows about what it can see, through line-of-sight checks, a per-agent camera and lidar.
* **Self-play training:** PPO training of both roles in Python, with live plots and checkpoints.
* **Evaluation:** policies play matches against scripted opponents (stationary, random) and against each other. Results are logged per match and summarized in a payoff table.
* **ONNX inference:** trained policies play inside the game, through C# on desktop and `onnxruntime-web` in the browser.
* **Web build:** playable in the browser on GitHub Pages, with a dropdown to choose the opponent's model.
<!-- TODO: add additional features -->


## Prerequisites
* **Python:** `3.13`
* **Godot Engine:** `4.6.x` or newer
  * *Optional:* the **.NET edition**, only needed to run ONNX inference on desktop through `PolicyRunner.cs`

## Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd tag
```
The modified Godot RL Agents addon is included in `game/externals/`, so there are no submodules to fetch.

### 2. Create and Activate the Virtual Environment
Create the virtual environment, activate it, and install the required Python dependencies.
**Dependencies:** `godot-rl` `torch` `matplotlib` `"ray[tune]"` `pyqtgraph` `PyQt6` `pytest`
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Patch the Installed `godot_env.py`
This project uses a modified `GodotEnv` (`from godot_rl.core.godot_env import GodotEnv`), but `pip install` puts the **unmodified** file in `.venv`. After installing, apply the change by hand.

Around **line 221**, in `step()`, the truncated flags must come from Godot's reply:
```python
np.array(response["trunc"]).tolist()
```
Without this, episodes that end by timeout are never reported as truncated. Repeat this step whenever `.venv` is recreated or `godot-rl` is reinstalled.

### 4. Open the Game
Open `game/project.godot` in Godot 4.6 or newer. If you use the .NET edition for desktop ONNX inference, build the C# project once (**Build** button, top right).

## Usage
All settings (environment, training, evaluation, devices, output folders) are in `config.yaml`.

**Train:**
```bash
python train.py
```
<!-- TODO: add arguments, if any, and how to select baseline vs wm -->

**Evaluate** policies against scripted opponents and each other:
```bash
python evaluate.py
```

**Export** a checkpoint to ONNX for the game (see [Model Inference](#model-inference-onnx)):
```bash
python export_onnx.py --checkpoint runs/baseline/checkpoints/final_*.pt --mode baseline --output-dir game/models
```


## Model Inference (ONNX)
Trained checkpoints are exported with:
```bash
python export_onnx.py --checkpoint runs/<mode>/checkpoints/final.pt --mode <baseline|wm> --output-dir game/models
```
This writes `<name>.onnx` and `<name>.json` (input shapes and memory size) to `game/models/`.

* **Desktop (Godot .NET):** inference runs through `game/PolicyRunner.cs`.
* **Web build:** C# is not available, so inference runs in the browser with `onnxruntime-web`. The JS runner lives in the export preset's **HTML → Head Include**, and the game sends observations to it from `character_controller_ai_web.gd`. Models are packed into the `.pck` from `game/models/`.

> ⚠️ **Note:** Inference was only tested with `baselinePolicy`. Models with memory (`wmPolicy`) have not been tested, either through the C# script.


## Repository Layout
```
.
├── docs/                 web export (served by GitHub Pages) and documentation
├── game/                 Godot project
│   ├── externals/        modified Godot RL Agents addon
│   ├── models/           exported .onnx + .json models
│   └── PolicyRunner.cs   desktop ONNX inference
├── runs/
│   ├── baseline/
│   │   ├── checkpoints/
│   │   ├── logs/
│   │   └── plots/
│   └── world_model/      same layout
├── src/                  training code (models, PPO)
├── tests/
├── config.yaml  evaluate.py  export_onnx.py  requirements.txt  train.py
```


## License
The Godot RL Agents addon in `game/externals/` is licensed under its own license (see `game/externals/LICENSE`).
<!-- TODO: add this project's license -->