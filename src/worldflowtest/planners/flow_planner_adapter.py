"""Flow Planner (Tan et al., NeurIPS 2025) as a black-box planner (planner id 14).

The released nuPlan checkpoint (``ttwhy/flow-planner`` on HuggingFace:
``model.pth`` + ``model_config.yaml``) and the authors' model code
(github.com/DiffusionAD/Flow-Planner, commit 366df76) are used unchanged.  Its
inputs have the same layout as Diffusion Planner's (32 neighbours x 21 frames,
5 static objects, 70 lanes and 25 route lanes x 20 points), so this module
reuses the MetaDrive feature construction of ``diffusion_planner_adapter``.

Adaptations, stated so they can be reported:

* the map, route and neighbour adaptations are those of
  ``diffusion_planner_adapter`` (lanes cut into segments of at most 50 m,
  boundaries from the lane width, traffic lights unknown);
* the released configuration has no dataset section, so the two values it
  references are set to the ones its normalization statistics and model
  section define (``uniform`` future downsampling, no predicted neighbours);
* the ego history is disabled in the released model, so the ego inputs are the
  anchor pose with zero padding;
* flow sampling uses a fixed seed per call, so the planner is deterministic
  given its input;
* the predicted rear-axle trajectory is tracked with the repository's
  pure-pursuit and speed-feedback controller.
"""

from __future__ import annotations

import os

import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..provenance import canonical_sha256, file_sha256
from .diffusion_planner_adapter import REAR_AXLE_TO_CENTER, _agent_features, _Episode, _to_local
from .idm import _scenario_seed
from .pdm_closed import TRACKER

FP_PLANNER_ID = 14
FP_ROOT = Path(os.environ.get("WORLDFLOW_FLOW_PLANNER_ROOT",
                              str(Path(__file__).resolve().parents[3] / "third_party/flow_planner_src")))
FP_CODE = FP_ROOT / "Flow-Planner"
FP_DEPS = FP_ROOT / "pydeps"
FP_CONFIG = FP_ROOT / "checkpoints/model_config.yaml"
FP_WEIGHTS = FP_ROOT / "checkpoints/model.pth"
FP_WEIGHTS_SHA256 = "9231b4c02968c9e42dd2881ad3e7dd4bd362796f7b2c0158e0458c4ab3bde88e"
FP_CONFIG_SHA256 = "2914c4f174e7fba8baf9ee7d42300c640a285f9d6fa13d36b78f0a3cbb9a03fe"
SAMPLING_SEED = 0
# The released configuration sets the guidance weight to 1.0, so the guided velocity equals the
# conditional one.  The unconditional branch is skipped; on a real input the two differ by 1.3e-5.
USE_CFG = False
CFG_WEIGHT = 1.0
EGO_PAST_DIM, EGO_CURRENT_DIM, HISTORY = 14, 16, 21


def _source_files() -> list[Path]:
    model = FP_CODE / "flow_planner/model"
    return sorted(model.rglob("*.py")) + sorted((FP_CODE / "flow_planner/data/normalization").glob("*.py"))


def planner_identity() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": "worldflowtest.pcwm_planner_identity_v1",
        "planner_id": FP_PLANNER_ID,
        "planner_name": "flow_planner_nuplan_release",
        "identity_kind": "source_weights_and_config",
        "runtime_action_symbol": "worldflowtest.planners.flow_planner_adapter:act",
        "reference": "Tan et al., Flow Matching-Based Autonomous Driving Planning with Advanced Interactive Behavior Modeling, NeurIPS 2025",
        "metadrive_version": str(version("metadrive-simulator")),
        "adapter_source_sha256": file_sha256(Path(__file__).resolve(strict=True)),
        "feature_source_sha256": file_sha256((Path(__file__).parent / "diffusion_planner_adapter.py").resolve(strict=True)),
        "weights_sha256": file_sha256(FP_WEIGHTS),
        "config_sha256": file_sha256(FP_CONFIG),
        "model_source_sha256": {str(p.relative_to(FP_CODE)): file_sha256(p) for p in _source_files()},
        "parameters": {"sampling_seed": SAMPLING_SEED, "use_cfg": USE_CFG, "cfg_weight": CFG_WEIGHT,
                       "rear_axle_to_center_m": REAR_AXLE_TO_CENTER, "tracker": TRACKER, "device": "cpu"},
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


_MODEL: Any = None
_SAMPLE_CLASS: Any = None


def _model():
    global _MODEL, _SAMPLE_CLASS
    if _MODEL is None:
        if file_sha256(FP_WEIGHTS) != FP_WEIGHTS_SHA256 or file_sha256(FP_CONFIG) != FP_CONFIG_SHA256:
            raise ValueError("Flow Planner release files changed")
        if str(FP_CODE) not in sys.path:
            sys.path.insert(0, str(FP_CODE))
        if str(FP_DEPS) not in sys.path:
            sys.path.append(str(FP_DEPS))  # after the environment, so it cannot shadow installed packages
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from flow_planner.data.dataset.nuplan import NuPlanDataSample

        config = OmegaConf.merge(
            OmegaConf.load(FP_CONFIG),
            {"device": "cpu", "data": {"dataset": {"train": {"future_downsampling_method": "uniform",
                                                             "predicted_neighbor_num": 0}}}},
        )
        model = instantiate(config.model)
        state = torch.load(FP_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict({k[len("module."):]: v for k, v in state.items() if k.startswith("module.")}, strict=True)
        model.device = "cpu"
        model.eval()
        _MODEL, _SAMPLE_CLASS = model, NuPlanDataSample
    return _MODEL, _SAMPLE_CLASS


def _predict(data: dict[str, np.ndarray], use_cfg: bool = USE_CFG) -> np.ndarray:
    """Local rear-axle prediction [80, 4] (x, y, cos, sin) from the model inputs."""
    model, sample_class = _model()
    tensor = lambda key: torch.as_tensor(data[key])[None]
    ego_current = np.zeros(EGO_CURRENT_DIM, dtype=np.float32)
    ego_current[2] = 1.0
    ego_past = np.zeros((HISTORY, EGO_PAST_DIM), dtype=np.float32)
    ego_past[:, 2] = 1.0
    sample = sample_class(
        batched=True,
        ego_past=torch.as_tensor(data.get("ego_past", ego_past))[None],
        ego_current=torch.as_tensor(data.get("ego_current", ego_current))[None],
        neighbor_past=tensor("neighbor_agents_past"),
        lanes=tensor("lanes"),
        lanes_speedlimit=tensor("lanes_speed_limit"),
        lanes_has_speedlimit=tensor("lanes_has_speed_limit"),
        routes=tensor("route_lanes"),
        routes_speedlimit=tensor("route_lanes_speed_limit"),
        routes_has_speedlimit=tensor("route_lanes_has_speed_limit"),
        map_objects=tensor("static_objects"),
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(SAMPLING_SEED)
        output = model(sample, mode="inference", use_cfg=use_cfg, cfg_weight=CFG_WEIGHT)
    return output[0, 0].detach().cpu().numpy().astype(np.float64)


_EPISODE: _Episode | None = None
_KEY: tuple[int, int, int] | None = None
_LAST_STEP = -1
_LAST_POS = None
ROUTE_STATS = {"episodes": 0, "route_found": 0}


def _continues_episode(env: Any, vehicle: Any) -> bool:
    """True iff this call is the next step of the episode seen on the previous call."""
    global _LAST_STEP, _LAST_POS
    step = int(env.engine.episode_step)
    pos = np.asarray(vehicle.position, dtype=np.float64)[:2]
    same = (step == _LAST_STEP + 1 and _LAST_POS is not None
            and float(np.linalg.norm(pos - _LAST_POS)) < 5.0)
    _LAST_STEP, _LAST_POS = step, pos
    return same


def _controlled_vehicle(env: Any) -> Any:
    vehicle = getattr(env, "agent", None) or getattr(env, "vehicle", None)
    if vehicle is None:
        raise RuntimeError("Flow Planner adapter cannot resolve the ego vehicle")
    return vehicle


def model_inputs(env: Any) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Model inputs for the current step, with the rear-axle position and heading."""
    global _EPISODE, _KEY
    ego = _controlled_vehicle(env)
    key = (id(getattr(env, "engine", None)), id(ego), _scenario_seed(env))
    if not _continues_episode(env, ego) or _EPISODE is None or _KEY != key:
        _EPISODE, _KEY = _Episode(env, ego), key
        ROUTE_STATS["episodes"] += 1
        ROUTE_STATS["route_found"] += int(_EPISODE.map.route_found)
    step = int(env.engine.episode_step)
    h0 = float(ego.heading_theta)
    center = np.asarray(ego.position, dtype=np.float64)
    rear = center - REAR_AXLE_TO_CENTER * np.array([np.cos(h0), np.sin(h0)])
    anchor = np.array([rear[0], rear[1], h0])
    current = _EPISODE.history.record(env, ego, step)
    agents, static = _agent_features(env, ego, _EPISODE.history, current, anchor, step)
    return {"neighbor_agents_past": agents, "static_objects": static, **_EPISODE.map.features(anchor)}, rear, h0


def plan(env: Any) -> np.ndarray:
    """World-frame rear-axle trajectory [80, 4] (x, y, heading, speed)."""
    data, rear, h0 = model_inputs(env)
    pred = _predict(data)
    c, s = np.cos(h0), np.sin(h0)
    xy = np.stack((rear[0] + pred[:, 0] * c - pred[:, 1] * s, rear[1] + pred[:, 0] * s + pred[:, 1] * c), axis=1)
    heading = np.arctan2(pred[:, 3], pred[:, 2]) + h0
    full = np.vstack((rear, xy))
    speed = np.linalg.norm(np.diff(full, axis=0), axis=1) / 0.1
    return np.column_stack((xy, heading, speed))


def act(observation: Any, env: Any) -> np.ndarray:
    del observation
    ego = _controlled_vehicle(env)
    trajectory = plan(env)
    h = float(ego.heading_theta)
    v = max(float(ego.speed), 0.0)
    rear = np.asarray(ego.position, dtype=np.float64) - REAR_AXLE_TO_CENTER * np.array([np.cos(h), np.sin(h)])
    local = _to_local(trajectory[:, :2], np.array([rear[0], rear[1], h]))
    lookahead_min = max(TRACKER["lookahead_min"], v * TRACKER["lookahead_time"])
    dist = np.linalg.norm(local, axis=1)
    eligible = np.flatnonzero(dist >= lookahead_min)
    i = int(eligible[0]) if len(eligible) else len(local) - 1
    target = local[i]
    lookahead = max(float(np.linalg.norm(target)), lookahead_min)
    steering = np.arctan(TRACKER["wheelbase"] * 2.0 * float(target[1]) / (lookahead * lookahead)) / TRACKER["max_steer"]
    acc = TRACKER["gain"] * (float(trajectory[i, 3]) - v)
    throttle = acc / TRACKER["a_max"] if acc >= 0 else acc / TRACKER["b_max"]
    action = np.clip(np.asarray((steering, throttle), dtype=np.float32), -1.0, 1.0)
    if not np.all(np.isfinite(action)):
        raise RuntimeError(f"Flow Planner produced an invalid action: {action!r}")
    return action


def reset_cached_policy() -> None:
    global _EPISODE, _KEY, _LAST_STEP, _LAST_POS
    _EPISODE, _KEY = None, None
    _LAST_STEP, _LAST_POS = -1, None


__all__ = ["FP_PLANNER_ID", "ROUTE_STATS", "act", "model_inputs", "plan", "planner_identity", "reset_cached_policy"]
