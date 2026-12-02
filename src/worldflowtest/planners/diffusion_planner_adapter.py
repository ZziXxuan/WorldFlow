"""Diffusion Planner (Zheng et al., ICLR 2025) as a black-box planner (planner id 13).

The released nuPlan checkpoint (``ZhengYinan2001/Diffusion-Planner`` on
HuggingFace: ``model.pth`` + ``args.json``) and the authors' model code
(github.com/ZhengYinan-AIR/Diffusion-Planner) are used unchanged.  This
module only rebuilds the model's input dictionary from MetaDrive, following
``diffusion_planner/data_process/{agent,map}_process.py``:

* 32 neighbours x 21 frames (2 s at 0.1 s) of [x, y, cos, sin, vx, vy, width,
  length, one-hot vehicle/pedestrian/bicycle] in the ego rear-axle frame,
  nearest first, at most 10 pedestrians/bicycles; frames before the episode are
  taken from the logged tracks and missing frames are padded with the nearest
  available state, as the original padding does, except that frames before
  the first record are extrapolated backwards at constant velocity;
* 5 static objects; 70 lanes and 25 route lanes x 20 points x [x, y, dx, dy,
  to-left, to-right, traffic-light one-hot] plus speed limits.

Adaptations, stated so they can be reported:

* nuPlan lanes are short segments grouped in roadblocks; ScenarioNet lanes can
  be hundreds of metres long, so each lane is cut into segments of at most
  50 m, and a route "roadblock" is a route lane with its left/right neighbours;
  the route itself is the lane path to the logged final position, as for
  PDM-Closed in this repository;
* lane boundaries are the centerline offset by half the lane width (ScenarioNet
  lanes carry a width, not boundary polylines);
* traffic lights are encoded as unknown;
* diffusion sampling uses a fixed seed per call, so the planner is
  deterministic given its input;
* the predicted rear-axle trajectory is tracked with the repository's
  pure-pursuit and speed-feedback controller.
"""

from __future__ import annotations

import os

import sys
import types
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import shapely
import shapely.ops
import torch
from shapely import LineString

from ..provenance import canonical_sha256, file_sha256
from .idm import _scenario_seed
from .pdm_closed import TRACKER, _bfs, _nearest_lane_id, _peer_ids

DP_PLANNER_ID = 13
DP_ROOT = Path(os.environ.get("WORLDFLOW_DIFFUSION_PLANNER_ROOT",
                              str(Path(__file__).resolve().parents[3] / "third_party/diffusion_planner_src")))
DP_CODE = DP_ROOT / "Diffusion-Planner"
DP_ARGS = DP_ROOT / "checkpoints/args.json"
DP_WEIGHTS = DP_ROOT / "checkpoints/model.pth"
DP_WEIGHTS_SHA256 = "7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45"
REAR_AXLE_TO_CENTER = 1.461  # nuPlan (Pacifica) parameter the model was trained with
SEGMENT_M = 50.0
REF_WIDTH = 3.5  # width given to the reference-route lane
ROUTE_MIN_LENGTH = 200.0  # extend the lane route along exit lanes
RADIUS = 100.0
HISTORY = 21
N_AGENTS, N_STATIC, N_LANES, N_ROUTE, N_POINTS, MAX_PED_BIKE = 32, 5, 70, 25, 20, 10
UNKNOWN_LIGHT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
SAMPLING_SEED = 0


def _source_files() -> list[Path]:
    model = DP_CODE / "diffusion_planner/model"
    return sorted(p for p in model.rglob("*.py")) + [DP_CODE / "diffusion_planner/utils/normalizer.py"]


def planner_identity() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": "worldflowtest.pcwm_planner_identity_v1",
        "planner_id": DP_PLANNER_ID,
        "planner_name": "diffusion_planner_nuplan_release",
        "identity_kind": "source_weights_and_config",
        "runtime_action_symbol": "worldflowtest.planners.diffusion_planner_adapter:act",
        "reference": "Zheng et al., Diffusion-Based Planning for Autonomous Driving with Flexible Guidance, ICLR 2025",
        "metadrive_version": str(version("metadrive-simulator")),
        "adapter_source_sha256": file_sha256(Path(__file__).resolve(strict=True)),
        "route_helper_source_sha256": file_sha256((Path(__file__).parent / "pdm_closed.py").resolve(strict=True)),
        "weights_sha256": file_sha256(DP_WEIGHTS),
        "args_sha256": file_sha256(DP_ARGS),
        "model_source_sha256": {str(p.relative_to(DP_CODE)): file_sha256(p) for p in _source_files()},
        "parameters": {"segment_m": SEGMENT_M, "reference_route_lane_width_m": REF_WIDTH, "route_min_length_m": ROUTE_MIN_LENGTH, "radius_m": RADIUS, "sampling_seed": SAMPLING_SEED,
                       "rear_axle_to_center_m": REAR_AXLE_TO_CENTER, "tracker": TRACKER, "device": "cpu"},
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


# --------------------------------------------------------------------------- model

_MODEL: Any = None
_NORMALIZER: Any = None


def _model():
    global _MODEL, _NORMALIZER
    if _MODEL is None:
        if file_sha256(DP_WEIGHTS) != DP_WEIGHTS_SHA256:
            raise ValueError("Diffusion Planner weights changed")
        if "mmengine" not in sys.modules:  # training-only file IO dependency, unused at inference
            stub = types.ModuleType("mmengine")
            stub.fileio = types.ModuleType("mmengine.fileio")
            sys.modules["mmengine"], sys.modules["mmengine.fileio"] = stub, stub.fileio
        if str(DP_CODE) not in sys.path:
            sys.path.insert(0, str(DP_CODE))
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner
        from diffusion_planner.utils.config import Config

        config = Config(str(DP_ARGS), guidance_fn=None)
        model = Diffusion_Planner(config)
        state = torch.load(DP_WEIGHTS, map_location="cpu")["ema_state_dict"]
        model.load_state_dict({k[len("module."):]: v for k, v in state.items() if k.startswith("module.")})
        model.eval()
        _MODEL, _NORMALIZER = model, config.observation_normalizer
    return _MODEL, _NORMALIZER


# --------------------------------------------------------------------------- frames

def _to_local(xy, anchor):
    c, s = np.cos(anchor[2]), np.sin(anchor[2])
    d = np.asarray(xy, dtype=np.float64) - anchor[:2]
    return np.stack((d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c), axis=-1)


def _vel_local(v, anchor):
    c, s = np.cos(anchor[2]), np.sin(anchor[2])
    v = np.asarray(v, dtype=np.float64)
    return np.stack((v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c), axis=-1)


def _resample(line: np.ndarray, n: int) -> np.ndarray:
    ls = LineString(line)
    return np.asarray(shapely.get_coordinates(shapely.line_interpolate_point(ls, np.linspace(0.0, ls.length, n))))


# --------------------------------------------------------------------------- map

class _Map:
    """Lane segments of at most 50 m with boundaries, speed limits and route flags."""

    def __init__(self, env, ego):
        graph = env.engine.current_map.road_network.graph
        start = _nearest_lane_id(graph, np.asarray(ego.position), ego.heading_theta)
        route = np.asarray(env.engine.map_manager.current_sdc_route.get_polyline(), dtype=np.float64)
        seg = route[-1] - route[max(len(route) - 6, 0)]
        goal = _nearest_lane_id(graph, route[-1], float(np.arctan2(seg[1], seg[0])))
        path = _bfs(graph, start, goal) if goal is not None else [start]
        if len(path) == 1 and goal != start:
            path = []
            for i in range(0, len(route), 5):
                j = min(i + 1, len(route) - 1)
                d = route[j] - route[max(j - 1, 0)]
                key = _nearest_lane_id(graph, route[i], float(np.arctan2(d[1], d[0])))
                if key is not None and (not path or path[-1] != key) and key not in path:
                    path.append(key)
            path = path or [start]
        self.route_found = len(path) > 1
        length = sum(graph[k].lane.length for k in path)
        while length < ROUTE_MIN_LENGTH and len(path) < 60:  # nuPlan routes run far past the horizon
            exits = [str(e) for e in (graph[path[-1]].exit_lanes or ()) if str(e) in graph and str(e) not in path]
            if not exits:
                break
            path.append(exits[0])
            length += graph[exits[0]].lane.length
        on_route = set()
        for key in path:
            on_route.update(_peer_ids(graph, key))
        self.mid, self.left, self.right, self.limit, self.has_limit, self.route = [], [], [], [], [], []
        for key, info in graph.items():
            lane = info.lane
            poly = np.asarray(lane.get_polyline(), dtype=np.float64)
            if len(poly) < 2:
                continue
            keep = np.r_[True, np.linalg.norm(np.diff(poly, axis=0), axis=1) > 1e-3]
            poly = poly[keep]
            if len(poly) < 2:
                continue
            line = LineString(poly)
            n_seg = max(1, int(np.ceil(line.length / SEGMENT_M)))
            width = float(getattr(lane, "width", 3.5) or 3.5)
            speed = getattr(lane, "speed_limit", None)
            has = speed is not None and float(speed) < 99.0
            for k in range(n_seg):
                part = shapely.ops.substring(line, k * line.length / n_seg, (k + 1) * line.length / n_seg)
                pts = np.asarray(part.coords, dtype=np.float64)
                if len(pts) < 2:
                    continue
                mid = _resample(pts, N_POINTS)
                tangent = np.gradient(mid, axis=0)
                tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
                normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)  # left
                self.mid.append(mid)
                self.left.append(mid + normal * width / 2.0)
                self.right.append(mid - normal * width / 2.0)
                self.limit.append(float(speed) / 3.6 if has else 0.0)
                self.has_limit.append(has)
                self.route.append(key in on_route)
        # The navigation reference every other planner in this repository receives:
        # MetaDrive's reference trajectory (the logged ego path), as route lanes.
        ref = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-3]]
        if len(ref) >= 2:
            ref_line = LineString(ref)
            start_speed = getattr(graph[start].lane, "speed_limit", None)
            ref_has = start_speed is not None and float(start_speed) < 99.0
            n_ref = max(1, int(np.ceil(ref_line.length / SEGMENT_M)))
            for k in range(n_ref):
                pts = np.asarray(shapely.ops.substring(ref_line, k * ref_line.length / n_ref,
                                                       (k + 1) * ref_line.length / n_ref).coords, dtype=np.float64)
                if len(pts) < 2:
                    continue
                mid = _resample(pts, N_POINTS)
                tangent = np.gradient(mid, axis=0)
                tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
                normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
                self.mid.append(mid)
                self.left.append(mid + normal * REF_WIDTH / 2.0)
                self.right.append(mid - normal * REF_WIDTH / 2.0)
                self.limit.append(float(start_speed) / 3.6 if ref_has else 0.0)
                self.has_limit.append(ref_has)
                self.route.append(True)
        self.mid = np.stack(self.mid)
        self.left = np.stack(self.left)
        self.right = np.stack(self.right)
        self.limit = np.asarray(self.limit, dtype=np.float32)
        self.has_limit = np.asarray(self.has_limit, dtype=bool)
        self.route = np.asarray(self.route, dtype=bool)
        self.seg_end = self.mid[:, -1, :]

    def features(self, anchor):
        dist = np.linalg.norm(self.mid - anchor[None, None, :2], axis=-1).min(axis=1)
        # nuPlan prunes the route to roadblocks from the ego's onwards: drop route
        # segments that end behind the ego.
        route = self.route & (_to_local(self.seg_end, anchor)[:, 0] > 0.0)
        order = [i for i in np.argsort(dist) if dist[i] <= RADIUS][:N_LANES]
        lanes = np.zeros((N_LANES, N_POINTS, 12), dtype=np.float32)
        limit = np.zeros((N_LANES, 1), dtype=np.float32)
        has = np.zeros((N_LANES, 1), dtype=bool)
        route_flags = []
        for r, i in enumerate(order):
            mid = _to_local(self.mid[i], anchor)
            vec = np.vstack((mid[1:] - mid[:-1], np.zeros((1, 2))))
            lanes[r] = np.concatenate((mid, vec, _to_local(self.left[i], anchor) - mid,
                                       _to_local(self.right[i], anchor) - mid,
                                       np.tile(UNKNOWN_LIGHT, (N_POINTS, 1))), axis=-1)
            limit[r, 0], has[r, 0] = self.limit[i], self.has_limit[i]
            route_flags.append(bool(route[i]))
        route_lanes = np.zeros((N_ROUTE, N_POINTS, 12), dtype=np.float32)
        route_limit = np.zeros((N_ROUTE, 1), dtype=np.float32)
        route_has = np.zeros((N_ROUTE, 1), dtype=bool)
        loc = 0
        for r, flag in enumerate(route_flags):
            if flag and loc < N_ROUTE:
                route_lanes[loc], route_limit[loc], route_has[loc] = lanes[r], limit[r], has[r]
                loc += 1
        return {"lanes": lanes, "lanes_speed_limit": limit, "lanes_has_speed_limit": has,
                "route_lanes": route_lanes, "route_lanes_speed_limit": route_limit,
                "route_lanes_has_speed_limit": route_has}


# --------------------------------------------------------------------------- agents

_STATIC_CODE = {"TrafficCone": (0, 0, 1, 0), "TrafficBarrier": (0, 1, 0, 0), "TrafficWarning": (1, 0, 0, 0)}


def _kind(obj) -> str:
    name = type(obj).__name__
    if name in _STATIC_CODE:
        return "static"
    if "Pedestrian" in name:
        return "pedestrian"
    if "Cyclist" in name or "Bicycle" in name:
        return "bicycle"
    return "vehicle"


class _History:
    """Live 0.1 s history of every object, backfilled from the logged tracks."""

    def __init__(self):
        self.frames: dict[str, dict[int, np.ndarray]] = {}

    def record(self, env, ego, step):
        current = {}
        for name, obj in env.engine.get_objects().items():
            if obj is ego or not hasattr(obj, "heading_theta"):
                continue
            try:
                state = np.array([*np.asarray(obj.position, float)[:2], float(obj.heading_theta),
                                  *np.asarray(getattr(obj, "velocity", (0.0, 0.0)), float)[:2],
                                  float(getattr(obj, "top_down_width", 1.0)), float(getattr(obj, "top_down_length", 1.0))])
            except Exception:  # noqa: BLE001
                continue
            current[str(name)] = (obj, state)
            self.frames.setdefault(str(name), {})[step] = state
        return current

    def track(self, env, name, step):
        """21 frames ending at ``step``; logged states fill frames not observed live."""
        live = self.frames.get(name, {})
        tracks = env.engine.data_manager.current_scenario.get("tracks", {})
        logged = tracks.get(name)
        rows = []
        for t in range(step - HISTORY + 1, step + 1):
            if t in live:
                rows.append(live[t])
                continue
            if logged is not None and 0 <= t < len(logged["state"]["position"]) and bool(logged["state"]["valid"][t]):
                st = logged["state"]
                rows.append(np.array([st["position"][t][0], st["position"][t][1], st["heading"][t],
                                      st["velocity"][t][0], st["velocity"][t][1],
                                      live[step][5], live[step][6]]))
            else:
                rows.append(None)
        first = next(k for k, r in enumerate(rows) if r is not None)
        out, last = [], rows[first]
        for k, r in enumerate(rows):
            if r is None and k < first:
                # Before any record (episode start, no logged past): extrapolate
                # backwards at the first state's velocity.  nuPlan always supplies
                # 2 s of real history; static padding with a non-zero velocity is
                # a state the model never saw.
                back = rows[first].copy()
                back[:2] = rows[first][:2] - rows[first][3:5] * (first - k) * 0.1
                out.append(back)
                continue
            last = r if r is not None else last  # later gaps: hold the last state
            out.append(last)
        return np.stack(out)


def _agent_features(env, ego, history, current, anchor, step):
    agents, kinds, statics = [], [], []
    for name, (obj, _state) in current.items():
        kind = _kind(obj)
        if kind == "static":
            statics.append((obj, _state))
            continue
        tr = history.track(env, name, step)
        xy = _to_local(tr[:, :2], anchor)
        h = tr[:, 2] - anchor[2]
        v = _vel_local(tr[:, 3:5], anchor)
        feat = np.concatenate((xy, np.cos(h)[:, None], np.sin(h)[:, None], v, tr[:, 5:7]), axis=1)
        agents.append(feat)
        kinds.append(kind)
    out = np.zeros((N_AGENTS, HISTORY, 11), dtype=np.float32)
    if agents:
        dist = np.array([np.linalg.norm(a[-1, :2]) for a in agents])
        order = list(np.argsort(dist))
        ped = [i for i in order if kinds[i] != "vehicle"]
        veh = [i for i in order if kinds[i] == "vehicle"]
        if len(order) <= N_AGENTS:
            chosen = order[:N_AGENTS]
        else:
            chosen = ped[:MAX_PED_BIKE] + veh
            chosen += ped[MAX_PED_BIKE:][: max(N_AGENTS - len(chosen), 0)]
            chosen = sorted(chosen, key=lambda i: dist[i])[:N_AGENTS]
        for r, i in enumerate(chosen):
            out[r, :, :8] = agents[i]
            out[r, :, 8:] = {"vehicle": (1, 0, 0), "pedestrian": (0, 1, 0)}.get(kinds[i], (0, 0, 1))
    static = np.zeros((N_STATIC, 10), dtype=np.float32)
    if statics:
        rows = []
        for obj, st in statics:
            xy = _to_local(st[:2], anchor)
            h = st[2] - anchor[2]
            rows.append((np.linalg.norm(xy), [*xy, np.cos(h), np.sin(h), st[5], st[6], *_STATIC_CODE.get(type(obj).__name__, (0, 0, 0, 1))]))
        for r, (_d, row) in enumerate(sorted(rows, key=lambda x: x[0])[:N_STATIC]):
            static[r] = row
    return out, static


# --------------------------------------------------------------------------- planner

class _Episode:
    def __init__(self, env, ego):
        self.map = _Map(env, ego)
        self.history = _History()


_EPISODE: _Episode | None = None
_KEY: tuple[int, int, int] | None = None
# Episode caches are keyed by (engine, ego object, scenario seed) AND must see the
# simulator step advance: some reset paths (closed-loop pursuit execution) do not call
# reset_cached_policy, and the same scene/vehicle/seed then reappears.  Within an
# episode the planner is called exactly once per step, so a step that does not
# advance by exactly one, or an ego that jumps by more than 5 m, means a new episode.
_LAST_STEP = -1
_LAST_POS = None


def _continues_episode(env: Any, vehicle: Any) -> bool:
    """True iff this call is the next step of the episode seen on the previous call."""
    global _LAST_STEP, _LAST_POS
    step = int(env.engine.episode_step)
    pos = np.asarray(vehicle.position, dtype=np.float64)[:2]
    same = (step == _LAST_STEP + 1 and _LAST_POS is not None
            and float(np.linalg.norm(pos - _LAST_POS)) < 5.0)
    _LAST_STEP, _LAST_POS = step, pos
    return same
ROUTE_STATS = {"episodes": 0, "route_found": 0}


def _controlled_vehicle(env: Any) -> Any:
    vehicle = getattr(env, "agent", None) or getattr(env, "vehicle", None)
    if vehicle is None:
        raise RuntimeError("Diffusion Planner adapter cannot resolve the ego vehicle")
    return vehicle


def plan(env: Any) -> np.ndarray:
    """World-frame rear-axle trajectory [80, 4] (x, y, heading, speed)."""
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
    data = {"ego_current_state": np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            "neighbor_agents_past": agents, "static_objects": static, **_EPISODE.map.features(anchor)}
    model, normalizer = _model()
    inputs = {k: torch.as_tensor(v)[None] for k, v in data.items()}
    inputs = normalizer(inputs)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(SAMPLING_SEED)
        _, outputs = model(inputs)
    pred = outputs["prediction"][0, 0].detach().cpu().numpy().astype(np.float64)  # [80, 4] local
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
        raise RuntimeError(f"Diffusion Planner produced an invalid action: {action!r}")
    return action


def reset_cached_policy() -> None:
    global _EPISODE, _KEY, _LAST_STEP, _LAST_POS
    _EPISODE, _KEY = None, None
    _LAST_STEP, _LAST_POS = -1, None


__all__ = ["DP_PLANNER_ID", "ROUTE_STATS", "act", "plan", "planner_identity", "reset_cached_policy"]
