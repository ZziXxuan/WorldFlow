"""Public MetaDrive PPO expert as a black-box planner (planner id 11).

The expert is the PPO policy released with MetaDrive (Li et al., TPAMI 2022):
``metadrive/examples/ppo_expert/expert_weights.npz``, a 275-256-256-4 MLP
(Gaussian mean and log-std for steering and throttle) over the lidar state
observation.  We run its weights unmodified and deterministically (the mean).

The expert was trained with lane-graph navigation (two checkpoints x 5
features).  ScenarioEnv gives the ego a trajectory navigation with a different
feature layout, so the released ``expert()`` helper refuses the observation.
This adapter rebuilds the expert's own 275-d observation:

* ego state (9) and lidar (4 x 4 nearest vehicles + 240 lasers) exactly as
  MetaDrive's ``LidarStateObservation`` computes them with the expert's sensor
  configuration;
* navigation (10) from MetaDrive's ``EdgeNetworkNavigation`` -- the lane-graph
  navigation MetaDrive uses on real-world maps -- routed from the ego's current
  lane to the lane of its logged final position.  If the lane graph has no
  route, the route is the current lane alone (recorded in ``ROUTE_STATS``).

The ego vehicle and the environment's own navigation are not modified: the
private navigation's side effect on ``vehicle.on_lane`` is undone each step.
:func:`planner_identity` binds the adapter source, the released expert source
and the weight file.
"""

from __future__ import annotations

import inspect
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from metadrive.component.navigation_module.base_navigation import BaseNavigation
from metadrive.component.navigation_module.edge_network_navigation import (
    EdgeNetworkNavigation,
)
from metadrive.examples.ppo_expert import numpy_expert
from metadrive.obs.state_obs import LidarStateObservation
from metadrive.utils.pg.utils import ray_localization

from ..provenance import canonical_sha256, file_sha256
from .idm import _scenario_seed

MD_EXPERT_PLANNER_ID = 11
MD_EXPERT_IDENTITY_SCHEMA = "worldflowtest.pcwm_planner_identity_v1"
METADRIVE_VERSION = version("metadrive-simulator")
EXPERT_SENSORS = dict(
    lidar=dict(num_lasers=240, distance=50, num_others=4, gaussian_noise=0.0, dropout_prob=0.0),
    side_detector=dict(num_lasers=0, distance=50, gaussian_noise=0.0, dropout_prob=0.0),
    lane_line_detector=dict(num_lasers=0, distance=20, gaussian_noise=0.0, dropout_prob=0.0),
)
ROUTE_STATS = {"episodes": 0, "route_found": 0}


def _peer_lanes(graph: Any, index: str) -> list[Any]:
    """Lane plus its left/right neighbours; ScenarioNet records neighbours as {"feature_id": ...}."""

    info = graph[index]
    peers = [info.lane]
    for record in list(info.left_lanes or ()) + list(info.right_lanes or ()):
        key = str(record.get("feature_id", record.get("id"))) if isinstance(record, dict) else str(record)
        if key in graph:
            peers.append(graph[key].lane)
    return peers


def _nearest_lane(graph: Any, position: Any) -> Any:
    """Graph lane closest to ``position`` (used only when ray localization finds none)."""

    return min((info.lane for info in graph.values()), key=lambda lane: lane.distance(position))


class _ScenarioEdgeNavigation(EdgeNetworkNavigation):
    """EdgeNetworkNavigation with ScenarioNet-compatible peer-lane lookup.

    ``update_localization`` is MetaDrive's own, minus visualisation, with
    ``road_network.get_peer_lanes_from_index`` (which expects ``{"id": ...}``)
    replaced by :func:`_peer_lanes`.  The checkpoint features come from the
    unchanged ``_get_info_for_checkpoint``.
    """

    def _update_current_lane(self, ego_vehicle):
        # MetaDrive's version assigns the read-only ``current_lane`` property and
        # writes ``ego_vehicle.on_lane``; this one does neither.
        lane, lane_index, _on_lane = self._get_current_lane(ego_vehicle)
        if lane is None:
            lane = _nearest_lane(self.map.road_network.graph, ego_vehicle.position)
            lane_index = lane.index
        self._current_lane = lane
        return lane, str(lane_index)

    def update_localization(self, ego_vehicle):  # noqa: D401 - MetaDrive signature
        _lane, lane_index = self._update_current_lane(ego_vehicle)
        graph = self.map.road_network.graph
        if self._update_target_checkpoints(lane_index):
            self.current_ref_lanes = _peer_lanes(graph, self.current_checkpoint_lane_index)
            self.next_ref_lanes = _peer_lanes(graph, self.next_checkpoint_lane_index)
            if self.current_checkpoint_lane_index == self.next_checkpoint_lane_index:
                self.next_ref_lanes = None
        self._navi_info.fill(0.0)
        half = self.CHECK_POINT_INFO_DIM
        self._navi_info[:half], _h1, _c1 = self._get_info_for_checkpoint(
            lanes_id=0, ref_lane=graph[self.current_checkpoint_lane_index].lane, ego_vehicle=ego_vehicle
        )
        self._navi_info[half:], _h2, _c2 = self._get_info_for_checkpoint(
            lanes_id=1, ref_lane=graph[self.next_checkpoint_lane_index].lane, ego_vehicle=ego_vehicle
        )


def planner_identity() -> dict[str, object]:
    """Return a path-independent identity of the released expert and its adapter."""

    payload: dict[str, object] = {
        "schema": MD_EXPERT_IDENTITY_SCHEMA,
        "planner_id": MD_EXPERT_PLANNER_ID,
        "planner_name": "metadrive_ppo_expert",
        "identity_kind": "source_weights_and_config",
        "runtime_action_symbol": "worldflowtest.planners.metadrive_expert:act",
        "metadrive_version": str(METADRIVE_VERSION),
        "adapter_source_sha256": file_sha256(Path(__file__).resolve(strict=True)),
        "expert_source_sha256": file_sha256(
            Path(inspect.getfile(numpy_expert)).resolve(strict=True)
        ),
        "expert_weights_sha256": file_sha256(
            Path(numpy_expert.ckpt_path).resolve(strict=True)
        ),
        "parameters": {"deterministic": True, "navigation": "edge_network_to_logged_final_lane", "lidar": "analytic_2d_box_raycast"},
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


_WEIGHTS: Any = None
_OBSERVER: LidarStateObservation | None = None
_NAVIGATION: _ScenarioEdgeNavigation | None = None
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


def _controlled_vehicle(env: Any) -> Any:
    vehicle = getattr(env, "agent", None)
    if vehicle is None:
        vehicle = getattr(env, "vehicle", None)
    if vehicle is None:
        raise RuntimeError("MetaDrive expert adapter cannot resolve the ego vehicle")
    return vehicle


def _observer(vehicle: Any) -> LidarStateObservation:
    global _OBSERVER, _WEIGHTS
    if _OBSERVER is None:
        config = vehicle.engine.global_config.copy()
        config["vehicle_config"] = {**config["vehicle_config"], **EXPERT_SENSORS, "navigation_module": None}
        _OBSERVER = LidarStateObservation(config)
        _WEIGHTS = np.load(numpy_expert.ckpt_path)
    return _OBSERVER


def _lane_at(vehicle: Any, position: Any, heading: Any) -> Any:
    lanes = ray_localization(heading, position, vehicle.engine, use_heading_filter=False)
    return lanes[0][0] if lanes else None


def _navigation(env: Any, vehicle: Any) -> _ScenarioEdgeNavigation:
    global _NAVIGATION, _KEY
    key = (id(getattr(env, "engine", None)), id(vehicle), _scenario_seed(env))
    if _continues_episode(env, vehicle) and _NAVIGATION is not None and _KEY == key:
        return _NAVIGATION
    navigation = _ScenarioEdgeNavigation(vehicle_config=vehicle.config)
    current = _lane_at(vehicle, vehicle.position, vehicle.heading)
    if current is None:  # ray localization found no lane: nearest graph lane
        current = _nearest_lane(vehicle.engine.current_map.road_network.graph, vehicle.position)
    route = vehicle.engine.map_manager.current_sdc_route
    finals = [lane for lane, _index, _dist in ray_localization(
        vehicle.heading, route.end, vehicle.engine, use_heading_filter=False)]
    BaseNavigation.reset(navigation, current)  # EdgeNetworkNavigation.reset reads spawn config
    ROUTE_STATS["episodes"] += 1
    graph = vehicle.engine.current_map.road_network.graph
    path = [str(current.index)]
    for final in finals:  # nearest lanes at the logged final position, first reachable one
        path = _route(graph, str(current.index), str(final.index))
        if len(path) > 1 or str(final.index) == str(current.index):
            break
    if len(path) > 1:
        ROUTE_STATS["route_found"] += 1
    # Same assignments as EdgeNetworkNavigation.set_route, whose BFS cannot read
    # ScenarioNet neighbour records ({"id": ...}) in this MetaDrive version.
    navigation.checkpoints = path
    navigation._target_checkpoints_index = [0, 1] if len(path) > 1 else [0, 0]
    navigation.final_lane = graph[path[-1]].lane
    navigation._navi_info.fill(0.0)
    navigation.current_ref_lanes = _peer_lanes(graph, path[0])
    navigation.next_ref_lanes = _peer_lanes(graph, path[1]) if len(path) > 1 else None
    _NAVIGATION, _KEY = navigation, key
    return navigation


def _route(graph: Any, start: str, goal: str | None, limit: int = 5000) -> list[str]:
    """Breadth-first lane route along exit lanes; ``[start]`` if none is found."""

    if goal is None or goal == start:
        return [start]
    queue, seen, expanded = [(start, [start])], {start}, 0
    while queue and expanded < limit:
        lane, path = queue.pop(0)
        expanded += 1
        for nxt in map(str, graph[lane].exit_lanes or ()):  # exits are ints, graph keys are str
            if nxt in seen or nxt not in graph:
                continue
            if nxt == goal:
                return path + [nxt]
            seen.add(nxt)
            queue.append((nxt, path + [nxt]))
    return [start]


def _analytic_lidar(vehicle: Any) -> np.ndarray:
    """MetaDrive lidar ``lidar_observe`` with the 240 rays intersected analytically.

    MetaDrive casts the rays in Bullet at 1.2 m height; hit points on replayed
    bodies differ by up to ~1e-4 between resets of the same scene, which the
    expert amplifies into anchor drift under the re-simulation the audit
    requires.  Here each ray is intersected with the 2-D boxes (LENGTH x WIDTH,
    as MetaDrive's own lidar mask uses) of the objects MetaDrive's broad phase
    returns; the 4-nearest-vehicle features use MetaDrive's own function.
    Output layout equals ``LidarStateObservation.lidar_observe``: 16 + 240.
    """
    lidar = vehicle.engine.get_sensor("lidar")
    distance = float(EXPERT_SENSORS["lidar"]["distance"])
    n = int(EXPERT_SENSORS["lidar"]["num_lasers"])
    objs = lidar.get_surrounding_objects(vehicle, int(distance))
    others = lidar.get_surrounding_vehicles_info(vehicle, objs, distance, EXPERT_SENSORS["lidar"]["num_others"], False)
    origin = np.asarray(vehicle.position, dtype=np.float64)[:2]
    angles = float(vehicle.heading_theta) + np.arange(n) * (2.0 * np.pi / n)
    dirs = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    cloud = np.ones(n, dtype=np.float64)
    for obj in objs:
        if obj is vehicle or type(obj).__name__ in ("TrafficCone", "TrafficWarning", "TrafficBarrier"):
            continue
        length = float(getattr(obj, "LENGTH", vehicle.LENGTH))
        width = float(getattr(obj, "WIDTH", vehicle.WIDTH))
        c, s_ = np.cos(obj.heading_theta), np.sin(obj.heading_theta)
        rot = np.array([[c, s_], [-s_, c]])  # world -> box frame
        o = rot @ (origin - np.asarray(obj.position, dtype=np.float64)[:2])
        d = dirs @ rot.T
        half = np.array([length / 2.0, width / 2.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-half[None, :] - o[None, :]) / d
            t2 = (half[None, :] - o[None, :]) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin >= 0.0) & (tmin <= distance)
        cloud = np.where(hit, np.minimum(cloud, tmin / distance), cloud)
    return np.concatenate((np.asarray(others, dtype=np.float64), cloud)).astype(np.float32)


def act(observation: Any, env: Any) -> np.ndarray:
    """Return the expert's deterministic steering/throttle for the ego."""

    del observation
    vehicle = _controlled_vehicle(env)
    observer = _observer(vehicle)
    navigation = _navigation(env, vehicle)
    on_lane = getattr(vehicle, "on_lane", None)
    original = vehicle.config.copy()
    try:
        navigation.update_localization(vehicle)
        vehicle.config.update(EXPERT_SENSORS)
        state = np.asarray(observer.state_observe(vehicle), dtype=np.float32)
        lidar = _analytic_lidar(vehicle)
    finally:
        vehicle.config.update(original)
        if on_lane is not None:
            vehicle.on_lane = on_lane
    obs = np.concatenate((state, navigation.get_navi_info().astype(np.float32), lidar))
    if obs.shape != (275,):
        raise RuntimeError(f"MetaDrive expert observation has shape {obs.shape}, expected (275,)")
    obs = numpy_expert.obs_correction(obs)
    w = _WEIGHTS
    x = np.tanh(obs @ w["default_policy/fc_1/kernel"] + w["default_policy/fc_1/bias"])
    x = np.tanh(x @ w["default_policy/fc_2/kernel"] + w["default_policy/fc_2/bias"])
    x = x @ w["default_policy/fc_out/kernel"] + w["default_policy/fc_out/bias"]
    action = np.asarray(np.split(x.reshape(-1), 2)[0], dtype=np.float32)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise RuntimeError(f"MetaDrive expert returned invalid action: {action!r}")
    return np.clip(action, -1.0, 1.0)


def reset_cached_policy() -> None:
    """Drop the per-episode navigation (the observer and weights are stateless)."""

    global _NAVIGATION, _KEY, _LAST_STEP, _LAST_POS
    _NAVIGATION = None
    _KEY = None
    _LAST_STEP, _LAST_POS = -1, None


__all__ = [
    "MD_EXPERT_PLANNER_ID",
    "ROUTE_STATS",
    "act",
    "planner_identity",
    "reset_cached_policy",
]
