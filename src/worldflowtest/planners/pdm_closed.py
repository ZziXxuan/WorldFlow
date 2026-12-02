"""PDM-Closed (Dauner et al., CoRL 2023) re-implemented for MetaDrive (planner id 12).

This follows the released tuplan_garage implementation
(``pdm_planner/abstract_pdm_closed_planner.py`` and its proposal, scoring and
emergency-brake modules) with its default configuration:

* centerline along the route, built once per episode, and lateral offsets
  ``[-1, 0, +1]`` m -> three paths;
* five IDM policies per path with target speeds ``[0.2..1.0] x`` the lane speed
  limit (15 m/s fallback), min gap 1 m, headway 1.5 s, a_max 1.5, b_max 3.0,
  exponent 10 -> 15 proposals over 4 s at 0.1 s;
* leading agents from constant-velocity forecasts intersecting the driving
  corridor, refreshed every 2 steps;
* nuPlan-style scoring: multiplicative no-at-fault-collision, drivable-area and
  driving-direction terms; weighted progress (5), TTC (5) and comfort (2);
* emergency brake when the best proposal collides within 2 s at <= 5 m/s.

Adaptations to MetaDrive, stated so they can be reported:

* the route is the lane path from the ego's lane to the lane of its logged
  final position (nuPlan supplies a mission route); it is extended along exit
  lanes to at least 200 m;
* on-route lanes are the path lanes and their left/right neighbours (nuPlan
  roadblocks); the drivable area is the union of lane polygons (ScenarioNet
  has no separate drivable layer); the intersection layer is not available;
* proposals are scored on their IDM states directly; the LQR/kinematic-bicycle
  re-simulation of proposals is omitted;
* the selected trajectory is tracked with the same pure-pursuit and speed
  feedback controller used for the other trajectory planners in this
  repository (nuPlan uses an LQR tracker).
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import shapely
import shapely.ops
from shapely import LineString, STRtree

from ..provenance import canonical_sha256, file_sha256
from .idm import _scenario_seed

PDM_PLANNER_ID = 12
METADRIVE_VERSION = version("metadrive-simulator")

DT = 0.1
NUM_POSES = 40
TTC_FUTURE = (0, 3, 6, 9)
SPEED_FRACTIONS = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
LATERAL_OFFSETS = (0.0, -1.0, 1.0)
FALLBACK_SPEED = 15.0
MIN_GAP, HEADWAY, A_MAX, B_MAX, IDM_EXP = 1.0, 1.5, 1.5, 3.0, 10.0
LEAD_UPDATE = 2
W_PROGRESS, W_TTC, W_COMFORT = 5.0, 5.0, 2.0
DIRECTION_OK, DIRECTION_BAD = 2.0, 6.0
STOPPED = 5e-2
PROGRESS_EPS = 0.1
BRAKE_TIME, BRAKE_SPEED = 2.0, 5.0
COMFORT = dict(lon_max=2.40, lon_min=-4.05, lat=4.89, jerk=8.37, lon_jerk=4.13, yaw_acc=1.93, yaw_rate=0.95)
TRACKER = dict(wheelbase=2.8, max_steer=1.0471975511965976, a_max=3.5, b_max=6.0, gain=1.0, lookahead_min=5.0, lookahead_time=0.8)
ROUTE_MIN_LENGTH = 200.0
MAP_RADIUS = 50.0


def planner_identity() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": "worldflowtest.pcwm_planner_identity_v1",
        "planner_id": PDM_PLANNER_ID,
        "planner_name": "pdm_closed_metadrive",
        "identity_kind": "source_and_config",
        "runtime_action_symbol": "worldflowtest.planners.pdm_closed:act",
        "reference": "tuplan_garage pdm_closed_planner (Dauner et al., CoRL 2023)",
        "metadrive_version": str(METADRIVE_VERSION),
        "adapter_source_sha256": file_sha256(Path(__file__).resolve(strict=True)),
        "parameters": {
            "speed_fractions": SPEED_FRACTIONS.tolist(), "lateral_offsets": list(LATERAL_OFFSETS),
            "idm": [MIN_GAP, HEADWAY, A_MAX, B_MAX, IDM_EXP], "weights": [W_PROGRESS, W_TTC, W_COMFORT],
            "tracker": TRACKER, "num_poses": NUM_POSES, "dt": DT,
        },
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


# --------------------------------------------------------------------------- geometry

def _boxes(x, y, h, length, width):
    """Corner array [..., 5, 2]: front-left, rear-left, rear-right, front-right, center."""
    x, y, h = np.asarray(x, float), np.asarray(y, float), np.asarray(h, float)
    hl = np.broadcast_to(np.asarray(length, float) / 2.0, x.shape)[..., None]
    hw = np.broadcast_to(np.asarray(width, float) / 2.0, x.shape)[..., None]
    lx = hl * np.array([1.0, -1.0, -1.0, 1.0, 0.0])
    ly = hw * np.array([1.0, 1.0, -1.0, -1.0, 0.0])
    c, s = np.cos(h)[..., None], np.sin(h)[..., None]
    return np.stack((x[..., None] + lx * c - ly * s, y[..., None] + lx * s + ly * c), axis=-1)


def _polygons(corners):
    return shapely.polygons(corners[..., :4, :])


def _angle_to(ego_xy, ego_h, other_xy):
    d = np.asarray(other_xy) - np.asarray(ego_xy)
    return abs((np.arctan2(d[1], d[0]) - ego_h + np.pi) % (2 * np.pi) - np.pi)


def _is_ahead(ego_xy, ego_h, other_xy, tol=np.deg2rad(30.0)):
    return _angle_to(ego_xy, ego_h, other_xy) < tol


def _is_behind(ego_xy, ego_h, other_xy, tol=np.deg2rad(150.0)):
    return _angle_to(ego_xy, ego_h, other_xy) > tol


# --------------------------------------------------------------------------- map / route

def _peer_ids(graph, index):
    info = graph[index]
    out = [index]
    for record in list(info.left_lanes or ()) + list(info.right_lanes or ()):
        key = str(record.get("feature_id", record.get("id"))) if isinstance(record, dict) else str(record)
        if key in graph:
            out.append(key)
    return out


def _bfs(graph, start, goal, limit=5000):
    if goal == start:
        return [start]
    queue, seen, n = [(start, [start])], {start}, 0
    while queue and n < limit:
        lane, path = queue.pop(0)
        n += 1
        for nxt in map(str, graph[lane].exit_lanes or ()):
            if nxt in seen or nxt not in graph:
                continue
            if nxt == goal:
                return path + [nxt]
            seen.add(nxt)
            queue.append((nxt, path + [nxt]))
    return [start]


def _nearest_lane_id(graph, xy, heading=None):
    best, best_cost = None, np.inf
    for key, info in graph.items():
        poly = info.lane.get_polyline()
        d = np.linalg.norm(poly - xy, axis=1)
        i = int(np.argmin(d))
        cost = d[i]
        if heading is not None and len(poly) > 1:
            j = min(i + 1, len(poly) - 1)
            k = max(j - 1, 0)
            seg = poly[j] - poly[k]
            lane_h = np.arctan2(seg[1], seg[0])
            cost += 2.0 * abs((lane_h - heading + np.pi) % (2 * np.pi) - np.pi)
        if cost < best_cost:
            best, best_cost = key, cost
    return best


class _Episode:
    """Per-episode route, centerline paths and map geometry (built at iteration 0)."""

    def __init__(self, env, ego):
        graph = env.engine.current_map.road_network.graph
        self.graph = graph
        start = _nearest_lane_id(graph, np.asarray(ego.position), ego.heading_theta)
        route = np.asarray(env.engine.map_manager.current_sdc_route.get_polyline(), dtype=np.float64)
        seg = route[-1] - route[max(len(route) - 6, 0)]
        goal = _nearest_lane_id(graph, route[-1], float(np.arctan2(seg[1], seg[0])))
        path = _bfs(graph, start, goal) if goal is not None else [start]
        if len(path) == 1 and goal != start:
            # No lane-graph route: follow the lanes under the logged route (nuPlan's
            # mission route is likewise derived from the logged drive).
            path = []
            for i in range(0, len(route), 5):
                j = min(i + 1, len(route) - 1)
                d = route[j] - route[max(j - 1, 0)]
                key = _nearest_lane_id(graph, route[i], float(np.arctan2(d[1], d[0])))
                if key is not None and (not path or path[-1] != key) and key not in path:
                    path.append(key)
            path = path or [start]
        length = sum(graph[k].lane.length for k in path)
        while length < ROUTE_MIN_LENGTH and len(path) < 60:  # extend along exit lanes
            exits = [str(e) for e in (graph[path[-1]].exit_lanes or ()) if str(e) in graph and str(e) not in path]
            if not exits:
                break
            path.append(exits[0])
            length += graph[exits[0]].lane.length
        points = []
        for key in path:
            poly = np.asarray(graph[key].lane.get_polyline(), dtype=np.float64)
            if points and np.linalg.norm(points[-1][-1] - poly[0]) < 0.5:
                poly = poly[1:]
            if len(poly):
                points.append(poly)
        center = np.concatenate(points) if points else np.asarray([ego.position, ego.position + 1.0])
        keep = np.r_[True, np.linalg.norm(np.diff(center, axis=0), axis=1) > 0.05]
        center = center[keep]
        self.centerline = LineString(center)
        self.paths = [self.centerline] + [
            self.centerline.offset_curve(-off) for off in LATERAL_OFFSETS[1:]
        ]  # shapely: positive offset = left; nuPlan offsets are signed the same way after negation
        self.paths = [p if isinstance(p, LineString) and p.length > 1.0 else self.centerline for p in self.paths]
        route_ids = set()
        for key in path:
            route_ids.update(_peer_ids(graph, key))
        keys = list(graph.keys())
        self.lane_polys = np.array([graph[k].lane.shapely_polygon for k in keys], dtype=object)
        self.lane_on_route = np.array([k in route_ids for k in keys])
        self.lane_tree = STRtree(self.lane_polys)
        speed = graph[start].lane.speed_limit
        self.speed_limit = None if (speed is None or speed >= 99.0) else float(speed) / 3.6
        self.ego_length = float(ego.top_down_length)
        self.ego_width = float(ego.top_down_width)
        self.route_found = len(path) > 1


# --------------------------------------------------------------------------- planner

def _objects(env, ego):
    rows = []
    for obj in env.engine.get_objects().values():
        if obj is ego or not hasattr(obj, "heading_theta"):
            continue
        try:
            pos = np.asarray(obj.position, dtype=np.float64)[:2]
            vel = np.asarray(getattr(obj, "velocity", (0.0, 0.0)), dtype=np.float64)[:2]
            length = float(getattr(obj, "top_down_length", getattr(obj, "LENGTH", 1.0)))
            width = float(getattr(obj, "top_down_width", getattr(obj, "WIDTH", 1.0)))
        except Exception:  # noqa: BLE001 - objects without a physical body
            continue
        if np.linalg.norm(pos - np.asarray(ego.position)) > MAP_RADIUS + 30.0:
            continue
        is_agent = type(obj).__name__ not in {"TrafficCone", "TrafficWarning", "TrafficBarrier"}
        rows.append((pos, float(obj.heading_theta), vel, length, width, is_agent))
    return rows


class PDMClosed:
    def __init__(self):
        self.episode: _Episode | None = None

    def _forecast(self, objects, steps):
        """Constant-velocity forecasts: list over time of (polygons, centroids, headings)."""
        if not objects:
            return [None] * steps
        pos = np.stack([o[0] for o in objects])
        h = np.array([o[1] for o in objects])
        vel = np.stack([o[2] for o in objects])
        ln = np.array([o[3] for o in objects])
        wd = np.array([o[4] for o in objects])
        out = []
        for t in range(steps):
            p = pos + vel * t * DT
            polys = _polygons(_boxes(p[:, 0], p[:, 1], h, ln, wd))
            out.append((polys, p, STRtree(polys)))
        return out

    def plan(self, env, ego):
        ep = self.episode
        xy0 = np.asarray(ego.position, dtype=np.float64)
        h0 = float(ego.heading_theta)
        v0 = max(float(ego.speed), 0.0)
        objects = _objects(env, ego)
        forecast = self._forecast(objects, NUM_POSES + 1 + max(TTC_FUTURE))
        is_agent = np.array([o[5] for o in objects], dtype=bool)
        obj_speed = np.array([np.linalg.norm(o[2]) for o in objects]) if objects else np.zeros(0)
        obj_heading = np.array([o[1] for o in objects]) if objects else np.zeros(0)
        ego_box0 = _polygons(_boxes(xy0[:1], xy0[1:2], np.array([h0]), ep.ego_length, ep.ego_width))[0]
        collided = set(forecast[0][2].query(ego_box0, predicate="intersects").tolist()) if objects else set()

        targets = SPEED_FRACTIONS * (ep.speed_limit if ep.speed_limit is not None else FALLBACK_SPEED)
        n_paths, n_pol = len(ep.paths), len(targets)
        P = n_paths * n_pol
        T = NUM_POSES + 1
        xs = np.zeros((P, T)); ys = np.zeros((P, T)); hs = np.zeros((P, T)); vs = np.zeros((P, T))
        max_target = float(targets.max())
        for pi, path in enumerate(ep.paths):
            sl = slice(pi * n_pol, (pi + 1) * n_pol)
            s = np.full(n_pol, path.project(shapely.Point(xy0)))
            v = np.full(n_pol, v0)
            corridor = shapely.ops.substring(path, s[0], s[0] + max_target * NUM_POSES * DT * 2).buffer(
                ep.ego_width / 2.0, cap_style="square") if path.length > s[0] + 0.5 else None
            lead = np.zeros((n_pol, 3))
            xs[sl, 0], ys[sl, 0], hs[sl, 0], vs[sl, 0] = xy0[0], xy0[1], h0, v0
            for t in range(1, T):
                if t % LEAD_UPDATE == 0 or t == 1:
                    lead = np.zeros((n_pol, 3))
                    hits = []
                    if objects and corridor is not None:
                        hits = [j for j in forecast[t][2].query(corridor, predicate="intersects").tolist() if j not in collided]
                    prog = {j: path.project(shapely.Point(forecast[t][1][j])) for j in hits}
                    for k in range(n_pol):
                        ahead = [j for j, pj in prog.items() if pj > s[k]]
                        if ahead:
                            pt = path.interpolate(s[k])
                            ego_poly = _polygons(_boxes(np.array([pt.x]), np.array([pt.y]), np.array([hs[pi * n_pol + k, t - 1]]), ep.ego_length, ep.ego_width))[0]
                            d = [ego_poly.distance(forecast[t][0][j]) for j in ahead]
                            j = ahead[int(np.argmin(d))]
                            rel = obj_heading[j] - hs[pi * n_pol + k, t - 1]
                            lead[k] = (s[k] + min(d), obj_speed[j] * np.cos(rel) if is_agent[j] else 0.0, 0.0)
                        else:
                            lead[k] = (path.length, 0.0, ep.ego_length / 2.0)
                s_star = MIN_GAP + v * HEADWAY + v * (v - lead[:, 1]) / (2.0 * np.sqrt(A_MAX * B_MAX))
                s_alpha = np.maximum(lead[:, 0] - s - lead[:, 2], MIN_GAP)
                acc = A_MAX * (1.0 - (v / np.maximum(targets, 1e-3)) ** IDM_EXP - (s_star / s_alpha) ** 2)
                acc = np.clip(acc, -B_MAX, A_MAX)
                s = s + DT * v
                v = np.maximum(v + DT * acc, 0.0)
                pts = shapely.line_interpolate_point(path, s)
                ahead_pts = shapely.line_interpolate_point(path, s + 0.5)
                px, py = shapely.get_x(pts), shapely.get_y(pts)
                hx = shapely.get_x(ahead_pts) - px
                hy = shapely.get_y(ahead_pts) - py
                heading = np.where(np.hypot(hx, hy) > 1e-3, np.arctan2(hy, hx), hs[sl, t - 1])
                xs[sl, t], ys[sl, t], hs[sl, t], vs[sl, t] = px, py, heading, v
        scores, collision_t = self._score(ep, xs, ys, hs, vs, forecast, objects, is_agent, obj_speed, obj_heading, collided)
        best = int(np.argmax(scores))
        if collision_t[best] * DT <= BRAKE_TIME and v0 <= BRAKE_SPEED:
            return None  # emergency brake
        return np.stack((xs[best], ys[best], hs[best], vs[best]), axis=-1)

    def _score(self, ep, xs, ys, hs, vs, forecast, objects, is_agent, obj_speed, obj_heading, collided):
        P, T = xs.shape
        corners = _boxes(xs, ys, hs, ep.ego_length, ep.ego_width)  # P,T,5,2
        polys = _polygons(corners)
        # ego areas
        flat = corners.reshape(-1, 2)
        near = ep.lane_tree.query(shapely.box(flat[:, 0].min() - 1, flat[:, 1].min() - 1, flat[:, 0].max() + 1, flat[:, 1].max() + 1))
        inside = np.zeros((len(near), flat.shape[0]), dtype=bool)
        for r, li in enumerate(near):
            inside[r] = shapely.contains_xy(ep.lane_polys[li], flat[:, 0], flat[:, 1])
        inside = inside.reshape(len(near), P, T, 5)
        corners_in = inside[..., :4]
        multi_lane = ((corners_in.sum(-1) > 0).sum(0) > 1) & np.all(corners_in.sum(-1) != 4, axis=0)
        nondrivable = (corners_in.any(0).sum(-1) < 4)
        on_route = ep.lane_on_route[near] if len(near) else np.zeros(0, bool)
        oncoming = inside[on_route, :, :, 4].sum(0) == 0 if on_route.any() else np.ones((P, T), bool)
        speeds = vs
        # no at-fault collision
        no_coll = np.ones(P); coll_t = np.full(P, np.inf)
        collided_p = [set(collided) for _ in range(P)]
        if objects:
            for t in range(T):
                hit = forecast[t][2].query(polys[:, t], predicate="intersects")
                for p, j in zip(hit[0], hit[1]):
                    if j in collided_p[p]:
                        continue
                    ego_xy = (xs[p, t], ys[p, t])
                    if speeds[p, t] <= STOPPED:
                        at_fault = False
                    elif obj_speed[j] <= STOPPED:
                        at_fault = True
                    elif _is_behind(ego_xy, hs[p, t], forecast[t][1][j]):
                        at_fault = False
                    elif LineString([corners[p, t, 0], corners[p, t, 3]]).intersects(forecast[t][0][j]):
                        at_fault = True
                    else:
                        at_fault = bool(multi_lane[p, t] or nondrivable[p, t])
                    if at_fault:
                        no_coll[p] = min(no_coll[p], 0.0 if is_agent[j] else 0.5)
                        coll_t[p] = min(coll_t[p], t)
                    else:
                        collided_p[p].add(j)
        # driving direction
        cum = np.zeros((P, T))
        cum[:, 1:] = np.hypot(np.diff(xs, axis=1), np.diff(ys, axis=1))
        cum[~oncoming] = 0.0
        direction = np.ones(P)
        for p in range(P):
            splits = np.split(cum[p], np.where(np.diff(oncoming[p]))[0] + 1)
            worst = max(seg.sum() for seg in splits)
            direction[p] = 1.0 if worst < DIRECTION_OK else (0.5 if worst < DIRECTION_BAD else 0.0)
        drivable = np.where(nondrivable.any(-1), 0.0, 1.0)
        multi = no_coll * drivable * direction
        # progress
        start = shapely.line_locate_point(ep.centerline, shapely.points(xs[:, 0], ys[:, 0]))
        end = shapely.line_locate_point(ep.centerline, shapely.points(xs[:, -1], ys[:, -1]))
        progress = np.clip(end - start, 0.0, None)
        # TTC
        ttc = np.ones(P)
        if objects:
            vx, vy = np.cos(hs) * speeds, np.sin(hs) * speeds
            ext = corners.copy()
            ext[:, :, 4] = ext[:, :, 0]
            for t in range(T):
                for fi in TTC_FUTURE:
                    shifted = ext[:, t] + np.stack((vx[:, t], vy[:, t]), -1)[:, None, :] * fi * DT
                    hit = forecast[t + fi][2].query(_polygons(shifted), predicate="intersects")
                    for p, j in zip(hit[0], hit[1]):
                        if j in collided_p[p] or speeds[p, t] < 5e-3 or ttc[p] == 0.0:
                            continue
                        ego_xy = (xs[p, t], ys[p, t])
                        other = forecast[t + fi][1][j]
                        if _is_ahead(ego_xy, hs[p, t], other) or (
                            (multi_lane[p, t] or nondrivable[p, t]) and not _is_behind(ego_xy, hs[p, t], other)
                        ):
                            ttc[p] = 0.0
        # comfort
        yaw = np.unwrap(hs, axis=1)
        yaw_rate = np.diff(yaw, axis=1) / DT
        lon_acc = np.diff(speeds, axis=1) / DT
        lat_acc = speeds[:, 1:] * yaw_rate
        jerk = np.diff(lon_acc, axis=1) / DT
        yaw_acc = np.diff(yaw_rate, axis=1) / DT
        comfortable = (
            np.all((lon_acc > COMFORT["lon_min"]) & (lon_acc < COMFORT["lon_max"]), axis=1)
            & np.all(np.abs(lat_acc) < COMFORT["lat"], axis=1)
            & np.all(np.abs(jerk) < COMFORT["lon_jerk"], axis=1)
            & np.all(np.abs(yaw_acc) < COMFORT["yaw_acc"], axis=1)
            & np.all(np.abs(yaw_rate) < COMFORT["yaw_rate"], axis=1)
        ).astype(float)
        raw = progress * multi
        norm = raw / raw.max() if raw.max() > PROGRESS_EPS else np.where(multi == 0.0, 0.0, 1.0)
        weighted = (W_PROGRESS * norm + W_TTC * ttc + W_COMFORT * comfortable) / (W_PROGRESS + W_TTC + W_COMFORT)
        return multi * weighted, coll_t


def _track(ego, trajectory):
    """Pure pursuit + speed feedback (same controller family as the repository's IL planners)."""
    xy = np.asarray(ego.position, dtype=np.float64)
    h = float(ego.heading_theta)
    v = max(float(ego.speed), 0.0)
    if trajectory is None:  # emergency brake: decelerate straight ahead
        return np.asarray((0.0, -min(1.0, TRACKER["gain"] * v / TRACKER["b_max"]) if v > 0.2 else -1.0), dtype=np.float32)
    d = trajectory[:, :2] - xy
    c, s = np.cos(-h), np.sin(-h)
    local = np.stack((d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c), -1)
    lookahead_min = max(TRACKER["lookahead_min"], v * TRACKER["lookahead_time"])
    dist = np.linalg.norm(local, axis=1)
    eligible = np.flatnonzero(dist >= lookahead_min)
    i = int(eligible[0]) if len(eligible) else len(local) - 1
    target = local[i]
    lookahead = max(float(np.linalg.norm(target)), lookahead_min)
    curvature = 2.0 * float(target[1]) / (lookahead * lookahead)
    steering = np.arctan(TRACKER["wheelbase"] * curvature) / TRACKER["max_steer"]
    acc = TRACKER["gain"] * (float(trajectory[i, 3]) - v)
    throttle = acc / TRACKER["a_max"] if acc >= 0 else acc / TRACKER["b_max"]
    return np.clip(np.asarray((steering, throttle), dtype=np.float32), -1.0, 1.0)


_PLANNER = PDMClosed()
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
        raise RuntimeError("PDM-Closed adapter cannot resolve the ego vehicle")
    return vehicle


def act(observation: Any, env: Any) -> np.ndarray:
    global _KEY
    del observation
    ego = _controlled_vehicle(env)
    key = (id(getattr(env, "engine", None)), id(ego), _scenario_seed(env))
    if not _continues_episode(env, ego) or _PLANNER.episode is None or _KEY != key:
        _PLANNER.episode = _Episode(env, ego)
        _KEY = key
        ROUTE_STATS["episodes"] += 1
        ROUTE_STATS["route_found"] += int(_PLANNER.episode.route_found)
    action = _track(ego, _PLANNER.plan(env, ego))
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise RuntimeError(f"PDM-Closed produced an invalid action: {action!r}")
    return action


def reset_cached_policy() -> None:
    global _KEY, _LAST_STEP, _LAST_POS
    _PLANNER.episode = None
    _KEY = None
    _LAST_STEP, _LAST_POS = -1, None


__all__ = ["PDM_PLANNER_ID", "ROUTE_STATS", "act", "planner_identity", "reset_cached_policy"]
