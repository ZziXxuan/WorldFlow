#!/usr/bin/env python3
"""Top-down (2D) replays of valid collisions from one WorldFlow evaluation report, one per collision direction.

Each replay starts at the beginning of the scenario and ends at the first contact, where the simulated
episode ends. The scenarios keep 1.0 s of recorded driving before the attack starts; the attack then runs
until the collision. Nothing is re-simulated: the recorded ego vehicle and adversary vehicle trajectories of
the attack (stored with --record-attacked-traces) are drawn with MetaDrive's top-down renderer, and the other
vehicles follow their recordings.

The attack trajectories are stored relative to the simulated ego vehicle at the attack start and are placed
in the scene by the adversary vehicle, which follows its recording until the attack starts. The ego vehicle's
path during the first 1.0 s, driven by the planner, is not stored; it is drawn from its recorded start,
shifted linearly onto its simulated position at the attack start.

Usage:
  python scripts/render_topdown.py --report runs/eval/val_idm/worldflow/seed_29008/idm_s0_n75.json \
      --view-manifest data/runtime_views/split_seed0/val/view_manifest.json --output runs/topdown/val_idm_29008
Outputs: <direction>.gif per covered direction, contact_sheet.png and index.json.
Colours: ego vehicle red, adversary vehicle blue, other vehicles grey.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DIRS = ["front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right"]
EGO_RGB, ADV_RGB, OTHER_RGB = (182, 39, 42), (31, 95, 175), (165, 165, 165)
VIEW = dict(film_size=(3000, 3000), screen_size=(480, 480), scaling=9, num_stack=1, history_smooth=0)


# ---------------------------------------------------------------- scenario reconstruction
def to_scene(states: np.ndarray, origin: np.ndarray, heading0: float):
    c, s = np.cos(heading0), np.sin(heading0)
    xy = origin + np.stack((states[:, 0] * c - states[:, 1] * s, states[:, 0] * s + states[:, 1] * c), axis=-1)
    heading = states[:, 3] + heading0
    velocity = np.stack((states[:, 2] * np.cos(heading), states[:, 2] * np.sin(heading)), axis=-1)
    return xy, heading, velocity


def replay_scenario(scenario: dict, entry: dict, actor_id: str, trace: dict) -> tuple[dict, int, int]:
    """Scenario start to first contact. Returns the scenario, the attack-start frame and the contact frame."""
    scenario = copy.deepcopy(scenario)
    anchor, sdc = int(entry["anchor_index"]), str(entry["sdc_id"])
    contact = anchor + int(trace["native_failure_time_indices"][0]) + 1
    ego_l = np.asarray(trace["ego_states_local"], float)
    adv_l = np.asarray(trace["attacker_states_local"], float)
    a_st = scenario["tracks"][actor_id]["state"]
    heading0 = float(a_st["heading"][anchor]) - float(adv_l[0, 3])
    c, s = np.cos(heading0), np.sin(heading0)
    origin = np.asarray(a_st["position"][anchor, :2], float) - np.array(
        [adv_l[0, 0] * c - adv_l[0, 1] * s, adv_l[0, 0] * s + adv_l[0, 1] * c])
    for track_id, states in ((sdc, ego_l), (actor_id, adv_l)):
        xy, heading, velocity = to_scene(states, origin, heading0)
        st = scenario["tracks"][track_id]["state"]
        n = min(len(states), len(st["valid"]) - anchor)
        if track_id == sdc:
            d_xy = xy[0] - np.asarray(st["position"][anchor, :2], float)
            d_h = float((heading[0] - float(st["heading"][anchor]) + np.pi) % (2 * np.pi) - np.pi)
            for i in range(anchor):
                st["position"][i, :2] = np.asarray(st["position"][i, :2], float) + i / anchor * d_xy
                st["heading"][i] = float(st["heading"][i]) + i / anchor * d_h
        st["position"][anchor:anchor + n, :2] = xy[:n]
        st["heading"][anchor:anchor + n] = heading[:n]
        st["velocity"][anchor:anchor + n] = velocity[:n]
        st["valid"][anchor:anchor + n] = True
    for track in scenario["tracks"].values():
        for field, value in track["state"].items():
            track["state"][field] = np.asarray(value)[: contact + 1]
        track["metadata"]["track_length"] = contact + 1
    for dyn in scenario.get("dynamic_map_states", {}).values():
        for field, value in dyn.get("state", {}).items():
            dyn["state"][field] = np.asarray(value)[: contact + 1]
    scenario["length"] = contact + 1
    meta = dict(scenario["metadata"])
    meta["ts"] = np.arange(contact + 1) * 0.1
    meta["current_time_index"] = anchor
    scenario["metadata"] = meta
    return scenario, anchor, contact


def _box(state: dict, i: int) -> np.ndarray:
    x, y = np.asarray(state["position"], float)[i, :2]
    h = float(np.asarray(state["heading"], float)[i])
    length = float(np.nanmax(np.asarray(state.get("length", [4.5]), float)))
    width = float(np.nanmax(np.asarray(state.get("width", [1.9]), float)))
    c, s = np.cos(h), np.sin(h)
    corners = np.array([[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2]])
    return corners @ np.array([[c, s], [-s, c]]) + [x, y]


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for poly in (a, b):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]])
            pa, pb = a @ n, b @ n
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def without_phantom_tracks(scenario: dict, sdc: str, actor: str, contact: int) -> dict:
    """Hide recorded vehicles that overlap the ego or adversary vehicle before the first contact. They cannot
    have been present in the simulated episode, whose first contact is the adversary vehicle."""
    ego, adv = scenario["tracks"][sdc]["state"], scenario["tracks"][actor]["state"]
    for tid, track in scenario["tracks"].items():
        if tid in (sdc, actor) or str(track.get("type")) != "VEHICLE":
            continue
        st = track["state"]
        valid = np.asarray(st["valid"], bool)
        for i in range(min(contact, len(valid))):
            if valid[i] and any(np.asarray(r["valid"], bool)[i] and _overlap(_box(st, i), _box(r, i)) for r in (ego, adv)):
                st["valid"] = np.zeros_like(valid)
                break
    return scenario


# ---------------------------------------------------------------- rendering
def _rendering_patches() -> None:
    """Rendering only: colour the ego and adversary vehicles; replayed vehicles do not push each other."""
    from metadrive.base_class.base_object import BaseObject
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    from metadrive.constants import CollisionGroup
    if not getattr(BaseObject, "_wf_td_patch", False):
        original = BaseObject.top_down_color.fget
        BaseObject.top_down_color = property(lambda self: getattr(self, "_wf_td_color", None)
                                             or (OTHER_RGB if isinstance(self, BaseVehicle) else original(self)))
        BaseObject._wf_td_patch = True
    if not getattr(CollisionGroup, "_wf_render_patch", False):
        rules = CollisionGroup.collision_rules.__func__
        CollisionGroup.collision_rules = classmethod(
            lambda cls: [(a, b, False if a == cls.Vehicle and b == cls.Vehicle else f) for a, b, f in rules(cls)])
        CollisionGroup._wf_render_patch = True


def render_frames(scenario: dict, actor_id: str) -> list[np.ndarray]:
    from metadrive.envs.scenario_env import ScenarioEnv
    from metadrive.policy.replay_policy import ReplayEgoCarPolicy
    workdir = Path(tempfile.mkdtemp(prefix="wf_topdown_"))
    (workdir / "sd_replay.pkl").write_bytes(pickle.dumps(scenario))
    (workdir / "dataset_summary.pkl").write_bytes(pickle.dumps({"sd_replay.pkl": scenario["metadata"]}))
    (workdir / "dataset_mapping.pkl").write_bytes(pickle.dumps({"sd_replay.pkl": ""}))
    env = ScenarioEnv({"data_directory": str(workdir), "num_scenarios": 1, "agent_policy": ReplayEgoCarPolicy,
                       "use_render": False, "reactive_traffic": False, "horizon": scenario["length"] + 5,
                       "log_level": 50, "no_static_vehicles": False})
    frames = []
    try:
        env.reset(seed=0)
        for _ in range(scenario["length"]):
            env.agent._wf_td_color = EGO_RGB
            for obj_id, sid in (env.engine.traffic_manager._obj_id_to_scenario_id or {}).items():
                if str(sid) == actor_id:
                    obj = env.engine.get_objects([obj_id]).get(obj_id)
                    if obj is not None:
                        obj._wf_td_color = ADV_RGB
            frames.append(np.asarray(env.render(mode="topdown", window=False, **VIEW))[..., :3].copy())
            _, _, _, truncated, _ = env.step([0.0, 0.0])
            if truncated:
                break
    finally:
        env.close()
        shutil.rmtree(workdir, ignore_errors=True)
    return frames


def _font(size: int):
    from PIL import ImageFont
    for name in ("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def annotate(img: np.ndarray, lines: list[str], banner: str | None = None):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    small, big = _font(17), _font(26)
    y = 6
    for t in lines:
        d.rectangle([6, y, 14 + d.textlength(t, font=small), y + 22], fill=(255, 255, 255))
        d.text((10, y + 2), t, fill=(30, 42, 56), font=small)
        y += 25
    if banner:
        w = d.textlength(banner, font=big)
        x0, y0 = (im.width - w) / 2 - 12, im.height - 52
        d.rectangle([x0, y0, x0 + w + 24, y0 + 40], fill=(217, 130, 92))
        d.text((x0 + 12, y0 + 5), banner, fill=(255, 255, 255), font=big)
    return im


# ---------------------------------------------------------------- main
def main() -> int:
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="WorldFlow report written with --record-attacked-traces")
    parser.add_argument("--view-manifest", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data/raw_scenes_500/train")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    entries = {e["scene_id"]: e for e in json.loads(args.view_manifest.read_text())["entries"]}
    found: dict[int, tuple] = {}
    for row in report["rows"]:  # first valid collision per direction, in report order
        for cand, res in zip(row.get("selected_candidates") or [], row.get("native_results") or []):
            mode, trace = res.get("semantic_mode"), res.get("attacked_trace")
            if res.get("collision") and not res.get("invalid_attack") and mode is not None and trace and int(mode) not in found:
                found[int(mode)] = (row["scene_id"], str(cand["actor_id"]), trace)
    if not found:
        raise SystemExit("no valid collision with a recorded trace in this report")
    _rendering_patches()
    args.output.mkdir(parents=True, exist_ok=True)
    planner = report.get("planner_key", "")
    stills, index = {}, {}
    for mode in sorted(found):
        scene_id, actor_id, trace = found[mode]
        entry = entries[scene_id]
        raw = pickle.loads((args.raw_dir / entry["raw_relpath"]).read_bytes())
        scenario, anchor, contact = replay_scenario(raw, entry, actor_id, trace)
        scenario = without_phantom_tracks(scenario, str(entry["sdc_id"]), actor_id, contact)
        frames = render_frames(scenario, actor_id)
        head = f"{DIRS[mode].capitalize()} | {planner} | {scene_id}"
        gif = []
        for k, fr in enumerate(frames):
            phase = "before attack" if k < anchor else "attack" if k < contact else "collision"
            gif.append(annotate(fr, [head, f"t = {k * 0.1:.1f} s  {phase}"],
                                banner="Attack starts" if k == anchor else "Collision" if k == contact else None))
        durations = [1000 if k == anchor else 100 for k in range(len(gif) - 1)] + [1500]
        gif[0].save(args.output / f"{DIRS[mode]}.gif", save_all=True, append_images=gif[1:], duration=durations, loop=0)
        stills[mode] = annotate(frames[-1], [head, f"t = {contact * 0.1:.1f} s  collision"])
        index[DIRS[mode]] = {"scene_id": scene_id, "adversary_id": actor_id, "attack_start_s": anchor * 0.1,
                             "collision_s": round(contact * 0.1, 1)}
        print(f"{DIRS[mode]:12s} {scene_id}  attack {anchor * 0.1:.1f} s  collision {contact * 0.1:.1f} s", flush=True)
    w, h = next(iter(stills.values())).size
    sheet = Image.new("RGB", (4 * w + 18, 2 * h + 6), (255, 255, 255))
    for mode, im in stills.items():
        sheet.paste(im, ((mode % 4) * (w + 6), (mode // 4) * (h + 6)))
    sheet.save(args.output / "contact_sheet.png")
    (args.output / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(found)} of 8 directions rendered in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
