# Checkpoints (not included)

No trained weights are distributed. `pipelines/01_evaluate.sh` takes two model files by path:

- the generative world model checkpoint;
- the collision prediction model checkpoint (used for Game-IL and Vector-IL).

The in-house learned planners are loaded from these paths:

```
checkpoints/vut/planner_route_v2.pt       Vector-IL
checkpoints/vut/planner_game_seed0.pt     Game-IL
checkpoints/vut/ppo_bc_planner_seed0.pt   PPO-BC
```

The planner registry `configs/planner_portfolio_development.yaml` pins each file by SHA-256.
After placing planner checkpoints, run `python scripts/update_planner_checkpoint_hashes.py`.
IDM, PDM-Closed and the MetaDrive expert need no checkpoint here.
