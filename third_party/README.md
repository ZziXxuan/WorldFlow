# Third-party planners (not included)

IDM, PDM-Closed and the MetaDrive expert run with the code in `src/worldflowtest/planners`.
Diffusion Planner and Flow Planner need the authors' code and released weights:

```
third_party/diffusion_planner_src/Diffusion-Planner/        code
third_party/diffusion_planner_src/checkpoints/args.json
third_party/diffusion_planner_src/checkpoints/model.pth
third_party/flow_planner_src/Flow-Planner/                  code
third_party/flow_planner_src/checkpoints/model_config.yaml
third_party/flow_planner_src/checkpoints/model.pth
third_party/flow_planner_src/pydeps/                        optional: extra packages Flow Planner needs
```

Other locations can be set with `WORLDFLOW_DIFFUSION_PLANNER_ROOT` and `WORLDFLOW_FLOW_PLANNER_ROOT`.
The adapters check the SHA-256 of the released weights used in the paper.
