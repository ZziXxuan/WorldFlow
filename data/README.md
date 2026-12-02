# Data (not included)

Place the 500 Waymo Open Motion Dataset scenarios in ScenarioNet format, as distributed with
[CAT](https://github.com/metadriverse/cat) (`raw_scenes_500`), here:

```
data/raw_scenes_500/train/0.pkl ... 499.pkl
```

Use of these files is subject to the Waymo Open Dataset license. `pipelines/00_prepare_scenarios.sh`
writes everything else in this folder:

```
data/prepared/raw_scenes_500_h11_f30/   per-scenario NPZ samples
data/prepared/split_seed0.json          train / val / test split
data/runtime_views/split_seed0/         MetaDrive views used by every script
```
