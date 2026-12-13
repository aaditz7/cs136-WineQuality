# cs136-WineQuality
CS 136 final project to determine wine quality based on characteristics of white wine.

Run everything in the CS136 class conda environment (`spr_26f_env`).

Run `python baseline.py` to generate the five-fold baseline outputs under `results/`.
The code tunes alpha on the existing validation split, then refits on the combined
fit and validation rows before evaluating the unchanged test fold.

`results/fold_assignments.csv` records the exact fit, validation, and test row
indices for every fold. Reuse these assignments for model comparisons so each
model sees the same data partitions. Row indices refer to the deduplicated
white-wine dataset returned by `load_wine`.

