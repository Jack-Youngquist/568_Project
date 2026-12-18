"""Settings chosen on validation. Each ablation changes one setting."""

SEEDS = (42, 43, 44)

# task, positive class weight, Adam weight decay
FINAL = {
    "mortality": ("mortality", 1, 0.0003),
    "prolonged_stay": ("los", 3, 0.001),
}
ABLATIONS = {
    "ablation/mortality_no_decay": ("mortality", 1, 0),
    "ablation/los_no_decay": ("los", 3, 0),
    "ablation/los_weight_one": ("los", 1, 0.001),
}
RUNS = {**FINAL, **ABLATIONS}
