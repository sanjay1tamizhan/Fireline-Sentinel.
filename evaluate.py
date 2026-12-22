from pathlib import Path
import pandas as pd
from simulation import run_simulation

ROOT = Path(__file__).resolve().parent

def compare(scenario="CAL01", seeds=(11, 22, 33), max_steps=72):
    rows = []
    for seed in seeds:
        # Both policies receive the same scenario, seed, horizon and deterministic
        # per-edge spread draws, making this a paired comparison.
        for policy in ("baseline", "optimised"):
            result = run_simulation(policy, scenario, int(seed), int(max_steps))
            rows.append({
                "scenario": scenario,
                "seed": int(seed),
                "policy": policy,
                "burned_area_ha": result["burned_area_ha"],
                "containment_minutes": result["containment_minutes"],
                "contained": result["contained"],
                "suppression_actions": result["resource_use"],
                "suppressed_cells": result["suppressed_cells"],
                "travel_m": result["travel_m"]
            })
    data = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "benchmark_runs.csv", index=False)
    return data

if __name__ == "__main__":
    print(compare().to_string(index=False))
