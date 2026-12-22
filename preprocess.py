from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
N = 64

def load_and_clean():
    OUT.mkdir(parents=True, exist_ok=True)
    terrain_path = RAW / "core_reference" / "terrain.csv"
    if not terrain_path.exists():
        raise FileNotFoundError(f"Missing mandatory terrain file: {terrain_path}")
    terrain = pd.read_csv(terrain_path)
    required = {"cell_id","x_m","y_m","elevation","fuel_density","fuel_moisture","land_cover"}
    missing = required - set(terrain.columns)
    if missing:
        raise ValueError(f"terrain.csv missing columns: {sorted(missing)}")

    audit = []
    audit.append(f"terrain rows before cleaning: {len(terrain)}")
    audit.append(f"exact duplicate rows: {int(terrain.duplicated().sum())}")
    # Resolve duplicate cell records by retaining the row with the most non-null fields.
    terrain["_non_null"] = terrain.notna().sum(axis=1)
    terrain = terrain.sort_values("_non_null", ascending=False).drop_duplicates("cell_id").drop(columns="_non_null")
    audit.append(f"unique cell IDs after deduplication: {terrain.cell_id.nunique()}")
    for col in ["fuel_density", "fuel_moisture"]:
        terrain.loc[terrain[col] < 0, col] = np.nan
        terrain[col] = terrain[col].fillna(terrain[col].median())
    terrain["elevation"] = terrain["elevation"].fillna(terrain["elevation"].median())
    # The organiser terrain mixes metres and feet; convert every elevation to metres
    # before deriving slope so neighbouring cells use a consistent physical unit.
    if "elevation_unit" in terrain.columns:
        feet_mask = terrain["elevation_unit"].astype(str).str.strip().str.lower().isin(["ft", "feet", "foot"])
        terrain.loc[feet_mask, "elevation"] = terrain.loc[feet_mask, "elevation"] * 0.3048
        audit.append(f"Converted {int(feet_mask.sum())} feet-based elevation values to metres.")
    terrain["fuel_density"] = terrain["fuel_density"].clip(0, 1)
    terrain["fuel_moisture"] = terrain["fuel_moisture"].clip(0, 1)

    # Cell IDs encode row-major grid positions, e.g. C2015 -> index 2015.
    terrain["cell_index"] = terrain.cell_id.str.extract(r"(\d+)$", expand=False).astype(int)
    if terrain.cell_index.duplicated().any() or not terrain.cell_index.between(0, N*N-1).all():
        raise ValueError("Invalid or duplicate cell index in terrain.csv")
    terrain = terrain.sort_values("cell_index")
    if terrain.cell_index.nunique() != N*N:
        raise ValueError(f"Expected {N*N} unique terrain cells, found {terrain.cell_index.nunique()}")

    # Derive slope in degrees from elevation and 100 m cell spacing.
    elev = np.full(N*N, np.nan)
    elev[terrain.cell_index.to_numpy()] = terrain.elevation.to_numpy()
    elev = elev.reshape(N, N)
    gy, gx = np.gradient(elev, 100.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    terrain["slope_deg"] = slope.ravel()[terrain.cell_index.to_numpy()]

    terrain.to_csv(OUT/"terrain_clean.csv", index=False)
    audit.append("Invalid negative fuel values treated as missing; median imputation applied.")
    audit.append("Slope derived from elevation using 100 m grid spacing.")
    audit.append(f"Remaining missing values: {int(terrain.isna().sum().sum())}")

    # Preserve and audit other supplied files without inventing schema.
    for rel in ["scenario_catalog.csv","checkpoints.csv","calibration_truth.csv",
                "thermal_packets.csv","weather_packets.csv","sensor_sources.csv",
                "core_reference/historical_transitions.csv","core_reference/weather.csv",
                "core_reference/resources.csv"]:
        p = RAW/rel
        if p.exists():
            d = pd.read_csv(p)
            audit.append(f"{rel}: {len(d)} rows; {d.duplicated().sum()} exact duplicate rows; columns={','.join(d.columns)}")
    (OUT/"data_audit.txt").write_text("\n".join(audit), encoding="utf-8")
    return terrain, "\n".join(audit)

if __name__ == "__main__":
    _, report = load_and_clean()
    print(report)
