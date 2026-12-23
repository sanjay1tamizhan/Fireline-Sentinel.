
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
N = 64
CELL_M = 100
STEP_MIN = 10


def load_inputs():
    terrain_path = ROOT / "data/processed/terrain_clean.csv"
    if not terrain_path.exists():
        from preprocess import load_and_clean
        load_and_clean()
    terrain = pd.read_csv(terrain_path).sort_values("cell_index").reset_index(drop=True)
    resources = pd.read_csv(ROOT / "data/raw/core_reference/resources.csv")
    catalog = pd.read_csv(ROOT / "data/raw/scenario_catalog.csv")
    weather_path = ROOT / "data/raw/weather_packets.csv"
    weather = pd.read_csv(weather_path) if weather_path.exists() else pd.DataFrame()
    return terrain, resources, catalog, weather


def _neighbors(i):
    r, c = divmod(int(i), N)
    for dr, dc in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        rr, cc = r+dr, c+dc
        if 0 <= rr < N and 0 <= cc < N:
            yield rr*N+cc


def _manhattan(a, b):
    ar, ac = divmod(int(a), N)
    br, bc = divmod(int(b), N)
    return abs(ar-br) + abs(ac-bc)


def _move_toward(pos, target, max_cells):
    r, c = divmod(int(pos), N)
    tr, tc = divmod(int(target), N)
    moved = 0
    while moved < max_cells and (r != tr or c != tc):
        if r != tr:
            r += 1 if tr > r else -1
        elif c != tc:
            c += 1 if tc > c else -1
        moved += 1
    return r*N+c, moved


def _clean_weather_rows(frame):
    """Convert mixed speed units and reject invalid values."""
    if frame.empty:
        return frame.copy()

    w = frame.copy()
    speed = pd.to_numeric(w["wind_speed"], errors="coerce")
    unit = w["speed_unit"].astype(str).str.lower().str.strip()
    speed_ms = speed.where(unit.eq("m/s"), speed / 3.6)
    w["speed_ms"] = speed_ms.where(speed_ms.between(0, 40))

    for col, lo, hi in (
        ("wind_from_deg", 0, 360),
        ("temp_c", -40, 60),
        ("humidity_pct", 0, 100)
    ):
        w[col] = pd.to_numeric(w[col], errors="coerce")
        w.loc[~w[col].between(lo, hi), col] = np.nan

    w = w.dropna(subset=[
        "x_m", "y_m", "speed_ms",
        "wind_from_deg", "temp_c", "humidity_pct"
    ])
    return w


def _weather_interpolator(terrain, weather):
    """Prepare inverse-distance weights from each grid cell to four nearest stations."""
    xy = terrain[["x_m", "y_m"]].to_numpy(float)

    if weather.empty:
        return None

    stations = weather[["x_m", "y_m"]].drop_duplicates().to_numpy(float)

    if not len(stations):
        return None

    dist = np.sqrt(
        ((xy[:, None, :] - stations[None, :, :]) ** 2).sum(axis=2)
    )

    k = min(4, len(stations))
    nearest = np.argpartition(dist, kth=k-1, axis=1)[:, :k]
    nd = np.take_along_axis(dist, nearest, axis=1)

    weights = 1.0 / np.maximum(nd, 50.0) ** 2
    weights /= weights.sum(axis=1, keepdims=True)

    return stations, nearest, weights


def _weather_field(weather, step, interpolation):
    """Use only packets available by this tick."""
    if weather.empty or interpolation is None:
        return None

    observed = weather[weather.available_step <= step].copy()

    if observed.empty:
        return None

    observed = observed.sort_values(
        ["available_step", "event_step"]
    ).drop_duplicates("station_id", keep="last")

    clean = _clean_weather_rows(observed)

    if clean.empty:
        return None

    stations, nearest, weights = interpolation

    station_values = clean.groupby(
        ["x_m", "y_m"], as_index=False
    ).agg(
        speed_ms=("speed_ms", "median"),
        wind_from_deg=("wind_from_deg", "median"),
        temp_c=("temp_c", "median"),
        humidity_pct=("humidity_pct", "median"),
    )

    lookup = {
        (float(r.x_m), float(r.y_m)): r
        for r in station_values.itertuples(index=False)
    }

    speed = np.full(len(stations), 7.0)
    east = np.zeros(len(stations))
    north = np.zeros(len(stations))
    temp = np.full(len(stations), 25.0)
    humidity = np.full(len(stations), 45.0)

    for j, xy in enumerate(stations):
        rec = lookup.get((float(xy[0]), float(xy[1])))

        if rec is None:
            continue

        speed[j] = float(rec.speed_ms)
        theta = np.deg2rad(float(rec.wind_from_deg) + 180.0)

        east[j] = speed[j] * np.sin(theta)
        north[j] = speed[j] * np.cos(theta)
        temp[j] = float(rec.temp_c)
        humidity[j] = float(rec.humidity_pct)

    e = (east[nearest] * weights).sum(axis=1)
    n = (north[nearest] * weights).sum(axis=1)
    t = (temp[nearest] * weights).sum(axis=1)
    h = (humidity[nearest] * weights).sum(axis=1)

    return e, n, np.hypot(e, n), t, h


def run_simulation(policy="baseline", scenario="CAL01", seed=42, max_steps=72):

    if policy not in {"baseline", "optimised"}:
        raise ValueError("policy must be 'baseline' or 'optimised'")

    terrain, resources, catalog, weather = load_inputs()

    fuel = terrain.fuel_density.to_numpy(float)
    moisture = terrain.fuel_moisture.to_numpy(float)
    slope = terrain.slope_deg.to_numpy(float)
    elevation = terrain.elevation.to_numpy(float)

    land = terrain.land_cover.fillna("").astype(str).str.lower().to_numpy()

    burnable = ~np.isin(
        land,
        ["water", "rock", "urban", "bare", "built-up", "built_up"]
    )

    row = catalog[catalog.scenario_id == scenario]

    if row.empty:
        raise ValueError(f"Unknown scenario {scenario}")

    ignition = int(str(row.iloc[0].initial_ignition_cell)[1:])

    state = np.zeros(N*N, dtype=np.int8)

    if not burnable[ignition]:
        raise ValueError("Initial ignition is on a non-burnable cell")

    state[ignition] = 1

    scenario_weather = (
        weather[weather.scenario_id == scenario].copy()
        if len(weather) else pd.DataFrame()
    )

    interpolation = _weather_interpolator(terrain, scenario_weather)

    units = []

    for _, u in resources.iterrows():
        units.append({
            "id": str(u.unit_id),
            "pos": int(str(u.start_cell)[1:]),
            "speed": float(u.speed_m_per_min),
            "capacity": int(u.capacity_cells),
            "initial_capacity": int(u.capacity_cells),
            "cooldown": 0,
            "cooldown_len": int(u.cooldown_min),
            "travel": 0,
            "used": 0,
            "target": None
        })

    history = []
    total_travel = 0
    total_used = 0
    contained_step = None

    for step in range(int(max_steps)):

        burning = np.flatnonzero(state == 1)

        if not len(burning):
            contained_step = step
            break

        wf = _weather_field(
            scenario_weather, step, interpolation
        )

        new_cells = set()

        # Fire propagation
        for src in burning:
            sr, sc = divmod(int(src), N)

            for dst in _neighbors(src):

                if state[dst] != 0 or not burnable[dst]:
                    continue

                dr, dc = divmod(int(dst), N)
                dx, dy = dc-sc, dr-sr
                norm = np.hypot(dx, dy)

                if wf is None:
                    wind_e, wind_n = 0.0, 0.0
                    wind_speed, temp, humidity = 7.0, 25.0, 45.0
                else:
                    wind_e, wind_n, wind_speed, temp, humidity = (
                        float(a[dst]) for a in wf
                    )

                if wind_speed > 0.1:
                    alignment = (
                        dx*wind_e + dy*wind_n
                    ) / (norm*wind_speed)
                else:
                    alignment = 0.0

                wind_effect = np.clip(
                    1.0 + 0.65 * alignment * min(wind_speed/12.0, 1.5),
                    0.35, 1.8
                )

                dryness = np.clip(
                    1.15 - humidity/100.0*0.55,
                    0.55, 1.15
                )

                heat = np.clip(
                    0.90 + max(temp-20.0, 0.0)*0.012,
                    0.85, 1.15
                )

                uphill = max(
                    float(elevation[dst]-elevation[src]), 0.0
                ) / CELL_M

                slope_effect = 1.0 + min(uphill, 0.5)*0.25

                base = (
                    0.06
                    + 0.18*float(fuel[dst])
                    + 0.10*(1.0-float(moisture[dst]))
                    + 0.0005*float(slope[dst])
                )

                p = float(np.clip(
                    base*wind_effect*dryness*heat*slope_effect,
                    0.005, 0.82
                ))

                draw = np.random.default_rng(
                    np.random.SeedSequence([
                        int(seed), step, int(src), int(dst)
                    ])
                ).random()

                if draw < p:
                    new_cells.add(dst)

        # Identify current fire front
        front = set()

        for b in burning:
            front.update(
                x for x in _neighbors(b)
                if state[x] == 0 and burnable[x]
            )

        # Resource movement and suppression
        for u in units:

            if u["capacity"] <= 0:
                continue

            if u["cooldown"] > 0:
                u["cooldown"] = max(
                    0, u["cooldown"]-STEP_MIN
                )

            target = u["target"]

            # FIX: Keep the assigned target if it is still unburned.
            # Do not cancel it just because it left the current fire front.
            if target is not None and state[target] != 0:
                u["target"] = None
                target = None

            if target is None and front:

                occupied_targets = {
                    v["target"]
                    for v in units
                    if v is not u and v["target"] is not None
                }

                choices = [
                    x for x in front
                    if state[x] == 0 and x not in occupied_targets
                ]

                if choices:

                    if policy == "baseline":
                        target = min(
                            choices,
                            key=lambda x: (
                                _manhattan(u["pos"], x), x
                            )
                        )

                    else:
                        # Risk-aware dispatch
                        def priority(x):
                            dist = _manhattan(u["pos"], x)

                            hazard = (
                                0.35*fuel[x]
                                + 0.35*(1-moisture[x])
                                + 0.15*min(slope[x]/45, 1.0)
                            )

                            if wf is not None:
                                directional = max(
                                    0.0,
                                    (wf[0][x] + wf[1][x])
                                    / max(wf[2][x], 0.1)
                                )
                            else:
                                directional = 0.0

                            return (
                                -(hazard + 0.15*directional)
                                + 0.006*dist,
                                dist,
                                x
                            )

                        target = min(choices, key=priority)

                    u["target"] = target

            if target is None:
                continue

            max_cells = max(
                1,
                int((u["speed"]*STEP_MIN)//CELL_M)
            )

            new_pos, moved_cells = _move_toward(
                u["pos"], target, max_cells
            )

            moved_m = moved_cells*CELL_M

            u["pos"] = new_pos
            u["travel"] += moved_m
            total_travel += moved_m

            # Suppress an unburned target when the unit arrives.
            if (
                u["pos"] == target
                and u["cooldown"] == 0
                and u["capacity"] > 0
                and state[target] == 0
            ):
                state[target] = 3

                u["capacity"] -= 1
                u["used"] += 1
                total_used += 1

                u["cooldown"] = u["cooldown_len"]
                u["target"] = None

        # Apply new fire ignitions
        ignited_now = []

        for x in new_cells:
            if state[x] == 0:
                state[x] = 1
                ignited_now.append(x)

        history.append({
            "step": step+1,
            "burned_cells": int(np.isin(state, [1, 2]).sum()),
            "burning_cells": int((state == 1).sum()),
            "contained_cells": int((state == 3).sum()),
            "resource_cells_used": int(total_used),
            "travel_m": int(total_travel)
        })

        state[state == 1] = 2

        if ignited_now:
            state[np.asarray(ignited_now, dtype=int)] = 1

    if contained_step is None and not (state == 1).any():
        contained_step = len(history)

    burned_cells = int(np.isin(state, [1, 2]).sum())

    return {
        "history": pd.DataFrame(history),
        "state": state,
        "units": units,
        "burned_area_ha": burned_cells,
        "containment_minutes": (
            int(contained_step*STEP_MIN)
            if contained_step is not None else None
        ),
        "resource_use": int(total_used),
        "travel_m": int(total_travel),
        "contained": contained_step is not None,
        "policy": policy,
        "scenario": scenario,
        "seed": int(seed),
        "suppressed_cells": int((state == 3).sum())
    }
