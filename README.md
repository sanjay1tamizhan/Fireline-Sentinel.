# Fireline Sentinel

Software-only prototype for Ooty Hacks Mission 01: Wildfire Simulation & Containment Intelligence.

## Current implementation
- 64 x 64 grid, 100 m cells, 10-minute simulation ticks.
- Cleans the supplied terrain layer and preserves organiser raw CSVs.
- Uses a transparent stochastic spread heuristic informed by fuel density, moisture, slope and available weather packets.
- Simulates six virtual response units with finite suppression capacity, travel speed and cooldown.
- Baseline policy dispatches to the nearest active fire-front cell.
- Optimised policy dispatches to a nearest active fire-front cell and uses local fuel/moisture/slope hazard as a tie-breaker.
- Both policies use the same deterministic per-edge random draws for paired seeds.
- Tracks burned area (1 hectare per cell), containment time, suppression actions and travel distance.

## Important limitations
This is a research/demo prototype, not a validated wildfire forecasting or operational firefighting system. Spread probabilities and the risk-aware dispatch rule are heuristic assumptions. The historical-transition classifier in `risk.py` is a separate training experiment and is not currently connected to the simulation policy. Do not call the policy a trained AI model or claim real-world accuracy. A strategy may perform better or worse depending on scenario and seed; report the paired benchmark results honestly.

## Windows setup
From this folder, with Python installed:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python preprocess.py
python -m unittest discover -s tests
python -m streamlit run app.py
```

## Data layout
Keep the organiser CSVs in `data/raw/`, including the `core_reference` subfolder. `preprocess.py` writes the cleaned terrain to `data/processed/terrain_clean.csv`.

## Reproducibility
Use the same scenario, seed and simulation horizon for both policies. The paired benchmark uses seeds 11, 22 and 33 by default. Preserve raw datasets and export the benchmark CSV from the dashboard.


## Scenario-specific weather update

The simulation now reads `weather_packets.csv` separately for the selected scenario. At each 10-minute tick it uses only packets whose `available_step` is no later than the current tick, selects the latest available report per station, rejects sentinel/out-of-range values, converts km/h to m/s, and interpolates local wind vectors, temperature, and humidity onto the 64×64 grid. Wind direction is treated as a meteorological “from” direction and reversed to obtain the downwind vector. The spread heuristic uses directional wind alignment, humidity, temperature, fuel, moisture, and uphill movement.

The supplied scenario catalogue uses the same initial ignition cell (`C2015`) and shared terrain reference for CAL01, BLIND01, and BLIND02; the scenario-specific weather packets are therefore a key source of scenario variation. A three-seed benchmark can still produce identical outcomes by chance because the model is stochastic and the scenarios are similar. Use more paired seeds for diagnostic analysis, and report the exact seeds and settings. Do not claim that a small benchmark proves general superiority. This is a transparent research prototype, not an operational fire prediction system.
