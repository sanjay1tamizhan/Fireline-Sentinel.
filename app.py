from pathlib import Path
import streamlit as st
import pandas as pd
from preprocess import load_and_clean
from simulation import run_simulation
from evaluate import compare

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Fireline Sentinel", layout="wide")
st.title("🔥 Fireline Sentinel")
st.caption("64 × 64 wildfire simulation | 100 m cells | 10-minute simulation ticks | scenario-specific local weather")
st.info(
    "Research prototype only. The spread model and risk-aware policy are transparent heuristics, "
    "not a validated operational wildfire predictor or real-world firefighting tool. Local weather packets are cleaned and interpolated by grid cell using only reports available at each simulation tick."
)

if st.button("Run data audit"):
    _, report = load_and_clean()
    st.success("Terrain preprocessing completed.")
    st.code(report)

if not (ROOT / "data/processed/terrain_clean.csv").exists():
    st.warning("Run the data audit first to create the cleaned terrain layer.")
    st.stop()

scenario = st.selectbox("Scenario", ["CAL01", "BLIND01", "BLIND02"])
seed = st.number_input("Random seed", min_value=0, value=42, step=1)
steps = st.slider("Simulation steps", min_value=10, max_value=72, value=48)
col_base, col_opt = st.columns(2)

with col_base:
    if st.button("Run baseline", use_container_width=True):
        st.session_state.base = run_simulation("baseline", scenario, int(seed), int(steps))
with col_opt:
    if st.button("Run optimised", use_container_width=True):
        st.session_state.opt = run_simulation("optimised", scenario, int(seed), int(steps))

for key, label in (("base", "Baseline — nearest-front dispatch"), ("opt", "Optimised — risk-aware nearest-front dispatch")):
    if key in st.session_state:
        result = st.session_state[key]
        st.subheader(label)
        a, b, c, d = st.columns(4)
        a.metric("Burned area", f'{result["burned_area_ha"]} ha')
        b.metric("Containment", f'{result["containment_minutes"]} min' if result["contained"] else "Not contained")
        c.metric("Suppression actions", result["resource_use"])
        d.metric("Travel distance", f'{result["travel_m"]:,} m')
        st.caption(
            f'Suppressed cells: {result["suppressed_cells"]} | '
            f'All 6 virtual units have finite capacities and cooldowns.'
        )
        if not result["history"].empty:
            st.line_chart(result["history"].set_index("step")[["burned_cells", "burning_cells", "contained_cells"]])
        else:
            st.warning("No simulation steps were recorded.")

st.divider()
st.subheader("Paired benchmark")
st.write("Runs both policies with identical scenario, simulation horizon and paired random seeds.")
if st.button("Run paired benchmark (3 seeds)", type="primary"):
    data = compare(scenario=scenario, seeds=(11, 22, 33), max_steps=int(steps))
    st.dataframe(data, use_container_width=True)
    summary = data.groupby("policy")[["burned_area_ha", "suppression_actions", "travel_m"]].mean().round(2)
    st.markdown("**Mean results across the three paired seeds**")
    st.dataframe(summary, use_container_width=True)
    st.download_button(
        "Download benchmark CSV",
        data.to_csv(index=False),
        file_name="benchmark_runs.csv",
        mime="text/csv"
    )
