from pathlib import Path

import pandas as pd
import streamlit as st

from preprocess import load_and_clean
from simulation import run_simulation
from evaluate import compare


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Fireline Sentinel | Wildfire Intelligence",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual identity ----------
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(190, 65, 30, .13), transparent 34%),
            linear-gradient(180deg, #101216 0%, #15181e 100%);
    }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
    .hero {
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(115,39,25,.38), rgba(27,31,39,.92) 58%, rgba(33,37,45,.85));
        margin-bottom: 1rem;
    }
    .eyebrow {
        color: #ff9b70; font-size: .76rem; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .hero h1 { font-size: clamp(2rem, 4vw, 3.15rem); margin: .25rem 0 .35rem 0; }
    .hero p { color: #c8cbd1; font-size: 1.02rem; margin: 0; max-width: 850px; }
    .section-kicker {
        color: #ff9b70; font-size: .72rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase; margin-bottom: .2rem;
    }
    .step-card {
        background: rgba(255,255,255,.035);
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 13px; padding: .9rem 1rem; min-height: 112px;
    }
    .step-number { color: #ff9b70; font-size: .78rem; font-weight: 800; letter-spacing: .1em; }
    .step-title { color: #f4f4f5; font-weight: 700; margin: .25rem 0; }
    .step-copy { color: #b7bbc4; font-size: .88rem; line-height: 1.4; }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,.035);
        border: 1px solid rgba(255,255,255,.08);
        padding:  .8rem 1rem; border-radius: 12px;
    }
    div[data-testid="stMetricLabel"] { color: #b9bec8; }
    .small-muted { color: #aeb4bf; font-size: .86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Ooty Hacks 2026 · Mission 01 · The Fireline</div>
      <h1>🔥 Fireline Sentinel</h1>
      <p>Adaptive wildfire simulation and containment intelligence.
      Explore how terrain, fuel, moisture and weather shape simulated fire behaviour,
      then compare two response strategies under matched conditions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Research prototype only. Fire spread and response policies are transparent "
    "simulation heuristics, not validated operational wildfire predictions or "
    "real-world firefighting recommendations. Results are for experimentation."
)

# ---------- Sidebar: setup ----------
with st.sidebar:
    st.markdown("## Control panel")
    st.caption("Configure one experiment, then compare the response policies.")
    scenario = st.selectbox("Scenario", ["CAL01", "BLIND01", "BLIND02"], help="Choose the prepared scenario to simulate.")
    seed = st.number_input("Random seed", min_value=0, value=42, step=1, help="Keep the same seed when comparing policies.")
    steps = st.slider("Simulation duration", min_value=10, max_value=72, value=48, help="Each step represents 10 simulated minutes.")
    st.caption(f"Simulation horizon: **{steps * 10} minutes** ({steps / 6:.1f} simulated hours)")
    st.divider()
    st.markdown("### Data preparation")
    st.write("Run the audit once if the cleaned terrain file has not been created.")
    audit_clicked = st.button("Run data audit", use_container_width=True)

# ---------- First-time guide ----------
with st.expander("👋 New here? Start with this 60-second guide", expanded=True):
    st.markdown("### What should I do?")
    guide_cols = st.columns(4)
    guide_items = [
        ("01", "Prepare data", "Run the data audit if this is your first visit or cleaned terrain is missing."),
        ("02", "Choose a scenario", "Select a scenario, seed and simulation duration in the left control panel."),
        ("03", "Run both policies", "Run Baseline and Optimised using the same settings."),
        ("04", "Compare results", "Use the paired benchmark to compare both policies across three seeds."),
    ]
    for col, (num, title, copy) in zip(guide_cols, guide_items):
        with col:
            st.markdown(
                f'<div class="step-card"><div class="step-number">{num}</div>'
                f'<div class="step-title">{title}</div><div class="step-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )
    st.caption("Tip: the fairest comparison uses the same scenario, random seed and simulation duration for both policies.")

# ---------- Data audit ----------
if audit_clicked:
    with st.spinner("Checking and preparing terrain data..."):
        _, report = load_and_clean()
    st.session_state["audit_report"] = report
    st.session_state["audit_complete"] = True

if st.session_state.get("audit_report"):
    with st.expander("Data audit report", expanded=False):
        st.success("Terrain preprocessing completed.")
        st.code(st.session_state["audit_report"])

terrain_path = ROOT / "data" / "processed" / "terrain_clean.csv"
if not terrain_path.exists():
    st.warning("The cleaned terrain layer has not been created yet. Use **Run data audit** in the left control panel to prepare it.")
    st.stop()

# ---------- Main actions ----------
st.markdown('<div class="section-kicker">Experiment workspace</div>', unsafe_allow_html=True)
st.header("Run a wildfire experiment")
st.markdown(
    '<div class="small-muted">Both policies use the selected scenario, seed and duration. '
    'Run them separately or use the quick demo to execute both with one click.</div>',
    unsafe_allow_html=True,
)

action_a, action_b, action_c = st.columns([1, 1, 1.15])
with action_a:
    run_base = st.button("▶ Run baseline", use_container_width=True)
with action_b:
    run_opt = st.button("⚡ Run optimised", use_container_width=True)
with action_c:
    run_demo = st.button("✨ Run guided demo (both)", type="primary", use_container_width=True)

if run_base or run_demo:
    with st.spinner("Running baseline simulation..."):
        st.session_state["base"] = run_simulation("baseline", scenario, int(seed), int(steps))

if run_opt or run_demo:
    with st.spinner("Running optimised simulation..."):
        st.session_state["opt"] = run_simulation("optimised", scenario, int(seed), int(steps))

# ---------- Results ----------
if "base" in st.session_state or "opt" in st.session_state:
    st.divider()
    st.markdown('<div class="section-kicker">Simulation output</div>', unsafe_allow_html=True)
    st.header("What happened?")
    result_tabs = st.tabs(["Baseline response", "Optimised response", "Side-by-side comparison"])

    for tab, key, label in [
        (result_tabs[0], "base", "Baseline — nearest-front dispatch"),
        (result_tabs[1], "opt", "Optimised — risk-aware nearest-front dispatch"),
    ]:
        with tab:
            if key not in st.session_state:
                st.info("This policy has not been run yet. Use its Run button above, or choose the guided demo.")
            else:
                result = st.session_state[key]
                st.subheader(label)
                a, b, c, d = st.columns(4)
                a.metric("Burned area", f'{result["burned_area_ha"]} ha')
                b.metric("Containment time", f'{result["containment_minutes"]} min' if result["contained"] else "Not contained")
                c.metric("Suppression actions", result["resource_use"])
                d.metric("Travel distance", f'{result["travel_m"]:,} m')
                st.caption(
                    f'Suppressed cells: {result["suppressed_cells"]} · '
                    "The simulation models six virtual units with finite capacities and cooldowns."
                )
                history = result["history"]
                if history is not None and not history.empty:
                    st.markdown("**Fire activity over simulation steps**")
                    st.line_chart(history.set_index("step")[["burned_cells", "burning_cells", "contained_cells"]])
                    st.caption("These are simulated cell counts, not real-world measurements.")
                else:
                    st.warning("No simulation steps were recorded.")

    with result_tabs[2]:
        if "base" in st.session_state and "opt" in st.session_state:
            base = st.session_state["base"]
            opt = st.session_state["opt"]
            comparison = pd.DataFrame(
                [
                    {"Metric": "Burned area (ha)", "Baseline": base["burned_area_ha"], "Optimised": opt["burned_area_ha"]},
                    {"Metric": "Containment time (min)", "Baseline": base["containment_minutes"] if base["contained"] else "Not contained", "Optimised": opt["containment_minutes"] if opt["contained"] else "Not contained"},
                    {"Metric": "Suppression actions", "Baseline": base["resource_use"], "Optimised": opt["resource_use"]},
                    {"Metric": "Suppressed cells", "Baseline": base["suppressed_cells"], "Optimised": opt["suppressed_cells"]},
                    {"Metric": "Travel distance (m)", "Baseline": base["travel_m"], "Optimised": opt["travel_m"]},
                ]
            )
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            st.caption("A lower value is not automatically better for every metric; interpret each measure in context.")
        else:
            st.info("Run both policies with the same settings to see the side-by-side comparison.")

# ---------- Paired benchmark ----------
st.divider()
st.markdown('<div class="section-kicker">Repeatable evaluation</div>', unsafe_allow_html=True)
st.header("Paired benchmark")
st.write(
    "Runs baseline and optimised policies with the same scenario, simulation horizon "
    "and paired random seeds (11, 22 and 33). This helps show whether differences are consistent."
)

if st.button("Run paired benchmark · 3 seeds", type="primary"):
    with st.spinner("Running six paired simulations..."):
        st.session_state["benchmark"] = compare(
            scenario=scenario,
            seeds=(11, 22, 33),
            max_steps=int(steps),
        )

if "benchmark" in st.session_state:
    data = st.session_state["benchmark"]
    st.markdown("### Individual benchmark runs")
    st.dataframe(data, use_container_width=True, hide_index=True)
    summary = data.groupby("policy")[["burned_area_ha", "containment_minutes", "suppression_actions", "travel_m"]].mean().round(2)
    st.markdown("### Mean results across the three seeds")
    st.dataframe(summary, use_container_width=True)
    st.download_button(
        "⬇ Download benchmark CSV",
        data=data.to_csv(index=False),
        file_name="fireline_sentinel_benchmark.csv",
        mime="text/csv",
    )
    st.caption("Benchmark outcomes depend on the selected scenario and simulation settings. Report measured results without assuming the optimised policy always performs better.")

# ---------- Metric glossary ----------
with st.expander("📘 What do the metrics mean?"):
    st.markdown(
        """
        - **Burned area:** simulated area affected by fire, reported in hectares.
        - **Containment time:** simulated time until the fire is contained; otherwise shown as not contained.
        - **Suppression actions:** number of simulated suppression actions taken by response units.
        - **Suppressed cells:** number of grid cells recorded as suppressed.
        - **Travel distance:** total distance travelled by the simulated response units.
        - **Burning cells:** cells actively burning at a simulation step.
        """
    )

# ---------- About ----------
with st.expander("ℹ️ About Fireline Sentinel"):
    st.markdown(
        """
        **Fireline Sentinel** is a software-based wildfire simulation and containment
        intelligence prototype developed for Ooty Hacks 2026, Mission 01 – The Fireline.

        - Grid: 64 × 64 cells (4,096 cells total)
        - Cell size: 100 metres
        - Simulation interval: 10 minutes per step
        - Evaluation: baseline versus optimised response policies under matched conditions

        The core simulation is designed to run locally/offline after the project data
        and Python dependencies are available. This prototype is intended for research
        and demonstration, not operational emergency decision-making.
        """
    )

st.divider()
st.caption("FIRELINE SENTINEL · Team Pattasu baalu · Ooty Hacks 2026")
