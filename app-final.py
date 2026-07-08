import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# ==========================================
# 1. ENGINEERING & OPTIMIZATION FUNCTIONS
# ==========================================

def vogel_equation(pwf, q_max, pr):
    """Vogel's IPR model for solution-gas drive reservoirs."""
    q = q_max * (1 - 0.2 * (pwf / pr) - 0.8 * (pwf / pr)**2)
    return np.maximum(q, 0) # Prevent negative flow rates

def fetkovich_equation(pwf, c, n, pr):
    """Fetkovich's IPR model (multi-point testing approximation)."""
    base = np.maximum(pr**2 - pwf**2, 0)
    return c * (base)**n

def calculate_vlp(q_array, p_wh, tubing_id, depth, fluid_gradient):
    """
    Simplified Vertical Lift Performance (VLP) model.
    Represents wellbore outflow dynamics (Hydrostatic + Friction losses).
    """
    hydrostatic = fluid_gradient * depth  
    friction = (1.5 * q_array**1.8) / (tubing_id**4.8)
    return p_wh + hydrostatic + friction

def find_operating_point(q_array, pwf_ipr, pwf_vlp):
    """Calculates the mathematical intersection of IPR and VLP curves."""
    diff = pwf_ipr - pwf_vlp
    idx = np.where(np.diff(np.sign(diff)))[0]
    
    if len(idx) > 0:
        i = idx[0]
        # Linear interpolation for exact intersection coordinates
        q_op = q_array[i] + (q_array[i+1] - q_array[i]) * (0 - diff[i]) / (diff[i+1] - diff[i])
        pwf_op = pwf_ipr[i] + (pwf_ipr[i+1] - pwf_ipr[i]) * (q_op - q_array[i]) / (q_array[i+1] - q_array[i])
        return q_op, pwf_op
    return None, None

# ==========================================
# 2. STREAMLIT USER INTERFACE
# ==========================================

st.set_page_config(page_title="Nodal Analysis & IPR Fitting", layout="wide")
st.title("Well Deliverability & Nodal Analysis System")
st.markdown("Automated non-linear least squares regression for Vogel and Fetkovich IPR models.")

# Sidebar Controls
st.sidebar.header("1. Reservoir Parameters")
pr_input = st.sidebar.number_input("Reservoir Pressure (Pr) [psi]", value=4500.0, step=50.0)

st.sidebar.header("2. VLP Parameters")
p_wh_input = st.sidebar.number_input("Wellhead Pressure (Pwh) [psi]", value=300.0, step=10.0)
tubing_id_input = st.sidebar.slider("Tubing ID [inches]", min_value=1.5, max_value=4.5, value=2.44, step=0.1)
depth_input = st.sidebar.number_input("Well Depth [ft]", value=8200.0, step=100.0)
# Updated to a slider with 0.350 default
gradient_input = st.sidebar.slider("Fluid Gradient [psi/ft]", min_value=0.100, max_value=0.600, value=0.350, step=0.001, format="%.3f")

st.sidebar.header("3. Well Test Data")
uploaded_file = st.sidebar.file_uploader("Upload Well Test CSV (Columns: FlowRate, Pwf)", type=['csv'])

if uploaded_file is not None:
    # Read and display imported dataset
    df = pd.read_csv(uploaded_file)
    with st.expander("View Uploaded Well Test Data", expanded=False):
        st.dataframe(df, use_container_width=True)
    
    q_test = df['FlowRate'].values
    pwf_test = df['Pwf'].values
    
    # ==========================================
    # 3. ALGORITHMIC CURVE FITTING
    # ==========================================
    
    # Fit Vogel Model
    try:
        popt_vogel, _ = curve_fit(lambda p, qm: vogel_equation(p, qm, pr_input), pwf_test, q_test, bounds=(0, np.inf))
        q_max_opt = popt_vogel[0]
        q_vogel_pred = vogel_equation(pwf_test, q_max_opt, pr_input)
        r2_vogel = r2_score(q_test, q_vogel_pred)
    except Exception as e:
        st.error(f"Vogel curve fitting failed: {e}")
        r2_vogel, q_max_opt = -np.inf, 0.0

    # Fit Fetkovich Model (Bounding exponent n between 0.5 and 1.0)
    try:
        popt_fetk, _ = curve_fit(lambda p, c, n: fetkovich_equation(p, c, n, pr_input), 
                                 pwf_test, q_test, 
                                 bounds=([0, 0.5], [np.inf, 1.0]),
                                 p0=[0.001, 0.8])
        c_opt, n_opt = popt_fetk
        q_fetk_pred = fetkovich_equation(pwf_test, c_opt, n_opt, pr_input)
        r2_fetk = r2_score(q_test, q_fetk_pred)
    except Exception as e:
        st.error(f"Fetkovich curve fitting failed: {e}")
        r2_fetk, c_opt, n_opt = -np.inf, 0.0, 0.0

    # Identify Overall Best Fit
    best_model_name = "Vogel" if r2_vogel > r2_fetk else "Fetkovich"
    
    # --- METRICS DASHBOARD ---
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric(label="Vogel R² Score", value=f"{r2_vogel:.4f}")
    col2.metric(label="Fetkovich R² Score", value=f"{r2_fetk:.4f}")
    col3.metric(label="Overall Best Fit Model", value=f"{best_model_name} IPR")
    
    # --- OPTIMIZED PARAMETERS DISPLAY ---
    st.markdown("#### Optimized Model Coefficients")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.info(f"**Vogel Model Parameter:**\n* **Absolute Open Flow ($Q_{{max}}$):** `{q_max_opt:,.2f}` STB/d")
    with p_col2:
        st.success(f"**Fetkovich Best-Fit Parameters:**\n* **Coefficient ($C$):** `{c_opt:.6f}`\n* **Flow Exponent ($n$):** `{n_opt:.4f}`")

    # ==========================================
    # 4. INTERACTIVE PLOTTING & NODAL ANALYSIS
    # ==========================================
    
    st.markdown("---")
    
    # Interactive Model Selection for Display
    display_mode = st.radio(
        "Select IPR Model(s) to Visualize on Graph:",
        options=["Both Models", "Vogel IPR Only", "Fetkovich IPR Only"],
        horizontal=True
    )
    
    # Generate high-resolution pressure arrays for smooth curves
    pwf_plot = np.linspace(pr_input, 0, 200)
    q_vogel_plot = vogel_equation(pwf_plot, q_max_opt, pr_input)
    q_fetk_plot = fetkovich_equation(pwf_plot, c_opt, n_opt, pr_input)
    
    # Generate VLP (Outflow) curve
    max_flow = max(q_vogel_plot.max(), q_fetk_plot.max()) if max(q_vogel_plot.max(), q_fetk_plot.max()) > 0 else 5000
    q_vlp = np.linspace(0, max_flow * 1.2, 200)
    
    # Calculate VLP array with new depth and gradient parameters
    pwf_vlp = calculate_vlp(q_vlp, p_wh_input, tubing_id_input, depth_input, gradient_input)
    
    # Determine which curve to use for the Operating Point calculation
    if display_mode == "Vogel IPR Only":
        pwf_vlp_op = calculate_vlp(q_vogel_plot, p_wh_input, tubing_id_input, depth_input, gradient_input)
        q_op, pwf_op = find_operating_point(q_vogel_plot, pwf_plot, pwf_vlp_op)
        active_label = "Vogel"
    elif display_mode == "Fetkovich IPR Only":
        pwf_vlp_op = calculate_vlp(q_fetk_plot, p_wh_input, tubing_id_input, depth_input, gradient_input)
        q_op, pwf_op = find_operating_point(q_fetk_plot, pwf_plot, pwf_vlp_op)
        active_label = "Fetkovich"
    else: # Both Models -> default to the statistically superior model
        if best_model_name == "Vogel":
            pwf_vlp_op = calculate_vlp(q_vogel_plot, p_wh_input, tubing_id_input, depth_input, gradient_input)
            q_op, pwf_op = find_operating_point(q_vogel_plot, pwf_plot, pwf_vlp_op)
        else:
            pwf_vlp_op = calculate_vlp(q_fetk_plot, p_wh_input, tubing_id_input, depth_input, gradient_input)
            q_op, pwf_op = find_operating_point(q_fetk_plot, pwf_plot, pwf_vlp_op)
        active_label = f"Best Fit ({best_model_name})"

    # Plot Setup
    fig, ax = plt.subplots(figsize=(11, 6.5))
    
    # Plot Empirical Test Data (Lower zorder so it sits behind the regression lines)
    ax.scatter(q_test, pwf_test, color='black', s=50, label='Well Test Data', zorder=3)
    
    # Conditionally Plot IPR Curves based on Radio Selection (Higher zorder)
    if display_mode in ["Both Models", "Vogel IPR Only"]:
        ax.plot(q_vogel_plot, pwf_plot, label=f'Vogel IPR (R² = {r2_vogel:.4f})', 
                linestyle='--', color='blue', linewidth=2.5, zorder=5)
        
    if display_mode in ["Both Models", "Fetkovich IPR Only"]:
        ax.plot(q_fetk_plot, pwf_plot, label=f'Fetkovich IPR (R² = {r2_fetk:.4f})', 
                linestyle='-.', color='green', linewidth=2.5, zorder=5)
        
    # Plot VLP Curve (Placed between data points and intersection marker)
    ax.plot(q_vlp, pwf_vlp, label='VLP (Outflow Curve)', color='red', linewidth=2.5, zorder=4)
    
    # Plot Operating Point (Highest zorder to always sit on top)
    if q_op is not None and not np.isnan(q_op):
        ax.scatter(q_op, pwf_op, color='darkred', s=120, zorder=6, 
                   label=f'Operating Point [{active_label}]: {q_op:.0f} STB/d @ {pwf_op:.0f} psi')
        ax.axvline(x=q_op, color='gray', linestyle=':', alpha=0.8, zorder=2)
        ax.axhline(y=pwf_op, color='gray', linestyle=':', alpha=0.8, zorder=2)
    else:
        st.warning("⚠️ No operating point detected. Wellbore outflow pressure exceeds reservoir deliverability.")

    # Graph Formatting
    ax.set_title("System Nodal Analysis (Inflow vs. Outflow Performance)", fontsize=14, pad=15)
    ax.set_xlabel("Flow Rate ($Q$) [STB/d]", fontsize=12)
    ax.set_ylabel("Flowing Bottomhole Pressure ($P_{wf}$) [psi]", fontsize=12)
    ax.set_ylim(bottom=0, top=pr_input + 250)
    ax.set_xlim(left=0, right=max_flow * 1.1)
    ax.grid(True, linestyle='--', alpha=0.5, zorder=1)
    ax.legend(loc='upper right', frameon=True, shadow=True)
    
    st.pyplot(fig)
    
else:
    st.info("👋 Please upload your well test CSV dataset in the sidebar to generate the Nodal Analysis.")