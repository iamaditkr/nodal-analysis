# Interactive Nodal Analysis Simulator

An interactive engineering tool built with Python and Streamlit to visualize wellbore production optimization. This project models the intersection of Inflow Performance Relationships (IPR) and Tubing Performance Relationships (TPR/VLP) to determine optimal operating conditions.

## Features
* **Multi-Model IPR Calculation:** Computes reservoir deliverability using both Vogel's two-phase correlation and Fetkovich's empirical equation.
* **Vertical Lift Performance (TPR):** Simulates the required lifting pressure based on well depth, friction, and tubing inner diameter.
* **Data-Driven 'Best Fit' Algorithm:** Automatically compares theoretical IPR models against uploaded empirical well test data, calculating Mean Squared Error (MSE) to actively select and plot the most accurate reservoir model.
* **Interactive Parameter Tuning:** Adjust reservoir pressure, productivity index, and tubing sizing in real-time to observe the immediate impact on the system's operating point.

## Tech Stack
* Python 
* Streamlit (UI & Interactivity)
* NumPy & Pandas (Vectorized calculations and data handling)
* Matplotlib (Engineering visualizations)
* Scikit-Learn (Error analysis metrics)

## How to Run Locally
1. Clone this repository.
2. Install the required dependencies:
   `pip install -r requirements.txt`
3. Launch the application:
   `streamlit run app.py`

## 📊 Benchmark Dataset (For used Dataset)
   Well Depth: 8,200 ft (True Vertical Depth)
   Reservoir Pressure : 4,500 psi
   Wellhead Pressure : 300 psi
   Tubing ID: 2.44 inches
   Fluid Gradient: 0.35 psi/ft (typical for a light crude oil/gas mixture)