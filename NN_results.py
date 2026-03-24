import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import glob
from StaticData import StaticData
from ProgramModes import ProgramModes

print("--- GENERATING NN DASHBOARD ---")

# 1. CONFIGURATION
AI_RESULTS_FILE = "ai_full_simulation_results.csv"
ORIGINAL_EDGES_FILE = "pinn_training_data/graph_csvs/edges.csv"
GLOBALS_FILE = "pinn_training_data/graph_csvs/globals.csv"

# Find latest Node Simulation Results (for Pressure)
list_of_sim_files = glob.glob('simulation_output/simulation_results_*.csv')
# Exclude "network_summary" or "dynamic" files if they match the pattern (they seem to start with different prefixes)
# The pattern 'simulation_results_*.csv' might match 'simulation_results_network_summary...', so be careful.
# Refine pattern: 'simulation_results_[0-9]*.csv'
list_of_sim_files = [f for f in list_of_sim_files if "network_summary" not in f and "dynamic" not in f]

if not list_of_sim_files:
    print("Warning: No node simulation results found. Pressure plot will be empty.")
    NODE_RESULTS_FILE = None
else:
    NODE_RESULTS_FILE = max(list_of_sim_files, key=os.path.getctime)
    print(f"Using Node Results file: {NODE_RESULTS_FILE}")

if not os.path.exists(AI_RESULTS_FILE):
    print(f"Error: {AI_RESULTS_FILE} not found. Run validate_gnn.py first.")
    exit()

# 2. LOAD DATA
print("Loading data...")
# AI Temperatures [Timesteps, Num_Pipes]
df_ai = pd.read_csv(AI_RESULTS_FILE)

# Original Physics Edges
df_edges = pd.read_csv(ORIGINAL_EDGES_FILE)

# Original Physics Nodes (for Pressure)
if NODE_RESULTS_FILE:
    df_nodes_fom = pd.read_csv(NODE_RESULTS_FILE)
else:
    df_nodes_fom = pd.DataFrame()

# Global conditions (Time, Ambient)
df_globals = pd.read_csv(GLOBALS_FILE)
df_globals['datetime'] = pd.to_datetime(df_globals['datetime'])

# Static Data for topology
modes = ProgramModes()
modes.SystemMode = 'TimeSeries'
static = StaticData()
static.readData(modes)
static.convertAllData()

# 3. PREPARE PLOTTING DATA
print("Processing data for plotting...")

# Create a time axis
# Ensure we limit to the number of timesteps we actually have in AI results
num_steps = len(df_ai)
time_axis = df_globals['datetime'].iloc[:num_steps]

# --- A. TEMPERATURE DATA ---
pipes_to_plot = [0, 5, 10, static.nbPipes // 2, static.nbPipes - 1]
pipes_to_plot = [p for p in pipes_to_plot if p < static.nbPipes]

gt_temp_data = {}
for p in pipes_to_plot:
    pipe_rows = df_edges[df_edges['pipe_index'] == p]
    # Reindex to match time_axis length if needed
    gt_vals = pipe_rows.groupby('timestep')['temperature'].mean().values
    gt_temp_data[p] = gt_vals[:num_steps]

# --- B. PRESSURE DATA (Nodes) ---
# We want to plot pressure for specific nodes.
# Let's pick Source Node, Return Node, and some consumers.
nodes_to_plot = [0, static.nbNodes-1, static.nbNodes // 2]
gt_pressure_data = {}

if not df_nodes_fom.empty:
    for n in nodes_to_plot:
        # Filter by node number
        node_rows = df_nodes_fom[df_nodes_fom['node_number'] == n]
        # Sort by timestep
        node_rows = node_rows.sort_values('timestep')
        # Extract pressure
        vals = node_rows['pressure'].values
        # Align length
        if len(vals) > num_steps:
            vals = vals[:num_steps]
        elif len(vals) < num_steps:
            # Pad or trim
            vals = np.pad(vals, (0, num_steps - len(vals)), 'edge')
        gt_pressure_data[n] = vals

# --- C. MASSFLOW DATA ---
gt_velocity_data = {}
for p in pipes_to_plot:
    pipe_rows = df_edges[df_edges['pipe_index'] == p]
    vals = pipe_rows.groupby('timestep')['velocity'].mean().values
    gt_velocity_data[p] = vals[:num_steps]

# --- D. HEAT LOSS DATA ---
# ... (Calculations remain similar, ensure length alignment)
t_amb = df_globals['T_ambient'].values[:num_steps]

# Physics Loss
edges_agg = df_edges.groupby(['timestep', 'pipe_index']).agg({'temperature':'mean', 'total_pipe_length':'first'}).reset_index()
edges_agg = edges_agg.merge(df_globals[['timestep', 'T_ambient']], on='timestep')
edges_agg['Q_proxy'] = (edges_agg['temperature'] - edges_agg['T_ambient']) * edges_agg['total_pipe_length']
total_loss_physics = edges_agg.groupby('timestep')['Q_proxy'].sum().values[:num_steps]

# AI Loss
total_loss_ai = []
lengths = static.Pipes_l
for t in range(num_steps):
    t_ai_row = df_ai.iloc[t, :-1].values
    q_sum = np.sum( (t_ai_row - t_amb[t]) * lengths )
    total_loss_ai.append(q_sum)
total_loss_ai = np.array(total_loss_ai)

# 4. GENERATE INDIVIDUAL PLOTS
print("Creating separate figures...")

locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
formatter = mdates.DateFormatter('%m-%d %H:%M')

def save_plot(filename, title, ylabel):
    plt.gca().xaxis.set_major_locator(locator)
    plt.gca().xaxis.set_major_formatter(formatter)
    plt.setp(plt.gca().xaxis.get_majorticklabels(), rotation=30, ha='right')
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Saved: {filename}")
    plt.close()

# --- PLOT 1: TEMPERATURE ---
plt.figure(figsize=(10, 6))
for p in pipes_to_plot:
    plt.plot(time_axis, gt_temp_data[p], label=f'Phys Pipe {p}', alpha=0.6)
    ai_col = f'pipe_{p}'
    plt.plot(time_axis, df_ai[ai_col], label=f'NN Pipe {p}', linestyle='--')
save_plot("NN_Temperature.png", "Temperature: NN vs Physics", "Temperature [°C]")

# --- PLOT 2: PRESSURE (Nodes) ---
plt.figure(figsize=(10, 6))
if gt_pressure_data:
    for n in nodes_to_plot:
        plt.plot(time_axis, gt_pressure_data[n], label=f'Node {n}')
    save_plot("NN_Pressure.png", "Node Pressure (Ground Truth / FOM)", "Pressure [bar]")
else:
    print("Skipping Pressure plot (no data).")

# --- PLOT 3: MASSFLOW / VELOCITY ---
plt.figure(figsize=(10, 6))
for p in pipes_to_plot:
    plt.plot(time_axis, gt_velocity_data[p], label=f'Vel Pipe {p}')
save_plot("NN_Massflow.png", "Flow Velocity (Hydraulic Input)", "Velocity [m/s]")

# --- PLOT 4: HEAT LOSS ---
plt.figure(figsize=(10, 6))
plt.plot(time_axis, total_loss_physics, label='Physics Loss (Proxy)', color='black', linewidth=2, alpha=0.7)
plt.plot(time_axis, total_loss_ai, label='NN Prediction (Proxy)', color='red', linestyle='--', linewidth=2)
save_plot("NN_HeatLoss.png", "Total Network Heat Loss (Energy Consistency)", "Heat Loss Proxy [K * m]")

print("\nAll separate plots generated successfully.")

