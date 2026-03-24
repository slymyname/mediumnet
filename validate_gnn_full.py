import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import datetime
from gnn_model import DHN_GNN
from StaticData import StaticData
from ProgramModes import ProgramModes
from hydraulicMesh import hydraulicMesh
from TimeSeries import TimeSeries
from GNNIntegration import GNNPredictor

# --- CONFIGURATION ---
MODEL_PATH = 'gnn_dhn_model.pth'
OUTPUT_DIR = 'validation_output'
FOM_RESULTS_DIR = 'simulation_output' # Where Main.py saved its CSVs

# Custom Tsupply Profile (MUST MATCH Main.py EXACTLY)
custom_tsupply_values = [
    # --- DAY 1: Full Sweep ---
    80.0, 82.5, 85.0, 87.5, 90.0, 92.5, 95.0, 97.5,  # 00:00 - 04:00 (+2.5 K/step)
    100.0, 102.5, 105.0, 107.5, 110.0, 112.5, 115.0, 117.5, # 04:00 - 08:00
    120.0, 122.5, 125.0, 127.5, 130.0, 132.5, 135.0, 137.5, # 08:00 - 12:00
    140.0, 142.5, 145.0, 147.5, 150.0, 150.0, 150.0, 150.0, # 12:00 - 16:00 (Reach Max)
    147.5, 145.0, 142.5, 140.0, 137.5, 135.0, 132.5, 130.0, # 16:00 - 20:00 (-2.5 K/step)
    127.5, 125.0, 122.5, 120.0, 117.5, 115.0, 112.5, 110.0, # 20:00 - 24:00

    # --- DAY 2: Dynamic Operation ---
    107.5, 105.0, 102.5, 100.0, 97.5, 95.0, 92.5, 90.0,     # 00:00 - 04:00
    87.5, 85.0, 82.5, 80.0, 80.0, 80.0, 80.0, 80.0,         # 04:00 - 08:00 (Hold Min)
    82.5, 85.0, 87.5, 90.0, 95.0, 100.0, 105.0, 110.0,      # 08:00 - 12:00 (Morning Ramp)
    115.0, 120.0, 125.0, 130.0, 130.0, 125.0, 120.0, 115.0, # 12:00 - 16:00 (Plateau & Drop)
    110.0, 105.0, 100.0, 95.0, 90.0, 85.0, 82.5, 80.0,      # 16:00 - 20:00 (Return to Min)
    80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0,         # 20:00 - 24:00 (End Steady)
    # --- BUFFER ---
    80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0
]

def load_fom_results():
    """
    Loads the Ground Truth directly from the processed PINN training data.
    This ensures we compare against exactly what the GNN was trained on.
    """
    data_dir = 'pinn_training_data/graph_csvs'
    print(f"Loading Ground Truth from: {data_dir}/edges.csv")
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Training data not found in {data_dir}")
        
    edges_df = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
    
    # edges.csv has [timestep, pipe_index, ..., T_0, T_1]
    # We need to reconstruct Node Temperatures.
    # For a simple comparison, we can just grab the Source Node temperature of every pipe.
    # But we want the full node list.
    
    # Better approach: 
    # The GNN outputs Node Temps (Sim.T).
    # edges.csv contains T_0 (Source Node T) and T_1 (Target Node T) for every pipe.
    # We can reconstruct the full node matrix from this.
    
    # 1. Get unique nodes
    unique_nodes = sorted(list(set(edges_df['source_node'].unique()) | set(edges_df['target_node'].unique())))
    num_nodes = len(unique_nodes)
    num_timesteps = edges_df['timestep'].max() + 1
    
    print(f"Reconstructing Ground Truth for {num_nodes} nodes over {num_timesteps} steps...")
    
    # Optimization: Pivot is slow on huge data. 
    # Let's just pick one pipe connected to each node to get its temperature.
    # Or just pivot T_0 for source nodes.
    
    # Create a DataFrame with [timestep, node_id, temperature]
    # We combine Source Nodes (T_0) and Target Nodes (T_1) to get ALL nodes
    
    # 1. Source Nodes
    df_source = edges_df[['timestep', 'source_node', 'T_0']].rename(columns={'source_node': 'node_number', 'T_0': 'temperature'})
    
    # 2. Target Nodes
    df_target = edges_df[['timestep', 'target_node', 'T_1']].rename(columns={'target_node': 'node_number', 'T_1': 'temperature'})
    
    # 3. Concatenate and Drop Duplicates
    # (If a node is both source and target, the temp should be identical, so keep first)
    fom_df = pd.concat([df_source, df_target]).drop_duplicates(subset=['timestep', 'node_number']).sort_values(['timestep', 'node_number'])
    
    return fom_df

def run_gnn_simulation():
    """Runs the simulation using GNN mode."""
    print("--- Starting GNN Simulation ---")
    
    # Setup Simulation Environment
    Modes = ProgramModes()
    Modes.SystemMode = 'TimeSeries'
    Modes.TempratureCalculationMode = 'dynamic'
    Modes.TemperatureDynamicMode = 'GNN' # <--- KEY CHANGE
    Modes.TsupplyMode = 'Custom' # Use our profile
    Modes.PowerInput = 'None'    # Missing attribute
    Modes.MeasurementMode = 'ideal'
    Modes.HeatLossMode = 'Norm'
    Modes.HeatLossNextPipe = 'No'
    Modes.randomConsumerMode = 'default'
    Modes.TInput = 'None'
    Modes.Optimize = 'No'
    Modes.SimulationEngine = 'FOM'
    Modes.ExportPINNData = 'No'
    Modes.SnapshotGeneration = 'No'
    Modes.EnableSnapshotSaving = False
    
    # CRITICAL: Run Simulation at 300s to match Training DT
    Modes.dynamicTimestep = 300 
    
    Modes.startTime = datetime.datetime(2022, 8, 1, 0, 0, 0, 0)
    Modes.endTime = datetime.datetime(2022, 8, 3, 0, 0, 0)
    
    Static = StaticData()
    Static.readData(Modes)
    Static.convertAllData()
    
    Mesh = hydraulicMesh()
    Mesh.MeshPrep(Static)
    
    Sim = TimeSeries(Static, Mesh, Modes)
    
    # Run Loop
    gnn_results = []
    dynamic_step = 0
    
    Sim.datestart(Modes)
    
    # Initial Stationary Step
    Tsupply = np.array([custom_tsupply_values[0]])
    from LoadMeasValues import LoadMeasValues
    Meas = LoadMeasValues()
    Sim.timestepStationary(Static, Mesh, Modes, Meas, Tsupply, False)
    
    # Main Loop
    while Sim.datetimeStationary[-1] < Modes.endTime:
        while Sim.datetimeDynamic[-1] < Sim.datetimeStationary[-1] + Sim.time_change_stationary:
            
            # Determine Tsupply from profile
            time_diff = Sim.datetimeDynamic[-1] - Modes.startTime
            hours_elapsed = time_diff.total_seconds() / 3600.0
            profile_idx = int(hours_elapsed * 2)
            
            if profile_idx < len(custom_tsupply_values):
                Tsupply = np.array([custom_tsupply_values[profile_idx]])
            else:
                Tsupply = np.array([custom_tsupply_values[-1]])
            
            # Run GNN Step
            Sim.timestepDynamic(Static, Modes, Tsupply)
            
            # Record Result (Timestep, Node Temps)
            gnn_results.append(Sim.T.copy())
            dynamic_step += 1
            
        if len(Sim.datetimeStationary) > 0:
             Sim.timestepDynamicHydraulic(Static, Mesh, Modes, Meas)
             
    return np.array(gnn_results)

def plot_comparison(gnn_data, fom_df, num_nodes):
    """Plots GNN vs FOM traces."""
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    print("--- Plotting Results ---")
    
    # Extract FOM data into matrix [Time, Nodes]
    try:
        fom_matrix = fom_df.pivot(index='timestep', columns='node_number', values='temperature').values
        
        # The Training Data is ALREADY at 300s resolution (subsampled in Main.py).
        # So we do NOT need to downsample it again.
        print(f"Loaded Ground Truth matrix: {fom_matrix.shape}")
        
    except Exception as e:
        print(f"Error pivoting FOM data: {e}. Checking structure...")
        print(fom_df.head())
        return

    # Align lengths (GNN might have +/- 1 step)
    min_len = min(len(gnn_data), len(fom_matrix))
    gnn_data = gnn_data[:min_len]
    fom_matrix = fom_matrix[:min_len]
    
    # Calculate Errors
    abs_error = np.abs(gnn_data - fom_matrix)
    mae = np.mean(abs_error)
    max_error = np.max(abs_error)
    
    print(f"\n[METRICS]")
    print(f"Mean Absolute Error (All Nodes): {mae:.4f}°C")
    print(f"Max Error (Worst Node):        {max_error:.4f}°C")
    
    # 1. Plot Representative Nodes (e.g., Start, Middle, End)
    # Start (0), Middle (~300), End (~600)
    plt.figure(figsize=(15, 10))
    
    nodes_to_plot = [0, 100, 300, 500, 600] # Adjust indices if out of bounds
    nodes_to_plot = [n for n in nodes_to_plot if n < num_nodes]
    
    for n in nodes_to_plot:
        plt.plot(fom_matrix[:, n], label=f'FOM - Node {n}', linestyle='-', linewidth=2, alpha=0.7)
        plt.plot(gnn_data[:, n], label=f'GNN - Node {n}', linestyle='--', linewidth=2, alpha=0.9)
        
    plt.title(f"GNN vs FOM Comparison (Sample Nodes)\nMAE: {mae:.4f}°C | Max Err: {max_error:.4f}°C")
    plt.xlabel("Timesteps (20s)")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'gnn_vs_fom_comparison.png'))
    print(f"Saved comparison plot to {OUTPUT_DIR}/gnn_vs_fom_comparison.png")
    
    # 2. Histogram of Errors
    plt.figure(figsize=(10, 6))
    plt.hist(abs_error.flatten(), bins=50, log=True, color='purple')
    plt.title("Distribution of Temperature Errors (Log Scale)")
    plt.xlabel("Absolute Error (°C)")
    plt.ylabel("Count")
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'error_distribution.png'))
    print(f"Saved error histogram to {OUTPUT_DIR}/error_distribution.png")

if __name__ == "__main__":
    # 1. Load FOM
    fom_df = load_fom_results()
    
    # 2. Run GNN
    gnn_results = run_gnn_simulation()
    
    # 3. Compare
    num_nodes = gnn_results.shape[1]
    plot_comparison(gnn_results, fom_df, num_nodes)
