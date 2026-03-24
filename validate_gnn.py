import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from gnn_model import DHN_GNN
from gnn_config import GNN_DT_SEC, GNN_STEP_INTERVAL

print("--- GNN VALIDATION & BENCHMARK ---")

# 1. SETUP
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters (must match train_gnn.py)
HIDDEN_SIZE = 64
NUM_LAYERS = 3
data_dir = 'pinn_training_data/graph_csvs'

# 2. LOAD DATA
print("Loading data...")
nodes_df = pd.read_csv(os.path.join(data_dir, 'nodes_static.csv'))
edges_df = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
globals_df = pd.read_csv(os.path.join(data_dir, 'globals.csv'))

# 3. RECONSTRUCT GRAPH TENSORS
unique_pipes = edges_df[['pipe_index', 'source_node', 'target_node']].drop_duplicates().sort_values('pipe_index')
source = torch.tensor(unique_pipes['source_node'].values, dtype=torch.long)
target = torch.tensor(unique_pipes['target_node'].values, dtype=torch.long)
edge_index = torch.stack([source, target], dim=0).to(device)

# Global Features
t_min, t_max = globals_df['timestep'].min(), globals_df['timestep'].max()
globals_df['time_norm'] = (globals_df['timestep'] - t_min) / (t_max - t_min + 1e-5)
global_features = ['time_norm', 'T_ambient', 'T_supply_inlet']
u_tensor = torch.tensor(globals_df.sort_values('timestep')[global_features].values, dtype=torch.float).to(device)

# Node Features
x_tensor = torch.tensor(nodes_df[['node_type']].values, dtype=torch.float).to(device)

# 4. LOAD MODEL (matches train_gnn: edge_dim=6, output_dim=2)
print("Loading trained model...")
node_dim = 1
edge_dim = 6
global_dim = 3
output_dim = 2

num_timesteps = len(globals_df)
num_edges = len(unique_pipes)

model = DHN_GNN(node_dim, edge_dim, global_dim,
                hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_dim=output_dim).to(device)
try:
    model.load_state_dict(torch.load('gnn_dhn_model.pth', map_location=device))
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'gnn_dhn_model.pth' not found. Train the model first!")
    exit()
model.eval()

# 5. EDGE TENSOR (6 cols: Vel, L, D, Ins, T_0, T_1)
base_cols = ['velocity', 'total_pipe_length', 'diameter_inner', 'd_ins_out']
profile_cols = [f'T_{i}' for i in range(2)]
all_feat_cols = base_cols + profile_cols

edges_sorted = edges_df.sort_values(['timestep', 'pipe_index'])
edge_attr_all = edges_sorted[all_feat_cols].values
edge_attr_tensor = torch.tensor(edge_attr_all, dtype=torch.float)
edge_attr_tensor = edge_attr_tensor.view(num_timesteps, num_edges, 6).to(device)

# 6. ROLLOUT (GNN at dt300s every 15 steps; physics-only at dt20s for fill steps)
print(f"\nRollout: GNN dt={GNN_DT_SEC}s every {GNN_STEP_INTERVAL} steps, physics dt=20s fill...")

ai_temperatures = np.zeros((num_timesteps, num_edges))
ai_temperatures[0] = edge_attr_tensor[0, :, -2:].mean(dim=1).cpu().numpy()

physics_temperatures = edge_attr_tensor[:, :, -2:].mean(dim=2).cpu().numpy()

current_edge_state = edge_attr_tensor[0].clone()
zero_correction = torch.zeros(num_edges, 2, device=device)

with torch.no_grad():
    for t in range(0, num_timesteps - 1):
        if t % 500 == 0:
            print(f"  Step {t}/{num_timesteps}...")

        u_t = u_tensor[t].unsqueeze(0)
        input_state = current_edge_state.clone()
        input_state[:, :4] = edge_attr_tensor[t, :, :4]

        if t % GNN_STEP_INTERVAL == 0:
            pred_residual, _ = model(x_tensor, edge_index, input_state, u_t, dt=float(GNN_DT_SEC))
        else:
            # Physics-only (advection) for 20s fill steps
            pred_residual, _ = model(x_tensor, edge_index, input_state, u_t, dt=20.0, cached_correction=zero_correction)

        current_edge_state[:, 4:] = current_edge_state[:, 4:] + pred_residual
        ai_temperatures[t + 1] = current_edge_state[:, 4:].mean(dim=1).cpu().numpy()

# 7. METRICS
print("\nCalculating metrics...")
ai_mean_temp = np.mean(ai_temperatures, axis=1)
phys_mean_temp = np.mean(physics_temperatures, axis=1)
rmse_per_pipe = np.sqrt(np.mean((ai_temperatures - physics_temperatures)**2, axis=0))
print(f"RMSE (mean over pipes): {rmse_per_pipe.mean():.4f} °C")

# 8. PLOTS
print("Generating plots...")

plt.figure(figsize=(12, 6))
plt.plot(phys_mean_temp, label='Physics (Ground Truth)', color='black', linewidth=2)
plt.plot(ai_mean_temp, label='GNN', color='red', linestyle='--', linewidth=2)
plt.title("Average Network Temperature Over Time")
plt.xlabel("Timesteps")
plt.ylabel("Avg Temp [°C]")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("ai_benchmark_global.png")
print("Saved: ai_benchmark_global.png")

fig, axes = plt.subplots(5, 1, figsize=(10, 15), sharex=True)
for i in range(5):
    ax = axes[i]
    ax.plot(physics_temperatures[:, i], label='Physics', color='black')
    ax.plot(ai_temperatures[:, i], label='GNN', color='red', linestyle='--')
    ax.set_ylabel(f'Pipe {i} [°C]')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Timesteps")
plt.suptitle("Pipe Temperature Trajectories")
plt.tight_layout()
plt.savefig("ai_benchmark_pipes.png")
print("Saved: ai_benchmark_pipes.png")

plt.figure(figsize=(10, 6))
plt.bar(range(num_edges), rmse_per_pipe, color='orange')
plt.title("Prediction Error (RMSE) per Pipe")
plt.xlabel("Pipe Index")
plt.ylabel("RMSE [°C]")
plt.grid(True, alpha=0.3, axis='y')
plt.savefig("ai_benchmark_error.png")
print("Saved: ai_benchmark_error.png")

# 9. SAVE RAW
df_ai_results = pd.DataFrame(ai_temperatures, columns=[f'pipe_{i}' for i in range(num_edges)])
df_ai_results['timestep'] = range(num_timesteps)
df_ai_results.to_csv("ai_full_simulation_results.csv", index=False)
print("Saved: ai_full_simulation_results.csv")

print("\n--- BENCHMARK COMPLETE ---")
