import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from gnn_model import DHN_GNN
from gnn_config import DATA_DT_SEC, GNN_DT_SEC, GNN_STEP_INTERVAL
import os

print("--- GNN TRAINING SESSION ---")

# 1. SETUP & CONFIGURATION
# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters
HIDDEN_SIZE = 64
NUM_LAYERS = 3
LEARNING_RATE = 0.001
EPOCHS = 5
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
# Lower so GNN can learn heat loss (physics backbone has advection only)
PHYSICS_DEVIATION_WEIGHT = 0.02

# 2. LOAD DATA
print("Loading CSV datasets...")
data_dir = 'pinn_training_data/graph_csvs'

nodes_df = pd.read_csv(os.path.join(data_dir, 'nodes_static.csv'))
edges_df = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
globals_df = pd.read_csv(os.path.join(data_dir, 'globals.csv'))

# 3. PREPARE STATIC GRAPH STRUCTURE
# The topology (which node connects to which) is constant for all timesteps.
# We build the 'edge_index' once.
# Note: In edges.csv, 'source_node' and 'target_node' are consistent per pipe_index.
# We just need one snapshot of connectivity.
unique_pipes = edges_df[['pipe_index', 'source_node', 'target_node']].drop_duplicates()
unique_pipes = unique_pipes.sort_values('pipe_index') # Ensure sorted by pipe index 0,1,2...

source = torch.tensor(unique_pipes['source_node'].values, dtype=torch.long)
target = torch.tensor(unique_pipes['target_node'].values, dtype=torch.long)
edge_index = torch.stack([source, target], dim=0).to(device)

print(f"Graph Structure: {len(nodes_df)} Nodes, {len(unique_pipes)} Edges")

# 4. PREPARE DYNAMIC FEATURES (Tensors)
# We need to reshape the flat CSVs into [Timesteps, Num_Elements, Num_Features]

# Get unique timesteps and sort them
timesteps = globals_df['timestep'].unique()
timesteps.sort()
num_timesteps = len(timesteps)

print("Reshaping data into tensors...")

# --- Global Features [Timesteps, 3] ---
# Features: [Time, T_ambient, T_supply]
# Normalize Time (0 to 1) just for stability
t_min, t_max = globals_df['timestep'].min(), globals_df['timestep'].max()
globals_df['time_norm'] = (globals_df['timestep'] - t_min) / (t_max - t_min + 1e-5)

global_features = ['time_norm', 'T_ambient', 'T_supply_inlet']
# Use pivot or just ensure order matches sorted timesteps
u_tensor = torch.tensor(globals_df.sort_values('timestep')[global_features].values, dtype=torch.float).to(device)

# --- Node Features [Num_Nodes, 1] ---
# Static features only: [node_type]
# x is constant across time in this setup (unless we added pressure history)
x_tensor = torch.tensor(nodes_df[['node_type']].values, dtype=torch.float).to(device)

# --- Edge Features [Timesteps, Num_Edges, 6] ---
# Features: [Velocity, Length, Diameter, Insulation] + [T_0, T_1]
print("Loading edge profiles...")

# Define columns
base_cols = ['velocity', 'total_pipe_length', 'diameter_inner', 'd_ins_out']
profile_cols = [f'T_{i}' for i in range(2)]
all_feat_cols = base_cols + profile_cols

# Sort edges_df by timestep then pipe_index to ensure correct ordering
# Since create_graph_dataset.py already did the heavy lifting, we just sort to be safe.
edges_sorted = edges_df.sort_values(['timestep', 'pipe_index'])

num_edges = len(unique_pipes)
num_features = len(all_feat_cols) # 4 + 2 = 6

# Reshape
# Expected total rows = num_timesteps * num_edges
try:
    edge_attr_all = edges_sorted[all_feat_cols].values
    edge_attr_tensor = torch.tensor(edge_attr_all, dtype=torch.float)
    edge_attr_tensor = edge_attr_tensor.view(num_timesteps, num_edges, num_features).to(device)
except RuntimeError as e:
    print(f"Error reshaping edge data: {e}")
    print(f"Expected {num_timesteps * num_edges} rows, got {len(edges_sorted)}")
    exit()

# 5. INITIALIZE MODEL
# Input Dimensions:
node_dim = x_tensor.shape[1]      # 1 (Node Type)
edge_dim = edge_attr_tensor.shape[2] # 6 (Vel, L, D, Ins, T0, T1)
global_dim = u_tensor.shape[1]    # 3 (Time, Amb, Supply)
output_dim = 2                   # Predict 2 spatial points (Start, End)

model = DHN_GNN(node_dim, edge_dim, global_dim, 
                hidden_size=HIDDEN_SIZE, 
                num_layers=NUM_LAYERS,
                output_dim=output_dim).to(device)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
criterion = nn.MSELoss()

print(f"Model initialized. Inputs: {edge_dim}, Outputs: {output_dim}")
print(f"Trainable params: {sum(p.numel() for p in model.parameters())}")
print(f"Regularization: weight_decay={WEIGHT_DECAY}, physics_deviation_weight={PHYSICS_DEVIATION_WEIGHT}")

# 6. TRAINING LOOP
# Task: Predict Temperature at t+GNN_STEP_INTERVAL (dt300s) given state at t
print(f"\nStarting Training (dt={GNN_DT_SEC}s, data at dt={DATA_DT_SEC}s)...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    num_train_pairs = num_timesteps - GNN_STEP_INTERVAL
    
    for t in range(0, num_train_pairs):
        
        # --- PREPARE INPUTS (at time t) ---
        # Current Edge State
        edge_attr_t = edge_attr_tensor[t] 
        # Current Global State
        u_t = u_tensor[t].unsqueeze(0) # [1, 3]
        
        # --- PREPARE TARGET (at time t+TRAIN_STEP = t+300s) ---
        # With Physics Backbone: Target is still Total Residual
        # Model outputs: (Physics_Advected - Current) + GNN_Correction
        # Loss Target: (Next - Current) over 300s
        # So we compare Model_Output vs (Next - Current) directly.
        
        # Extract just the temperature profile columns (last 2 columns)
        current_profile = edge_attr_tensor[t, :, -2:] # [Num_Edges, 2]
        next_profile = edge_attr_tensor[t + GNN_STEP_INTERVAL, :, -2:]  # [Num_Edges, 2] at t+300s
        
        target_residual = next_profile - current_profile
        
        # --- FORWARD PASS ---
        optimizer.zero_grad()
        
        # Predict Residual Vector over dt300s
        # Model returns (total_residual, correction_residual)
        predicted_residual, correction_residual = model(x_tensor, edge_index, edge_attr_t, u_t, dt=float(GNN_DT_SEC))
        
        # --- LOSS ---
        # Data loss: match target residual
        loss_data = criterion(predicted_residual, target_residual)
        # Physics deviation: penalize large GNN corrections (encourage staying close to physics backbone)
        loss_physics = (correction_residual ** 2).mean()
        loss = loss_data + PHYSICS_DEVIATION_WEIGHT * loss_physics
        
        # --- BACKPROP ---
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        if t % 500 == 0:
            print(f"  [Epoch {epoch+1}] Step {t}: Loss = {loss.item():.6f}")

    avg_loss = total_loss / num_train_pairs
    scheduler.step(avg_loss)
    print(f"Epoch {epoch+1}/{EPOCHS} Completed. Avg Loss: {avg_loss:.6f} LR: {optimizer.param_groups[0]['lr']:.2e}")

# 7. SAVE MODEL
torch.save(model.state_dict(), 'gnn_dhn_model.pth')
print("\nTraining Complete. Model saved as 'gnn_dhn_model.pth'")

