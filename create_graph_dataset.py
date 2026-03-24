import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from StaticData import StaticData
from ProgramModes import ProgramModes
import os
import glob

print("--- GRAPH DATASET GENERATOR ---")

# 1. LOAD TOPOLOGY (StaticData)
print("Loading network topology...")
modes = ProgramModes()
modes.SystemMode = 'TimeSeries'
static = StaticData()
static.readData(modes)
static.convertAllData()

# 2. BUILD THE GRAPH STRUCTURE
# Nodes: static.Nodes
# Edges: static.Pipes
print(f"Topology: {static.nbNodes} Nodes, {static.nbPipes} Pipes")

# Create Edge Index (Source -> Target)
# PyG expects shape [2, num_edges]
source_nodes = static.Pipes[:, 0].astype(int)
target_nodes = static.Pipes[:, 1].astype(int)
edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)

# 3. LOAD DYNAMIC DATA
list_of_files = glob.glob('pinn_training_data/final_pinn_training_set.csv')
if not list_of_files:
    print("Error: No 'final_pinn_training_set.csv' found.")
    exit()

# We prefer the 'enriched' one we just made
csv_path = list_of_files[0] 
print(f"Loading dynamic data from: {csv_path}")
df = pd.read_csv(csv_path)

# 4. CONVERT TO PYG DATA LIST
# We need to slice the dataframe by timestep.
# Each timestep = One Graph Snapshot.

timesteps = df['timestep'].unique()
timesteps.sort()
print(f"Found {len(timesteps)} timesteps. Converting to Graph Snapshots...")

graph_snapshots = []

# Group by timestep for speed
grouped = df.groupby('timestep')

for t in timesteps:
    group = grouped.get_group(t)
    
    # --- NODE FEATURES (x) ---
    # We need a matrix of shape [Num_Nodes, Num_Node_Features]
    # NOTE: Your CSV focuses on PIPES (Edges). 
    # For a GNN, we ideally need NODE data too (e.g., Temperature at Node).
    # Since 'final_pinn_training_set.csv' is Edge-Centric, we will use a trick:
    # We will use the 'T_supply_inlet' and 'T_ambient' as global context,
    # and initialize nodes with 0 or a placeholder if we don't have their exact T.
    # ideally, we would join with a Node-CSV. 
    # For now, let's create simple Node features: [Node_Type (Consumer/Supply/Junction)]
    
    node_features = np.zeros((static.nbNodes, 1)) # Placeholder
    # Mark Supply Nodes (Type 1)
    node_features[static.supplyNodes, 0] = 1 
    # Mark Return Nodes (Type -1)
    node_features[static.returnNodes, 0] = -1
    x = torch.tensor(node_features, dtype=torch.float)

    # --- EDGE FEATURES (edge_attr) ---
    # Shape: [Num_Edges, Num_Edge_Features]
    
    # NEW STRATEGY: Interpolate Temperature Profile to Fixed Size (N=2)
    NUM_POINTS = 2
    
    # We need to process each pipe individually to interpolate
    # This is slower but necessary for spatial resolution
    
    pipe_indices = sorted(group['pipe_index'].unique())
    edge_data_list = []
    
    for p_idx in pipe_indices:
        pipe_rows = group[group['pipe_index'] == p_idx].sort_values('x_normalized')
        
        # Base features
        vel = pipe_rows['velocity'].mean()
        length = pipe_rows['total_pipe_length'].iloc[0]
        diam = pipe_rows['diameter_inner'].iloc[0]
        ins = pipe_rows['d_ins_out'].iloc[0]
        
        # Interpolate Temperature
        # x_norm from 0 to 1
        x_vals = pipe_rows['x_normalized'].values
        t_vals = pipe_rows['temperature'].values
        
        # Handle single-point case (uniform temp)
        if len(x_vals) < 2:
             t_profile = np.full(NUM_POINTS, t_vals[0])
        else:
            # Linear interpolation onto fixed grid
            fixed_grid = np.linspace(0, 1, NUM_POINTS)
            t_profile = np.interp(fixed_grid, x_vals, t_vals)
            
        # Feature Vector: [Velocity, Length, Diameter, Insulation, T_0, T_1]
        # We put physical props first, then the profile
        feats = [vel, length, diam, ins] + t_profile.tolist()
        edge_data_list.append(feats)

    # Convert to Tensor
    # Check if we have all pipes (fill missing with 0 if needed, though robust sim shouldn't miss pipes)
    if len(edge_data_list) != static.nbPipes:
         # Simplified: Assuming all pipes exist in dynamic data for now
         # In robust code, we'd map p_idx to slot
         pass

    edge_attr = torch.tensor(edge_data_list, dtype=torch.float)
    
    # --- GLOBAL FEATURES (u) ---
    # [Time, T_ambient, T_supply]
    # We take the first row's value since these are global
    t_amb = group['T_ambient'].iloc[0]
    t_supp = group['T_supply_inlet'].iloc[0]
    u = torch.tensor([[t, t_amb, t_supp]], dtype=torch.float)
    
    # Create Data Object
    # data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, u=u)
    # graph_snapshots.append(data)

    if t % 50 == 0:
        print(f"Processed timestep {t}/{len(timesteps)}")

# 5. SAVE AS 3 CSVs (Nodes, Edges, Globals)
print("Saving graph data to CSVs...")
output_dir = 'pinn_training_data/graph_csvs'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- EDGES CSV ---
# We save the features used above: [timestep, pipe_index, velocity, length, diameter, insulation, T_0...T_9]

# We map pipe_index to source/target nodes first so we can use it in the loop
pipe_to_source = dict(zip(np.arange(static.nbPipes), source_nodes))
pipe_to_target = dict(zip(np.arange(static.nbPipes), target_nodes))

edge_data_csv = []
# We need to re-loop because we processed inside the timestep loop for tensors.
# But for CSV export, it's easier to process the GroupBy results again or store them as we go.
# To save memory/time, let's reconstruct from the loop logic. 
# Actually, let's just redo the loop for CSV writing to be safe and clear.

print("Generating Edge CSV with profiles...")
edge_rows = []

# Pre-compute static props for fallback
static_pipe_props = {}
for p_idx in range(static.nbPipes):
    dn = static.Pipes_DN[p_idx]
    try:
        if dn is not None:
             d_ins = static.pipe_dimensions[dn]['d_ins_out']
        else:
             d_ins = 0.0
    except:
        d_ins = 0.0
        
    static_pipe_props[p_idx] = {
        'length': static.Pipes_l[p_idx],
        'diam': static.Pipes_d[p_idx],
        'ins': d_ins,
        'source': source_nodes[p_idx],
        'target': target_nodes[p_idx]
    }

for t, group in df.groupby('timestep'):
    # Create a dict of pipe_rows for O(1) access
    pipe_groups = {p: g for p, g in group.groupby('pipe_index')}
    
    for p_idx in range(static.nbPipes):
        if p_idx in pipe_groups:
            pipe_rows = pipe_groups[p_idx].sort_values('x_normalized')
            
            # Base
            vel = pipe_rows['velocity'].mean()
            length = pipe_rows['total_pipe_length'].iloc[0]
            diam = pipe_rows['diameter_inner'].iloc[0]
            ins = pipe_rows['d_ins_out'].iloc[0]
            
            # Profile
            x_vals = pipe_rows['x_normalized'].values
            t_vals = pipe_rows['temperature'].values
            
            if len(x_vals) < 2:
                 t_profile = np.full(2, t_vals[0])
            else:
                t_profile = np.interp(np.linspace(0, 1, 2), x_vals, t_vals)
                
            row = {
                'timestep': t,
                'pipe_index': p_idx,
                'source_node': pipe_to_source.get(p_idx, -1),
                'target_node': pipe_to_target.get(p_idx, -1),
                'velocity': vel,
                'total_pipe_length': length,
                'diameter_inner': diam,
                'd_ins_out': ins
            }
            # Add T_0 to T_1
            for i in range(2):
                row[f'T_{i}'] = t_profile[i]
                
        else:
            print(f"WARNING: Pipe {p_idx} missing at timestep {t}. Filling with defaults.")
            props = static_pipe_props[p_idx]
            t_amb = group['T_ambient'].iloc[0]
            row = {
                'timestep': t,
                'pipe_index': p_idx,
                'source_node': props['source'],
                'target_node': props['target'],
                'velocity': 0.0, # Assume zero flow if missing
                'total_pipe_length': props['length'],
                'diameter_inner': props['diam'],
                'd_ins_out': props['ins']
            }
            # Add T_0 to T_1 (Assume equilibrium with ambient)
            for i in range(2):
                row[f'T_{i}'] = t_amb 
                
        edge_rows.append(row)

df_edges = pd.DataFrame(edge_rows)
df_edges.to_csv(os.path.join(output_dir, 'edges.csv'), index=False)
print(f"Edges saved to: {os.path.join(output_dir, 'edges.csv')}")

# --- NODES CSV ---
# Nodes are static in topology but have dynamic states (if we had them). 
# Currently we only have static node types.
# We'll create a simple static node table.
node_data = []
for i in range(static.nbNodes):
    n_type = 0
    if i in static.supplyNodes: n_type = 1
    elif i in static.returnNodes: n_type = -1
    node_data.append({'node_id': i, 'node_type': n_type})
    
pd.DataFrame(node_data).to_csv(os.path.join(output_dir, 'nodes_static.csv'), index=False)
print(f"Static Nodes saved to: {os.path.join(output_dir, 'nodes_static.csv')}")

# --- GLOBALS CSV ---
# [timestep, T_ambient, T_supply]
# We can extract this from the original df by dropping duplicates on timestep
global_cols = ['timestep', 'datetime', 'T_ambient', 'T_supply_inlet']
df_globals = df[global_cols].drop_duplicates(subset=['timestep'])
df_globals.to_csv(os.path.join(output_dir, 'globals.csv'), index=False)
print(f"Globals saved to: {os.path.join(output_dir, 'globals.csv')}")

print("\nGraph CSV export complete.")

