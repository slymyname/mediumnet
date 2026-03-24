import torch
import numpy as np
import pandas as pd
import os
from gnn_model import DHN_GNN
from gnn_config import GNN_DT_SEC

class GNNPredictor:
    def __init__(self, model_path, static_data, device=None):
        # OPTIMIZATION: Default to CPU for small networks (like 17 pipes) to avoid CUDA overhead
        self.device = device if device else torch.device('cpu') 
        # self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.static_data = static_data
        
        # Load Model Parameters (Must match training!)
        # UPDATE: Matching the saved checkpoint dimensions (Small Model)
        self.HIDDEN_SIZE = 64
        self.NUM_LAYERS = 3
        
        # Initialize Model
        # We need to know dimensions. 
        # Node Dim: 1 (Type)
        # Edge Dim: 6 (Vel, L, D, Ins, T_0, T_1)
        # Global Dim: 3 (Time, Amb, Supply)
        # Output Dim: 2 (Start, End Profile Residuals)
        self.model = DHN_GNN(node_in_dim=1, edge_in_dim=6, global_in_dim=3, 
                             hidden_size=self.HIDDEN_SIZE, num_layers=self.NUM_LAYERS,
                             output_dim=2)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"[[ GNN ]] Model loaded from {model_path} (Spatial Profile Mode)")
            
            # OPTIMIZATION: JIT Script the model
            # This fuses layers and removes Python interpreter overhead during forward pass
            # Now enabled as we fixed the cached_correction typing issue
            try:
                self.model = torch.jit.script(self.model)
                print("[[ GNN ]] Model successfully JIT-compiled for faster inference.")
            except Exception as e:
                print(f"[[ GNN ]] WARNING: JIT compilation failed. Running in eager mode. Error: {e}")
                
        else:
            raise FileNotFoundError(f"GNN Model not found at {model_path}")
            
        # Pre-compute Static Tensors
        self._prepare_static_tensors()
        
    def _prepare_static_tensors(self):
        # 1. Graph Structure (Edge Index)
        # We need to match the edge ordering used in training (pipe_index sorted)
        # StaticData.Pipes has [Source, Target]
        source_nodes = self.static_data.Pipes[:, 0].astype(int)
        target_nodes = self.static_data.Pipes[:, 1].astype(int)
        
        # In training, we sorted by pipe_index. StaticData.Pipes is indexed by pipe_index by default.
        self.edge_index = torch.tensor(np.array([source_nodes, target_nodes]), dtype=torch.long).to(self.device)
        
        # 2. Node Features (Static Type)
        node_features = np.zeros((self.static_data.nbNodes, 1))
        node_features[self.static_data.supplyNodes, 0] = 1 
        node_features[self.static_data.returnNodes, 0] = -1
        self.x_tensor = torch.tensor(node_features, dtype=torch.float).to(self.device)
        
        # 3. Static Edge Features (L, D, Ins)
        # We prepare a base tensor [Num_Pipes, 3]
        # Cols: Length, Diameter, Insulation
        self.pipe_lengths = self.static_data.Pipes_l
        self.pipe_diams = self.static_data.Pipes_d
        
        # Insulation: We need to look it up like in process_data.py
        # This is a bit slow to do every step, so we cache it.
        insulation_dims = []
        for i in range(self.static_data.nbPipes):
            dn = self.static_data.Pipes_DN[i]
            # Handle potential None or missing keys
            try:
                d_ins = self.static_data.pipe_dimensions[dn]['d_ins_out']
            except:
                d_ins = 0.0 # Default fallback
            insulation_dims.append(d_ins)
            
        self.static_edge_props = np.column_stack([
            self.pipe_lengths,
            self.pipe_diams,
            np.array(insulation_dims)
        ])
        
        # Optimize: Store static props as a permanent tensor on device
        self.static_props_tensor = torch.tensor(self.static_edge_props, dtype=torch.float).to(self.device)
        
        # OPTIMIZATION: Pre-allocate edge_attr buffer to avoid repeated allocation/concatenation
        # Shape: [Num_Pipes, 6] -> [Vel(1), Static(3), Temp(2)]
        self.edge_attr_buffer = torch.zeros((self.static_data.nbPipes, 6), dtype=torch.float, device=self.device)
        self.edge_attr_buffer[:, 1:4] = self.static_props_tensor
        
        # Cache for Skip-Step Optimization
        self.cached_correction_numpy = None

    def _physics_step_numpy(self, current_profile, velocity, length, dt):
        """
        Numpy implementation of the 2-point Implicit Upwind scheme.
        Matches the logic in gnn_model.py PhysicsAdvectionLayer.
        """
        # Unpack T_start, T_end [Batch]
        T_start_old = current_profile[:, 0]
        T_end_old = current_profile[:, 1]
        
        # Courant-like Number C = v * dt / L
        # Add epsilon to length to avoid division by zero
        C = velocity * dt / (length + 1e-5)
        
        T_start_new = T_start_old.copy()
        T_end_new = T_end_old.copy()
        
        # --- CASE 1: Positive Velocity (Flow Start -> End) ---
        mask_pos = velocity >= 0
        if np.any(mask_pos):
            t_e_old = T_end_old[mask_pos]
            t_s_old = T_start_old[mask_pos]
            c_pos = C[mask_pos]
            
            # Implicit Upwind: T_end_new = (T_end_old + C * T_start_new) / (1 + C)
            # Assuming T_start_new = T_start_old (Inlet)
            T_end_new[mask_pos] = (t_e_old + c_pos * t_s_old) / (1 + c_pos)
            
        # --- CASE 2: Negative Velocity (Flow End -> Start) ---
        mask_neg = velocity < 0
        if np.any(mask_neg):
            t_s_old = T_start_old[mask_neg]
            t_e_old = T_end_old[mask_neg]
            c_neg = np.abs(C[mask_neg])
            
            # Implicit Upwind: T_start_new = (T_start_old + |C| * T_end_new) / (1 + |C|)
            T_start_new[mask_neg] = (t_s_old + c_neg * t_e_old) / (1 + c_neg)
            
        # Stack back to [Batch, 2]
        new_profile = np.column_stack((T_start_new, T_end_new))
        
        # Return Residual (New - Old)
        return new_profile - current_profile

    def predict(self, current_profiles, velocities, t_ambient, t_supply, timestep_idx, dt=None, max_timesteps=4321, use_cache=False, return_correction=False):
        """
        current_profiles: np.array [Num_Pipes, 2] (Current 2-point Temp Profile)
        velocities: np.array [Num_Pipes]
        dt: timestep in seconds (default GNN_DT_SEC=300 to match training)
        return_correction: If True, returns (total_residual, correction_residual)
        """
        if dt is None:
            dt = GNN_DT_SEC
        # Ensure inputs are numpy arrays for the fast path
        if not isinstance(velocities, np.ndarray):
            velocities = np.array(velocities)
        if not isinstance(current_profiles, np.ndarray):
            current_profiles = np.array(current_profiles)
            
        # Static props (Length) needed for physics
        # We can extract them from the pre-computed static_edge_props
        # buffer structure: [Lengths, Diams, Ins]
        pipe_lengths = self.static_edge_props[:, 0]

        # --- FAST PATH: CACHED GNN ---
        if use_cache and self.cached_correction_numpy is not None:
            # 1. Calculate Physics Residual (Numpy)
            phys_residual = self._physics_step_numpy(current_profiles, velocities, pipe_lengths, dt)
            
            # 2. Add Cached GNN Correction
            total_residual = phys_residual + self.cached_correction_numpy
            
            if return_correction:
                return total_residual, self.cached_correction_numpy
            return total_residual

        # --- SLOW PATH: FULL GNN INFERENCE ---
        with torch.inference_mode():
            
            # 1. Update Dynamic Parts of Edge Buffer
            # Avoid creating new tensors, copy directly to GPU buffer
            
            # Update Velocity (Col 0)
            v_data = torch.as_tensor(velocities, dtype=torch.float, device=self.device).view(-1)
            self.edge_attr_buffer[:, 0] = v_data
            
            # Update Temperatures (Col 4-5)
            t_data = torch.as_tensor(current_profiles, dtype=torch.float, device=self.device)
            self.edge_attr_buffer[:, 4:] = t_data
            
            # 2. Build Global Tensor [1, 3] -> [TimeNorm, Amb, Supply]
            # FIX: Use Cyclical Time Embedding instead of Linear 0-1 Normalization
            effective_step = timestep_idx % max_timesteps
            time_norm = effective_step / max_timesteps 
            
            u = torch.tensor([[time_norm, t_ambient, t_supply]], dtype=torch.float, device=self.device)
            
            # 3. Run Model
            pred_residual_tensor, new_correction_tensor = self.model(
                self.x_tensor, 
                self.edge_index, 
                self.edge_attr_buffer, 
                u, 
                dt=float(dt)
            )
            
            # 4. Update Cache (Convert to Numpy once)
            self.cached_correction_numpy = new_correction_tensor.cpu().numpy()
            
            total_residual_numpy = pred_residual_tensor.cpu().numpy()
            
            if return_correction:
                return total_residual_numpy, self.cached_correction_numpy
            return total_residual_numpy


