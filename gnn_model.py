import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from typing import Optional, Tuple

class MLP(nn.Module):
    
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x)

class InteractionNetworkLayer(MessagePassing):
    
    def __init__(self, hidden_size):
        # aggr='add' means we sum up the messages (like summing mass flows)
        super(InteractionNetworkLayer, self).__init__(aggr='add', flow='source_to_target')
        
        # 1. Edge Model: Updates edge state based on source node, target node, and its own previous state
        # Input: [Source_Node_Latent, Target_Node_Latent, Edge_Latent] -> Output: [New_Edge_Latent]
        self.edge_mlp = MLP(hidden_size * 3, hidden_size, hidden_size)
        
        # 2. Node Model: Updates node state based on aggregated messages + its own previous state
        # Input: [Node_Latent, Aggregated_Messages] -> Output: [New_Node_Latent]
        self.node_mlp = MLP(hidden_size * 2, hidden_size, hidden_size)

    def forward(self, x, edge_index, edge_attr):
        
        # Save edge_attr for use in the message function
        # self.edge_attr_current = edge_attr # TorchScript doesn't like dynamic attributes well
        
        # 1. Start Message Passing
        # This automatically calls message() -> aggregate() -> update()
        # The result is the NEW Node Features
        new_x = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        
        # 2. Update Edges manually (since propagate returns node updates)
        # We need to access source and target node features again
        # Use simple indexing instead of unpacking to avoid tensor-tuple inference issues
        row = edge_index[0]
        col = edge_index[1]
        
        # x[row] = Source Nodes, x[col] = Target Nodes
        # Note: We use the OLD 'x' here for stability (synchronous update)
        edge_input = torch.cat([x[row], x[col], edge_attr], dim=1)
        new_edge_attr = self.edge_mlp(edge_input)
        
        # Return specific residual connection (Previous State + Change)
        # This helps the model learn dynamics (changes) rather than absolute values
        return x + new_x, edge_attr + new_edge_attr

    def message(self, x_i, x_j, edge_attr):
        # The message is calculated by the Edge MLP
        # Use local variable edge_attr passed by propagate
        input_features = torch.cat([x_j, x_i, edge_attr], dim=1)
        return self.edge_mlp(input_features)

    def update(self, aggr_out, x):
       
        input_features = torch.cat([x, aggr_out], dim=1)
        return self.node_mlp(input_features)


class PhysicsAdvectionLayer(nn.Module):
    """
    Physics Layer implementing Implicit Upwind (Space) + Backward Euler (Time) for 2 points (Start/End).
    Equation: (T_new - T_old)/dt + v * (T_out - T_in)/L = 0
    """
    def __init__(self, num_points: int=2):
        super().__init__()
        self.num_points = num_points
        if num_points != 2:
            print("WARNING: PhysicsAdvectionLayer optimized for 2 points (Start/End). Other values may fail.")

    def forward(self, temp_profile, velocity, length, dt: torch.Tensor):
        """
        temp_profile: [Batch, 2] (Current State T_old [Start, End])
        velocity: [Batch, 1]
        length: [Batch, 1]
        dt: float or scalar tensor
        """
        # Unpack T_start, T_end
        T_start_old = temp_profile[:, 0].unsqueeze(1) # [Batch, 1]
        T_end_old = temp_profile[:, 1].unsqueeze(1)   # [Batch, 1]
        
        # Courant-like Number C = v * dt / L
        # We add epsilon to length to avoid division by zero
        C = velocity * dt / (length + 1e-5) # [Batch, 1] (Can be positive or negative)
        
        # Initialize T_new with T_old
        T_start_new = T_start_old.clone()
        T_end_new = T_end_old.clone()
        
        # --- CASE 1: Positive Velocity (Flow Start -> End) ---
        # T_start is Inlet (Fixed from upstream/old). T_end is Outlet.
        # Equation: T_end_new = (T_end_old + C * T_start_new) / (1 + C)
        # Here we assume T_start_new = T_start_old (local boundary condition)
        
        mask_pos = (velocity >= 0).squeeze()
        if mask_pos.any():
            # Filter
            t_e_old = T_end_old[mask_pos]
            t_s_old = T_start_old[mask_pos]
            c_pos = C[mask_pos]
            
            # Implicit Upwind
            t_e_new = (t_e_old + c_pos * t_s_old) / (1 + c_pos)
            
            # Update T_end
            T_end_new[mask_pos] = t_e_new
            # T_start remains T_start_old

        # --- CASE 2: Negative Velocity (Flow End -> Start) ---
        # T_end is Inlet (Fixed). T_start is Outlet.
        # Equation: T_start_new = (T_start_old + |C| * T_end_new) / (1 + |C|)
        
        mask_neg = (velocity < 0).squeeze()
        if mask_neg.any():
            # Filter
            t_s_old = T_start_old[mask_neg]
            t_e_old = T_end_old[mask_neg]
            c_neg = C[mask_neg].abs() # Use absolute value for magnitude
            
            # Implicit Upwind
            t_s_new = (t_s_old + c_neg * t_e_old) / (1 + c_neg)
            
            # Update T_start
            T_start_new[mask_neg] = t_s_new
            # T_end remains T_end_old
            
        return torch.cat([T_start_new, T_end_new], dim=1)


class DHN_GNN(nn.Module):
    """
    The full Simulator Model.
    Structure: Physics Backbone (Advection) + GNN Correction (Residual)
    """
    def __init__(self, node_in_dim, edge_in_dim, global_in_dim, hidden_size=64, num_layers=3, output_dim=2):
        super(DHN_GNN, self).__init__()
        
        # Physics Layer
        self.physics_layer = PhysicsAdvectionLayer(num_points=output_dim)
        
        # --- ENCODERS ---
        # Map raw physical numbers to the hidden space
        self.node_encoder = MLP(node_in_dim + global_in_dim, hidden_size, hidden_size)
        self.edge_encoder = MLP(edge_in_dim + global_in_dim, hidden_size, hidden_size)
        
        # --- PROCESSOR ---
        # Stack multiple interaction layers to propagate info across the network
        self.layers = nn.ModuleList([
            InteractionNetworkLayer(hidden_size) for _ in range(num_layers)
        ])
        
        # --- DECODER ---
        # We want to predict the Temperature Profile Residual (Vector)
        self.edge_decoder = MLP(hidden_size, hidden_size, output_dim)

    def forward(self, x, edge_index, edge_attr, u, dt: float=20.0, cached_correction: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: Raw Node Features
        edge_index: Connectivity
        edge_attr: Raw Edge Features [Num_Edges, 6] 
                   Cols: [Vel, L, D, Ins] + [T_0, T_1]
        u: Global Features
        dt: Timestep size (seconds)
        cached_correction: Optional tensor. If provided, skips GNN part and uses this correction.
        """
        num_nodes = x.size(0)
        num_edges = edge_attr.size(0)
        
        # --- 1. PHYSICS STEP (Advection) ---
        # Extract features
        velocity = edge_attr[:, 0].unsqueeze(1)
        length = edge_attr[:, 1].unsqueeze(1)
        current_profile = edge_attr[:, 4:] # Last 2 columns are T_0, T_1
        
        # Calculate Advected Profile (Baseline)
        dt_tensor = torch.tensor(dt, device=x.device, dtype=x.dtype)
        advected_profile = self.physics_layer(current_profile, velocity, length, dt_tensor)
        
        # Calculate Physics Residual
        physics_residual = advected_profile - current_profile

        # --- 2. GNN STEP (Residual Correction) ---
        if cached_correction is not None:
            # SKIP GNN: Use cached correction
            correction_residual = cached_correction
        else:
            # RUN GNN
            # Broadcast Globals
            u_node = u.repeat(num_nodes, 1)
            u_edge = u.repeat(num_edges, 1)
            
            # Encode
            x_latent = self.node_encoder(torch.cat([x, u_node], dim=1))
            edge_latent = self.edge_encoder(torch.cat([edge_attr, u_edge], dim=1))
            
            # Process
            for layer in self.layers:
                x_latent, edge_latent = layer(x_latent, edge_index, edge_latent)
                
            # Decode Residual
            correction_residual = self.edge_decoder(edge_latent)
        
        # --- 3. COMBINE ---
        # Total Predicted Residual
        total_residual = physics_residual + correction_residual
        
        # Return both total and the correction (so we can cache it)
        return total_residual, correction_residual
