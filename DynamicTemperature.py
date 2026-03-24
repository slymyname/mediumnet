# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 13:57:18 2023

@author: sander
"""

from scipy.interpolate import BSpline, make_interp_spline, lagrange
from scipy import sparse
import numpy as np
import matplotlib as mpl
from GNNIntegration import GNNPredictor
from gnn_config import GNN_DT_SEC, GNN_STEP_INTERVAL

class DynamicTemperature:
    
    def __init__(self,ProgramModes):
        self.ti=ProgramModes.dynamicTimestep
        self.int_faster=5
        self.T_dynamic=[]
        self.step=int(0)
        self.flowtime=0
        self.v=[]
        self.delta_x_max=ProgramModes.delta_x_max
        self.TPipe=[]
        self.gnn_predictor = None
        self.GNN_DT_SEC = GNN_DT_SEC
        self.gnn_step_interval = GNN_STEP_INTERVAL
        self.current_2point_profile = None 
        self.gnn_correction_per_step = None # New attribute for smoothing GNN jumps
        
    def Timestep(self,StaticData,TimeSeries,ProgramModes,Tsupply):
        """ Dynamic TempretureTimeStep for different Methods""" 
        if ProgramModes.TemperatureDynamicMode in [ 'Icking']:
            self.v.append(TimeSeries.v)
            self.calculatetime(StaticData,TimeSeries)
            self.buildSE(StaticData,TimeSeries)
            self.calculateTE(StaticData,TimeSeries)
            self.calculateTcoeff(StaticData,TimeSeries)
            self.calcTk(StaticData,TimeSeries)
            self.setTValues(StaticData,TimeSeries,Tsupply)
            T=self.finishstep()
            return T
        elif ProgramModes.TemperatureDynamicMode in ['default','ImplicitUpwind']:
            self.spanControlVolumes(StaticData)
            self.buildSE(StaticData,TimeSeries)
            if self.step==0:
                self.StartValues(StaticData, TimeSeries)
            else:
                self.setFirstControlElement(StaticData,TimeSeries)
                self.calcImplicitUpwind(StaticData, TimeSeries,ProgramModes)
            self.calcT(StaticData,TimeSeries)
            self.setTValues(StaticData,TimeSeries,Tsupply)
            T=self.finishstep()
            return T
        
        elif ProgramModes.TemperatureDynamicMode in ['ImplicitUpwind2']:
            self.spanControlVolumes(StaticData)
            self.buildSE(StaticData,TimeSeries)
            if self.step==0:
                self.StartValues(StaticData, TimeSeries)
            else:
                self.setFirstControlElement(StaticData,TimeSeries)
                self.calcImplicitUpwind2(StaticData, TimeSeries,ProgramModes)
            self.calcT(StaticData,TimeSeries)
            self.setTValues(StaticData,TimeSeries,Tsupply)
            T=self.finishstep()
            return T
            
        elif ProgramModes.TemperatureDynamicMode == 'GNN':
            # Initialize Grid (Only Once)
            if not hasattr(self, 'nbControlVolumes'):
                 self.nbControlVolumes=np.ceil(StaticData.Pipes_l/self.delta_x_max).astype(int)+1
                 self.ControlLength=StaticData.Pipes_l/(self.nbControlVolumes-1)
                 self._build_interpolation_matrices(StaticData)
                 
            # Initialize GNN if needed
            if self.gnn_predictor is None:
                print(f"[[ INFO ]] Initializing GNN Predictor for Dynamic Simulation...")
                self.gnn_predictor = GNNPredictor('gnn_dhn_model.pth', StaticData)
                print(f"[[ INFO ]] GNN trained at dt={self.GNN_DT_SEC}s; using smeared corrections every step for smoothness.")

            self.buildSE(StaticData, TimeSeries)
            
            if self.step == 0:
                self.StartValues(StaticData, TimeSeries)
                # Initial correction for first 15 steps
                self._update_gnn_correction(StaticData, TimeSeries, Tsupply)
            else:
                # Refresh correction every 15 steps
                if self.step % self.gnn_step_interval == 0:
                    self._update_gnn_correction(StaticData, TimeSeries, Tsupply)
                
                # 1. Physics Advance (20s)
                self.setFirstControlElement(StaticData, TimeSeries)
                self.calcImplicitUpwind2(StaticData, TimeSeries, ProgramModes)
                
                # 2. Add smeared GNN correction (Smoothing)
                if self.gnn_correction_per_step is not None:
                    self._apply_smeared_correction(StaticData)
                
            # Physics Consistency: Calculate Node Temps from new Pipe Temps
            self.calcT(StaticData, TimeSeries)
            self.setTValues(StaticData, TimeSeries, Tsupply)
            T = self.finishstep()
            return T
        
            
            
    def _build_interpolation_matrices(self, StaticData):
        """
        Pre-computes sparse interpolation matrices for Physics <-> GNN grid conversion.
        M_in:  [NbPipes*2, TotalPhysicsNodes] -> Interpolates Physics to GNN
        M_out: [TotalPhysicsNodes, NbPipes*2] -> Interpolates GNN to Physics
        """
        print(f"[[ INFO ]] Building sparse interpolation matrices for GNN (Steps: {len(self.TPipe)} pipes)...")
        
        total_phys_nodes = int(np.sum(self.nbControlVolumes))
        total_gnn_nodes = StaticData.nbPipes * 2
        
        # --- Build M_in (Physics -> GNN) ---
        rows_in = []
        cols_in = []
        data_in = []
        
        phys_offset = 0
        gnn_offset = 0
        
        for p in range(StaticData.nbPipes):
            n_phys = self.nbControlVolumes[p]
            n_gnn = 2
            
            x_phys = np.linspace(0, 1, n_phys)
            x_gnn = np.linspace(0, 1, n_gnn)
            
            # For each GNN node, find contribution from Physics nodes
            # We use linear interpolation: y = (1-w)*y_left + w*y_right
            # np.searchsorted finds indices where elements should be inserted to maintain order
            # indices i means: x_phys[i-1] <= x_gnn < x_phys[i]
            
            indices = np.searchsorted(x_phys, x_gnn)
            indices = np.clip(indices, 1, n_phys - 1) # Ensure we have left neighbor
            
            x_L = x_phys[indices - 1]
            x_R = x_phys[indices]
            weights = (x_gnn - x_L) / (x_R - x_L)
            
            # Handle potential division by zero if x_L == x_R (single point case)
            if n_phys == 1:
                weights = np.zeros_like(x_gnn)
                indices = np.ones_like(x_gnn, dtype=int)
            
            # Left neighbor (col = phys_offset + indices - 1)
            rows_in.extend(range(gnn_offset, gnn_offset + n_gnn))
            cols_in.extend(phys_offset + indices - 1)
            data_in.extend(1 - weights)
            
            # Right neighbor (col = phys_offset + indices)
            rows_in.extend(range(gnn_offset, gnn_offset + n_gnn))
            cols_in.extend(phys_offset + indices)
            data_in.extend(weights)
            
            phys_offset += n_phys
            gnn_offset += n_gnn
            
        self.M_in = sparse.coo_matrix((data_in, (rows_in, cols_in)), shape=(total_gnn_nodes, total_phys_nodes)).tocsr()
        
        # --- Build M_out (GNN -> Physics) ---
        rows_out = []
        cols_out = []
        data_out = []
        
        phys_offset = 0
        gnn_offset = 0
        
        for p in range(StaticData.nbPipes):
            n_phys = self.nbControlVolumes[p]
            n_gnn = 2
            
            x_phys = np.linspace(0, 1, n_phys)
            x_gnn = np.linspace(0, 1, n_gnn)
            
            indices = np.searchsorted(x_gnn, x_phys)
            indices = np.clip(indices, 1, n_gnn - 1)
            
            x_L = x_gnn[indices - 1]
            x_R = x_gnn[indices]
            weights = (x_phys - x_L) / (x_R - x_L)
            
            # Left neighbor
            rows_out.extend(range(phys_offset, phys_offset + n_phys))
            cols_out.extend(gnn_offset + indices - 1)
            data_out.extend(1 - weights)
            
            # Right neighbor
            rows_out.extend(range(phys_offset, phys_offset + n_phys))
            cols_out.extend(gnn_offset + indices)
            data_out.extend(weights)
            
            phys_offset += n_phys
            gnn_offset += n_gnn
            
        self.M_out = sparse.coo_matrix((data_out, (rows_out, cols_out)), shape=(total_phys_nodes, total_gnn_nodes)).tocsr()
        self.interpolation_matrices_built = True


    def _update_gnn_correction(self, StaticData, TimeSeries, Tsupply):
        """
        Computes the GNN correction for the next 300s interval and divides it
        by gnn_step_interval to get a smooth per-step bias.
        """
        # 1. Gather Inputs (2-point profile)
        current_profiles = np.zeros((StaticData.nbPipes, 2))
        for p in range(StaticData.nbPipes):
            current_profiles[p, 0] = self.TPipe[p][0]
            current_profiles[p, 1] = self.TPipe[p][-1]
            
        # 2. GNN Inference
        velocities = TimeSeries.v
        t_amb = TimeSeries.T_out
        t_supp_val = Tsupply[0] if isinstance(Tsupply, np.ndarray) else Tsupply
        
        # We want the CORRECTION part only (residual beyond physics advection)
        _, correction_300s = self.gnn_predictor.predict(
            current_profiles, velocities, t_amb, t_supp_val, self.step,
            dt=float(self.GNN_DT_SEC), return_correction=True
        )
        
        # 3. Calculate per-step bias
        # Map [NbPipes, 2] correction to [NbPipes*2]
        self.gnn_correction_per_step = correction_300s / self.gnn_step_interval

    def _apply_smeared_correction(self, StaticData):
        """
        Applies 1/15th of the 300s GNN correction to the current TPipe state.
        Ensures smooth transitions instead of periodic jumps.
        """
        # 1. Interpolate GNN 2nd-point correction to physics grid
        # Map: [NbPipes*2] -> [TotalPhys]
        T_phys_correction_flat = self.M_out.dot(self.gnn_correction_per_step.reshape(-1))
        
        # 2. Add to TPipe list structure
        idx = 0
        for p in range(StaticData.nbPipes):
            count = self.nbControlVolumes[p]
            self.TPipe[p][:] += T_phys_correction_flat[idx : idx+count]
            idx += count
            
        # 3. Update cache for calcT (Direct addition for speed)
        if self.current_2point_profile is not None:
            self.current_2point_profile += self.gnn_correction_per_step
        else:
            # Fallback initialization
            self.current_2point_profile = np.zeros((StaticData.nbPipes, 2))
            for p in range(StaticData.nbPipes):
                self.current_2point_profile[p, 0] = self.TPipe[p][0]
                self.current_2point_profile[p, 1] = self.TPipe[p][-1]

    def calcGNN(self, StaticData, TimeSeries, Tsupply):
        """
        Uses the trained Graph Neural Network to update pipe temperatures.
        Optimized with Sparse Matrix Interpolation.
        """
        # 1. Initialization (Run Once)
        if not hasattr(self, 'interpolation_matrices_built'):
            self._build_interpolation_matrices(StaticData)
        
        # 2. Gather Inputs (Flatten TPipe)
        # OPTIMIZATION: Manually extract Start/End points to avoid full concatenation
        # [NbPipes, 2]
        current_profiles = np.zeros((StaticData.nbPipes, 2))
        for p in range(StaticData.nbPipes):
            current_profiles[p, 0] = self.TPipe[p][0]
            current_profiles[p, 1] = self.TPipe[p][-1]
            
        # 4. GNN Inference (dt=300s to match training; called every 15 steps)
        velocities = TimeSeries.v
        t_amb = TimeSeries.T_out
        t_supp_val = Tsupply[0] if isinstance(Tsupply, np.ndarray) else Tsupply
        
        residuals = self.gnn_predictor.predict(
            current_profiles, velocities, t_amb, t_supp_val, self.step,
            dt=float(self.GNN_DT_SEC), use_cache=False
        )
        
        # 5. Apply Residuals
        new_profiles = current_profiles + residuals
        
        # CACHE: Save for calcT to avoid slow list extraction
        self.current_2point_profile = new_profiles
        
        # 6. Interpolate GNN -> Physics (Sparse Matrix Mult)
        # Map: [NbPipes*2] -> [TotalPhys]
        T_phys_new_flat = self.M_out.dot(new_profiles.reshape(-1))
        
        # 7. Distribute back to TPipe
        # We must update the list structure in-place
        idx = 0
        for p in range(StaticData.nbPipes):
            count = self.nbControlVolumes[p]
            # Efficient slice assignment using numpy indexing
            self.TPipe[p][:] = T_phys_new_flat[idx : idx+count]
            idx += count

    def spanControlVolumes(self,StaticData):
        """spans Controls Volume Grid over all Pipes at least 2 per Pipe"""
        self.nbControlVolumes=np.ceil(StaticData.Pipes_l/self.delta_x_max).astype(int)+1
        self.ControlLength=StaticData.Pipes_l/(self.nbControlVolumes-1)
        
        # Pre-compute normalized x positions for GNN interpolation
        self.x_physics_normalized = []
        for p in range(StaticData.nbPipes):
            # Same as np.linspace(0, 1, self.nbControlVolumes[p])
            self.x_physics_normalized.append(np.linspace(0, 1, self.nbControlVolumes[p]))
        
        
    def StartValues(self,StaticData,TimeSeries):
        """ Define the start values in the ControlVolumes"""
        TE=TimeSeries.T[StaticData.startnode]
        TA=TimeSeries.T[StaticData.targetnode]
        self.TPipe = [] # Reset TPipe
        
        # Initialize the cache for calcT
        self.current_2point_profile = np.column_stack((TE, TA))
        
        # Initialize Tk for ImplicitUpwind2 and other modes
        self.Tk = TimeSeries.T.copy()
        
        for p in range(len(TE)):
            # Create a numpy array for the pipe with the correct size
            # Using linspace directly generates the interpolated values efficiently
            pipe_values = np.linspace(TE[p], TA[p], self.nbControlVolumes[p])
            self.TPipe.append(pipe_values)
            
        # Ensure older arrays are independent copies
        self.TPipe_old = [pipe.copy() for pipe in self.TPipe]
        self.TPipe_older = [pipe.copy() for pipe in self.TPipe]
                
    def calcT(self,StaticData,TimeSeries):
        """ Calculate the tempreture at the Nodes from the last ControlVolumes in the pippes"""
        
        # OPTIMIZATION: Use cached 2-point profile instead of slow list extraction
        if self.current_2point_profile is not None:
            TA = np.zeros(StaticData.nbPipes)
            mask = TimeSeries.v > 0
            
            # If v > 0, output is at End (index 1)
            # If v < 0, output is at Start (index 0)
            TA[mask] = self.current_2point_profile[mask, 1]
            TA[~mask] = self.current_2point_profile[~mask, 0]
            
        else:
            # Fallback for non-GNN modes (Legacy)
            TA=np.zeros(StaticData.nbPipes)
            mask = TimeSeries.v > 0
            TA[mask]=np.array(([last for *_, last in [item for item, keep in zip(self.TPipe, mask) if keep]])).flatten()
            TA[~mask]=np.array(([first for first,*_ in [item for item, keep in zip(self.TPipe, ~mask) if keep]])).flatten()
        
        TA=np.concatenate((TA,TimeSeries.T[self.start[StaticData.nbPipes:]]))
        # Compute the numerator and denominator
        # Optimized: Removed astype(float) as arrays should already be float
        numerator = self.Se @ (TimeSeries.W[:StaticData.nbPipes + StaticData.nbPumps] * TA)
        denominator = self.Se @ TimeSeries.W[:StaticData.nbPipes + StaticData.nbPumps]
        
        # Safeguard the denominator to avoid division by zero
        denominator = np.where(denominator == 0, np.inf, denominator)
        
        # Perform the division
        self.Tk = numerator / denominator
        
    def setFirstControlElement(self,StaticData,TimeSeries):
        """sets First Element in Pipe from Node before"""
        for p in range(StaticData.nbPipes):
            if TimeSeries.v[p]>=0:
                self.TPipe[p][0]=TimeSeries.T[self.start[p]]
                                            
            else:
                self.TPipe[p][-1]=TimeSeries.T[self.start[p]]
        
            

    def _advanced_q_loss_array(self, StaticData, TimeSeries, ProgramModes):
        """
        Compute Q_loss [nbPipes] for Norm/EMCM heat loss. Sets self.T_pipe_mean.
        Vectorized Norm path; EMCM keeps a small per-pipe loop (dict geometry).

        Heat-loss driving temperature uses T_pipe_mean = (T_start + T_end) / 2 per pipe,
        not the mean over all control volumes — avoids ~nbPipes np.mean calls per timestep
        (~0.8s+ in profiling). For nearly linear profiles along a pipe this matches the
        old behavior closely; if you need strict volume-averaged T_f, restore np.mean(TPipe[p]).
        """
        if not hasattr(StaticData, 'supply_pipe_mask'):
            StaticData.cache_pipe_heat_loss_geometry()
        nb = StaticData.nbPipes
        self.T_pipe_mean = np.empty(nb, dtype=np.float64)
        for n in range(nb):
            self.T_pipe_mean[n] = 0.5 * (float(self.TPipe[n][0]) + float(self.TPipe[n][-1]))
        # T_f for heat loss: same as T_pipe_mean (fast). Old code used np.mean(self.TPipe[p]).

        if ProgramModes.HeatLossNextPipe == 'No':
            T_supply_avg = float(np.mean(self.Tk[StaticData.supplyNodes]))
            T_return_avg = float(np.mean(self.Tk[StaticData.returnNodes]))
            T_next = None
        else:
            T_next = self.T_pipe_mean[StaticData.Pipes_next]

        sm = StaticData.supply_pipe_mask
        d_i = StaticData.pipe_d_ins_out
        d_o = StaticData.pipe_d_st_out
        Q_loss = np.zeros(nb, dtype=np.float64)

        if ProgramModes.HeatLossMode == 'Norm':
            if ProgramModes.HeatLossNextPipe == 'No':
                if np.any(sm):
                    Q_loss[sm] = TimeSeries.heatLossNorm_vector(
                        self.T_pipe_mean[sm], T_return_avg, d_i[sm], d_o[sm])
                if np.any(~sm):
                    Q_loss[~sm] = TimeSeries.heatLossNorm_vector(
                        self.T_pipe_mean[~sm], T_supply_avg, d_i[~sm], d_o[~sm])
            else:
                Q_loss[:] = TimeSeries.heatLossNorm_vector(
                    self.T_pipe_mean, T_next, d_i, d_o)
        else:  # EMCM
            for p in range(nb):
                dims = StaticData.pipe_dimensions[StaticData.Pipes_DN[p]]
                if ProgramModes.HeatLossNextPipe == 'No':
                    if sm[p]:
                        Q_loss[p] = TimeSeries.heatLossEMCM(
                            self.T_pipe_mean[p], T_return_avg, TimeSeries.T_out, dims)
                    else:
                        Q_loss[p] = TimeSeries.heatLossEMCM(
                            self.T_pipe_mean[p], T_supply_avg, TimeSeries.T_out, dims)
                else:
                    Q_loss[p] = TimeSeries.heatLossEMCM(
                        self.T_pipe_mean[p], T_next[p], TimeSeries.T_out, dims)
        return Q_loss

        
    def calcImplicitUpwind(self,StaticData,TimeSeries,ProgramModes):
        """Calculates one ImplicitUpwind step"""
        if ProgramModes.HeatLossMode  in [ 'default','simple']:
            self.T_pipe_mean=np.zeros(StaticData.nbPipes)
            for n in range(StaticData.nbPipes):
                self.T_pipe_mean[n]=1/2*(TimeSeries.T[StaticData.startnode[n]]+TimeSeries.T[StaticData.targetnode[n]])
            TimeSeries.Q_loss_Pipe=StaticData.Pipes_l/TimeSeries.Ur*(self.T_pipe_mean-TimeSeries.T_out)
            k=1/(StaticData.Pipes_A*TimeSeries.rho*TimeSeries.cp)/TimeSeries.Ur
            for p in range(StaticData.nbPipes):
                if TimeSeries.v[p]>=0:
                    for i in range(1,self.nbControlVolumes[p]):
        
                        self.TPipe[p][i]=\
                        (self.TPipe[p][i] +\
                        TimeSeries.v[p] * self.ti / self.ControlLength[p] * self.TPipe[p][i-1] +\
                        self.ti*k[p]*TimeSeries.T_out)/\
                        (1+
                         TimeSeries.v[p]* self.ti / self.ControlLength[p]+
                         k[p]*self.ti)
                else:
                    for i in reversed(range(0,self.nbControlVolumes[p]-1)):
                        self.TPipe[p][i]=\
                        (self.TPipe[p][i] -\
                        TimeSeries.v[p] * self.ti / self.ControlLength[p] * self.TPipe[p][i+1] +\
                        self.ti*k[p]*TimeSeries.T_out)/\
                        (1-
                         TimeSeries.v[p]* self.ti / self.ControlLength[p]+
                         k[p]*self.ti)
                            
        
        if ProgramModes.HeatLossMode not in [ 'default','simple']:
            Q_loss = self._advanced_q_loss_array(StaticData, TimeSeries, ProgramModes)
            for p in range(StaticData.nbPipes):
                S=-Q_loss[p]/(TimeSeries.cp[p]*TimeSeries.rho[p]*StaticData.Pipes_A[p])
                TimeSeries.Q_loss_Pipe[p]=Q_loss[p]*StaticData.Pipes_l[p]
                    
                    
                    
                if TimeSeries.v[p]>=0:
                    for i in range(1,self.nbControlVolumes[p]):
                        self.TPipe[p][i]=\
                        (self.TPipe[p][i] *self.ControlLength[p] +\
                        S * self.ti *self.ControlLength[p] +\
                        self.TPipe[p][i-1]*TimeSeries.v[p]*self.ti)/\
                        (self.ti*TimeSeries.v[p]+self.ControlLength[p])
                        
                else:
                    for i in reversed(range(0,self.nbControlVolumes[p]-1)):
                        self.TPipe[p][i]=\
                        (self.TPipe[p][i]*self.ControlLength[p] +\
                        S * self.ti *self.ControlLength[p] -\
                        self.TPipe[p][i+1]*TimeSeries.v[p]*self.ti)/\
                        (-self.ti*TimeSeries.v[p]+self.ControlLength[p])
                        
    def calcImplicitUpwind2(self,StaticData,TimeSeries,ProgramModes):
        """Calculates one ImplicitUpwind step using BDF2 in time and 2nd order upwind in space"""
        
        # 1. Handle Heat Loss Coefficients
        if ProgramModes.HeatLossMode in ['default', 'simple']:
            self.T_pipe_mean = np.zeros(StaticData.nbPipes)
            for n in range(StaticData.nbPipes):
                self.T_pipe_mean[n] = 1/2 * (self.TPipe[n][0] + self.TPipe[n][-1])
            
            # Efficiently update heat loss array
            TimeSeries.Q_loss_Pipe = StaticData.Pipes_l / TimeSeries.Ur * (self.T_pipe_mean - TimeSeries.T_out)
            k = 1 / (StaticData.Pipes_A * TimeSeries.rho * TimeSeries.cp) / TimeSeries.Ur
            
            for p in range(StaticData.nbPipes):
                if TimeSeries.v[p] >= 0:  # Positive velocity
                    # First-order upwind for second control volume (i = 1)
                    self.TPipe[p][1] = (
                        4 * self.TPipe_old[p][1] - self.TPipe_older[p][1] +
                        2 * TimeSeries.v[p] * self.ti / self.ControlLength[p] * self.TPipe[p][0] +
                        2 * self.ti * k[p] * TimeSeries.T_out
                    ) / (3 + 2 * k[p] * self.ti + 2 * TimeSeries.v[p] * self.ti / self.ControlLength[p])
                    
                    # Second-order upwind for control volumes (i >= 2)
                    for i in range(2, self.nbControlVolumes[p]):
                        self.TPipe[p][i] = (
                            4 * self.TPipe_old[p][i] - self.TPipe_older[p][i] +
                            TimeSeries.v[p] * self.ti / self.ControlLength[p] * (4 * self.TPipe[p][i-1] - self.TPipe[p][i-2]) +
                            2 * self.ti * k[p] * TimeSeries.T_out
                        ) / (3 + 2 * k[p] * self.ti + 3 * TimeSeries.v[p] * self.ti / self.ControlLength[p])
            
                else:  # Negative velocity
                    last_idx = self.nbControlVolumes[p] - 1
                    # First-order upwind for second-to-last control volume
                    self.TPipe[p][last_idx - 1] = (
                        4 * self.TPipe_old[p][last_idx - 1] - self.TPipe_older[p][last_idx - 1] +
                        2 * abs(TimeSeries.v[p]) * self.ti / self.ControlLength[p] * self.TPipe[p][last_idx] +
                        2 * self.ti * k[p] * TimeSeries.T_out
                    ) / (3 + 2 * k[p] * self.ti + 2 * abs(TimeSeries.v[p]) * self.ti / self.ControlLength[p])
            
                    # Second-order upwind for remaining volumes
                    for i in reversed(range(0, last_idx - 1)):
                        self.TPipe[p][i] = (
                            4 * self.TPipe_old[p][i] - self.TPipe_older[p][i] +
                            abs(TimeSeries.v[p]) * self.ti / self.ControlLength[p] * (4 * self.TPipe[p][i+1] - self.TPipe[p][i+2]) +
                            2 * self.ti * k[p] * TimeSeries.T_out
                        ) / (3 + 2 * k[p] * self.ti + 3 * abs(TimeSeries.v[p]) * self.ti / self.ControlLength[p])

        else: # Advanced Heat Loss Modes (Norm, EMCM)
            Q_loss = self._advanced_q_loss_array(StaticData, TimeSeries, ProgramModes)
            for p in range(StaticData.nbPipes):
                S = -Q_loss[p] / (TimeSeries.cp[p] * TimeSeries.rho[p] * StaticData.Pipes_A[p])
                TimeSeries.Q_loss_Pipe[p] = Q_loss[p] * StaticData.Pipes_l[p]
                
                if TimeSeries.v[p] >= 0:
                    self.TPipe[p][1] = (
                        (4 * self.TPipe_old[p][1] - self.TPipe_older[p][1]) * self.ControlLength[p] +
                        2 * S * self.ti * self.ControlLength[p] +
                        2 * self.TPipe[p][0] * TimeSeries.v[p] * self.ti
                    ) / (2 * self.ti * TimeSeries.v[p] + 3 * self.ControlLength[p])
            
                    for i in range(2, self.nbControlVolumes[p]):
                        self.TPipe[p][i] = (
                            (4 * self.TPipe_old[p][i] - self.TPipe_older[p][i]) * self.ControlLength[p] +
                            2 * S * self.ti * self.ControlLength[p] +
                            (4 * self.TPipe[p][i-1] - self.TPipe[p][i-2]) * TimeSeries.v[p] * self.ti
                        ) / (3 * TimeSeries.v[p] * self.ti + 3 * self.ControlLength[p])
                
                else:
                    last_idx = self.nbControlVolumes[p] - 1
                    self.TPipe[p][last_idx - 1] = (
                        (4 * self.TPipe_old[p][last_idx - 1] - self.TPipe_older[p][last_idx - 1]) * self.ControlLength[p] +
                        2 * S * self.ti * self.ControlLength[p] +
                        2 * self.TPipe[p][last_idx] * abs(TimeSeries.v[p]) * self.ti
                    ) / (2 * abs(TimeSeries.v[p]) * self.ti + 3 * self.ControlLength[p])
            
                    for i in reversed(range(0, last_idx - 1)):
                        self.TPipe[p][i] = (
                            (4 * self.TPipe_old[p][i] - self.TPipe_older[p][i]) * self.ControlLength[p] +
                            2 * S * self.ti * self.ControlLength[p] +
                            (4 * self.TPipe[p][i+1] - self.TPipe[p][i+2]) * abs(TimeSeries.v[p]) * self.ti
                        ) / (3 * abs(TimeSeries.v[p]) * self.ti + 3 * self.ControlLength[p])
    
        # ALWAYS Update older states for BDF2 (reuse buffers — no new allocations)
        for p in range(StaticData.nbPipes):
            np.copyto(self.TPipe_older[p], self.TPipe_old[p])
            np.copyto(self.TPipe_old[p], self.TPipe[p])
        
        # Update cache for calcT to avoid using stale StartValues
        t_start = np.array([pipe[0] for pipe in self.TPipe])
        t_end = np.array([pipe[-1] for pipe in self.TPipe])
        self.current_2point_profile = np.column_stack((t_start, t_end))
                            
    def calculatetime(self,StaticData,TimeSeries):
        """ Calculates the time where the Medium at every was last at a node"""
        # if self.step>0:
        #     idx=np.where(self.flowtime<=self.ti)[0]
        #     not_idx=np.where(self.flowtime>self.ti)[0]
        #     self.flowtime[idx]=StaticData.Pipes_l[idx]/abs(TimeSeries.v[idx])
        #     self.flowtime[not_idx]=(1-self.ti/self.flowtime[not_idx])*self.flowtime[not_idx]+self.ti*StaticData.Pipes_l[not_idx]/self.flowtime[not_idx]/abs(TimeSeries.v[not_idx])
            
        # else:
        #     self.flowtime=StaticData.Pipes_l/abs(TimeSeries.v)
            
        # self.te=self.step*self.ti-self.flowtime
        
        # self.s= self.ti*np.floor(self.te/self.ti)
        
        self.s=np.ones(StaticData.nbPipes)*self.step*self.ti
        self.te=np.zeros(StaticData.nbPipes)
        self.change_direction=[]
        for i in range(StaticData.nbPipes):
            if self.v[-1][i]==0:
                self.te[i]=self.step*self.ti
                continue
            Z=-StaticData.Pipes_l[i]
            while Z<0:
                if int(self.s[i]/self.ti)>=0:
                    if self.v[int(self.s[i]/self.ti)][i]==0:
                        self.te[i]=self.step*self.ti
                        break
                    Z=Z+self.ti*self.int_faster*self.v[int(self.s[i]/self.ti)][i]*np.sign(self.v[-1][i])
                else:
                    if self.v[0][i]==0:
                        self.te[i]=self.step*self.ti
                        break
                    Z=Z+self.ti*self.int_faster*abs(self.v[0][i])
                

                    
                self.s[i]=self.s[i]-self.ti*self.int_faster
                if Z<-StaticData.Pipes_l[i]:
                    print('change direction of pipe', i, 'at timestep', self.step)
                    self.change_direction.append(i)
                    break


            if Z>0:
                self.te[i]=self.s[i]+Z/abs(self.v[-1][i])
            else:
                self.te[i]=self.s[i]+abs(StaticData.Pipes_l[i]+Z)/abs(self.v[-1][i])
            
    def interpolate_temperature(self,te, t_values, T_values):
        """Interpolates the tempreture for time te from TimeValues where Tempretures exists"""
        poly_coeff=np.polyfit(t_values, T_values,1)
        return np.poly1d(poly_coeff)(te)
        
        #return lagrange(t_values, T_values)(te)
            
    def calculateTE(self,StaticData,TimeSeries):
        """Calculate the input tempreture of every Pipe"""
        self.TE=np.zeros(StaticData.nbPipes+StaticData.nbPumps)
        if self.step==0:
            self.T_dynamic.append(TimeSeries.T[:StaticData.nbNodes])
        
        for i in range(StaticData.nbPipes): 
            t_m1=self.s[i]
            t_m2=self.s[i]+self.ti*self.int_faster
            t_strich=(t_m1+t_m2)/2
            
            
            
            if round((t_m1 - 1 * self.ti*self.int_faster) / self.ti) > 0 and round((t_m1 + self.ti*self.int_faster) / self.ti) <= self.step - 1:
                if self.te[i] > t_strich:
                    
                    # t_values = [round((t_m2 - 4 * self.ti) / self.ti), round((t_m2 - 3 * self.ti) / self.ti), round((t_m2 - 2 * self.ti) / self.ti), round((t_m2 - self.ti) / self.ti), round(t_m2 / self.ti), round((t_m2 + self.ti) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m2 - 4 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 - 3 * self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round((t_m2 - 2 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 - self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round(t_m2 / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 + self.ti) / self.ti)][self.start[i]]
                    #             ]
                    # t_values = [round((t_m2 - 2 * self.ti) / self.ti), round((t_m2 - self.ti) / self.ti), round(t_m2 / self.ti), round((t_m2 + self.ti) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m2 - 2 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 - self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round(t_m2 / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 + self.ti) / self.ti)][self.start[i]]
                    #             ]

                    t_values = [round((t_m2 - 1 * self.ti*self.int_faster) / self.ti), round((t_m2 - 0 * self.ti*self.int_faster) / self.ti), round((t_m2 + 1 * self.ti*self.int_faster) / self.ti)]
                    T_values = [self.T_dynamic[round((t_m2 - 1 * self.ti*self.int_faster) / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 - 0 * self.ti*self.int_faster) / self.ti)][self.start[i]],
                                self.T_dynamic[round((t_m2 + 1 * self.ti*self.int_faster) / self.ti)][self.start[i]]
                                ]
                    
                    # t_values = [round((t_m2 - 1 * self.ti*self.int_faster) / self.ti), round((t_m2 - 0 * self.ti*self.int_faster) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m2 - 1 * self.ti*self.int_faster) / self.ti)][self.start[i]], self.T_dynamic[round((t_m2 - 0 * self.ti*self.int_faster) / self.ti)][self.start[i]]   
                    #             ]
            
                if self.te[i] <= t_strich:
                    # t_values = [round((t_m1 - 4 * self.ti) / self.ti), round((t_m1 - 3 * self.ti) / self.ti), round((t_m1 - 2 * self.ti) / self.ti), round((t_m1 - self.ti) / self.ti), round(t_m1 / self.ti), round((t_m1 + self.ti) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m1 - 4 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 - 3 * self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round((t_m1 - 2 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 - self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round(t_m1 / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 + self.ti) / self.ti)][self.start[i]]
                    #           ]
                    # t_values = [round((t_m1 - 2 * self.ti) / self.ti), round((t_m1 - self.ti) / self.ti), round(t_m1 / self.ti), round((t_m1 + self.ti) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m1 - 2 * self.ti) / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 - self.ti) / self.ti)][self.start[i]],
                    #             self.T_dynamic[round(t_m1 / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 + self.ti) / self.ti)][self.start[i]]
                    #             ]

                    t_values = [round((t_m1 - 1 * self.ti*self.int_faster) / self.ti), round((t_m1 - 0 * self.ti*self.int_faster) / self.ti), round((t_m1 + 1 * self.ti*self.int_faster) / self.ti)]
                    T_values = [self.T_dynamic[round((t_m1 - 1 * self.ti*self.int_faster) / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 - 0 * self.ti*self.int_faster) / self.ti)][self.start[i]],
                                self.T_dynamic[round((t_m1 + 1 * self.ti*self.int_faster) / self.ti)][self.start[i]]
                                ]
                    # t_values = [round((t_m1 - 1 * self.ti*self.int_faster) / self.ti), round((t_m1 - 0 * self.ti*self.int_faster) / self.ti)]
                    # T_values = [self.T_dynamic[round((t_m1 - 1 * self.ti*self.int_faster) / self.ti)][self.start[i]], self.T_dynamic[round((t_m1 - 0 * self.ti*self.int_faster) / self.ti)][self.start[i]]   
                    #             ]
                
                try:
                    self.TE[i] = self.interpolate_temperature(self.te[i]/self.ti, t_values, T_values)
                except:
                    self.TE[i] = self.T_dynamic[0][self.target[i]]
                    
            elif round((t_m1 + self.ti*self.int_faster) / self.ti) > self.step - 1:
                self.TE[i]=self.T_dynamic[-1][self.start[i]]
                
                
            else:
                self.TE[i]=self.T_dynamic[0][self.target[i]]
            
        self.TE[StaticData.nbPipes:]=self.T_dynamic[-1][self.start[StaticData.nbPipes:]]
        
        self.TE=np.clip(self.TE, 1.0, 150) # Clip lower bound to 1.0°C to avoid XSteam errors
            
    def calculateTcoeff(self,StaticData,TimeSeries):
        """ Calculate the T at the end of each * heat flow """ 
        self.ta=self.step*self.ti
        exp=np.exp(-1*(self.ta-self.te)/\
        (StaticData.Pipes_A*TimeSeries.cp*TimeSeries.rho*TimeSeries.Ur)).astype(float) # e^(-Ur*l/d/cp/rho/v)
        exp=np.concatenate((exp, np.ones(StaticData.nbPumps)),axis=0)
        self.Tcoeff=(TimeSeries.T_out+(self.TE-TimeSeries.T_out)*exp)*abs(TimeSeries.W[:StaticData.nbPipes+StaticData.nbPumps])
        
    def buildSE(self,StaticData,TimeSeries):
        """ get the diretion of flow in each Pipe and get the Node entry matrix """
        
        # Optimization: Only rebuild SE if flow direction changes
        # Sign of mass flow determines connectivity
        current_flow_signs = np.sign(TimeSeries.m_i).astype(int)
        
        if hasattr(self, 'last_flow_signs') and hasattr(self, 'Se'):
            # Check if signs changed
            if np.array_equal(self.last_flow_signs, current_flow_signs):
                return # Reuse existing connectivity
        
        # If we are here, either first run or flow direction changed
        self.last_flow_signs = current_flow_signs.copy()
        
        self.start=np.concatenate((StaticData.startnode,StaticData.Pumps_startnode)) #startnodes Pipes and Pumps
        self.target=np.concatenate((StaticData.targetnode,StaticData.Pumps_targetnode)) #self.targetnodes Pipes and Pumps
        idx=np.where(TimeSeries.m_i<0) #idx[0] with negative massflow --> temperature change in the other direction
        if len(idx[0])>0:
            self.start[idx[0]],self.target[idx[0]]=self.target[idx[0]],self.start[idx[0]]
        try:
            self.start[self.change_direction]=self.target[self.change_direction]
        except:
            pass

        
        self.Se=np.zeros((StaticData.nbNodes,self.target.shape[0]))
        
        for n in range(self.target.shape[0]): # iterarte through start/self.target maybe check if same length else error
            self.Se[self.target[n],n]=1
            
    def calcTk(self,StaticData,TimeSeries):
        """ calulate the Tempreture at each Node"""
        # Compute numerator and denominator
        numerator = self.Se @ self.Tcoeff
        denominator = self.Se @ TimeSeries.W[:StaticData.nbPipes + StaticData.nbPumps]
        
        # Safeguard the denominator to avoid division by zero
        denominator = np.where(denominator == 0, np.inf, denominator)
        
        # Perform the division
        self.Tk = (numerator / denominator).astype(float)
        
    def setTValues(self,StaticData,TimeSeries,Tsupply):
        """ Set The Tempreture Values at Network flow in Nodes  Suplliers Supply Network and consumers in the rerutnm network"""
        
        Tset=np.concatenate((StaticData.vorlauf_SupplieNodes,StaticData.ruecklauf_consumptionnode_unique))
        # Tsupply=110*np.ones(StaticData.nbSupplies)
        # if self.step>1000:
            
        #     Tsupply[0]=Tsupply[0]#+20#*np.sin((self.step)/80)
        Tconsumer=StaticData.Outlets_Tref
        W=TimeSeries.cp_consumer*TimeSeries.m_consumer
        # Create a mask for non-zero elements in W
        non_zero_mask = W != 0
        
        # Initialize safe_division with zeros or a fallback value
        safe_division = np.zeros_like(TimeSeries.Q)
        
        # Perform division only for non-zero W
        safe_division[non_zero_mask] = TimeSeries.Q[non_zero_mask] / W[non_zero_mask]
        
        # Compute the mask
        mask = self.Tk[StaticData.vorlauf_consumptionnode] - Tconsumer < safe_division -5
        
        # Explicitly set mask to True where W is zero
        mask[~non_zero_mask] = False
        

        Tconsumer[mask]=self.Tk[StaticData.vorlauf_consumptionnode][mask]-TimeSeries.Q[mask]/W[mask]
        
        # Check if self.Se_consumer already exists
        if not hasattr(self, 'Se_consumer'):
            # Initialize Se_consumer as a zero matrix
            self.Se_consumer = np.zeros((StaticData.nbNodes, StaticData.nbOutlets))
        
            # Iterate through StaticData.nbOutlets
            for n in range(StaticData.nbOutlets):
                # Assign 1 to the appropriate element if indices match
                self.Se_consumer[StaticData.ruecklauf_consumptionnode[n], n] = 1
        setTValues_idx=np.concatenate((StaticData.vorlauf_SupplieNodes,StaticData.ruecklauf_consumptionnode_unique))
        # Compute numerator and denominator
        numerator = self.Se_consumer @ (W*Tconsumer)
        denominator = self.Se_consumer @ W
        
        # Safeguard the denominator to avoid division by zero
        denominator = np.where(denominator == 0, np.inf, denominator)
        
        # Perform the division
        setTValues = numerator / denominator
        setTValues[StaticData.vorlauf_SupplieNodes]=Tsupply
        self.Tk[setTValues_idx]=setTValues[setTValues_idx]
        self.Tk[np.isnan(self.Tk)]=30
        self.Tk = np.clip(self.Tk, 1.0, 160.0)
        

            
        
        
    def finishstep(self):
        """ end the Timestep reurn Node tempreture
        inkrement step """
        self.step+=1
        self.T_dynamic.append(self.Tk)
        return self.Tk
        
            