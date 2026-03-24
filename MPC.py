# -*- coding: utf-8 -*-
"""
MPC Controller for Dynamic Supply Temperature Optimization
"""
import numpy as np
import copy
from scipy.optimize import minimize
import datetime

class MPCController:
    def __init__(
        self,
        cost_model_gas,
        cost_model_elec=None,
        horizon_hours=2,
        control_step_minutes=15,
        optimizer_method='SLSQP',
        initial_t_supply=120.0,
        print_violations=False,
    ):
        """
        cost_model_gas: CostModel(mode='gas') with CSV loaded via fetch_prices(...)
        cost_model_elec: CostModel(mode='electricity') with API data, or None (uses elec fallback in get_prices)
        print_violations: if True, log constraint / T_supply bound messages during simulate_step (noisy & slower).
        """
        self.cost_model_gas = cost_model_gas
        self.cost_model_elec = cost_model_elec
        self.horizon_hours = horizon_hours
        self.control_step_minutes = control_step_minutes
        self.horizon_steps = int(horizon_hours * 60 / control_step_minutes)
        self.optimizer_method = optimizer_method
        
        # Constraints
        self.p_out_max = 17.5 # bar
        self.p_in_min = 4.0   # bar
        self.dp_house_min = 0.8 # bar
        self.v_max = 4.0 # m/s (or mass flow equivalent)
        self.T_min = 80.0 # C
        self.T_max = 150.0 # C
        self.grad_max = 5.0 # K/h
        
        # Optimization settings
        self.prev_T_supply = float(initial_t_supply)  # Initial guess/state (default 120, or from custom_tsupply_values)
        self.n_segments = 4  # Piecewise constant: 4 segments over horizon (fewer vars = faster optimization)
        self.steps_per_segment = self.horizon_steps // self.n_segments
        self.lower_T_penalty = 0.001  # EUR/°C per step - creates gradient toward lower T_supply
        
        # Objective function weights
        self.weight_heat_cost = 50
        self.weight_pump_cost = 0
        self.weight_t_penalty = 1
        self.print_violations = bool(print_violations)

    def get_prices(self, dt):
        """Gas from hub CSV (TTF/NL); electricity from energy-charts API model if provided."""
        if self.cost_model_gas is not None:
            gas_price = self.cost_model_gas.get_last_price_before(
                dt, hub_name="TTF", country="Netherlands"
            )
        else:
            gas_price = None
        elec_price = None
        if self.cost_model_elec is not None and not self.cost_model_elec.df_prices.empty:
            try:
                elec_price = self.cost_model_elec.get_last_price_before(dt)
            except Exception:
                elec_price = None
        if gas_price is None:
            gas_price = 50.0  # EUR/MWh
        if elec_price is None:
            elec_price = 100.0  # EUR/MWh
        return float(gas_price), float(elec_price)

    def simulate_step(self, sim_engine, static_data, hydraulic_mesh, program_modes, load_meas_values, T_supply_target):
        """
        Runs the simulation forward for one control step (e.g. 15 mins) 
        comprised of multiple dynamic steps (e.g. 20s).
        Returns aggregated energy, max constraints violation, etc.
        """
        total_heat_loss_energy = 0 # Joules
        total_pump_energy = 0 # Joules
        
        constraint_violations = {
            'p_out': 0.0,
            'p_in': 0.0,
            'dp_house': 0.0,
            'v_max': 0.0
        }

        # Advance dynamic simulation by one control window from *current* dynamic clock
        target_time = sim_engine.datetimeDynamic[-1] + datetime.timedelta(
            minutes=self.control_step_minutes
        )
        
        # Run dynamic sub-steps
        while sim_engine.datetimeDynamic[-1] < target_time:
            # Update Tsupply (can be interpolated if we had a ramp, here we step)
            current_T_supply = np.array([T_supply_target])
            
            # Run one dynamic step
            sim_engine.timestepDynamic(static_data, program_modes, current_T_supply)
            
            # Accumulate energies (Power * dt)
            dt_seconds = program_modes.dynamicTimestep
            
            # Heat Loss is calculated in timestepDynamic -> calcImplicitUpwind2 -> updates Q_loss_Pipe
            heat_loss_power = np.sum(sim_engine.Q_loss_Pipe) # Watts
            
            # Pump Power: sim_engine.hydraulicPower is from last hydraulic step.
            pump_power = np.sum(sim_engine.hydraulicPower) # Watts
            
            total_heat_loss_energy += heat_loss_power * dt_seconds
            total_pump_energy += pump_power * dt_seconds

        # After dynamic loop, update hydraulics once
        load_meas_values.updateTout(sim_engine, program_modes)
        sim_engine.timestepDynamicHydraulic(static_data, hydraulic_mesh, program_modes, load_meas_values)
        
        # Check Constraints on the NEW hydraulic state (skip if network has no pump/supply indices)
        p = sim_engine.p
        # 1. Max pressure at first supply node (plant outlet), if any
        if len(static_data.vorlauf_SupplieNodes) > 0:
            p_out = float(p[static_data.vorlauf_SupplieNodes[0]])
            if p_out > self.p_out_max:
                constraint_violations['p_out'] = p_out - self.p_out_max

        # 2. Min pressure at first pump inlet, if the network has pumps
        if len(static_data.Pumps_startnode) > 0:
            p_in = float(p[static_data.Pumps_startnode[0]])
            if p_in < self.p_in_min:
                constraint_violations['p_in'] = self.p_in_min - p_in

        # 3. Min pressure difference at consumer stations
        if (
            len(static_data.vorlauf_consumptionnode) > 0
            and len(static_data.ruecklauf_consumptionnode) > 0
        ):
            p_diffs = p[static_data.vorlauf_consumptionnode] - p[
                static_data.ruecklauf_consumptionnode
            ]
            min_p_diff = float(np.min(p_diffs)) if len(p_diffs) > 0 else 0.0
            if min_p_diff < self.dp_house_min:
                constraint_violations['dp_house'] = self.dp_house_min - min_p_diff

        # 4. Max pipe flow velocity
        if sim_engine.v is not None and len(sim_engine.v) > 0:
            max_v = float(np.max(np.abs(sim_engine.v)))
            if max_v > self.v_max:
                constraint_violations['v_max'] = max_v - self.v_max

        # --- Violation Logging ---
        active_violations = []
        if constraint_violations['p_out'] > 0:
            active_violations.append(f"p_out > {self.p_out_max} (+{constraint_violations['p_out']:.2f})")
        if constraint_violations['p_in'] > 0:
            active_violations.append(f"p_in < {self.p_in_min} (-{constraint_violations['p_in']:.2f})")
        if constraint_violations['dp_house'] > 0:
            active_violations.append(f"dp_house < {self.dp_house_min} (-{constraint_violations['dp_house']:.2f})")
        if constraint_violations['v_max'] > 0:
            active_violations.append(f"v_max > {self.v_max} (+{constraint_violations['v_max']:.2f})")
        
        # Check T_supply bounds (handled by optimizer but good to log if out of bounds during intermediate steps)
        # T_supply_target is a scalar here (current step)
        if T_supply_target < self.T_min:
            active_violations.append(f"T_supply < {self.T_min} (Val: {T_supply_target:.2f})")
        if T_supply_target > self.T_max:
            active_violations.append(f"T_supply > {self.T_max} (Val: {T_supply_target:.2f})")

        if self.print_violations and active_violations:
            print(f"    [[ VIOLATION ]] {', '.join(active_violations)}")

        return total_heat_loss_energy, total_pump_energy, constraint_violations

    def objective_function(self, T_trajectory, sim_engine_initial, static_data, hydraulic_mesh, program_modes, load_meas_values, gnn_ref=None):
        # Deep copy the engine to run simulation
        sim = copy.deepcopy(sim_engine_initial)
        
        # Restore GNN predictor if using GNN mode
        if gnn_ref:
            sim.DynamicTemperature.gnn_predictor = gnn_ref
        
        total_cost = 0.0
        total_violation = 0.0
        
        current_T = self.prev_T_supply
        J_TO_MWH = 2.77778e-10
        
        for i, T_target in enumerate(T_trajectory):
            # Gradient penalty
            grad = abs(T_target - current_T) / (self.control_step_minutes / 60.0)
            if grad > self.grad_max:
                total_violation += (grad - self.grad_max) * 1000 
            
            current_T = T_target
            
            # Price at start of this control step (use dynamic clock for rolling horizon)
            if sim.datetimeDynamic:
                current_dt = sim.datetimeDynamic[-1]
            else:
                current_dt = sim.datetimeStationary[-1]
            gas_price, elec_price = self.get_prices(current_dt)
            
            # Run Simulation Step
            heat_energy_J, pump_energy_J, violations = self.simulate_step(
                sim, static_data, hydraulic_mesh, program_modes, load_meas_values, T_target
            )
            
            heat_energy_MWh = heat_energy_J * J_TO_MWH
            pump_energy_MWh = pump_energy_J * J_TO_MWH
            
            step_cost = (self.weight_heat_cost * heat_energy_MWh * gas_price) + (self.weight_pump_cost * pump_energy_MWh * elec_price)
            total_cost += step_cost
            # Preference for lower T_supply (reduces flatness of cost surface)
            total_cost += self.weight_t_penalty * self.lower_T_penalty * T_target
            
            # Add constraint penalties (heavily weighted to enforce feasibility)
            penalty_weight = 1e6 
            total_violation += violations['p_out'] * penalty_weight
            total_violation += violations['p_in'] * penalty_weight
            total_violation += violations['dp_house'] * penalty_weight
            total_violation += violations['v_max'] * penalty_weight
            
        # Scale for better optimizer sensitivity (cost ~241k -> ~241)
        return (total_cost + total_violation) / 1000.0

    def optimize(self, sim_engine, static_data, hydraulic_mesh, program_modes, load_meas_values):
        """
        Main method to be called from Main.py
        """
        # Ensure GNN is initialized and handle deepcopy efficiency
        gnn_ref = None
        if program_modes.TemperatureDynamicMode == 'GNN':
            if sim_engine.DynamicTemperature.gnn_predictor is None:
                print("[[ INFO ]] Pre-initializing GNN Predictor in MPC...")
                from GNNIntegration import GNNPredictor # Lazy import
                sim_engine.DynamicTemperature.gnn_predictor = GNNPredictor('gnn_dhn_model.pth', static_data)
            
            # Store reference and detach to prevent deepcopying the GNN model
            gnn_ref = sim_engine.DynamicTemperature.gnn_predictor
            sim_engine.DynamicTemperature.gnn_predictor = None
        
        # Deepcopy the simulation engine (now light-weight without GNN model)
        sim_engine_copy_for_optimization = copy.deepcopy(sim_engine)
        
        # Restore GNN predictor to the original engine
        if gnn_ref:
            sim_engine.DynamicTemperature.gnn_predictor = gnn_ref
            
        # Piecewise constant: optimize n_segments values, expand to horizon_steps for simulation
        initial_guess = np.full(self.n_segments, self.prev_T_supply)
        
        # Bounds for Tsupply (Used for SLSQP, converted to constraints for COBYLA)
        bounds = [(self.T_min, self.T_max) for _ in range(self.n_segments)]
        
        # Gradient constraints: max change between segments (over steps_per_segment * 15min)
        cons = []
        segment_duration_h = self.steps_per_segment * self.control_step_minutes / 60.0
        max_delta_segment = self.grad_max * segment_duration_h
        
        def constraint_upper(x, i, prev_val):
            if i == 0:
                return max_delta_segment - (x[i] - prev_val)
            else:
                return max_delta_segment - (x[i] - x[i-1])
        
        def constraint_lower(x, i, prev_val):
            if i == 0:
                return max_delta_segment - (prev_val - x[i])
            else:
                return max_delta_segment - (x[i-1] - x[i])

        for i in range(self.n_segments):
            cons.append({'type': 'ineq', 'fun': constraint_upper, 'args': (i, self.prev_T_supply)})
            cons.append({'type': 'ineq', 'fun': constraint_lower, 'args': (i, self.prev_T_supply)})
        
        # COBYLA Specific Setup: Add bounds as constraints
        run_bounds = bounds
        if self.optimizer_method == 'COBYLA':
            run_bounds = None  # COBYLA doesn't use bounds argument
            for i in range(self.n_segments):
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - self.T_min})
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: self.T_max - x[i]})

        print(f"\n[{datetime.datetime.now()}] >>> Starting MPC Optimization ({self.optimizer_method})")
        print(f"Horizon: {self.horizon_hours}h | Segments: {self.n_segments} | Current T_supply: {self.prev_T_supply:.2f}\u00b0C")
        
        self.iteration_count = 0
        
        def expand_to_trajectory(x_segments):
            """Expand segment values to full horizon trajectory."""
            return np.repeat(x_segments, self.steps_per_segment)
        
        # Wrapped objective: expand segments -> full trajectory, then evaluate
        def wrapped_objective(xk):
            T_trajectory = expand_to_trajectory(xk)
            return self.objective_function(T_trajectory, sim_engine_copy_for_optimization, static_data, hydraulic_mesh, program_modes, load_meas_values, gnn_ref)

        def callback(xk):
            self.iteration_count += 1
            cost = wrapped_objective(xk)
            if self.iteration_count % 10 == 0 or self.iteration_count <= 3:
                print(f"  > Iter {self.iteration_count:2d} | Cost: {cost:10.4f} | T_start: {xk[0]:6.2f} | T_mean: {np.mean(xk):6.2f}")

        # Optimization Options
        options = {'disp': False}
        if self.optimizer_method == 'SLSQP':
            options['ftol'] = 1e-3
            options['maxiter'] = 10
        elif self.optimizer_method == 'COBYLA':
            options['maxiter'] = 80   # Enough iterations to converge
            options['tol'] = 1e-2    # Relaxed tol so it can converge (cost is noisy)
            options['rhobeg'] = 1.0   # Larger step to escape flat regions faster

        # Run Optimization
        result = minimize(
            wrapped_objective,
            initial_guess,
            method=self.optimizer_method,
            bounds=run_bounds,
            constraints=cons,
            callback=callback,
            options=options
        )
        
        optimal_segments = result.x
        next_T_supply = optimal_segments[0]
        
        # Update internal state
        self.prev_T_supply = next_T_supply
        
        # Cost displayed is scaled (÷1000); raw cost ≈ result.fun * 1000
        print(f"[{datetime.datetime.now()}] MPC Result: Success={result.success} | Final Cost={result.fun:.4f} (scaled) | Next T_supply={next_T_supply:.2f}°C")
        print(f"Segments: {['%.2f' % t for t in optimal_segments]}\n")
        
        return np.array([next_T_supply])
