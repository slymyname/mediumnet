
import time
import numpy as np
import matplotlib.pyplot as plt
import datetime
from StaticData import StaticData
from ProgramModes import ProgramModes
from hydraulicMesh import hydraulicMesh
from TimeSeries import TimeSeries
from LoadMeasValues import LoadMeasValues

def run_simulation(mode_name, duration_hours=24):
    """
    Runs the simulation for a specific mode and returns the results.
    """
    print(f"\n--- Starting Simulation Mode: {mode_name} ---")
    
    # 1. Setup Modes
    pm = ProgramModes()
    pm.SystemMode = 'TimeSeries'
    pm.MeasurementMode = 'ideal'
    pm.TempratureCalculationMode = 'dynamic'
    pm.TemperatureDynamicMode = mode_name # 'ImplicitUpwind2' or 'GNN'
    pm.HeatLossMode = 'Norm'
    pm.HeatLossNextPipe = 'No'
    pm.TInput = 'None' # Use default Tsupply or Optimizer
    pm.TsupplyMode = 'Default' 
    pm.Optimize = 'No' # Disable optimizer for pure dynamic comparison
    pm.PowerInput = 'None' # Missing attribute fix
    pm.ExportPINNData = 'No' # Missing attribute fix
    pm.SimulationEngine = 'FOM' # Both use FOM engine logic (TimeSeries.py)
    
    # Set Duration
    pm.startTime = datetime.datetime(2024, 1, 1, 0, 0, 0)
    pm.endTime = pm.startTime + datetime.timedelta(hours=duration_hours)
    
    # 2. Load Data
    sd = StaticData()
    sd.readData(pm)
    sd.convertAllData()
    
    # 3. Setup Mesh
    mesh = hydraulicMesh()
    mesh.MeshPrep(sd)
    
    # 4. Initialize Engine
    sim = TimeSeries(sd, mesh, pm)
    sim.calcThermalResistanceVertical(sd)
    sim.datestart(pm)
    
    lmv = LoadMeasValues()
    
    # 5. Run Loop
    history = {
        'timestamps': [],
        'T_nodes': [],    # Temperature at all nodes
        'T_supply_in': [] # What we put in
    }
    
    start_real_time = time.time()
    
    # Initial Stationay Step
    Tsupply = np.array([120.0])
    sim.timestepStationary(sd, mesh, pm, lmv, Tsupply, False)
    
    while sim.datetimeStationary[-1] < pm.endTime:
        # Stationary/Hydraulic Step
        while sim.datetimeDynamic[-1] < sim.datetimeStationary[-1] + sim.time_change_stationary:
            # Dynamic Thermal Step
            sim.timestepDynamic(sd, pm, Tsupply)
            
            # Record Data (at every dynamic step)
            history['timestamps'].append(sim.datetimeDynamic[-1])
            history['T_nodes'].append(sim.T.copy())
            history['T_supply_in'].append(Tsupply[0])
            
        # Update Hydraulic (Stationary)
        # For comparison, we keep Tsupply constant or simple pattern to avoid optimizer noise
        sim.timestepStationary(sd, mesh, pm, lmv, Tsupply, True)
        
    end_real_time = time.time()
    duration = end_real_time - start_real_time
    
    print(f"--- Mode {mode_name} Finished. Time: {duration:.4f}s ---")
    
    return history, duration

def compare_results():
    # Run Both
    fom_hist, fom_time = run_simulation('ImplicitUpwind2', duration_hours=6)
    gnn_hist, gnn_time = run_simulation('GNN', duration_hours=6)
    
    # Convert to Numpy for easier math
    T_fom = np.array(fom_hist['T_nodes']) # [Steps, Nodes]
    T_gnn = np.array(gnn_hist['T_nodes']) # [Steps, Nodes]
    
    # Ensure lengths match (they should if timesteps are deterministic)
    min_len = min(len(T_fom), len(T_gnn))
    T_fom = T_fom[:min_len]
    T_gnn = T_gnn[:min_len]
    timestamps = fom_hist['timestamps'][:min_len]
    
    # Calculate Error
    abs_error = np.abs(T_fom - T_gnn)
    mae_global = np.mean(abs_error)
    max_error_global = np.max(abs_error)
    rmse_global = np.sqrt(np.mean((T_fom - T_gnn)**2))
    
    print("\n--- COMPARISON REPORT ---")
    print(f"Simulation Steps: {min_len}")
    print(f"FOM Time: {fom_time:.4f}s")
    print(f"GNN Time: {gnn_time:.4f}s")
    print(f"Speedup: {fom_time / gnn_time:.2f}x")
    print("-" * 30)
    print(f"Global MAE:  {mae_global:.4f} °C")
    print(f"Global RMSE: {rmse_global:.4f} °C")
    print(f"Max Error:   {max_error_global:.4f} °C")
    
    # Plotting
    # 1. Critical Node Comparison (e.g., a Return Node or far Consumer)
    # We define a critical node. Usually the last consumer.
    # Let's pick a random consumer node if we don't know the exact ID.
    # Assuming StaticData has 'ruecklauf_consumptionnode'
    # We need to reload static data just to get IDs? Or just pick node 10.
    
    target_node_idx = 5 # Arbitrary node to inspect
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(timestamps, T_fom[:, target_node_idx], label='FOM (ImplicitUpwind2)', linewidth=2)
    plt.plot(timestamps, T_gnn[:, target_node_idx], label='GNN', linestyle='--')
    plt.title(f'Temperature Comparison at Node {target_node_idx}')
    plt.xlabel('Time')
    plt.ylabel('Temperature [°C]')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(timestamps, abs_error[:, target_node_idx], color='red')
    plt.title(f'Absolute Error at Node {target_node_idx}')
    plt.xlabel('Time')
    plt.ylabel('Error [K]')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('comparison_fom_gnn.png')
    print("Comparison plot saved to 'comparison_fom_gnn.png'")
    
    # Histogram of errors
    plt.figure()
    plt.hist(abs_error.flatten(), bins=50, log=True)
    plt.title('Log-Histogram of Temperature Errors (Global)')
    plt.xlabel('Absolute Error [K]')
    plt.ylabel('Count (Log Scale)')
    plt.savefig('error_histogram.png')
    print("Error histogram saved to 'error_histogram.png'")

if __name__ == "__main__":
    compare_results()
