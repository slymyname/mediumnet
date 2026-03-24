# -*- coding: utf-8 -*-
"""
Created on Mon Feb 19 14:57:46 2024

@author: sander
"""
import time
import datetime
import os # Ensure os is imported
import cProfile 
import pstats   
import io       
import json
import ast

import numpy as np
import matplotlib.pyplot as plt
from StaticData import StaticData
import pandas as pd
from ProgramModes import ProgramModes
from hydraulicMesh import hydraulicMesh
from TimeSeries import TimeSeries
from ROMtimeseries import ROMTimeSeries # Import ROMTimeSeries
from LoadMeasValues import LoadMeasValues
from optimize import OptimizeStationary
from PlotResults import PlotResult
from CostModel import CostModel
from MPC import MPCController

# Project root (reliable output paths even if cwd differs when running Main.py)
_MAIN_DIR = os.path.dirname(os.path.abspath(__file__))


def save_mpc_tsupply_collected_to_file(collected, tsupply_mode, label=""):
    """
    Write MPC T_supply series to simulation_output/ next to this script.
    Called from finally() after the dynamic loop so a later error (e.g. PINN/CSV/plot)
    does not skip the save. Uses paths relative to this file, not the process cwd.
    """
    if tsupply_mode != "MPC":
        return False
    if not collected:
        print(
            f"[{datetime.datetime.now()}] INFO: MPC mode but no T_supply values collected "
            f"(mpc_controller ran zero steps?) — skipping mpc_optimized_tsupply_values export."
        )
        return False
    out_dir = os.path.join(_MAIN_DIR, "simulation_output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        print(f"[{datetime.datetime.now()}] WARNING: Could not create {out_dir}: {e}")
        return False
    mpc_tsupply_path = os.path.join(out_dir, "mpc_optimized_tsupply_values.txt")
    try:
        vals = np.asarray(collected, dtype=float).reshape(-1).tolist()
        # Same layout as `custom_tsupply_values` in Main.py (multiline list, paste-ready)
        per_line = 5
        assign = "custom_tsupply_values = "
        cont_indent = " " * (len(assign) + 1)  # align with first digit after '[' (25 spaces)
        lines_out = [
            "# MPC optimized T_supply [°C] per stationary step — copy into Main.py or use CUSTOM_TSUPPLY_FROM_FILE\n"
        ]
        if not vals:
            lines_out.append(assign + "[]\n")
        else:
            chunks = [vals[i : i + per_line] for i in range(0, len(vals), per_line)]
            first = chunks[0]
            head = assign + "[" + ", ".join(f"{x:.8f}" for x in first)
            if len(chunks) == 1:
                lines_out.append(head + "]\n")
            else:
                lines_out.append(head + ",\n")
                for j, chunk in enumerate(chunks[1:], start=1):
                    body = cont_indent + ", ".join(f"{x:.8f}" for x in chunk)
                    if j == len(chunks) - 1:
                        lines_out.append(body + "]\n")
                    else:
                        lines_out.append(body + ",\n")
        with open(mpc_tsupply_path, "w", encoding="utf-8") as f:
            f.writelines(lines_out)
        tag = f" {label}" if label else ""
        print(
            f"[{datetime.datetime.now()}] Saved MPC T_supply as custom_tsupply_values ({len(collected)} values){tag} → {mpc_tsupply_path}"
        )
        return True
    except OSError as e:
        print(f"[{datetime.datetime.now()}] WARNING: Could not write MPC T_supply file: {e}")
        return False


# Create a profiler object
profiler = cProfile.Profile()

start_time = time.time()

ProgramModes=ProgramModes()
ProgramModes.SystemMode='TimeSeries'
ProgramModes.MeasurementMode='ideal'
ProgramModes.TempratureCalculationMode='dynamic' # 'dynamic' or 'stationary'
ProgramModes.TemperatureDynamicMode='GNN'   # GNN; ImplicitUpwind2
ProgramModes.HeatLossMode='Norm' # 'simple' , 'Norm' and 'EMCM'
ProgramModes.HeatLossNextPipe='No' #'Yes' or 'No' 
ProgramModes.randomConsumerMode='default' # 'Gauss'
ProgramModes.PowerInput='None' #for Measurement Values 'None' 'Q' and 'm' 
ProgramModes.TsupplyMode = 'Custom'  # 'Default', 'BenchmarkReplay', 'Custom', or 'MPC' (dynamic + CostModel + MPCController)

# FOM snapshot generation
ProgramModes.TInput='None' # Optimizer determines Tsupply
# For TsupplyMode=='MPC', set Optimize='No' (MPC replaces supply optimization). Optimize='Yes' is for stationary SLSQP only.
ProgramModes.Optimize='No'
ProgramModes.SimulationEngine = 'FOM' # Set to FOM for the first benchmark run
# PINN Data Generation
ProgramModes.ExportPINNData = 'No' # 'Yes' to export training data for GNN, 'No' to skip

ProgramModes.SnapshotGeneration='No' # This flag is not used by current snapshot logic
ProgramModes.EnableSnapshotSaving = False #snapshots are saved for comparison
ProgramModes.startTime=datetime.datetime(2022, 7, 1, 0, 0, 0, 0) #change startdate
ProgramModes.endTime=datetime.datetime(2022,7, 2, 0, 0,0, 0) 

# --- MPC / gas hub prices (same folder as Main.py) ---
_MAIN_DIR = os.path.dirname(os.path.abspath(__file__))
GAS_PRICE_CSV = os.path.join(_MAIN_DIR, "2025_01_13_en_tsiny_haz_yevropeiski_khaby_spot.csv")
MPC_WARMUP_HOURS = 24  # 0 = skip warm-up (pre-run before startTime to settle thermal state)
MPC_INITIAL_T_SUPPLY = 100.0
# Single constant T_supply [°C] for TsupplyMode == 'Default' only (must be a float, not a list).
# Time-varying profiles → use TsupplyMode='Custom' with custom_tsupply_values or mpc_optimized_tsupply_values.txt
DEFAULT_T_SUPPLY = 120
MPC_HORIZON_HOURS = 12
MPC_CONTROL_STEP_MINUTES = 15
MPC_OPTIMIZER = "COBYLA"  # "COBYLA" or "SLSQP" — COBYLA often better with noisy GNN objective

StaticData=StaticData()
StaticData.readData(ProgramModes)
StaticData.convertAllData()

hydraulic_mesh_start_time = time.time()
hydraulicMesh=hydraulicMesh()
hydraulicMesh.MeshPrep(StaticData)
hydraulic_mesh_end_time = time.time()

# Conditional instantiation based on SimulationEngine
if ProgramModes.SimulationEngine == 'ROM':
    print("\n[[ INFO ]] Initializing ROMTimeSeries Engine...")
    SimEngine = ROMTimeSeries(StaticData, hydraulicMesh, ProgramModes)
elif ProgramModes.SimulationEngine == 'FOM':
    print("\n[[ INFO ]] Initializing TimeSeries Engine (FOM)...")
    SimEngine = TimeSeries(StaticData, hydraulicMesh, ProgramModes)
else:
    raise ValueError(f"Unknown SimulationEngine: {ProgramModes.SimulationEngine}")

SimEngine.calcThermalResistanceVertical(StaticData)
SimEngine.datestart(ProgramModes)

LoadMeasValues=LoadMeasValues()
# This section is for ROM, so it won't load Tsupply snapshots when Engine is FOM
loaded_fom_tsupply_values = None
fom_tsupply_idx = 0
using_fom_tsupply_snapshots = False

if ProgramModes.SimulationEngine == 'ROM': 
    tsupply_snapshot_path = os.path.join('fom_snapshots', 'fom_tsupply_snapshots.npy')
    try:
        loaded_fom_tsupply_values = np.load(tsupply_snapshot_path)
        if loaded_fom_tsupply_values.ndim > 1:
            loaded_fom_tsupply_values = loaded_fom_tsupply_values.flatten()
        if loaded_fom_tsupply_values.size > 0:
            using_fom_tsupply_snapshots = True
            print(f"[{datetime.datetime.now()}] INFO: Successfully loaded FOM Tsupply snapshots from {tsupply_snapshot_path} for ROM run. Shape: {loaded_fom_tsupply_values.shape}")
        else:
            print(f"[{datetime.datetime.now()}] WARNING: FOM Tsupply snapshot file {tsupply_snapshot_path} is empty. ROM will not use Tsupply snapshots.")
    except FileNotFoundError:
        print(f"[{datetime.datetime.now()}] WARNING: FOM Tsupply snapshot file not found at {tsupply_snapshot_path}. ROM will not use Tsupply snapshots.")
    except Exception as e:
        print(f"[{datetime.datetime.now()}] WARNING: Error loading FOM Tsupply snapshot file {tsupply_snapshot_path}: {e}. ROM will not use Tsupply snapshots.")



# Custom T_supply profile for TsupplyMode == 'Custom'
# ---------------------------------------------------------------------------
# After an MPC run, T_supply is written like Main.py `custom_tsupply_values = [ ... ]` to:
#   simulation_output/mpc_optimized_tsupply_values.txt
# Load in Custom mode via CUSTOM_TSUPPLY_FROM_FILE (overrides inline list).
CUSTOM_TSUPPLY_FROM_FILE = None  # e.g. os.path.join(_MAIN_DIR, 'simulation_output', 'mpc_optimized_tsupply_values.txt')


def _load_tsupply_list_from_mpc_export(path):
    """Load MPC .txt: plain numeric array (np.loadtxt), or legacy `custom_tsupply_values = [...]` block."""
    try:
        arr = np.loadtxt(path, comments="#", ndmin=1)
        out = np.asarray(arr, dtype=float).ravel().tolist()
        if out:
            return out
    except Exception:
        pass
    with open(path, encoding="utf-8") as f:
        text = f.read()
    body = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))
    i0 = body.find("[")
    i1 = body.rfind("]")
    if i0 < 0 or i1 <= i0:
        raise ValueError(f"No numeric array or Python list found in {path}")
    return ast.literal_eval(body[i0 : i1 + 1])


# Define your custom Tsupply values here (used if Custom mode and no file / file missing).
custom_tsupply_values = [99.04928427, 98.19931137, 98.24377961, 97.00967148, 95.76901843,
                         94.76671265, 93.52724051, 92.30709981, 91.08920835, 89.85199683,
                         88.62045878, 87.42080645, 86.20607835, 85.07552417, 83.87291849,
                         82.65960405, 81.42358344, 80.19287479, 80.00000000, 80.00000000,
                         80.00875906, 80.00133850, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.02209715, 80.00402332, 80.00368008,
                         80.00179063, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.01000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00569430, 80.00250493,
                         80.00352509, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00168907, 80.00888903,
                         82.46897558, 85.90386636, 89.75021933, 94.30314830, 98.15753078,
                         99.87769513, 103.22689566, 104.46375479, 105.71352114, 107.08492959,
                         108.30651231, 109.22550312, 109.79168922, 110.10172469, 109.98518464,
                         110.00000000, 110.00000000, 108.86192891, 110.00000000, 109.93750000,
                         109.98500000, 109.96875000, 110.00000000, 108.72934574, 107.48093209,
                         102.02872100, 96.74644098, 95.49653575, 95.00000000, 95.00000000,
                         95.00000000, 95.00000000, 95.00000000, 95.00000000, 93.73996104,
                         90.95767916, 90]
#Custom Tsupply Profile Definition 

#Benchmark Tsupply Profile Loading 
benchmark_tsupply_values = None
benchmark_idx = 0
#using_benchmark_tsupply = False
if ProgramModes.TsupplyMode == 'BenchmarkReplay':
    benchmark_profile_path = os.path.join('fom_snapshots', 'fom_tsupply_snapshots.npy')
    try:
        benchmark_tsupply_values = np.load(benchmark_profile_path)
        if benchmark_tsupply_values.ndim > 1:
            benchmark_tsupply_values = benchmark_tsupply_values.flatten()
        if benchmark_tsupply_values.size > 0:
            #using_benchmark_tsupply = True
            print(f"[{datetime.datetime.now()}] INFO: Successfully loaded FOM Tsupply snapshots from {benchmark_profile_path} for BenchmarkReplay. Shape: {benchmark_tsupply_values.shape}")
        else:
            print(f"[{datetime.datetime.now()}] CRITICAL: FOM Tsupply snapshot file {benchmark_profile_path} is empty. Exiting.")
            exit()
    except FileNotFoundError:
        print(f"[{datetime.datetime.now()}] CRITICAL: FOM Tsupply snapshot file not found at {benchmark_profile_path}. Please run a FOM simulation to generate snapshots first. Exiting.")
        exit()
elif ProgramModes.TsupplyMode == 'Custom':
    profile_list = None
    if CUSTOM_TSUPPLY_FROM_FILE and os.path.isfile(CUSTOM_TSUPPLY_FROM_FILE):
        try:
            profile_list = _load_tsupply_list_from_mpc_export(CUSTOM_TSUPPLY_FROM_FILE)
            print(
                f"[{datetime.datetime.now()}] INFO: Loaded custom T_supply from {CUSTOM_TSUPPLY_FROM_FILE} "
                f"({len(profile_list)} values)."
            )
        except Exception as e:
            print(
                f"[{datetime.datetime.now()}] WARNING: Could not load {CUSTOM_TSUPPLY_FROM_FILE}: {e}. "
                f"Falling back to inline custom_tsupply_values."
            )
    if profile_list is None:
        profile_list = custom_tsupply_values
    if profile_list:
        benchmark_tsupply_values = np.asarray(profile_list, dtype=float).flatten()
        print(
            f"[{datetime.datetime.now()}] INFO: Custom Tsupply profile ready. Shape: {benchmark_tsupply_values.shape}"
        )
    else:
        print(f"[{datetime.datetime.now()}] WARNING: Custom Tsupply profile is empty. Continuing with default Tsupply behavior.")

# END: Benchmark Tsupply Profile Loading 
elif ProgramModes.TsupplyMode == 'Default':
    Tsupply_current_step_value = np.array([DEFAULT_T_SUPPLY])
    print(f"[{datetime.datetime.now()}] INFO: Using default Tsupply value: {Tsupply_current_step_value}")
elif ProgramModes.TsupplyMode == 'MPC':
    Tsupply_current_step_value = np.array([MPC_INITIAL_T_SUPPLY])
    print(
        f"[{datetime.datetime.now()}] INFO: TsupplyMode=MPC — initial T_supply guess {Tsupply_current_step_value} "
        f"(optimized each stationary step in dynamic run)."
    )

if not(ProgramModes.PowerInput=='None' and ProgramModes.TInput=='None'):
    LoadMeasValues.loadmat(SimEngine.datetimeStationary)

# Stationary SLSQP optimizer (not used when TsupplyMode=='MPC')
if ProgramModes.Optimize == 'Yes' and ProgramModes.TsupplyMode != 'MPC':
    Optimize = OptimizeStationary()
    print(f"[{datetime.datetime.now()}] INFO: OptimizeStationary is ENABLED.")
else:
    Optimize = None
    print(f"[{datetime.datetime.now()}] INFO: OptimizeStationary is DISABLED (use TsupplyMode='MPC' for dynamic MPC).")

PlotResult=PlotResult(ProgramModes)

LoadMeasValues.TemperatureOutside(r'prm/produkt_tu_stunde_19970701_20231231_03379.txt')

# MPC: gas (CSV TTF) + electricity (DE-LU API) — only for dynamic + TsupplyMode MPC
mpc_controller = None
initial_tsupply = MPC_INITIAL_T_SUPPLY
if ProgramModes.TempratureCalculationMode == 'dynamic' and ProgramModes.TsupplyMode == 'MPC':
    print(f"[{datetime.datetime.now()}] Initializing MPC (gas CSV + electricity API)...")
    cost_gas = None
    cost_elec = None
    if os.path.isfile(GAS_PRICE_CSV):
        try:
            cost_gas = CostModel(mode="gas", gas_csv_path=GAS_PRICE_CSV)
            cost_gas.fetch_prices(
                ProgramModes.startTime,
                ProgramModes.endTime + datetime.timedelta(days=1),
                hub_name="TTF",
                country="Netherlands",
            )
            print(
                f"[{datetime.datetime.now()}] CostModel gas: TTF NL — {len(cost_gas.df_prices)} rows "
                f"({os.path.basename(GAS_PRICE_CSV)})."
            )
        except Exception as e:
            print(f"[{datetime.datetime.now()}] WARNING: Gas CSV load failed ({e}). MPC uses fallback gas EUR/MWh.")
            cost_gas = None
    else:
        print(f"[{datetime.datetime.now()}] WARNING: Missing {GAS_PRICE_CSV}. MPC uses fallback gas EUR/MWh.")
    cost_elec = CostModel(mode="electricity", zone="DE-LU")
    try:
        cost_elec.fetch_prices(
            ProgramModes.startTime.date(),
            ProgramModes.endTime.date() + datetime.timedelta(days=1),
        )
        print(f"[{datetime.datetime.now()}] CostModel electricity: DE-LU API — {len(cost_elec.df_prices)} rows.")
    except Exception as e:
        print(f"[{datetime.datetime.now()}] WARNING: Electricity API failed ({e}). MPC uses fallback pump price.")
        cost_elec.df_prices = pd.DataFrame()
    mpc_controller = MPCController(
        cost_gas,
        cost_elec if not cost_elec.df_prices.empty else None,
        horizon_hours=MPC_HORIZON_HOURS,
        control_step_minutes=MPC_CONTROL_STEP_MINUTES,
        optimizer_method=MPC_OPTIMIZER,
        initial_t_supply=float(initial_tsupply),
    )
    print(f"[{datetime.datetime.now()}] MPCController ready | horizon={MPC_HORIZON_HOURS}h | optimizer={MPC_OPTIMIZER}.")

initialization_end_time = time.time()

#Snapshot Collection Setup  
# THIS IS THE CORRECTED LOGIC
if ProgramModes.SimulationEngine == 'ROM':
    snapshot_dir = 'rom_snapshots'
    if ProgramModes.EnableSnapshotSaving:
        print(f"[[ INFO ]] ROM snapshots will be saved to: {snapshot_dir}")
    else:
        print(f"[[ INFO ]] ROM run: Snapshot saving is DISABLED for this run.")
elif ProgramModes.SimulationEngine == 'FOM':
    # Special case for benchmark runs if needed, otherwise default to fom_snapshots
    if ProgramModes.TsupplyMode == 'BenchmarkReplay':
        snapshot_dir = 'benchmark_fom_output'
        if ProgramModes.EnableSnapshotSaving:
            print(f"[[ INFO ]] BENCHMARK MODE: FOM snapshots will be saved to: {snapshot_dir}")
    elif ProgramModes.TsupplyMode == 'MPC':
        snapshot_dir = 'fom_snapshots'
        if ProgramModes.EnableSnapshotSaving:
            print(f"[[ INFO ]] MPC run: FOM snapshots -> {snapshot_dir}")
    else:
        snapshot_dir = 'fom_snapshots' # Default FOM snapshots go here
        if ProgramModes.EnableSnapshotSaving:
            print(f"[[ INFO ]] FOM snapshots will be saved to: {snapshot_dir} (will overwrite existing if any)")
        else:
            print(f"[[ INFO ]] FOM run: Snapshot saving is DISABLED. Existing fom_snapshots will NOT be overwritten.")
else:
    snapshot_dir = 'unknown_engine_snapshots' 
    print(f"[[ WARNING ]] Unknown simulation engine for snapshot directory: {snapshot_dir}")

if not os.path.exists(snapshot_dir):
    os.makedirs(snapshot_dir)
    print(f"Created directory: {snapshot_dir}")

current_T_snapshots = []
current_rho_nodes_snapshots = []
current_cp_nodes_snapshots = []
current_viscosity_nodes_snapshots = []
current_heat_losses_snapshots = [] 
current_q_loss_pipe_snapshots = [] 
current_t_out_snapshots = []
current_tsupply_snapshots = [] # This will capture the optimized Tsupply
current_datetime_snapshots = []
# End Snapshot Collection Setup 

# Initial Tsupply for the very first step (or if optimizer is off)
if ProgramModes.TsupplyMode == 'MPC':
    Tsupply_current_step_value = np.array([MPC_INITIAL_T_SUPPLY])
elif ProgramModes.TsupplyMode == 'Default':
    Tsupply_current_step_value = np.array([DEFAULT_T_SUPPLY])
elif ProgramModes.TsupplyMode in ('BenchmarkReplay', 'Custom'):
    if benchmark_tsupply_values is not None and len(benchmark_tsupply_values) > 0:
        Tsupply_current_step_value = np.array([float(np.ravel(benchmark_tsupply_values)[0])])
    else:
        Tsupply_current_step_value = np.array([DEFAULT_T_SUPPLY])
        print(
            f"[{datetime.datetime.now()}] WARNING: No benchmark/custom T_supply profile — "
            f"using DEFAULT_T_SUPPLY={DEFAULT_T_SUPPLY}°C for initial guess."
        )
else:
    Tsupply_current_step_value = np.array([120.0])
print(f"[{datetime.datetime.now()}] Initial Tsupply guess for first step: {Tsupply_current_step_value}")
Tsupply_default_fallback = DEFAULT_T_SUPPLY

mpc_tsupply_collected = []
did_mpc_warmup = False
dynamic_temp_calc_total_time = 0

# Optional warm-up: run dynamics before startTime so the main window does not start from cold state
if (
    ProgramModes.TempratureCalculationMode == 'dynamic'
    and ProgramModes.TsupplyMode == 'MPC'
    and MPC_WARMUP_HOURS > 0
):
    print(f"\n[{datetime.datetime.now()}] --- WARM-UP ({MPC_WARMUP_HOURS} h before startTime) ---")
    warmup_start = ProgramModes.startTime - datetime.timedelta(hours=MPC_WARMUP_HOURS)
    SimEngine.datetimeStationary = [warmup_start]
    SimEngine.datetimeDynamic = [warmup_start]
    T_warmup = np.array([MPC_INITIAL_T_SUPPLY])
    SimEngine.timestepStationary(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues, T_warmup, False)
    while SimEngine.datetimeStationary[-1] < ProgramModes.startTime:
        print(f"[{datetime.datetime.now()}] WARM-UP: {SimEngine.datetimeStationary[-1]}")
        LoadMeasValues.updateTout(SimEngine, ProgramModes)
        if not (ProgramModes.PowerInput == 'None' and ProgramModes.TInput == 'None'):
            LoadMeasValues.loadmat(SimEngine.datetimeStationary)
        SimEngine.timestepDynamicHydraulic(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues)
        while SimEngine.datetimeDynamic[-1] < SimEngine.datetimeStationary[-1] + SimEngine.time_change_stationary:
            if ProgramModes.TInput == 'Yes':
                try:
                    T_warmup = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])])
                except Exception:
                    T_warmup = np.array([MPC_INITIAL_T_SUPPLY])
            if ProgramModes.TemperatureDynamicMode == 'GNN':
                SimEngine.W = abs(
                    np.concatenate(
                        (SimEngine.m_i, SimEngine.m_p, SimEngine.m_consumer, np.atleast_1d(SimEngine.m_supply)),
                        axis=0,
                    )
                ) * np.concatenate(
                    (SimEngine.cp, SimEngine.cp_Pumps, SimEngine.cp_consumer, np.atleast_1d(SimEngine.cp_Supply)),
                    axis=0,
                )
            SimEngine.timestepDynamic(StaticData, ProgramModes, T_warmup)
    did_mpc_warmup = True
    print(f"[{datetime.datetime.now()}] --- WARM-UP COMPLETE (state at {ProgramModes.startTime}) ---\n")

simulation_start_time = time.time()
if ProgramModes.TempratureCalculationMode=='default' or ProgramModes.TempratureCalculationMode=='stationary':
    snapshot_status_message = "ENABLED" if ProgramModes.EnableSnapshotSaving else "DISABLED"
    print("\n[{datetime.datetime.now()}] Starting stationary simulation loop for {ProgramModes.SimulationEngine} (snapshot collection {snapshot_status_message})...")
    
    # profiler.enable() # Commented out global profiling

    while SimEngine.datetimeStationary[-1]<ProgramModes.endTime:
        print(f"\n[{datetime.datetime.now()}] --- Main Timestep Start: {SimEngine.datetimeStationary[-1]} ({ProgramModes.SimulationEngine}) ---")
        
        LoadMeasValues.updateTout(SimEngine, ProgramModes)
        print(f"[{datetime.datetime.now()}] Updated T_out: {SimEngine.T_out:.2f}°C")
        
        # Determine Tsupply for the current step
        if ProgramModes.TsupplyMode == 'BenchmarkReplay':
            if benchmark_idx < len(benchmark_tsupply_values):
                Tsupply_current_step_value = np.array([benchmark_tsupply_values[benchmark_idx]])
                benchmark_idx += 1
            else:
                # Fallback when benchmark values are exhausted
                Tsupply_current_step_value = np.array([120.0])
                print(f"[{datetime.datetime.now()}] BENCHMARK Tsupply profile exhausted, defaulting to 120.0°C")
            print(f"[{datetime.datetime.now()}] BENCHMARK using Tsupply from profile: {Tsupply_current_step_value[0]:.2f}°C")
        
        elif ProgramModes.TsupplyMode == 'Custom':
            if benchmark_idx < len(benchmark_tsupply_values):
                Tsupply_current_step_value = np.array([benchmark_tsupply_values[benchmark_idx]])
                benchmark_idx += 1
            else:
                Tsupply_current_step_value = np.array([120.0]) # Fallback
                print(f"[{datetime.datetime.now()}] CUSTOM Tsupply profile exhausted, defaulting to 120.0°C")
            print(f"[{datetime.datetime.now()}] CUSTOM using Tsupply from profile: {Tsupply_current_step_value[0]:.2f}°C")

        elif ProgramModes.TsupplyMode == 'Default':
            Tsupply_current_step_value = np.array([DEFAULT_T_SUPPLY])
            # This print is for clarity, though it can be verbose
            # print(f"[{datetime.datetime.now()}] DEFAULT using fixed Tsupply: {Tsupply_current_step_value[0]:.2f}°C")

        # Optimizer logic is now separate and can override the Tsupply from the modes above
        if ProgramModes.Optimize == 'Yes' and Optimize is not None:
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} Optimizer input Tsupply: {Tsupply_current_step_value}")
            Tsupply_optimized = Optimize.optimize(Tsupply_current_step_value, StaticData, SimEngine, hydraulicMesh, ProgramModes, LoadMeasValues)
            Tsupply_current_step_value = Tsupply_optimized # Update for this step
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} Optimizer output Tsupply: {Tsupply_current_step_value}")
        
        # Fallback for non-optimized measurement input (legacy)
        elif ProgramModes.TInput == 'Yes':
            Tsupply_from_meas = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeStationary[-1])])
            if Tsupply_from_meas.ndim > 1: Tsupply_from_meas = Tsupply_from_meas.flatten()
            Tsupply_current_step_value = Tsupply_from_meas
            print(f"[{datetime.datetime.now()}] Tsupply from measurements: {Tsupply_current_step_value}")

        print(f"[{datetime.datetime.now()}] Using Tsupply for timestepStationary: {Tsupply_current_step_value}")
        SimEngine.timestepStationary(StaticData,hydraulicMesh,ProgramModes,LoadMeasValues, Tsupply_current_step_value,True)
        
        PlotResult.T.append(SimEngine.T)
        PlotResult.m_i.append(SimEngine.m_i)
        PlotResult.p.append(SimEngine.p)
        PlotResult.m_consumer.append(SimEngine.m_consumer)
        PlotResult.HL1.append(SimEngine.HeatLoses) 
        PlotResult.PumpPower.append(SimEngine.hydraulicPower)

        
        if ProgramModes.EnableSnapshotSaving: 
            current_datetime_snapshots.append(SimEngine.datetimeStationary[-1])
            current_T_snapshots.append(SimEngine.T.copy())
            current_rho_nodes_snapshots.append(SimEngine.rho_Nodes.copy())
            current_cp_nodes_snapshots.append(SimEngine.cp_Nodes.copy())
            current_viscosity_nodes_snapshots.append(SimEngine.viscosity_Nodes.copy())
            current_heat_losses_snapshots.append(np.sum(SimEngine.Q_loss_Pipe)) 
            current_q_loss_pipe_snapshots.append(SimEngine.Q_loss_Pipe.copy()) 
            current_t_out_snapshots.append(SimEngine.T_out)
            current_tsupply_snapshots.append(Tsupply_current_step_value.copy()) # Save the Tsupply used for this step
        
        print(f"[{datetime.datetime.now()}] --- Main Timestep End: {SimEngine.datetimeStationary[-1]} ({ProgramModes.SimulationEngine}) ---")

    profiler.disable() 

elif ProgramModes.TempratureCalculationMode=='dynamic':
    print(f"[{datetime.datetime.now()}] Starting dynamic simulation setup ({ProgramModes.SimulationEngine})...")
    if ProgramModes.TsupplyMode == 'MPC' and mpc_controller is None:
        raise RuntimeError(
            "ProgramModes.TsupplyMode is 'MPC' but mpc_controller was not initialized "
            "(expected dynamic + MPC block after TemperatureOutside)."
        )

    # List to collect data for PINN training
    pinn_data_list = []

    LoadMeasValues.updateTout(SimEngine, ProgramModes)

    if ProgramModes.TsupplyMode == 'MPC':
        Tsupply = np.array([MPC_INITIAL_T_SUPPLY])
    elif ProgramModes.TsupplyMode in ('BenchmarkReplay', 'Custom'):
        if benchmark_tsupply_values is not None and len(benchmark_tsupply_values) > 0:
            Tsupply = np.array([benchmark_tsupply_values[0]])
        else:
            Tsupply = np.array([120.0])
    elif ProgramModes.TsupplyMode == 'Default':
        Tsupply = np.array([DEFAULT_T_SUPPLY])
    elif ProgramModes.TInput == 'Yes':
        Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeStationary[-1])])
    else:
        Tsupply = np.array([120.0])

    # Initial hydraulic/thermal coupling (skip if warm-up already advanced the engine to startTime)
    if not did_mpc_warmup:
        SimEngine.timestepStationary(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues, Tsupply, False)

    PlotResult.m_i.append(SimEngine.m_i.copy())
    PlotResult.p.append(SimEngine.p.copy())
    PlotResult.T_s.append(SimEngine.T.copy())
    PlotResult.HL1.append(SimEngine.HeatLoses)
    PlotResult.PumpPower.append(SimEngine.hydraulicPower)
    PlotResult.m_consumer.append(SimEngine.m_consumer.copy())

    dynamic_step_counter = 0
    if ProgramModes.TsupplyMode in ('BenchmarkReplay', 'Custom') and benchmark_tsupply_values is not None:
        benchmark_idx = 1  # index 0 was used for initial timestepStationary above
    else:
        benchmark_idx = 0
    total_stationary_steps = max(
        1,
        int(
            (ProgramModes.endTime - ProgramModes.startTime).total_seconds()
            / (ProgramModes.stationaryTimeStep * 60)
        ),
    )
    stationary_step_idx = 0

    try:
        while SimEngine.datetimeStationary[-1] < ProgramModes.endTime:
            stationary_step_idx += 1
            if ProgramModes.TsupplyMode == 'MPC' and mpc_controller is not None:
                print(
                    f"[{datetime.datetime.now()}] MPC step {stationary_step_idx}/{total_stationary_steps} | "
                    f"t = {SimEngine.datetimeStationary[-1]}"
                )
                Tsupply = mpc_controller.optimize(
                    SimEngine, StaticData, hydraulicMesh, ProgramModes, LoadMeasValues
                )
                mpc_tsupply_collected.append(float(np.ravel(Tsupply)[0]))
                print(
                    f"[{datetime.datetime.now()}] MPC T_supply = {float(np.ravel(Tsupply)[0]):.3f} °C "
                    f"(window {SimEngine.datetimeStationary[-1]})"
                )
            elif ProgramModes.TsupplyMode in ('BenchmarkReplay', 'Custom'):
                if benchmark_tsupply_values is not None and benchmark_idx < len(benchmark_tsupply_values):
                    Tsupply = np.array([benchmark_tsupply_values[benchmark_idx]])
                    benchmark_idx += 1
                else:
                    Tsupply = np.array([120.0])
                    print(f"[{datetime.datetime.now()}] {ProgramModes.TsupplyMode} profile exhausted → 120 °C")
                print(f"[{datetime.datetime.now()}] {ProgramModes.TsupplyMode} T_supply = {float(Tsupply[0]):.2f} °C")
            elif ProgramModes.TsupplyMode == 'Default':
                Tsupply = np.array([DEFAULT_T_SUPPLY])
            elif ProgramModes.TInput == 'Yes':
                Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeStationary[-1])])

            while SimEngine.datetimeDynamic[-1] < SimEngine.datetimeStationary[-1] + SimEngine.time_change_stationary:
                if ProgramModes.TInput == 'Yes' and not (
                    ProgramModes.TsupplyMode == 'MPC' and mpc_controller is not None
                ):
                    Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])])

                if ProgramModes.TemperatureDynamicMode == 'GNN':
                    SimEngine.W = abs(
                        np.concatenate(
                            (SimEngine.m_i, SimEngine.m_p, SimEngine.m_consumer, np.atleast_1d(SimEngine.m_supply)),
                            axis=0,
                        )
                    ) * np.concatenate(
                        (SimEngine.cp, SimEngine.cp_Pumps, SimEngine.cp_consumer, np.atleast_1d(SimEngine.cp_Supply)),
                        axis=0,
                    )

                dynamic_step_start_time = time.time()
                profiler.enable() # Start profiling only the dynamic step
                SimEngine.timestepDynamic(StaticData, ProgramModes, Tsupply)
                profiler.disable() # Stop profiling
                dynamic_step_end_time = time.time()
                dynamic_temp_calc_total_time += (dynamic_step_end_time - dynamic_step_start_time)
            
                PlotResult.T.append(SimEngine.T.copy())
            
                current_datetime = SimEngine.datetimeDynamic[-1]
                t_supply_val = Tsupply[0] if isinstance(Tsupply, np.ndarray) else Tsupply
                t_ambient = SimEngine.T_out

                # Collect data for each pipe and its segments
                if ProgramModes.ExportPINNData == 'Yes':
                    for pipe_idx in range(StaticData.nbPipes):
                        velocity = SimEngine.v[pipe_idx]
                        temp_segments = SimEngine.DynamicTemperature.TPipe[pipe_idx]
                        control_length = SimEngine.DynamicTemperature.ControlLength[pipe_idx]
                    
                        if hasattr(temp_segments, '__iter__'):
                            for segment_idx, temp in enumerate(temp_segments):
                                # Calculate relative x position in the pipe
                                x_pos = segment_idx * control_length
                            
                                pinn_data_list.append({
                                    'datetime': current_datetime,
                                    'timestep': dynamic_step_counter,
                                    'pipe_index': pipe_idx,
                                    'x_pos': x_pos,
                                    'temperature': temp,
                                    'velocity': velocity,
                                    'T_ambient': t_ambient,
                                    'T_supply_inlet': t_supply_val
                                })
            
                dynamic_step_counter += 1

            LoadMeasValues.updateTout(SimEngine, ProgramModes)
            if not (ProgramModes.PowerInput == 'None' and ProgramModes.TInput == 'None'):
                LoadMeasValues.loadmat(SimEngine.datetimeStationary)           
            if len(SimEngine.datetimeStationary) > 0:
                if ProgramModes.TInput == 'Yes':
                    Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])]) 
                SimEngine.timestepDynamicHydraulic(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues)
                PlotResult.m_i.append(SimEngine.m_i.copy())
                PlotResult.p.append(SimEngine.p.copy())
                PlotResult.m_consumer.append(SimEngine.m_consumer.copy())
                PlotResult.T_s.append(SimEngine.T.copy())
                PlotResult.HL1.append(SimEngine.HeatLoses)
                PlotResult.PumpPower.append(SimEngine.hydraulicPower)

    finally:
        # Always persist MPC T_supply after the dynamic loop, even if PINN/CSV/plotting fails later
        save_mpc_tsupply_collected_to_file(
            mpc_tsupply_collected,
            ProgramModes.TsupplyMode,
        )

    # Export PINN data using Pandas
    if ProgramModes.ExportPINNData == 'Yes' and pinn_data_list:
        print(f"[{datetime.datetime.now()}] Exporting PINN training data...")
        pinn_df = pd.DataFrame(pinn_data_list)
        pinn_output_dir = 'pinn_training_data'
        if not os.path.exists(pinn_output_dir):
            os.makedirs(pinn_output_dir)
        
        pinn_filename = f"pinn_dynamic_data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pinn_filepath = os.path.join(pinn_output_dir, pinn_filename)
        pinn_df.to_csv(pinn_filepath, index=False)
        print(f"PINN training data exported to {pinn_filepath}")

    def export_dynamic_to_csv(plot_result, num_nodes, datetimes, output_dir='.', filename_prefix='simulation_results_dynamic'):
        """Exports dynamic simulation data to CSV files."""
        import pandas as pd
        import os
        import datetime

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Create a separate summary CSV with network-wide values
        summary_data = []
        num_summary_steps = len(datetimes)
        for i in range(num_summary_steps):
            summary_data.append({
                'datetime': datetimes[i],
                'timestep': i,
                'total_heat_loss_network': plot_result.HL1[i] if i < len(plot_result.HL1) else 'N/A',
                'total_pump_power_network': plot_result.PumpPower[i] if i < len(plot_result.PumpPower) else 'N/A'
            })
        
        # Save summary CSV
        summary_df = pd.DataFrame(summary_data)
        summary_filename = f"{filename_prefix}_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        summary_filepath = os.path.join(output_dir, summary_filename)
        summary_df.to_csv(summary_filepath, index=False)
        print(f"Dynamic network summary exported to {summary_filepath}")

    export_dynamic_to_csv(
        PlotResult,
        StaticData.nbNodes,
        SimEngine.datetimeStationary,
        output_dir=os.path.join(_MAIN_DIR, 'simulation_output'),
    )


            
        
simulation_end_time = time.time()
        
def export_to_csv(plot_result, num_nodes, output_dir='.', filename_prefix='simulation_results'):
    """Exports simulation data to a CSV file.

    Args:
        plot_result (PlotResult): The PlotResult object containing the simulation data.
        num_nodes (int): The number of nodes in the simulation.
        output_dir (str): The directory to save the CSV file in.
        filename_prefix (str): The prefix for the output CSV filename.
    """
    import pandas as pd
    import os

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Prepare data for each time step
    all_data = []
    for i in range(len(plot_result.T)):
        for j in range(num_nodes):
            all_data.append({
                'timestep': i,
                'node_number': j,
                'temperature': plot_result.T[i][j] if i < len(plot_result.T) and j < len(plot_result.T[i]) else 'N/A',
                'pressure': plot_result.p[i][j] if i < len(plot_result.p) and j < len(plot_result.p[i]) else 'N/A',
                'mass_flow': plot_result.m_i[i][j] if i < len(plot_result.m_i) and j < len(plot_result.m_i[i]) else 'N/A'
            })

    # Create a DataFrame and save to CSV
    df = pd.DataFrame(all_data)
    filename = f"{filename_prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    filepath = os.path.join(output_dir, filename)
    df.to_csv(filepath, index=False)
    print(f"Data exported to {filepath}")
    
    # Create a separate summary CSV with network-wide values
    summary_data = []
    for i in range(len(plot_result.T)):
        summary_data.append({
            'timestep': i,
            'total_heat_loss_network': plot_result.HL1[i] if i < len(plot_result.HL1) else 'N/A',
            'total_pump_power_network': plot_result.PumpPower[i] if i < len(plot_result.PumpPower) else 'N/A'
        })
    
    # Save summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_filename = f"{filename_prefix}_network_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_filepath = os.path.join(output_dir, summary_filename)
    summary_df.to_csv(summary_filepath, index=False)
    print(f"Network summary exported to {summary_filepath}")

# Calculate and print execution time breakdown
total_duration = simulation_end_time - start_time
initialization_duration = initialization_end_time - start_time
hydraulic_mesh_duration = hydraulic_mesh_end_time - hydraulic_mesh_start_time
simulation_duration = simulation_end_time - simulation_start_time

print("\n--- Execution Time Breakdown ---")
print(f"Total Initialization:          {initialization_duration:.4f}s")
print(f"  - Hydraulic Mesh Setup:      {hydraulic_mesh_duration:.4f}s")
print(f"Simulation Run Time:           {simulation_duration:.4f}s")
if ProgramModes.TempratureCalculationMode=='dynamic':
    print(f"  - Dynamic Temp Calc:         {dynamic_temp_calc_total_time:.4f}s")
print(f"Total Execution Time:          {total_duration:.4f}s")
print("--------------------------------\n")

# Snapshot Saving (Adjusted for dynamic snapshot_dir) 
if ProgramModes.TempratureCalculationMode=='default' or ProgramModes.TempratureCalculationMode=='stationary':
    if current_datetime_snapshots: # Check if snapshots were collected
        if ProgramModes.EnableSnapshotSaving:
            print(f"\n[{datetime.datetime.now()}] Saving {ProgramModes.SimulationEngine} snapshots to {snapshot_dir}...")
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_datetimes.npy'), np.array(current_datetime_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_T_snapshots.npy'), np.array(current_T_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_rho_nodes_snapshots.npy'), np.array(current_rho_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_cp_nodes_snapshots.npy'), np.array(current_cp_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_viscosity_nodes_snapshots.npy'), np.array(current_viscosity_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_heat_losses_sum_snapshots.npy'), np.array(current_heat_losses_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_q_loss_pipe_snapshots.npy'), np.array(current_q_loss_pipe_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_t_out_snapshots.npy'), np.array(current_t_out_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_tsupply_snapshots.npy'), np.array(current_tsupply_snapshots).T if current_tsupply_snapshots and isinstance(current_tsupply_snapshots[0], np.ndarray) else np.array(current_tsupply_snapshots))
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} snapshots saved to '{snapshot_dir}/' directory.")
        else:
            print(f"\n[{datetime.datetime.now()}] Snapshot saving is DISABLED for {ProgramModes.SimulationEngine} run (EnableSnapshotSaving=False).")
    else:
        print(f"[{datetime.datetime.now()}] No {ProgramModes.SimulationEngine} snapshots collected to save.")
#  End Snapshot Saving 

# Export data to CSV
export_to_csv(PlotResult, StaticData.nbNodes, output_dir=os.path.join(_MAIN_DIR, 'simulation_output'))
    
# Load FOM key data if it exists (for ROM comparison runs)
fom_key_data = None
if ProgramModes.SimulationEngine == 'ROM':
    try:
        with open('fom_key_data.json', 'r') as f:
            fom_key_data = json.load(f)
        print("INFO: Successfully loaded fom_key_data.json for ROM plotting comparison.")
    except FileNotFoundError:
        print("INFO: fom_key_data.json not found. Proceeding with ROM-only data for plotting.")
    except Exception as e:
        print(f"WARNING: Could not load fom_key_data.json. Error: {e}")

PlotResult.plot_combined(SimEngine, StaticData, ProgramModes, fom_key_data=fom_key_data) 
# print(sum(PlotResult.HL1)*ProgramModes.stationaryTimeStep/60*1e-6,'MWh') # HL1 is already sums
total_heat_loss_joules = sum(h_sum * ProgramModes.stationaryTimeStep * 60 for h_sum in PlotResult.HL1 if isinstance(h_sum, (int, float, np.number)))
print(f"Total Heat Loss from PlotResult.HL1: {total_heat_loss_joules * 1e-6 / 3600:.4f} MWh ({ProgramModes.SimulationEngine} run)") # Convert Joules to MWh



print("\n\n--- cProfile Stats ---") 
s = io.StringIO()                  
sortby = pstats.SortKey.CUMULATIVE 
ps = pstats.Stats(profiler, stream=s).sort_stats(sortby) 
ps.print_stats(50) 
print(s.getvalue())                
# profiler.dump_stats(os.path.join(snapshot_dir, 'rom_profile.prof')) 
# print(f"Profiling data saved to {os.path.join(snapshot_dir, 'rom_profile.prof')}") 
