import pandas as pd
import numpy as np
import os
import glob
from StaticData import StaticData
from ProgramModes import ProgramModes

print('loading networkdata...')

# 1. Initialize System Mode so StaticData knows what to read
modes = ProgramModes()
modes.SystemMode = 'TimeSeries'

# 2. Load the Static Data (Topology & Geometry)
static = StaticData()
static.readData(modes)
static.convertAllData()  # This calculates static.Pipes_DN and others

# 3. Create the Pipe Physical Properties Library
# We include Length, Inner Diameter, Roughness, and Nominal Diameter (DN)
pipe_info = pd.DataFrame({
    'pipe_index': np.arange(static.nbPipes),
    'total_pipe_length': static.Pipes_l,
    'diameter_inner': static.Pipes_d,
    'roughness': static.Pipes_k,
    'DN': static.Pipes_DN #insulation directory
})

# 4. Map the complex geometry (Insulation) from the DN keys
# We use the dictionary 'static.pipe_dimensions' to look up values
def get_dim(dn_class, param):
    try:
        if dn_class is None: return np.nan
        return static.pipe_dimensions[dn_class][param]
    except (KeyError, TypeError):
        return np.nan

print("Adding insulation and casing dimensions...")
# Extract specific insulation parameters needed for Heat Loss calculation
pipe_info['d_ins_out'] = pipe_info['DN'].apply(lambda x: get_dim(x, 'd_ins_out')) # Insulation outer diameter
pipe_info['d_cas_out'] = pipe_info['DN'].apply(lambda x: get_dim(x, 'd_cas_out')) # Casing diameter
pipe_info['d_st_out']  = pipe_info['DN'].apply(lambda x: get_dim(x, 'd_st_out'))  # Steel outer diameter

print("Pipe library created. Columns:", pipe_info.columns.tolist())

# 5. Load and Merge with Dynamic Data
list_of_files = glob.glob('pinn_training_data/pinn_dynamic_data_*.csv')
if not list_of_files:
    print('no pinn data file found')
    exit()

latest_file = max(list_of_files, key=os.path.getctime)
print(f"Processing latest file: {latest_file}")

dynamic_df = pd.read_csv(latest_file)

# The "Left Join" - merging physical props into the dynamic steps
# EXPLANATION: This single line copies ALL columns from pipe_info (length, diameter, insulation, etc.)
# into dynamic_df wherever 'pipe_index' matches.
enriched_df = pd.merge(dynamic_df, pipe_info, on='pipe_index', how='left')

# 6. Add Normalized Coordinate (0 to 1) for easier PINN training
enriched_df['x_normalized'] = enriched_df['x_pos'] / enriched_df['total_pipe_length']

# 7. Save
output_path = 'pinn_training_data/final_pinn_training_set.csv'
enriched_df.to_csv(output_path, index=False)

print(f"\nSUCCESS!")
print(f"Total rows processed: {len(enriched_df)}")
print(f"Columns in final dataset: {enriched_df.columns.tolist()}")
print(f"Final training file saved to: {output_path}")
