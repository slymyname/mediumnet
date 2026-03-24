import pandas as pd
import numpy as np

def check_data():
    try:
        # Load Pipes
        pipes = pd.read_csv('Testnetz/LEACaGE/staticdata/Pipes.csv', sep=';', header=None)
        # 0:Node1, 1:Node2, 2:Length, 3:Diameter, 4:Roughness
        
        print(f"Pipes Shape: {pipes.shape}")
        
        # Check Length
        length = pipes[2]
        print(f"Min Length: {length.min()}")
        print(f"Max Length: {length.max()}")
        if (length <= 0).any():
            print("WARNING: Pipes with length <= 0 found!")
            print(pipes[length <= 0])
            
        # Check Diameter
        diameter = pipes[3]
        print(f"Min Diameter: {diameter.min()}")
        print(f"Max Diameter: {diameter.max()}")
        if (diameter <= 0).any():
            print("WARNING: Pipes with diameter <= 0 found!")
            print(pipes[diameter <= 0])
            
        # Check Roughness
        roughness = pipes[4]
        print(f"Min Roughness: {roughness.min()}")
        if (roughness <= 0).any():
            print("WARNING: Pipes with roughness <= 0 found!")
        
        # Check for NaNs
        if pipes.isnull().any().any():
            print("WARNING: NaNs found in Pipes.csv!")
            print(pipes[pipes.isnull().any(axis=1)])
            
    except Exception as e:
        print(f"Error checking Pipes: {e}")

if __name__ == "__main__":
    check_data()
