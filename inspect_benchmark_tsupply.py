import numpy as np
import os
import sys

def inspect_npy_file(file_path):
    """Loads, inspects, and prints a .npy file."""
    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' was not found.")
        return

    try:
        data = np.load(file_path)

        print(f"--- Inspection of {os.path.basename(file_path)} ---")
        print(f"File: {file_path}")
        print(f"Data type: {data.dtype}")
        print(f"Shape: {data.shape}")
        
        if data.size > 0:
            print(f"Number of elements: {data.size}")
            print(f"Minimum value: {np.min(data):.4f}")
            print(f"Maximum value: {np.max(data):.4f}")
            print(f"Mean value: {np.mean(data):.4f}")
            print(f"Standard Deviation: {np.std(data):.4f}")

            print("\n--- Array Content ---")
            np.set_printoptions(threshold=np.inf)
            print(data)
            np.set_printoptions(threshold=1000) # Reset to default
        else:
            print("The file is empty.")
        
        print("------------------------------------------")

    except Exception as e:
        print(f"An error occurred while reading or processing the file: {e}")

if __name__ == "__main__":
    # Default file to inspect
    default_snapshot_dir = 'fom_snapshots'
    default_filename = 'fom_tsupply_snapshots.npy'
    
    # Check for command-line argument
    if len(sys.argv) > 1:
        file_to_inspect = sys.argv[1]
    else:
        file_to_inspect = os.path.join(default_snapshot_dir, default_filename)
        print(f"No file path provided. Inspecting default file: {file_to_inspect}\n")

    inspect_npy_file(file_to_inspect)
