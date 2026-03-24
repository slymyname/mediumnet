import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

def perform_pod_analysis():
    fom_snapshot_dir = 'fom_snapshots'
    t_snapshots_path = os.path.join(fom_snapshot_dir, 'fom_T_snapshots.npy')
    modes_to_keep = 25 

    if not os.path.exists(t_snapshots_path):
        print(f"ERROR: Snapshot file not found: {t_snapshots_path}")
        print("Please ensure you have run Main.py to generate snapshots.")
        return

    try:
        # Load the temperature snapshots (N x N_s)
        # Each column is a snapshot, each row is a node
        T_snapshots = np.load(t_snapshots_path)
        print(f"Successfully loaded {t_snapshots_path}")
        print(f"Shape of T_snapshots: {T_snapshots.shape}")

        if T_snapshots.size == 0:
            print("T_snapshots array is empty. Cannot perform POD.")
            return
        
        num_nodes, num_snapshots = T_snapshots.shape
        if num_snapshots < 1:
            print("Not enough snapshots to perform POD.")
            return

        # Perform Singular Value Decomposition (SVD)
        # S = U * Sigma * V_transpose
        # U contains the POD modes (spatial basis vectors)
        # Sigma contains the singular values
        print("\nPerforming SVD...")
        U, s, Vt = np.linalg.svd(T_snapshots, full_matrices=False) # full_matrices=False for thin SVD
        print("SVD complete.")

        # Truncate to the desired number of modes
        U_r = U[:, :modes_to_keep]
        s_r = s[:modes_to_keep]
        # Vt_r is not used later but would be Vt[:modes_to_keep, :]

        print(f"Shape of U (POD modes): {U.shape}")
        print(f"Shape of s (singular values): {s.shape}")
        print(f"Shape of Vt (V transpose): {Vt.shape}")

        print(f"\nTruncating to r = {modes_to_keep} modes.")
        print(f"Shape of truncated U_r: {U_r.shape}")
        print(f"Shape of truncated s_r: {s_r.shape}")

        # Singular values indicate the energy of each mode
        print("\nSingular values (s):")
        print(s)

        # Calculate the energy captured by the modes
        squared_singular_values = s**2
        total_energy = np.sum(squared_singular_values)

        print(f"\nTotal energy (sum of squared singular values): {total_energy:.4e}")
        
        cumulative_energy = np.cumsum(squared_singular_values) / total_energy

        print("\nCumulative energy captured by retaining k modes:")
        for i, energy_fraction in enumerate(cumulative_energy):
            print(f"  {i+1} mode(s): {energy_fraction*100:.4f}%")
            if i + 1 >= modes_to_keep:
                print(f"   (Energy captured by {modes_to_keep} modes: {cumulative_energy[modes_to_keep-1]*100:.4f}%)")
                break

        # Save POD results for later use
        u_matrix_path = os.path.join(fom_snapshot_dir, 'pod_U_matrix.npy')
        singular_values_path = os.path.join(fom_snapshot_dir, 'pod_singular_values.npy')
        
        np.save(u_matrix_path, U_r)
        print(f"\nSaved U matrix ({modes_to_keep} POD modes) to: {u_matrix_path}")
        np.save(singular_values_path, s_r)
        print(f"Saved singular values ({modes_to_keep} values) to: {singular_values_path}")

        #Plotting Singular Values
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
        
        ax1.semilogy(np.arange(1, len(s) + 1), s, 'o-', color='gray', alpha=0.5, markersize=5)
        ax1.semilogy(np.arange(1, len(s_r) + 1), s_r, 'o-', color='blue', markersize=5)
        ax1.set_title('Singular Values (Log Scale)')
        ax1.set_xlabel('Mode Number')
        ax1.set_ylabel('Singular Value')
        ax1.grid(True, which="both", ls="--")
        ax1.set_xlim(0.5, 25.5)
        ax1.set_xticks(np.arange(1, 26, 2))

        ax2.plot(np.arange(1, len(cumulative_energy) + 1), cumulative_energy * 100, 'o-', color='gray', alpha=0.5, markersize=5)
        ax2.plot(np.arange(1, len(s_r) + 1), cumulative_energy[:modes_to_keep] * 100, 'o-', color='blue', markersize=5)
        ax2.set_title('Cumulative Energy Spectrum')
        ax2.set_xlabel('Number of Modes Retained')
        ax2.set_ylabel('Cumulative Energy (%)')
        ax2.grid(True, which="both", ls="--")
        ax2.set_xlim(0.5, 25.5)
        ax2.set_xticks(np.arange(1, 26, 2))
        ax2.set_ylim(99.9, 100.1)
        ax2.set_yticks(np.arange(99.9, 100.11, 0.02))
        ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        
        plot_dir = 'svd_analysis_plots'
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
        plot_path = os.path.join(plot_dir, 'pod_singular_value_analysis.png')
        plt.savefig(plot_path)
        print(f"Saved singular value plots to: {plot_path}")
        

    except FileNotFoundError:
        print(f"ERROR: Snapshot file not found at {t_snapshots_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    perform_pod_analysis() 