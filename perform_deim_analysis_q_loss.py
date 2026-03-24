import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

def perform_deim_analysis_q_loss():
    fom_snapshot_dir = 'fom_snapshots'
    snapshots_path = os.path.join(fom_snapshot_dir, 'fom_q_loss_pipe_snapshots.npy')
    output_prefix = 'deim_q_loss' # Prefix for output files
    modes_to_keep = 25

    if not os.path.exists(snapshots_path):
        print(f"ERROR: Snapshot file not found: {snapshots_path}")
        print("Please ensure you have run Main.py to generate snapshots.")
        return

    try:
        # Load the Q_loss_Pipe snapshots (num_pipes x num_snapshots)
        # Each column is a snapshot, each row corresponds to a pipe
        q_loss_snapshots = np.load(snapshots_path)
        print(f"Successfully loaded {snapshots_path}")
        print(f"Shape of Q_loss_Pipe snapshots: {q_loss_snapshots.shape}")

        if q_loss_snapshots.size == 0:
            print("Q_loss_Pipe snapshots array is empty. Cannot perform DEIM analysis.")
            return
        
        num_elements, num_s = q_loss_snapshots.shape # num_elements is num_pipes
        if num_s < 1:
            print("Not enough snapshots to perform SVD.")
            return

        # Perform Singular Value Decomposition (SVD)
        # Snapshots = U * Sigma * V_transpose
        # U contains the basis vectors for Q_loss_Pipe
        # Sigma contains the singular values
        print("\nPerforming SVD on Q_loss_Pipe snapshots...")
        U, s, Vt = np.linalg.svd(q_loss_snapshots, full_matrices=False)
        print("SVD complete.")

        # Truncate to the desired number of modes
        U_r = U[:, :modes_to_keep]
        s_r = s[:modes_to_keep]

        print(f"Shape of U (basis for Q_loss_Pipe): {U.shape}")
        print(f"Shape of s (singular values for Q_loss_Pipe): {s.shape}")
        print(f"Shape of Vt (V transpose): {Vt.shape}")

        print(f"\nTruncating to m = {modes_to_keep} modes for Q_loss_Pipe.")
        print(f"Shape of truncated U_r: {U_r.shape}")
        print(f"Shape of truncated s_r: {s_r.shape}")

        # Singular values indicate the energy of each mode
        print("\nSingular values for Q_loss_Pipe (s_q_loss):")
        print(s)

        # Calculate the energy captured by the modes
        squared_singular_values = s**2
        total_energy = np.sum(squared_singular_values)

        print(f"\nTotal energy (sum of squared s_q_loss values): {total_energy:.4e}")
        
        cumulative_energy = np.cumsum(squared_singular_values) / total_energy

        print("\nCumulative energy captured by retaining k modes for Q_loss_Pipe:")
        for i, energy_fraction in enumerate(cumulative_energy):
            print(f"  {i+1} mode(s): {energy_fraction*100:.4f}%")
            if i + 1 >= modes_to_keep:
                print(f"   (Energy captured by {modes_to_keep} modes: {cumulative_energy[modes_to_keep-1]*100:.4f}%)")
                break

        # Save DEIM analysis results for later use
        u_matrix_path = os.path.join(fom_snapshot_dir, f'{output_prefix}_U_matrix.npy')
        singular_values_path = os.path.join(fom_snapshot_dir, f'{output_prefix}_s_values.npy')
        
        np.save(u_matrix_path, U_r)
        print(f"\nSaved U matrix ({modes_to_keep} modes) for Q_loss_Pipe to: {u_matrix_path}")
        np.save(singular_values_path, s_r)
        print(f"Saved singular values ({modes_to_keep} values) for Q_loss_Pipe to: {singular_values_path}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
        
        ax1.semilogy(np.arange(1, len(s) + 1), s, 'o-', color='gray', alpha=0.5, markersize=5)
        ax1.semilogy(np.arange(1, len(s_r) + 1), s_r, 'o-', color='blue', markersize=5)
        ax1.set_title('Singular Values for Q_loss_Pipe (Log Scale)')
        ax1.set_xlabel('Mode Number')
        ax1.set_ylabel('Singular Value')
        ax1.grid(True, which="both", ls="--")
        ax1.set_xlim(0.5, 25.5)
        ax1.set_xticks(np.arange(1, 26, 2))

        ax2.plot(np.arange(1, len(cumulative_energy) + 1), cumulative_energy * 100, 'o-', color='gray', alpha=0.5, markersize=5)
        ax2.plot(np.arange(1, len(s_r) + 1), cumulative_energy[:modes_to_keep] * 100, 'o-', color='blue', markersize=5)
        ax2.set_title('Cumulative Energy for Q_loss_Pipe')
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
        plot_path = os.path.join(plot_dir, f'{output_prefix}_svalue_analysis.png')
        plt.savefig(plot_path)
        print(f"Saved Q_loss_Pipe singular value plots to: {plot_path}")

    except FileNotFoundError:
        print(f"ERROR: Snapshot file not found at {snapshots_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    perform_deim_analysis_q_loss() 