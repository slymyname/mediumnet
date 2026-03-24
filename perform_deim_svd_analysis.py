import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

def perform_deim_svd_analysis(snapshot_file_name, output_prefix, data_label, modes_to_keep):
    fom_snapshot_dir = 'fom_snapshots'
    snapshots_path = os.path.join(fom_snapshot_dir, snapshot_file_name)

    if not os.path.exists(snapshots_path):
        print(f"ERROR: Snapshot file not found: {snapshots_path}")
        return

    try:
        snapshots = np.load(snapshots_path)
        print(f"Successfully loaded {snapshots_path}")
        print(f"Shape of {data_label} snapshots: {snapshots.shape}")

        if snapshots.size == 0:
            print(f"{data_label} snapshots array is empty. Cannot perform SVD analysis.")
            return
        
        num_elements, num_s = snapshots.shape
        if num_s < 1:
            print("Not enough snapshots to perform SVD.")
            return

        print(f"\nPerforming SVD on {data_label} snapshots...")
        U, s, Vt = np.linalg.svd(snapshots, full_matrices=False)
        print("SVD complete.")

        # Truncate to the desired number of modes
        U_r = U[:, :modes_to_keep]
        s_r = s[:modes_to_keep]

        print(f"Shape of U (basis for {data_label}): {U.shape}")
        print(f"Shape of s (singular values for {data_label}): {s.shape}")
        
        print(f"\nTruncating to m = {modes_to_keep} modes for {data_label}.")
        print(f"Shape of truncated U_r: {U_r.shape}")
        print(f"Shape of truncated s_r: {s_r.shape}")

        print(f"\nSingular values for {data_label}:")
        print(s)

        squared_singular_values = s**2
        total_energy = np.sum(squared_singular_values)
        print(f"\nTotal energy for {data_label}: {total_energy:.4e}")
        
        cumulative_energy = np.cumsum(squared_singular_values) / total_energy
        print(f"\nCumulative energy captured for {data_label}:")
        for i, energy_fraction in enumerate(cumulative_energy):
            print(f"  {i+1} mode(s): {energy_fraction*100:.4f}%")
            if i + 1 >= modes_to_keep:
                print(f"   (Energy captured by {modes_to_keep} modes: {cumulative_energy[modes_to_keep-1]*100:.4f}%)")
                break

        u_matrix_path = os.path.join(fom_snapshot_dir, f'{output_prefix}_U_matrix.npy')
        singular_values_path = os.path.join(fom_snapshot_dir, f'{output_prefix}_s_values.npy')
        
        np.save(u_matrix_path, U_r)
        print(f"\nSaved U matrix ({modes_to_keep} modes) for {data_label} to: {u_matrix_path}")
        np.save(singular_values_path, s_r)
        print(f"Saved singular values ({modes_to_keep} values) for {data_label} to: {singular_values_path}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
        
        ax1.semilogy(np.arange(1, len(s) + 1), s, 'o-', color='gray', alpha=0.5, markersize=5)
        ax1.semilogy(np.arange(1, len(s_r) + 1), s_r, 'o-', color='blue', markersize=5)
        ax1.set_title(f'Singular Values for {data_label} (Log Scale)')
        ax1.set_xlabel('Mode Number')
        ax1.set_ylabel('Singular Value')
        ax1.grid(True, which="both", ls="--")
        ax1.set_xlim(0.5, 25.5)
        ax1.set_xticks(np.arange(1, 26, 2))

        ax2.plot(np.arange(1, len(cumulative_energy) + 1), cumulative_energy * 100, 'o-', color='gray', alpha=0.5, markersize=5)
        ax2.plot(np.arange(1, len(s_r) + 1), cumulative_energy[:modes_to_keep] * 100, 'o-', color='blue', markersize=5)
        ax2.set_title(f'Cumulative Energy for {data_label}')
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
        print(f"Saved {data_label} singular value plots to: {plot_path}")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    # Number of modes to keep for DEIM analyses
    num_modes_default = 25

    # Analysis for rho_Nodes 
    print("--- Starting DEIM SVD Analysis for rho_Nodes ---")
    perform_deim_svd_analysis(
        snapshot_file_name='fom_rho_nodes_snapshots.npy',
        output_prefix='deim_rho',
        data_label='rho_Nodes',
        modes_to_keep=num_modes_default
    )
    print("--------------------------------------------------\n")

    # Analysis for cp_Nodes
    print("--- Starting DEIM SVD Analysis for cp_Nodes ---")
    perform_deim_svd_analysis(
        snapshot_file_name='fom_cp_nodes_snapshots.npy',
        output_prefix='deim_cp',
        data_label='cp_Nodes',
        modes_to_keep=num_modes_default
    )
    print("--------------------------------------------------\n")

    # Analysis for viscosity_Nodes
    print("--- Starting DEIM SVD Analysis for viscosity_Nodes ---")
    perform_deim_svd_analysis(
        snapshot_file_name='fom_viscosity_nodes_snapshots.npy',
        output_prefix='deim_viscosity',
        data_label='viscosity_Nodes',
        modes_to_keep=num_modes_default
    )
    print("--------------------------------------------------\n") 