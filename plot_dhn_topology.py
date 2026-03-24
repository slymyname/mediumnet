import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import numpy as np

def categorize_dhn(static_data_dir, output_dir='categorization_output'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Loading static data from {static_data_dir}...")
    
    # 1. Load basic components
    nodes_df = pd.read_csv(os.path.join(static_data_dir, 'Nodes.csv'), header=None, delimiter=';', names=['id_str', 'height', 'type'])
    pipes_df = pd.read_csv(os.path.join(static_data_dir, 'Pipes.csv'), header=None, delimiter=';', names=['source', 'target', 'length', 'diameter', 'roughness'])
    
    # 2. Create NetworkX graph to analyze topology
    G = nx.Graph()
    for i, row in pipes_df.iterrows():
        G.add_edge(int(row['source']), int(row['target']), pipe_index=i)
        
    # 3. Categorize Nodes
    node_categories = []
    
    # Load functional data
    try:
        supplies_df = pd.read_csv(os.path.join(static_data_dir, 'Supplies.csv'), header=None, delimiter=';')
        supply_nodes = set(supplies_df[1].dropna().astype(int)).union(set(supplies_df[5].dropna().astype(int)))
        supply_vorlauf = set(supplies_df[1].dropna().astype(int))
        supply_ruecklauf = set(supplies_df[5].dropna().astype(int))
    except:
        supply_nodes = supply_vorlauf = supply_ruecklauf = set()
        
    try:
        outlets_df = pd.read_csv(os.path.join(static_data_dir, 'Outlets.csv'), header=None, delimiter=';')
        outlet_nodes = set(outlets_df[1].dropna().astype(int)).union(set(outlets_df[2].dropna().astype(int)))
    except:
        outlet_nodes = set()
        
    try:
        p_meas_df = pd.read_csv(os.path.join(static_data_dir, 'pMeasurements.csv'), header=None, delimiter=';')
        p_meas_nodes = set(p_meas_df[1].dropna().astype(int))
    except:
        p_meas_nodes = set()
        
    try:
        t_meas_df = pd.read_csv(os.path.join(static_data_dir, 'TMeasurements.csv'), header=None, delimiter=';')
        t_meas_nodes = set(t_meas_df[1].dropna().astype(int))
    except:
        t_meas_nodes = set()

    for i in range(len(nodes_df)):
        node_id = i
        categories = []
        
        # Topology based
        degree = G.degree(node_id) if node_id in G else 0
        if degree > 2:
            categories.append('Mixing/Junction')
        elif degree == 1:
            categories.append('Terminal')
        else:
            categories.append('Connection')
            
        # Function based
        if node_id in supply_vorlauf:
            categories.append('Main Supply (Inlet)')
        if node_id in supply_ruecklauf:
            categories.append('Main Return (Outlet)')
        if node_id in outlet_nodes:
            categories.append('Consumer/Outlet')
        if node_id in p_meas_nodes:
            categories.append('Pressure Measurement')
        if node_id in t_meas_nodes:
            categories.append('Temperature Measurement')
            
        node_categories.append({
            'node_id': node_id,
            'functions': ", ".join(categories),
            'degree': degree,
            'is_supply': node_id in supply_nodes,
            'is_supply_vorlauf': node_id in supply_vorlauf,
            'is_supply_ruecklauf': node_id in supply_ruecklauf,
            'is_outlet': node_id in outlet_nodes,
            'is_meas': node_id in p_meas_nodes or node_id in t_meas_nodes
        })
        
    node_cat_df = pd.DataFrame(node_categories)
    node_cat_df.to_csv(os.path.join(output_dir, 'node_categorization.csv'), index=False)
    print(f"Saved node categorization to {os.path.join(output_dir, 'node_categorization.csv')}")
    
    # 4. Categorize Pipes
    pipe_categories = []
    
    try:
        valves_df = pd.read_csv(os.path.join(static_data_dir, 'Valves.csv'), header=None, delimiter=';')
        valve_pipes = set(valves_df[1].dropna().astype(int))
    except:
        valve_pipes = set()
        
    try:
        m_meas_df = pd.read_csv(os.path.join(static_data_dir, 'mMeasurements.csv'), header=None, delimiter=';')
        m_meas_pipes = set(m_meas_df[1].dropna().astype(int))
    except:
        m_meas_pipes = set()
        
    try:
        pumps_df = pd.read_csv(os.path.join(static_data_dir, 'Pumps.csv'), header=None, delimiter=';')
        # Pumps are often defined between nodes, check structure
        # In StaticData.py: self.Pumps_startnode = self.Pumps[:, 1].astype(int)
        pump_nodes = set(pumps_df[1].dropna().astype(int)).union(set(pumps_df[2].dropna().astype(int)))
    except:
        pump_nodes = set()

    for i, row in pipes_df.iterrows():
        source = int(row['source'])
        target = int(row['target'])
        categories = []
        
        # Function based
        if i in valve_pipes:
            categories.append('Valve/Control')
        if i in m_meas_pipes:
            categories.append('Flow Measurement')
        if source in pump_nodes or target in pump_nodes:
            categories.append('Pump-related')
            
        # Type based on connected nodes
        s_type = nodes_df.iloc[source]['type']
        t_type = nodes_df.iloc[target]['type']
        
        if s_type == 1 and t_type == 1:
            categories.append('Supply Line')
        elif s_type == -1 and t_type == -1:
            categories.append('Return Line')
        else:
            categories.append('Bypass/Link')
            
        is_supply_pipe = 'Supply Line' in categories
        is_return_pipe = 'Return Line' in categories
        pipe_categories.append({
            'pipe_index': i,
            'source': source,
            'target': target,
            'functions': ", ".join(categories),
            'length': row['length'],
            'diameter': row['diameter'],
            'is_valve': i in valve_pipes,
            'is_meas': i in m_meas_pipes,
            'is_supply_pipe': is_supply_pipe,
            'is_return_pipe': is_return_pipe,
        })
        
    pipe_cat_df = pd.DataFrame(pipe_categories)
    pipe_cat_df.to_csv(os.path.join(output_dir, 'pipe_categorization.csv'), index=False)
    print(f"Saved pipe categorization to {os.path.join(output_dir, 'pipe_categorization.csv')}")
    
    return node_cat_df, pipe_cat_df, G

def plot_dhn_enhanced(node_cat_df, pipe_cat_df, G, output_file='dhn_detailed_topology.png'):
    print("Generating enhanced plot...")
    fig, ax = plt.subplots(figsize=(20, 16))
    
    # Layout
    pos = nx.kamada_kawai_layout(G)

    def edge_style(row):
        fn = row['functions']
        if 'Valve' in fn:
            return 'orange', 3.0
        if 'Flow Measurement' in fn:
            return 'green', 3.0
        if row.get('is_supply_pipe', False) or ('Supply Line' in fn):
            return '#c62828', 2.2  # supply pipes — strong red
        if row.get('is_return_pipe', False) or ('Return Line' in fn):
            return '#1565c0', 2.2  # return pipes — strong blue
        return 'gray', 1.0

    # 1. Draw edges: supply pipes, return pipes, then other (layer order)
    for layer_name in ('other', 'return', 'supply', 'special'):
        for i, row in pipe_cat_df.iterrows():
            color, lw = edge_style(row)
            is_sup = row.get('is_supply_pipe', False) or ('Supply Line' in row['functions'])
            is_ret = row.get('is_return_pipe', False) or ('Return Line' in row['functions'])
            is_special = ('Valve' in row['functions']) or ('Flow Measurement' in row['functions'])
            if layer_name == 'supply' and not (is_sup and not is_special):
                continue
            if layer_name == 'return' and not (is_ret and not is_special):
                continue
            if layer_name == 'other' and (is_sup or is_ret or is_special):
                continue
            if layer_name == 'special' and not is_special:
                continue
            u, v = int(row['source']), int(row['target'])
            if u in pos and v in pos:
                ax.plot(
                    [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color=color, linewidth=lw, alpha=0.75, zorder=1, solid_capstyle='round',
                )

    # 2. Draw nodes — supply (Vorlauf) vs return (Rücklauf) stations clearly separated
    if 'is_supply_vorlauf' in node_cat_df.columns:
        vor_df = node_cat_df[node_cat_df['is_supply_vorlauf'] == True]
        rueck_df = node_cat_df[node_cat_df['is_supply_ruecklauf'] == True]
    else:
        vor_df = node_cat_df[node_cat_df['functions'].str.contains('Main Supply', regex=False, na=False)]
        rueck_df = node_cat_df[node_cat_df['functions'].str.contains('Main Return', regex=False, na=False)]

    outlet_nodes = node_cat_df[node_cat_df['functions'].str.contains('Consumer', regex=False, na=False)]
    meas_nodes = node_cat_df[node_cat_df['functions'].str.contains('Measurement', regex=False, na=False)]
    mixing_nodes = node_cat_df[
        node_cat_df['functions'].str.contains('Mixing', regex=False, na=False)
        & ~node_cat_df['functions'].str.contains('Supply|Consumer|Measurement', regex=True, na=False)
    ]
    others = node_cat_df[
        ~node_cat_df['functions'].str.contains('Main Supply|Main Return|Consumer|Measurement|Mixing', regex=True, na=False)
    ]

    def draw_node_group(df, color, size, marker, zorder=3):
        nodes = [n for n in df['node_id'] if n in pos]
        if nodes:
            nx.draw_networkx_nodes(
                G, pos, ax=ax, nodelist=nodes, node_color=color,
                node_size=size, node_shape=marker, alpha=0.95, zorder=zorder,
            )
        return nodes

    draw_node_group(others, 'lightgray', 35, 'o', zorder=2)
    draw_node_group(mixing_nodes, 'purple', 85, 'p', zorder=3)
    draw_node_group(outlet_nodes, 'teal', 110, 'o', zorder=4)
    draw_node_group(meas_nodes, 'gold', 160, 'd', zorder=5)
    # Return station nodes (blue squares) then supply inlet (red squares) on top
    draw_node_group(rueck_df, '#0d47a1', 240, 's', zorder=6)
    draw_node_group(vor_df, '#b71c1c', 260, 's', zorder=7)

    # 3. Labels for supply/return stations and measurements
    important_df = node_cat_df[
        node_cat_df['functions'].str.contains('Main Supply|Main Return|Measurement', regex=True, na=False)
    ]
    labels = {
        row['node_id']: f"{row['node_id']}"
        for _, row in important_df.iterrows() if row['node_id'] in pos
    }
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, font_weight='bold', ax=ax)

    # Legend: pipes + nodes
    legend_elems = [
        Line2D([0], [0], color='#c62828', lw=3, label='Supply pipes (Vorlauf net)'),
        Line2D([0], [0], color='#1565c0', lw=3, label='Return pipes (Rücklauf net)'),
        Line2D([0], [0], color='gray', lw=2, label='Bypass / link pipes'),
        Line2D([0], [0], color='orange', lw=3, label='Valve / control'),
        Line2D([0], [0], color='green', lw=3, label='Flow measurement'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#b71c1c', markersize=12,
               linestyle='None', label='Supply node (Vorlauf)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#0d47a1', markersize=11,
               linestyle='None', label='Return node (Rücklauf)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='teal', markersize=9,
               linestyle='None', label='Consumer / outlet'),
    ]
    ax.legend(handles=legend_elems, loc='upper left', fontsize=11, framealpha=0.92)
    ax.set_title(
        "DHN topology: supply & return pipes and nodes",
        fontsize=20,
    )
    ax.axis('off')
    
    print(f"Saving enhanced plot to {output_file}...")
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Done.")

if __name__ == "__main__":
    static_data_dir = os.path.join('Testnetz', 'LEACaGE', 'staticdata')
    
    if os.path.exists(static_data_dir):
        node_cat, pipe_cat, G = categorize_dhn(static_data_dir)
        plot_dhn_enhanced(node_cat, pipe_cat, G)
    else:
        print(f"Error: Could not find static data directory at {static_data_dir}")
