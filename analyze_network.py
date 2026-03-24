import pandas as pd
import networkx as nx
import sys
import os

def analyze_network():
    nodes_path = 'Testnetz/LEACaGE/staticdata/Nodes.csv'
    pipes_path = 'Testnetz/LEACaGE/staticdata/Pipes.csv'

    print(f"Loading nodes from {nodes_path}...")
    try:
        # Nodes.csv: NodeLabel;Height;Type
        nodes_df = pd.read_csv(nodes_path, sep=';', header=None, names=['NodeLabel', 'Height', 'Type'], dtype={'NodeLabel': str})
        # Create a mapping from Index to NodeLabel for better reporting
        node_labels = nodes_df['NodeLabel'].to_dict() # {0: 'OT0011', 1: 'OT0012', ...}
        num_nodes = len(nodes_df)
        print(f"Found {num_nodes} nodes (indexed 0 to {num_nodes-1}).")
    except Exception as e:
        print(f"Error reading Nodes.csv: {e}")
        return

    print(f"Loading pipes from {pipes_path}...")
    try:
        # Pipes.csv: Node1Index;Node2Index;Length;Diameter;Roughness
        pipes_df = pd.read_csv(pipes_path, sep=';', header=None, names=['Node1', 'Node2', 'Length', 'Diameter', 'Roughness'])
        print(f"Found {len(pipes_df)} pipes.")
    except Exception as e:
        print(f"Error reading Pipes.csv: {e}")
        return

    # Build Graph using Indices
    G = nx.Graph()
    # Add all nodes by index to ensure isolated nodes are included
    G.add_nodes_from(range(num_nodes))
    
    edges = []
    missing_indices = set()

    for index, row in pipes_df.iterrows():
        u = int(row['Node1'])
        v = int(row['Node2'])
        
        # Check if indices are valid
        if u < 0 or u >= num_nodes:
            missing_indices.add(u)
        if v < 0 or v >= num_nodes:
            missing_indices.add(v)
            
        if u in node_labels and v in node_labels:
            G.add_edge(u, v, length=row['Length'], diameter=row['Diameter'], id=index)

    print("\n--- Network Analysis ---")
    print(f"Total Nodes in Graph: {G.number_of_nodes()}")
    print(f"Total Edges in Graph: {G.number_of_edges()}")

    if missing_indices:
        print(f"\n[WARNING] {len(missing_indices)} pipe endpoints have invalid node indices (out of range 0-{num_nodes-1})!")
        print(f"Invalid Indices (first 10): {list(missing_indices)[:10]}")
    else:
        print("\nAll pipe endpoints are valid node indices.")

    # Connectivity
    if nx.is_connected(G):
        print("\nThe network is CONNECTED (one single component).")
    else:
        num_components = nx.number_connected_components(G)
        print(f"\nThe network is DISCONNECTED. It has {num_components} connected components.")
        components = list(nx.connected_components(G))
        components.sort(key=len, reverse=True)
        print(f"Largest component size: {len(components[0])} nodes")
        if len(components) > 1:
            print(f"Second largest component size: {len(components[1])} nodes")
        print(f"Smallest component size: {len(components[-1])} nodes")
        
        print("\nIsolated Nodes (Nodes with no pipes):")
        isolated = [n for n in G.nodes() if G.degree(n) == 0]
        print(f"Count: {len(isolated)}")
        if len(isolated) > 0:
            # Print labels of isolated nodes
            isolated_labels = [f"{n} ({node_labels.get(n, 'Unknown')})" for n in isolated[:10]]
            print(f"IDs (first 10): {isolated_labels}")

    # Topology Type
    try:
        cycles = nx.cycle_basis(G)
        num_cycles = len(cycles)
        print(f"\nNumber of fundamental cycles: {num_cycles}")
        if num_cycles > 0:
            print("Topology Type: MESH (contains cycles)")
        else:
            print("Topology Type: TREE / RADIAL (no cycles)")
    except Exception as e:
        print(f"Error calculating cycles: {e}")

    # Important Nodes/Pipes
    print("\n--- Critical Elements ---")
    
    # Bridges (Critical Pipes)
    bridges = list(nx.bridges(G))
    print(f"Number of Bridges (Pipes that disconnect the graph if removed): {len(bridges)}")
    if len(bridges) > 0:
        # Convert bridge node indices to labels for better readability
        example_bridges = []
        for u, v in bridges[:5]:
             example_bridges.append(f"{u}({node_labels.get(u)}) -- {v}({node_labels.get(v)})")
        print(f"Example Bridges (first 5): {example_bridges}")
    
    # Articulation Points (Critical Nodes)
    articulation_points = list(nx.articulation_points(G))
    print(f"Number of Articulation Points (Nodes that disconnect the graph if removed): {len(articulation_points)}")
    if len(articulation_points) > 0:
        example_aps = [f"{n}({node_labels.get(n)})" for n in articulation_points[:5]]
        print(f"Example Articulation Points (first 5): {example_aps}")

    # Degree Centrality (Important Nodes)
    degrees = dict(G.degree())
    sorted_degrees = sorted(degrees.items(), key=lambda item: item[1], reverse=True)
    print("\nTop 5 Nodes by Degree (Number of connections):")
    for node, degree in sorted_degrees[:5]:
        print(f"Node {node} ({node_labels.get(node)}): {degree} connections")

if __name__ == "__main__":
    analyze_network()
