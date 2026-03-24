import pandas as pd
import networkx as nx
import numpy as np

def check_connectivity():
    try:
        # Load Pipes
        pipes = pd.read_csv('Testnetz/LEACaGE/staticdata/Pipes.csv', sep=';', header=None)
        # Columns: 0=Node1, 1=Node2, ...
        edges = pipes[[0, 1]].values
        
        # Build Graph
        G = nx.Graph()
        G.add_edges_from(edges)
        
        print(f"Graph Nodes: {G.number_of_nodes()}")
        print(f"Graph Edges: {G.number_of_edges()}")
        
        # Connected Components
        components = list(nx.connected_components(G))
        print(f"Number of Connected Components: {len(components)}")
        
        # Sort by size
        components.sort(key=len, reverse=True)
        
        for i, comp in enumerate(components):
            print(f"Component {i}: {len(comp)} nodes")
            
        # Check specific nodes
        target_nodes = [184, 185, 195, 196]
        
        for node in target_nodes:
            found = False
            for i, comp in enumerate(components):
                if node in comp:
                    print(f"Node {node} is in Component {i} (Size: {len(comp)})")
                    found = True
                    break
            if not found:
                print(f"Node {node} is NOT in the graph (Isolated or Missing)")

        # Check Supplies.csv
        try:
            supplies = pd.read_csv('Testnetz/LEACaGE/staticdata/Supplies.csv', sep=';', header=None)
            s_nodes = supplies[[1, 5]].values
            print(f"Supply Nodes from CSV: {s_nodes}")
        except Exception as e:
            print(f"Error reading Supplies.csv: {e}")

        # Check pFixed.csv
        try:
            pfixed = pd.read_csv('Testnetz/LEACaGE/staticdata/pFixed.csv', sep=';', header=None)
            pf_nodes = pfixed[[0]].values.flatten()
            print(f"Fixed Pressure Nodes from CSV: {pf_nodes}")
        except Exception as e:
            print(f"Error reading pFixed.csv: {e}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_connectivity()
