
import networkx as nx
import pandas as pd
import numpy as np
from helpers.dag import initialize_node_probabilities, generate_node_baselines, generate_edge_associations

working_dag = nx.read_graphml("data/second_fixed_dependency_dag.graphml")

"""
print(working_dag.number_of_nodes())
print(working_dag.number_of_edges())
print(nx.is_directed_acyclic_graph(working_dag))
initialize_node_probabilities(working_dag)
"""

working_dag = generate_node_baselines(
    working_dag,
    random_state = 101
)

working_dag = generate_edge_associations(
    working_dag,
    random_state = 202
)

working_dag = initialize_node_probabilities(working_dag)

node = "Z11"

parents = list(working_dag.predecessors(node))
class_cpts = working_dag.nodes[node]["conditional_probabilities"]

for class_name, cpt in class_cpts.items():
    print(f"Node: {node}, Class: {class_name}")
    print(f"Parents: {parents}")
    print(f"First key: {next(iter(cpt))}")
    print(f"Key length: {len(next(iter(cpt)))}")
    print(f"Value type: {type(next(iter(cpt.values())))}")