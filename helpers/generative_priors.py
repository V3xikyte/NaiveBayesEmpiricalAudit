
import numpy as np
import pandas as pd
import networkx as nx

# The DAG contains all information in regards to the parents of each node.
dag = nx.read_graphml("data/dependent_graphs/simple_fixed_dependency_dag.graphml")

# Parents will be represented in a dictionary for look-up
def find_parents(dag):
    parents = {}
    for node in dag:
        parents[node] = list(dag.predecessors(node))
    return(parents)

def find_topo_order(dag):
    return(list(nx.topological_sort(dag)))

# I need to replicate the logic needed to produce observations from a DAG.
def observation_generator(class_cpt, rng, parents, topo_order):

    observation = {}

    for node in topo_order:

        # Base Cases for Root Nodes
        if not parents[node]:
            if (rng.random() < class_cpt[node][()]):
                observation[node] = 1
            else:
                observation[node] = 0

        # For all nodes with parents
        else:
            configuration_tuple = ()
            for parent in parents[node]:
                configuration_tuple += (observation[parent],)
            if (rng.random() < class_cpt[node][configuration_tuple]):
                observation[node] = 1
            else:
                observation[node] = 0

    # Returns a dictionary of the nodes and their binary values; one observation for that Class
    return observation

# The main function we'll be running in testing.
# Ancestral Sampling
def dependent_dataset_generator(dag, class_cpt, n, master_seed, dag_class):
    seed_sequence = np.random.SeedSequence(master_seed)
    child_seeds = seed_sequence.spawn(n)
    topological_order = find_topo_order(dag)
    parents = find_parents(dag)

    observations = []

    for child_seed in child_seeds:
        rng = np.random.default_rng(child_seed)
        observations.append(
            observation_generator(class_cpt, rng, parents, topological_order)
        )

    dataset = pd.DataFrame(observations, columns = topological_order)
    dataset["Class"] = dag_class
    return dataset