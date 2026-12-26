
import pandas as pd
import networkx as nx

from helpers.dag_packaging import simple_dag_generator, connect_dags, add_dependency_edges, save_fixed_dag, generate_dag_cpts, load_fixed_dag, dag_cpt_synthesizer
from helpers.feature_helpers import obtain_feature_priors, empirical_feature_priors
from helpers.dependent_generators import dependent_dataset_generator
from helpers.score_computers import dag_metrics, compute_cpt_scores, compute_topological_scores, display_dag_topology, display_topological_scores, print_cpt_scores
from pathlib import Path
from pprint import pformat
from spare.dependent_dataset01 import spam_cpt, not_spam_cpt

# [===================================================================================================]

# DAG 1: Manual Creation

# Manually created a DiGraph DAG
dag_01 = nx.DiGraph()

dag_01.add_nodes_from([
    "A0", "A1", "A2", "A3", "A4", "A5",
    "B0", "B1", "B2", "B3", "B4"
])

dag_01.add_edges_from([
    ("A0", "A1"),
    ("A0", "A2"),
    ("A0", "A3"),
    ("A0", "A5"),
    ("A1", "A4"),
    ("A1", "B2"),
    ("A2", "A5"),
    ("A3", "B1"),
    ("B0", "B1"),
    ("B0", "B2"),
    ("B0", "A2"),
    ("B1", "B3"),
    ("B1", "B4"),
    ("B2", "B4")
])

save_fixed_dag(dag_01, "data/12_dependent_graphs/dag_graph_01")
print(dag_metrics(dag_01))

# Generate and assemble class dataset
testing_spam_dataset = dependent_dataset_generator(dag_01, spam_cpt, 4000, 1, "Spam")
testing_ham_dataset = dependent_dataset_generator(dag_01, not_spam_cpt, 6000, 1, "Not Spam")
testing_full_dataset = pd.concat([testing_ham_dataset, testing_spam_dataset], ignore_index = True)
final_testing_dataset = testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True)
save_fixed_dag(final_testing_dataset, "dependent_results/final_testing_dataset.csv")

spam_cpts = generate_dag_cpts(dag_01, random_state = 5)
not_spam_cpts = generate_dag_cpts(dag_01, random_state = 10)

# Write the cpts into a file
output_path = Path("proportion_dictionaries/dependent_proportions_01.py")

with output_path.open("w", encoding = "utf-8") as file:
    file.write("spam_cpts = ")
    file.write(pformat(spam_cpts, sort_dicts = False))
    file.write("\n\nnot_spam_cpts = ")
    file.write(pformat(not_spam_cpts, sort_dicts = False))

# GRAPH 1.5: Might Remove Later

# First Use Case?

working_dag = nx.read_graphml("data/12_dependent_graphs/dependent_graph01.graphml")

testing_spam_dataset = dependent_dataset_generator(working_dag, spam_cpt, 4000, 1, "Spam")
testing_ham_dataset = dependent_dataset_generator(working_dag, not_spam_cpt, 6000, 1, "Not Spam")
testing_full_dataset = pd.concat([testing_ham_dataset, testing_spam_dataset], ignore_index = True)
final_testing_dataset = testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True)
save_fixed_dag(final_testing_dataset, "dependent_results/final_testing_dataset.csv")

# [===================================================================================================]

# Generating a DAG with a single root

dag_02 = dag_cpt_synthesizer(1, "A", 3, 0.4, 10,
                    "data/12_dependent_graphs/dag_02",
                    4000, 6000,
                    "proportion_dictionaries/dependent_proportions_02.py",
                    "data/02_dependent_datasets/dependent_dataset02.csv",
                    (0.35, 0.15, 0.50))

# dag_metrics(dag_02)

# [===================================================================================================]

# Generating a DAG with a larger scoped topology
# More subtrees, more dependency edges, encoded probability tables rather than programmer-decided ones

# Objective is parallel to how independent tests were done: Create a bigger scoped dataset with more complexity, and see how results differ
# Perhaps more discriminative features would improve and waive performance in various ways, similar with the conditional independent results

dag_03 = dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_03",
                    4000, 6000,
                    "proportion_dictionaries/dependent_proportions_03.py",
                    "data/02_dependent_datasets/dependent_dataset03.csv",
                    (0.35, 0.15, 0.50))

# dag_metrics(dag_03)

# [===================================================================================================]

# Ambivalent

dag_04 = dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_04",
                    4000, 6000,
                    "proportion_dictionaries/dependent_proportions_04.py",
                    "data/02_dependent_datasets/dependent_dataset04.csv",
                    (0.0, 0.0, 1.00))

# dag_metrics(dag_04)

# [===================================================================================================]

# Less Observations

dag_05 = dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_05",
                    400, 600,
                    "proportion_dictionaries/dependent_proportions_05.py",
                    "data/02_dependent_datasets/dependent_dataset05.csv",
                    (0.35, 0.15, 0.50))

# dag_metrics(dag_05)

# [===================================================================================================]

# Poor Priors

dag_06 = dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_06",
                    9500, 500,
                    "proportion_dictionaries/dependent_proportions_06.py",
                    "data/02_dependent_datasets/dependent_dataset06.csv",
                    (0.35, 0.15, 0.50))

# dag_metrics(dag_06)

# [===================================================================================================]

# More Positive and Negative Dependence

dag_07 = dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_07",
                    4000, 6000,
                    "proportion_dictionaries/dependent_proportions_07.py",
                    "data/02_dependent_datasets/dependent_dataset07.csv",
                    (0.5, 0.3, 0.2))

# dag_metrics(dag_07)

# [===================================================================================================]

# Larger Neutral Proportion

dag_08= dag_cpt_synthesizer(5, "X", 3, 0.3, 15,
                    "data/12_dependent_graphs/dag_08",
                    4000, 6000,
                    "proportion_dictionaries/dependent_proportions_08.py",
                    "data/02_dependent_datasets/dependent_dataset08.csv",
                    (0.1, 0.1, 0.8))

# dag_metrics(dag_08)

# SCORES

"""
dag = load_fixed_dag("data/12_dependent_graphs/simple_fixed_dependency_dag.graphml")  # Topology DAG
dataset = pd.read_csv("data/02_dependent_datasets/final_testing_dataset.csv")  # Observational Data

prior_lists = empirical_feature_priors(dataset)

spam_priors = obtain_feature_priors(dag, spam_cpt)
not_spam_priors = obtain_feature_priors(dag, not_spam_cpt)

graph_metrics = dag_metrics(dag)

# Feature Priors: Ancestral Sampling with 6000 Ham and 4000 Spam vs Variable Elimination
print(prior_lists[0])
print(spam_priors)
print("\n")
print(prior_lists[1])
print(not_spam_priors)

print(dag_metrics(edge_dag))

spam_scores = compute_cpt_scores(edge_dag, spam_cpts)
not_spam_scores = compute_cpt_scores(edge_dag, not_spam_cpts)
topological_scores = compute_topological_scores(edge_dag)
display_topological_scores(topological_scores)
display_dag_topology(edge_dag, levels)
print_cpt_scores(topological_scores)
"""