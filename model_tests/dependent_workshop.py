
import pandas as pd
import networkx as nx

from helpers.dag_packaging import simple_dag_generator, connect_dags, add_dependency_edges, save_fixed_dag, generate_dag_cpts, load_fixed_dag
from helpers.feature_helpers import obtain_feature_priors, empirical_feature_priors
from helpers.dependent_generators import dependent_dataset_generator
from helpers.score_computers import dag_metrics, compute_cpt_scores, compute_topological_scores, display_dag_topology, display_topological_scores, print_cpt_scores
from pathlib import Path
from pprint import pformat
from proportion_dictionaries.dependent_proportions import spam_cpt, not_spam_cpt

# [===================================================================================================]

# First Use Case?

working_dag = nx.read_graphml("data/simple_fixed_dependency_dag.graphml")

print(working_dag.number_of_nodes())
print(working_dag.number_of_edges())
print(nx.is_directed_acyclic_graph(working_dag))

testing_spam_dataset = dependent_dataset_generator(working_dag, spam_cpt, 4000, 1, "Spam")
testing_ham_dataset = dependent_dataset_generator(working_dag, not_spam_cpt, 6000, 1, "Not Spam")
testing_full_dataset = pd.concat([testing_ham_dataset, testing_spam_dataset], ignore_index = True)
final_testing_dataset = testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True)
final_testing_dataset.to_csv("dependent_results/final_testing_dataset.csv", index = False)

# [===================================================================================================]

# Generating a DAG with a larger scoped topology
# More subtrees, more dependency edges, encoded probability tables rather than programmer-decided ones

# Objective is parallel to how independent tests were done: Create a bigger scoped dataset with more complexity, and see how results differ
# Perhaps more discriminative features would improve and waive performance in various ways, similar with the conditional independent results

dags = []
levels = []
for i in range(5):
    prefix = f"A{i}_"
    dag, node_levels = simple_dag_generator(prefix, 3, i)
    dags.append(dag)
    levels.append(node_levels)

dag = connect_dags(dags)
edge_dag = add_dependency_edges(dag, 0.3, 5)
save_fixed_dag(edge_dag, "data/12_dependent_graphs/testing_dag")

spam_cpts = generate_dag_cpts(edge_dag, random_state = 5)
not_spam_cpts = generate_dag_cpts(edge_dag, random_state = 10)

output_path = Path("proportion_dictionaries/testing_generated_cpts.py")

with output_path.open("w", encoding = "utf-8") as file:
    file.write("spam_cpts = ")
    file.write(pformat(spam_cpts, sort_dicts = False))
    file.write("\n\nnot_spam_cpts = ")
    file.write(pformat(not_spam_cpts, sort_dicts = False))

spam_dataset = dependent_dataset_generator(edge_dag, spam_cpts, 4000, 5, "Spam")
ham_dataset = dependent_dataset_generator(edge_dag, not_spam_cpts, 6000, 5, "Not Spam")

testing_full_dataset = pd.concat([ham_dataset, spam_dataset], ignore_index = True)
final_testing_dataset = (testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True))
final_testing_dataset.to_csv("data/02_dependent_datasets/larger_testing_dataset.csv",index = False)

# [===================================================================================================]

# SCORES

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