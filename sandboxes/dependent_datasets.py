
import networkx as nx
import pandas as pd
from helpers.generative_priors import dependent_dataset_generator
from proportion_dictionaries.dependent_proportions import spam_cpt, not_spam_cpt

working_dag = nx.read_graphml("data/simple_fixed_dependency_dag.graphml")

print(working_dag.number_of_nodes())
print(working_dag.number_of_edges())
print(nx.is_directed_acyclic_graph(working_dag))

testing_spam_dataset = dependent_dataset_generator(working_dag, spam_cpt, 4000, 1, "Spam")
testing_ham_dataset = dependent_dataset_generator(working_dag, not_spam_cpt, 6000, 1, "Not Spam")
testing_full_dataset = pd.concat([testing_ham_dataset, testing_spam_dataset], ignore_index = True)
final_testing_dataset = testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True)
final_testing_dataset.to_csv("dependent_results/final_testing_dataset.csv", index = False)