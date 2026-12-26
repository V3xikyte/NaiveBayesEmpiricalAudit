
import pandas as pd
import networkx as nx

from helpers.dag_packaging import save_fixed_dag, generate_dag_cpts, dag_cpt_synthesizer
from helpers.dependent_generators import dependent_dataset_generator
from pathlib import Path
from pprint import pformat
from data.proportion_dictionaries.dependent_proportions.dependent_origin_01 import spam_cpt, not_spam_cpt

# [===================================================================================================]

# dependent_workshop.py is the file where the DAGs, conditional dependence relations within said DAGs, and observations are generated.
# All synthesized structures and relations are mapped into dictionaries, dataset and .graphml
# The final Bernoulli datasets are then fitted into a BernoulliNB model within bernoulli_dependent.py
# This is ran before bernoulli_dependent.py, and its results are stored in various directories in data/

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

save_fixed_dag(dag_01, "data/dependent_graphs/dag_01.graphml")

# Generate and assemble class dataset
testing_spam_dataset = dependent_dataset_generator(dag_01, spam_cpt, 4000, 1, "Spam")
testing_ham_dataset = dependent_dataset_generator(dag_01, not_spam_cpt, 6000, 1, "Not Spam")
testing_full_dataset = pd.concat([testing_ham_dataset, testing_spam_dataset], ignore_index = True)
final_testing_dataset = testing_full_dataset.sample(frac = 1, random_state = 5).reset_index(drop = True)

output_path = Path("data/dependent_datasets/dependent_data01.csv")
output_path.parent.mkdir(parents = True, exist_ok = True)

final_testing_dataset.to_csv(output_path, index = False)

spam_cpts = generate_dag_cpts(dag_01, random_state = 5)
not_spam_cpts = generate_dag_cpts(dag_01, random_state = 10)

# Write the CPTs into a Python file
output_path = Path("data/proportion_dictionaries/dependent_proportions/dependent_props_01.py")

output_path.parent.mkdir(parents = True, exist_ok = True)

with output_path.open("w", encoding = "utf-8") as file:
    file.write("spam_cpts = ")
    file.write(pformat(spam_cpts, sort_dicts=False))
    file.write("\n\nnot_spam_cpts = ")
    file.write(pformat(not_spam_cpts, sort_dicts = False))

# [===================================================================================================]

# Test 2 DAG
# Generating a DAG with a single root

dag_02 = dag_cpt_synthesizer(
    1, ["A"], 3, 0.4, 10,
    "data/dependent_graphs/dag_02.graphml",
    4000, 6000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data02.csv",
    (0.35, 0.15, 0.50),
    "dependent_props_02")

# [===================================================================================================]

# Test 3-10 DAG
# Generating a DAG with a larger scoped topology
# More subtrees, more dependency edges, encoded probability tables rather than programmer-decided ones

# Objective is parallel to how independent tests were done: Create a bigger scoped dataset with more complexity, and see how results differ
# Perhaps more discriminative features would improve and waive performance in various ways, similar with the conditional independent results

dag_03 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_03.graphml",
    4000, 6000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data03.csv",
    (0.35, 0.15, 0.50),
    "dependent_props_03"
)

# [===================================================================================================]

# Test 4: Tweaked Dependence Mode Odds [100% Neutral]
# Ambivalent

dag_04 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_04.graphml",
    4000, 6000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data04.csv",
    (0.0, 0.0, 1.00),
    "dependent_props_04"
)

# [===================================================================================================]

# Test 5: 10000 observations lowered to 1000
# Less Observations

dag_05 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_05.graphml",
    400, 600,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data05.csv",
    (0.35, 0.15, 0.50),
    "dependent_props_05"
)

# [===================================================================================================]

# Test 6: Priors are narrowed to 5% Spam, 95% Not Spam
# Class Prior Imbalance

dag_06 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_06.graphml",
    500, 9500,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data06.csv",
    (0.35, 0.15, 0.50),
    "dependent_props_06"
)

# [===================================================================================================]

# Test 7: Neutral dependence proportion is lowered, and Positive and Negative dependence modes are more frequent
# More Positive and Negative Dependence

dag_07 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_07.graphml",
    4000, 6000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data07.csv",
    (0.5, 0.3, 0.2),
    "dependent_props_07"
)

# [===================================================================================================]

# Test 8: Less one-dimensional neutrality than Test 4
# Larger Neutral Proportion

dag_08 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_08.graphml",
    4000, 6000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data08.csv",
    (0.1, 0.1, 0.8),
    "dependent_props_08"
)

# [===================================================================================================]

# Test 9: Test 6's Priors, but 5% Not Spam and 95% Spam instead
# Swapped Imbalanced Class Priors [Spam Majority]

dag_09 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_09.graphml",
    9500, 500,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data09.csv",
    (0.35, 0.15, 0.50),
    "dependent_props_09"
)

# [===================================================================================================]

# Test 10: Test 4's ambivalence, but the priors are equalized as well
# What if the priors were equal too?

dag_10 = dag_cpt_synthesizer(
    5, ["A", "B", "C", "D", "E"], 3, 0.3, 15,
    "data/dependent_graphs/dag_10.graphml",
    5000, 5000,
    "data/proportion_dictionaries/dependent_proportions",
    "data/dependent_datasets/dependent_data10.csv",
    (0.0, 0.0, 1.00),
    "dependent_props_10"
)

# [===================================================================================================]
