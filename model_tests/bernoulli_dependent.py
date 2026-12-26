
import pandas as pd

from helpers.dag_packaging import load_fixed_dag
from helpers.model_runners import dependent_model_run
from pathlib import Path
from sklearn.naive_bayes import BernoulliNB

# [===================================================================================================]

# Model Generation: 0.1 Smoothing and 1 [Laplace] Smoothing

a_model = BernoulliNB(
    alpha = 0.1,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

b_model = BernoulliNB(
    alpha = 1.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

Path("results/dependent_results").mkdir(parents = True, exist_ok = True)

# [===================================================================================================]

# DESCRIPTION FOR DEPENDENCE SECTION

# [===================================================================================================]

# Simple_fixed_dependency_dag.graphml was created manually without generative functions
# The probability tables within each feature/node were also manually written and selected

dag = load_fixed_dag("data/12_dependent_graphs/simple_fixed_dependency_dag.graphml")  # Topology DAG
dataset = pd.read_csv("data/02_dependent_datasets/final_testing_dataset.csv")  # Observational Data

# Terminology: A DAG is a 'directed acyclic graph'. It is used as a Bayesian network for simulating conditional dependence, given a class.
# The following tests depend on the dependence DAG to generate feature priors and observations for BernoulliNB testing.
# The same DAG topology is used for both the "Spam" and "Not Spam" DAGs. What differs is their probability tables for each feature/node.

# [===================================================================================================]

# TEST 1: Laplace smoothing, 0.2 TT Split
# How does BernoulliNB perform with a small scaled dependency DAG representing feature relations?

# !!! CLARIFY OBSERVATION COUNTS

final_df = dependent_model_run(b_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test01.csv", index = True)

# [===================================================================================================]

# TEST 2: Same settings as Test 1, but the TT split is 50% for both Spam and Not-Spam
final_df = dependent_model_run(b_model, dataset, 0.5, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test02.csv", index = True)

# [===================================================================================================]

# TEST 3: Same settings as Test 1, but smoothing is lowered to 0.1.
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test03.csv", index = True)

# [===================================================================================================]

# TEST 4: Ambivalence
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test04.csv", index = True)

# [===================================================================================================]

# TEST 5: Less Observations
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test05csv", index = True)

# [===================================================================================================]

# TEST 6: Poor Priors
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test06.csv", index = True)

# [===================================================================================================]

# TEST 7: More +/- Dependence
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test07.csv", index = True)

# [===================================================================================================]

# TEST 8: Larger Neutral Proportion
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test08.csv", index = True)

# [===================================================================================================]

# TEST ?: Laplace smoothing, 10000 observations, 0.2 TT split.
# With the larger topology and generative probability tables for each feature/node, how does BernoulliNB perform?

edge_dag = load_fixed_dag("data/12_dependent_graphs/testing_dag.graphml")  # Topology DAG
final_testing_dataset = pd.read_csv("data/02_dependent_datasets/larger_testing_dataset.csv")

final_df = dependent_model_run(b_model, final_testing_dataset, 0.2, 1, "Class", "Not Spam", "Spam")
final_df.to_csv("data/02_dependent_datasets/dependent_test04.csv", index = True)
# Adjust this path later

# [===================================================================================================]
