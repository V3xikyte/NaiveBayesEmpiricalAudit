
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

results_path = Path("results/dependent_results")
results_path.mkdir(parents = True, exist_ok = True)

# [===================================================================================================]

# bernoulli_dependent.py is the main function calling domain for where model fitting and evaluation dataframes are generated.
# Data and relations generated within dependent_workshop.py are brought here via paths and fit into BernoulliNB models.
# The performance metrics and scores are organized into dataframes, and are stored in results/dependent_results
# The numbers pertaining to the data and results are the same as the number of the test itself.

# The entire section here is dedicated to conditional dependence behavioral tests.
# bernoulli_independent.py is where the conditional independence behavioral tests are conducted.
# They are separate within the repository.

# [===================================================================================================]

# MANUAL DEPENDENCY DAG
# The manually constructed DAG and its CPTs were used to generate Dataset 01.

dag_01 = load_fixed_dag("data/dependent_graphs/dag_01.graphml")  # Topology DAG
dataset_01 = pd.read_csv("data/dependent_datasets/dependent_data01.csv")  # Observational Data

# Terminology: A DAG is a directed acyclic graph.
# It is used as a Bayesian network for simulating conditional dependence, given a class.
# The same DAG topology is used for both Spam and Not Spam.
# What differs is their probability tables for each feature/node.

# All of these need metric and score discussions from the score_computer() functions
# That way we understand topology and dependence considerations before the model is ran
# Such details are elaborated on within dependence_eda.py

# [===================================================================================================]

# TEST 1.1: Laplace smoothing, 0.2 TT Split
# How does BernoulliNB perform with a small scaled dependency DAG representing feature relations?

final_df = dependent_model_run(b_model, dataset_01, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results011.csv", index = True)

# [===================================================================================================]

# TEST 1.2: Same settings as Test 1, but the TT split is 50% for both Spam and Not-Spam
final_df = dependent_model_run(b_model, dataset_01, 0.5, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results012.csv", index = True)

# [===================================================================================================]

# TEST 1.3: Same settings as Test 1, but smoothing is lowered to 0.1.
final_df = dependent_model_run(a_model, dataset_01, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results013.csv", index = True)

# [===================================================================================================]

# 1 [Laplace] Smoothing, 0.6 vs 0.4 Feature Priors, 0.2 TT Split, 10000 Observations
# Single Root Tree

dataset_02 = pd.read_csv("data/dependent_datasets/dependent_data02.csv")

final_df = dependent_model_run(b_model, dataset_02, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results02.csv", index = True)

# [===================================================================================================]

# 1 [Laplace] Smoothing, 0.6 vs 0.4 Feature Priors, 0.2 TT Split, 10000 Observations
# Multi Root Tree

dataset_03 = pd.read_csv("data/dependent_datasets/dependent_data03.csv")

final_df = dependent_model_run(b_model, dataset_03, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results03.csv", index = True)

# [===================================================================================================]

dataset_04 = pd.read_csv("data/dependent_datasets/dependent_data04.csv")

# TEST 4: Ambivalence
# With Test 3's Multi-Dag [5 Root] Tree
# The dependence model for every node relation is "neutral", so a small CPT change across nodes

final_df = dependent_model_run(b_model, dataset_04, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results04.csv", index = True)

# [===================================================================================================]

dataset_05 = pd.read_csv("data/dependent_datasets/dependent_data05.csv")

# TEST 5: Less Observations
# 1 [Laplace] Smoothing, 0.6 vs 0.4 Feature Priors, 0.2 TT Split, 1000 Observations
# With Test 3's Multi-Dag [5 Root] Tree
# Only 1000 observations instead of 10000

final_df = dependent_model_run(b_model, dataset_05, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results05.csv", index = True)

# [===================================================================================================]

dataset_06 = pd.read_csv("data/dependent_datasets/dependent_data06.csv")

# TEST 6: Poor Priors
# With Test 3's Multi-Dag [5 Root] Tree
# 1 [Laplace] Smoothing, 0.95 [Not Spam] vs 0.05 [Spam] Feature Priors, 0.2 TT Split, 10000 Observations
# A class prior disparity is generated

final_df = dependent_model_run(b_model, dataset_06, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results06.csv", index = True)

# [===================================================================================================]

dataset_07 = pd.read_csv("data/dependent_datasets/dependent_data07.csv")

# TEST 7: More +/- Dependence
# With Test 3's Multi-Dag [5 Root] Tree
# Instead of 50% Neutral, 35% Positive, and 15% Negative dependence mode proportions
# It is now 50% Positive, 30% Negative and 20% Neutral

final_df = dependent_model_run(b_model, dataset_07, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results07.csv", index = True)

# [===================================================================================================]

dataset_08 = pd.read_csv("data/dependent_datasets/dependent_data08.csv")

# TEST 8: Larger Neutral Dependence Proportion
# With Test 3's Multi-Dag [5 Root] Tree
# Similar to Test 4, but instead of total neutrality, it is 80% Neutrality with 10% Positive and 10% Negative

final_df = dependent_model_run(b_model, dataset_08, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results08.csv", index = True)

# [===================================================================================================]

dataset_09 = pd.read_csv("data/dependent_datasets/dependent_data09.csv")

# TEST 9: Poor Priors #2
# With Test 3's Multi-Dag [5 Root] Tree
# What if Spam is instead 0.95, and Not Spam is 0.05?

final_df = dependent_model_run(b_model, dataset_09, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results09.csv", index = True)

# [===================================================================================================]

dataset_10 = pd.read_csv("data/dependent_datasets/dependent_data10.csv")

# TEST 9: Poor Priors #2
# With Test 3's Multi-Dag [5 Root] Tree
# What if Spam is instead 0.95, and Not Spam is 0.05?

final_df = dependent_model_run(b_model, dataset_10, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("results/dependent_results/dependent_results10.csv", index = True)

# [===================================================================================================]
