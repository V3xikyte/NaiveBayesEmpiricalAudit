
from helpers.score_computers import dag_metrics
from helpers.feature_helpers import obtain_feature_priors, ancestral_sampling
from helpers.model_runners import dependent_model_run
import networkx as nx
import pandas as pd
from pathlib import Path
from proportion_dictionaries.dependent_proportions import spam_cpt, not_spam_cpt
from sklearn.naive_bayes import BernoulliNB

# Preparation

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

dag = nx.read_graphml("data/dependent_graphs/simple_fixed_dependency_dag.graphml")
dataset = pd.read_csv("data/dependent_datasets/final_testing_dataset.csv")

# graph_metrics = dag_metrics(dag)

spam_priors = obtain_feature_priors(dag, spam_cpt)
not_spam_priors = obtain_feature_priors(dag, not_spam_cpt)

# Left dictionary is Spam, right dictionary is Not-Spam
prior_lists = ancestral_sampling(dataset)

# Feature Priors: Ancestral Sampling with 6000 Ham and 4000 Spam vs Variable Elimination
# print(prior_lists[0])
# print(spam_priors)
# print("\n")
# print(prior_lists[1])
# print(not_spam_priors)

# Classic case
final_df = dependent_model_run(b_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/dependent_datasets/dependent_small.csv", index = True)

# Even split?
final_df = dependent_model_run(b_model, dataset, 0.5, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/dependent_datasets/split_dependent_small.csv", index = True)

# Lower smoothing?
final_df = dependent_model_run(a_model, dataset, 0.2, 5, "Class", "Not Spam", "Spam")
final_df.to_csv("data/dependent_datasets/weaksmoothing_dependent_small.csv", index = True)