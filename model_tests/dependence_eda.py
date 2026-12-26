
import networkx as nx

from helpers.dag_packaging import load_fixed_dag
from helpers.score_computers import dag_metrics, inspect_dependent_experiment
import data.proportion_dictionaries.dependent_proportions.dependent_props_03 as test03
import data.proportion_dictionaries.dependent_proportions.dependent_props_04 as test04
import data.proportion_dictionaries.dependent_proportions.dependent_props_07 as test07
import data.proportion_dictionaries.dependent_proportions.dependent_props_08 as test08

# [===================================================================================================]

# dependence_eda.py is where scores and metrics pertaining to the DAGs and dependence relations are evaluated
# Model behavior is heavily dependent on the relations and trends of its given data, especially in terms of conditional dependence
# Examining the testing material before the model is ran can provide insights for why certain model performance outcomes occurred

# Result displays are relatively bulky, so release comments based on what experiments are being examined.

# [===================================================================================================]

"""
# Evaluating the metrics of the manual, one-root and multi-root DAGs used throughout the conditional dependence examinations
dag_01_metrics = dag_metrics(load_fixed_dag("data/dependent_graphs/dag_01.graphml"))
dag_02_metrics = dag_metrics(load_fixed_dag("data/dependent_graphs/dag_02.graphml"))
dag_03_metrics = dag_metrics(load_fixed_dag("data/dependent_graphs/dag_03.graphml"))
print(dag_01_metrics)
print(dag_02_metrics)
print(dag_03_metrics)
"""

# print(inspect_dependent_experiment("TEST #3 EVALUATION", load_fixed_dag("data/dependent_graphs/dag_03.graphml"), test03.spam_cpts, test03.not_spam_cpts))
# print(inspect_dependent_experiment("TEST #4 EVALUATION", load_fixed_dag("data/dependent_graphs/dag_03.graphml"), test04.spam_cpts, test04.not_spam_cpts))
# print(inspect_dependent_experiment("TEST #7 EVALUATION", load_fixed_dag("data/dependent_graphs/dag_03.graphml"), test07.spam_cpts, test07.not_spam_cpts))
# print(inspect_dependent_experiment("TEST #8 EVALUATION", load_fixed_dag("data/dependent_graphs/dag_03.graphml"), test08.spam_cpts, test08.not_spam_cpts))