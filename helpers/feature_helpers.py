
from itertools import product
from helpers.dependent_generators import find_parents, find_topo_order
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

# [===================================================================================================]

# Returns the list of feature names that make up a proportions dictionary.
# Used for the conditional independence proportion dictionaries

# | class_proportions: The class_proportions nested dictionary within proportion_dictionaries/independent_proportions.py
# | proportions: The specific class dictionary within class_proportions that was of interest for the model being ran with this call

def retrieve_feature_names(class_proportions, proportions):
    all_keys = []
    for key in class_proportions[proportions]:
       all_keys.extend(class_proportions[proportions][key].keys())
    return sorted(set(all_keys) - {"frequency"})

# [===================================================================================================]

# Returns a version of class_proportions; a nested dictionary, to hold features that don't exist for each class
# Features don't always have total overlap, so it checks to ensure features that are missing are appended and rendered to 0.0.

# | class_proportions: The class_proportions nested dictionary within proportion_dictionaries/independent_proportions.py
# | proportions: The specific class dictionary within class_proportions that was of interest for the model being ran with this call

def normalize_features(class_proportions, proportions):
    spam_keys = set(class_proportions[proportions]["Spam"].keys()) - {"frequency"}
    ham_keys = set(class_proportions[proportions]["Not Spam"].keys()) - {"frequency"}

    missing_features = spam_keys ^ ham_keys

    for feature in missing_features:
        class_proportions[proportions]["Spam"].setdefault(feature, 0.0)
        class_proportions[proportions]["Not Spam"].setdefault(feature, 0.0)
    return class_proportions

# [===================================================================================================]

# Converts a CPT dictionary into a TabularCPD object that pgmpy can interpret
# Used node by node within obtain_feature_priors()

# | node: The node whose table is being converted
# | parent_node: A list of that node's parents
# | cpt: The class probability table of that node

def convert_cpt_to_tabular_cpd(node, parent_nodes, cpt):

    states = [0, 1]
    parent_combinations = list(product(states, repeat = len(parent_nodes)))
    probability_zero = []
    probability_one = []

    # TabularCPD objects need both the X = 1 and X = 0 child states
    for combination in parent_combinations:
        p_one = cpt[combination]
        p_zero = 1 - p_one
        probability_zero.append(p_zero)
        probability_one.append(p_one)

    cpd = TabularCPD(
        variable = node,
        variable_card = 2,
        values = [probability_zero, probability_one],
        evidence = parent_nodes if parent_nodes else None,
        evidence_card = [2] * len(parent_nodes) if parent_nodes else None,
        state_names = {variable: states for variable in [node] + parent_nodes}
    )

    return cpd

# [===================================================================================================]

# Calculates the theoretical marginal probability of each feature being present
# Returns a dictionary of marginal probabilities; an entry for each node in the DAG

# | dag: The DAG of the conditional dependence graph
# | class_tables: The probabiltity tables of the class that the DAG represents

def obtain_feature_priors(dag, class_tables):
    model = DiscreteBayesianNetwork(dag)

    dict_parents = find_parents(dag)
    topo_order = find_topo_order(dag)

    cpds = []
    for node in dict_parents:
        cpd = convert_cpt_to_tabular_cpd(
            node = node,
            parent_nodes = dict_parents[node],
            cpt = class_tables[node]
        )
        cpds.append(cpd)

    model.add_cpds(*cpds)

    inference = VariableElimination(model)

    feature_dict = {}
    for node in topo_order:
        result = inference.query(variables = [node], show_progress = False)
        feature_dict[node] = float(round(result.get_value(**{node: 1}), 4))

    return feature_dict

# [===================================================================================================]

# Calculates the empirical marginal feature probabilities directly from a generated dataset

# | dataset: An already-generated dataset with Bernoulli feature values and given classes within observations

# Returns a list of two dictionaries; one for each class. Spam and Not Spam.

def empirical_feature_priors(dataset):
    feature_columns = dataset.columns.drop("Class")
    spam_empirical_priors = (dataset.loc[dataset["Class"] == "Spam", feature_columns].mean().to_dict())
    not_spam_empirical_priors = (dataset.loc[dataset["Class"] == "Not Spam", feature_columns].mean().to_dict())

    spam_empirical_priors = {
    node: round(value, 4)
    for node, value in spam_empirical_priors.items()
}

    not_spam_empirical_priors = {
    node: round(value, 4)
    for node, value in not_spam_empirical_priors.items()
}

    return [spam_empirical_priors, not_spam_empirical_priors]
