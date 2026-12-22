
from itertools import product
import networkx as nx
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

def retrieve_feature_names(class_proportions, proportions):
    all_keys = []
    for key in class_proportions[proportions]:
       all_keys.extend(class_proportions[proportions][key].keys())
    return sorted(set(all_keys) - {"frequency"})

def normalize_features(class_proportions, proportions):
    spam_keys = set(class_proportions[proportions]["Spam"].keys()) - {"frequency"}
    ham_keys = set(class_proportions[proportions]["Not Spam"].keys()) - {"frequency"}

    missing_features = spam_keys ^ ham_keys

    for feature in missing_features:
        class_proportions[proportions]["Spam"].setdefault(feature, 0.0)
        class_proportions[proportions]["Not Spam"].setdefault(feature, 0.0)
    return class_proportions

def convert_cpt_to_tabular_cpd(node, parent_nodes, cpt):

    states = [0, 1]
    parent_combinations = list(product(states, repeat = len(parent_nodes)))
    probability_zero = []
    probability_one = []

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


def obtain_feature_priors(dag, class_tables):
    model = DiscreteBayesianNetwork(dag)

    dict_parents = {}
    topo_order = list(nx.topological_sort(dag))

    for node in topo_order:
        dict_parents[node] = list(dag.predecessors(node))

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


def ancestral_sampling(dataset):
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
