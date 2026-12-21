
from itertools import product
import numpy as np
import networkx as nx

dag = nx.DiGraph()

def random_number_generator(random_state):
    rng = np.random.default_rng(random_state)
    return rng

def simple_dag_generator(prefix, depth, default_state, min_children, max_children, child_probability):

    root = f"{prefix}0"

    node_levels = [[root]]
    dag = nx.DiGraph()
    dag.add_node(root)

    node_counter = 1
    rng = np.random.default_rng(default_state)

    for level in range(1, depth):
        current_level = []

        for parent in node_levels[level - 1]:
            n_children = rng.integers(min_children, max_children + 1)

            for _ in range(n_children):
                if rng.random() < child_probability:
                    child = f"{prefix}{node_counter}"
                    node_counter += 1

                    dag.add_node(child)
                    dag.add_edge(parent, child)

                    current_level.append(child)

        node_levels.append(current_level)

        if not current_level:
            break

    return dag, node_levels

def connect_dags(dags, random_state = None):
    rng = np.random.default_rng(random_state)
    combined_dag = nx.compose_all(dags)
    return combined_dag

def add_dependency_edges(dag, connection_probability, random_state=None):

    rng = np.random.default_rng(random_state)

    nodes = list(nx.topological_sort(dag))

    for i, source in enumerate(nodes):
        for target in nodes[i + 1:]:

            if dag.has_edge(source, target):
                continue

            if rng.random() < connection_probability:
                dag.add_edge(source, target)

    return dag

def load_fixed_dag(path="fixed_dependency_dag.graphml"):
    baseline_dag = nx.read_graphml(path)

    if not nx.is_directed_acyclic_graph(baseline_dag):
        raise ValueError("Loaded graph is not a DAG.")

    return baseline_dag

def get_node_parents(dag):
    node_parents = {}

    for node in dag.nodes:
        parents = list(dag.predecessors(node))
        node_parents[node] = parents

    return node_parents

def generate_conditional_probabilities(parents):
    configurations = product([0, 1], repeat = len(parents))

    probabilities = {
        configuration: 0.0
        for configuration in configurations
    }

    return probabilities

def node_probability_assignments(dag, positive, negative, neutral):
    if not np.isclose(positive + negative + neutral, 1.0):
        raise ValueError("Association probabilities must sum to 1.")

    rng = np.random.default_rng()

    association_types = ["positive", "negative", "neutral"]
    association_probabilities = [positive, negative, neutral]

    node_assignments = {}

    for node in dag.nodes:
        parents = list(dag.predecessors(node))
        node_assignments[node] = {}

        for parent in parents:
            association = rng.choice(
                association_types,
                p = association_probabilities
            )

            node_assignments[node][parent] = association

    return node_assignments

def initialize_node_probabilities(dag):
    for node in dag.nodes:
        parents = list(dag.predecessors(node))

        configurations = product([0, 1], repeat=len(parents))

        probabilities = {
            configuration: 0.0
            for configuration in configurations
        }

        dag.nodes[node]["conditional_probabilities"] = probabilities

    return dag

CLASS_SPECTRUM = {
    "Strong Spam": (0.95, 0.05),
    "Moderate Spam": (0.80, 0.25),
    "Weak Spam": (0.65, 0.45),
    "Shared": (0.50, 0.50),
    "Weak Not Spam": (0.45, 0.65),
    "Moderate Not Spam": (0.25, 0.80),
    "Strong Not Spam": (0.05, 0.95)
}

CLASS_PROPORTIONS = {
    "Strong Spam": 0.10,
    "Moderate Spam": 0.15,
    "Weak Spam": 0.15,
    "Shared": 0.20,
    "Weak Not Spam": 0.15,
    "Moderate Not Spam": 0.15,
    "Strong Not Spam": 0.10
}

ASSOCIATION_STRENGTHS = {
    "Weak": 0.10,
    "Moderate": 0.30,
    "Strong": 0.60
}

ASSOCIATION_PROPORTIONS = {
    "Positive": 0.35,
    "Negative": 0.15,
    "Ambivalent": 0.50
}

def logit(p):
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def generate_node_baselines(dag, random_state=None):
    rng = np.random.default_rng(random_state)

    categories = list(CLASS_PROPORTIONS)
    weights = list(CLASS_PROPORTIONS.values())

    for node in dag.nodes:
        category = rng.choice(categories, p=weights)

        spam_baseline, not_spam_baseline = (
            CLASS_SPECTRUM[category]
        )

        dag.nodes[node]["class_category"] = category

        dag.nodes[node]["baseline_probabilities"] = {
            "Spam": spam_baseline,
            "Not Spam": not_spam_baseline
        }

    return dag

def generate_edge_associations(
    dag,
    random_state=None,
    use_indegree_modifier=True
):
    rng = np.random.default_rng(random_state)

    association_types = list(ASSOCIATION_PROPORTIONS)
    association_weights = list(
        ASSOCIATION_PROPORTIONS.values()
    )

    strength_types = list(ASSOCIATION_STRENGTHS)
    strength_weights = [0.50, 0.35, 0.15]

    for source, target in dag.edges:
        target_indegree = dag.in_degree(target)

        # Optional structural modifier.
        modifier = (
            1 / (1 + 0.15 * target_indegree)
            if use_indegree_modifier
            else 1.0
        )

        class_associations = {}

        for class_name in ("Spam", "Not Spam"):
            association_type = rng.choice(
                association_types,
                p=association_weights
            )

            if association_type == "Ambivalent":
                effect = rng.uniform(-0.05, 0.05)

            else:
                strength_type = rng.choice(
                    strength_types,
                    p=strength_weights
                )

                magnitude = ASSOCIATION_STRENGTHS[
                    strength_type
                ]

                sign = (
                    1 if association_type == "Positive"
                    else -1
                )

                effect = sign * magnitude

            class_associations[class_name] = (
                effect * modifier
            )

        dag.edges[source, target][
            "association_effects"
        ] = class_associations

    return dag

def initialize_node_probabilities(dag):
    for node in dag.nodes:
        parents = list(dag.predecessors(node))

        configurations = product([0, 1], repeat=len(parents))

        baselines = dag.nodes[node]["baseline_probabilities"]

        class_tables = {}

        for class_name in ("Spam", "Not Spam"):
            baseline = baselines[class_name]
            intercept = logit(baseline)

            probabilities = {}

            for configuration in product(
                [0, 1],
                repeat=len(parents)
            ):
                log_odds = intercept

                for parent, parent_value in zip(
                    parents, configuration
                ):
                    effect = dag.edges[parent, node][
                        "association_effects"
                    ][class_name]

                    log_odds += effect * parent_value

                probabilities[configuration] = sigmoid(
                    log_odds
                )

            class_tables[class_name] = probabilities

        dag.nodes[node][
            "conditional_probabilities"
        ] = class_tables

    return dag

dag_a, levels_a = simple_dag_generator(
    prefix="A",
    depth = 3,
    default_state = 20,
    min_children = 1,
    max_children = 3,
    child_probability = 0.6
)

dag_b, levels_b = simple_dag_generator(
    prefix="B",
    depth = 3,
    default_state = 25,
    min_children = 1,
    max_children = 3,
    child_probability = 0.6
)

dags = [dag_a, dag_b]

final_dag = connect_dags(dags, random_state = 42)
assert nx.is_directed_acyclic_graph(final_dag)

final_dependency_dag = add_dependency_edges(final_dag, 0.15, 42)
assert nx.is_directed_acyclic_graph(final_dependency_dag)

nx.write_graphml(
    final_dependency_dag,
    "simple_fixed_dependency_dag.graphml"
)

def feature_computer(dag, class_dictionary):

    topological_order = list(nx.topological_sort(dag))
    parent_dictionary = {}
    feature_dictionary = {}

    for node in topological_order:
        node_parents = dag.predecessors(node)
        parent_dictionary[node] = list(node_parents)

    for node in parent_dictionary:

        # Base Case: It is a root node
        if not parent_dictionary[node]:
            feature_dictionary[node] = class_dictionary[node]

        # Parent values for parent = 0 and parent = 1 are in feature_dictionary, via 1 - parent or parent
        # The other value of the existing prior is within the dependent_proportions dictionary from a lookup
        # We need to multiply those two together, then multiply the products
        # Then append the result as a dictionary entry into feature_dictionary

        products = []
        node_parents = parent_dictionary[node]
        num_parents = len(node_parents)
        
# spam_cpt["A2"][(0, 1)][1] returns the second digit of the feature dictionary's A2 node
# for key in spam_cpt["A2"]
#   print(key[1])


# We're going to return a dictionary of proportions.
# Ex:
# dict = {
#   "X0": 0.72
# }

# Ran to produce [fixed_dependency_dag.graphml]

dag_y, levels_y = simple_dag_generator(
    prefix="Y",
    depth = 3,
    default_state = 20,
    min_children = 2,
    max_children = 5,
    child_probability = 0.6
)

dag_z, levels_z = simple_dag_generator(
    prefix="Z",
    depth = 3,
    default_state = 25,
    min_children = 2,
    max_children = 7,
    child_probability = 0.55
)

dags = [dag_y, dag_z]

final_dag = connect_dags(dags, random_state = 42)
assert nx.is_directed_acyclic_graph(final_dag)

final_dependency_dag = add_dependency_edges(final_dag, 0.15, 42)
assert nx.is_directed_acyclic_graph(final_dependency_dag)

nx.write_graphml(final_dependency_dag, "second_fixed_dependency_dag.graphml")