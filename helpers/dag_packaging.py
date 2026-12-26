
import networkx as nx
import numpy as np
import pandas as pd

from itertools import product
from helpers.dependent_generators import dependent_dataset_generator
from helpers.score_computers import dag_metrics
from pathlib import Path
from pprint import pformat

# [===================================================================================================]

# Generates a single DAG tree with one root node

# | prefix: Letter character. The DAGs in the repo are unlabelled for conditional dependence, so "Prefix#" is the naming convention for each node. Ex: "A0" is a root.
# | depth: The maximum integer depth the tree can be.
# | random_state: An RNG integer for deciding on the number of children of each node
# | min_children: The integer minimum number of children a node must at least have (except for the bottom depth nodes)
# | max_children: The integer maximum number of children a node could have (except for the bottom depth nodes)
# | child_probability: Float probability from 0 to 1. A random float is selected from 0 to 1, and if it's greater than this float, the child is created.

# Returns the generated DAG, alongside a nested list, with each list containing the nodes at each depth.

def simple_dag_generator(
    prefix,
    depth,
    random_state = None,
    min_children = 1,
    max_children = 3,
    max_parents = 3,
    child_probability = 0.7
):
    rng = np.random.default_rng(random_state)

    root = f"{prefix}0"
    node_levels = [[root]]

    # Initialize with the root
    dag = nx.DiGraph()
    dag.add_node(root)

    node_counter = 1

    for level in range(1, depth):
        current_level = []

        for parent in node_levels[level - 1]:

            if dag.out_degree(parent) >= max_children:
                continue

            n_children = rng.integers(
                min_children,
                max_children + 1
            )

            for _ in range(n_children):

                if dag.out_degree(parent) >= max_children:
                    break

                if rng.random() >= child_probability:
                    continue

                child = f"{prefix}{node_counter}"
                node_counter += 1

                dag.add_node(child)

                if dag.in_degree(child) < max_parents:
                    dag.add_edge(parent, child)
                    current_level.append(child)

        node_levels.append(current_level)

        if not current_level:
            break

    return dag, node_levels

# [===================================================================================================]

# Multiple DAGs created via simple_dag_generator() are combined here so they're separate subtrees in the same graph instance.

# | dags: A list of DAGs generated from simple_dag_generatior()

def compose_dags(dags):

    if not dags:
        raise ValueError("At least one DAG is required.")

    combined_dag = nx.compose_all(dags)

    if not nx.is_directed_acyclic_graph(combined_dag):
        raise ValueError("Combined graph is not a DAG.")

    return combined_dag

# [===================================================================================================]

# Repeats the child probability logic for implementing edges and children in simple_dag_generator()
# The graph is the DAG from compose_dags(dags), with the multiple subtrees combined together
# These subtrees are connected with more probabilistic edges, while abiding to the parameterized limits for children
# Curse of dimensionality is very prevalent based on the number of parents of a node

# | dag: The combined DAG of the multiple subtrees from compose_dags()
# | connection_probability: The float [0 to 1] odds of a proposed edge being created between two subtrees
# | random_state: The RNG integer for the random declaration
# | max_children: The maximum number of children a node can have (presumably same as when simple_dag_generator() was called)
# | max_children: The maximum number of parents a node can have (to prevent incomputable densities when probability tables are created)

def add_dependency_edges(dag, connection_probability, random_state=None,
                         max_children = 5, max_parents = 5):

    rng = np.random.default_rng(random_state)
    nodes = list(nx.topological_sort(dag))

    original_roots = {
        node for node in dag
        if dag.in_degree(node) == 0
    }

    for i, source in enumerate(nodes):
        for target in nodes[i + 1:]:
            if target in original_roots:
                continue

            if dag.has_edge(source, target):
                continue

            if dag.out_degree(source) >= max_children:
                continue

            if dag.in_degree(target) >= max_parents:
                continue

            if rng.random() < connection_probability:
                dag.add_edge(source, target)

    return dag

# [===================================================================================================]

# Returns a .graphml nx graph from within the repository, and checks if it's a DAG for conditional dependence compatibility

# | path: The repository path where the .graphml instance is located.

def load_fixed_dag(path):

    dag = nx.read_graphml(path)

    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Loaded graph is not a DAG.")

    return dag

# [===================================================================================================]

# Saves a .grapml nx graph into a position within the repository, and checks if it's a DAG to begin with.

# | dag: The directed acyclic graph aiming to be saved into the repository to be called later.
# | path: The path into the repository where the graph will be written

def save_fixed_dag(dag, path):

    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Cannot save a graph that is not a DAG.")

    nx.write_graphml(dag, path)

# [===================================================================================================]

# Helper to generate_dag_cpts()
# | rng: Integer value seed given to establish the generator
# | reference_min: The lowest float value the returned probability float could be
# | reference_max: The highest float value the returned probability float could be

# Returns a float value within the given parameters for probabiity table generation

def generate_reference_probability(
    rng,
    reference_min = 0.2,
    reference_max = 0.8
):
    return round(float(rng.uniform(reference_min, reference_max)), 4)

# [===================================================================================================]

# Helper to generate_dag_cpts()

# Returns one conditional probabiity based on a reference probability, as well as an assigned dependence mode
# A positive, negative or neutral mode is provided, and their resulting margins will adjust a given value in reference

# | reference: A float from 0 to 1 from generate_reference_probability() calls
# | mode: The string selected type of dependence that the function should induce
# | rng: The integer random value for RNG
# | min_magnitude: The float minimum shift in value that could be generated once the mode is selected
# | max_magnitude: The float maximum shift in value that could be generated once the mode is selected
# | neutral_tolerance: The float neutral-specific mode margin for adjusting relatively ambivalent probabilities


def generate_probability(
    reference,
    mode,
    rng,
    min_magnitude = 0.05,
    max_magnitude = 0.25,
    neutral_tolerance = 0.02
):

    magnitude = rng.uniform(min_magnitude, max_magnitude)

    if mode == "positive":
        probability = reference + magnitude

    elif mode == "negative":
        probability = reference - magnitude

    elif mode == "neutral":
        probability = reference + rng.uniform(-neutral_tolerance, neutral_tolerance)

    else:
        raise ValueError("Unknown dependence mode.")

    return round(float(np.clip(probability, 0.001, 0.999)), 4)

# [===================================================================================================]

# Generates a complete collection of conditional probability tables for the nodes of a DAG
# Output is expected to be used as a value object alongside the DAG itself for generating conditionally dependent data

# | dag: The topology DAG and the nodes that the probability tables will be based on
# | random_state: The integer random variable given to RNG
# | modes: A list of the possible three dependence modes that may be given to a particular parent-node relationship (typically the ones already given)
# | mode_proportions: A tuple of float proportions that sum to 1, describing the proportion of the modes in the list 'modes'
# | min_magnitude: The float minimum shift in value that could be generated once the mode is selected
# | max_magnitude: The float maximum shift in value that could be generated once the mode is selected
# | neutral_tolerance: The float neutral-specific mode margin for adjusting relatively ambivalent probabilities
# | reference_min: The lowest possible RNG float that could be generated from randomness
# | reference_max: The highest possible RNG float that could be generated from randomness

# Returns a nested dictionary where every node has its combination feature probabilities listed within tables

def generate_dag_cpts(
    dag,
    random_state = None,
    modes = ("positive", "negative", "neutral"),
    mode_proportions = (0.35, 0.15, 0.50),
    min_magnitude = 0.05,
    max_magnitude = 0.25,
    neutral_tolerance = 0.02,
    reference_min = 0.2,
    reference_max = 0.8
):

    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Input graph must be a DAG.")

    if len(modes) != len(mode_proportions):
        raise ValueError("Modes and proportions must have equal lengths.")

    if not np.isclose(sum(mode_proportions), 1.0):
        raise ValueError("Mode proportions must sum to 1.")

    if not 0 < reference_min < reference_max < 1:
        raise ValueError("Invalid reference probability boundaries.")

    if not 0 < min_magnitude <= max_magnitude:
        raise ValueError("Invalid magnitude boundaries.")

    if neutral_tolerance < 0:
        raise ValueError("Neutral tolerance cannot be negative.")

    rng = np.random.default_rng(random_state)

    cpts = {}

    for node in nx.topological_sort(dag):

        parents = list(dag.predecessors(node))
        configurations = list(product([0, 1], repeat=len(parents)))

        reference = generate_reference_probability(rng, reference_min, reference_max)

        cpt = {}
        for i, configuration in enumerate(configurations):
            if i == 0:
                cpt[configuration] = reference
                continue

            mode = rng.choice(modes, p = mode_proportions)

            cpt[configuration] = generate_probability(
                reference,
                mode,
                rng,
                min_magnitude,
                max_magnitude,
                neutral_tolerance
            )

        cpts[node] = cpt

    return cpts

# [===================================================================================================]

# Generates multiple DAGs and composes them into a single dependency structure.
# Additional edges are introduced according to a specified connection probability.
# Separate Spam and Not Spam CPTs are generated using programmer-defined dependency-mode proportions.
# Observations are sampled from their respective class-specific Bayesian networks.
# Random seeds are derived from a master seed for reproducibility.
# The DAG, CPT dictionaries, and shuffled dataset are saved to their specified paths.

# | num_trees: Number of DAGs to generate.
# | prefixes: Unique node-name prefixes for each DAG.
# | depth: Generation depth of each DAG.
# | connection_probability: Probability of adding eligible dependency edges.
# | master_seed: Master seed for deriving independent random states.
# | dag_save_path: Output path for the composed DAG.
# | num_spam_obs / num_ham_obs: Number of observations per class.
# | proportion_path: Directory for saving CPT dictionaries.
# | dataset_path: Output path for the generated dataset.
# | m_props: Programmer-defined proportions for dependency-generation modes.
# | experiment_name: CPT dictionary filename identifier.

def dag_cpt_synthesizer(
    num_trees, prefixes, depth, connection_probability,
    master_seed, dag_save_path, num_spam_obs, num_ham_obs,
    proportion_path, dataset_path, m_props, experiment_name
):

    if len(prefixes) != num_trees:
        raise ValueError("Number of prefixes must equal num_trees.")

    if len(set(prefixes)) != len(prefixes):
        raise ValueError("Prefixes must be unique.")

    seed_sequence = np.random.SeedSequence(master_seed)
    child_seeds = seed_sequence.spawn(6)

    (r_state, cpt_spam_state, cpt_ham_state, gen_spam_seed, gen_ham_seed,
     scramble_seed) = [int(seed.generate_state(1)[0]) for seed in child_seeds]

    dags = []
    levels = []

    for i in range(num_trees):
        prefix = f"{prefixes[i]}{i}_"
        dag, node_levels = simple_dag_generator(prefix, depth, i)
        dags.append(dag)
        levels.append(node_levels)

    dag = compose_dags(dags)
    final_dag = add_dependency_edges(dag, connection_probability, r_state)

    # Save graph
    graph_path = Path(dag_save_path)
    graph_path.parent.mkdir(parents = True, exist_ok = True)
    save_fixed_dag(final_dag, graph_path)

    print(dag_metrics(final_dag))

    spam_cpts = generate_dag_cpts(
        final_dag, random_state = cpt_spam_state,
        mode_proportions = m_props
    )
    not_spam_cpts = generate_dag_cpts(
        final_dag, random_state = cpt_ham_state,
        mode_proportions = m_props
    )

    # Save CPT dictionaries
    output_path = Path(proportion_path) / f"{experiment_name}.py"
    output_path.parent.mkdir(parents = True, exist_ok = True)

    with output_path.open("w", encoding = "utf-8") as file:
        file.write("spam_cpts = ")
        file.write(pformat(spam_cpts, sort_dicts=False))
        file.write("\n\nnot_spam_cpts = ")
        file.write(pformat(not_spam_cpts, sort_dicts=False))

    # Generate datasets
    spam_dataset = dependent_dataset_generator(final_dag, spam_cpts, num_spam_obs, gen_spam_seed, "Spam")
    ham_dataset = dependent_dataset_generator(final_dag, not_spam_cpts, num_ham_obs, gen_ham_seed, "Not Spam")

    testing_full_dataset = pd.concat([ham_dataset, spam_dataset], ignore_index = True)

    final_testing_dataset = (testing_full_dataset.sample(frac = 1, random_state = scramble_seed).reset_index(drop = True))

    # Save dataset
    dataset_output_path = Path(dataset_path)
    dataset_output_path.parent.mkdir(parents=True, exist_ok=True)
    final_testing_dataset.to_csv(dataset_output_path, index=False)

    return final_dag