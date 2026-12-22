
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

def models_and_matrices(dataframes, model, classifier, t_size, r_state, negative_label, positive_label):

    matrix_package = []

    training_matrices = []
    testing_matrices = []
    training_num = None
    testing_num = None

    for df in dataframes:

        # Train-Test Split and Setup
        X = df.drop(columns = [classifier])
        y = df[classifier]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size = t_size, random_state = r_state, stratify = y
        )

        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        training_matrices.append(confusion_matrix(y_train, y_train_pred, labels = [negative_label, positive_label]))
        testing_matrices.append(confusion_matrix(y_test, y_test_pred, labels = [negative_label, positive_label]))

        training_num = len(y_train)
        testing_num = len(y_test)

    matrix_package.append([training_matrices, training_num])
    matrix_package.append([testing_matrices, testing_num])

    return matrix_package

def average_matrices(matrices):

    training_matrices = matrices[0][0]
    testing_matrices = matrices[1][0]
    training_num = matrices[0][1]
    testing_num = matrices[1][1]

    training_tn, training_fp, training_fn, training_tp = [], [], [], []
    testing_tn, testing_fp, testing_fn, testing_tp = [], [], [], []

    for matrix in training_matrices:
        training_tn.append(matrix[0,0])
        training_fp.append(matrix[0,1])
        training_fn.append(matrix[1,0])
        training_tp.append(matrix[1,1])

    for matrix in testing_matrices:
        testing_tn.append(matrix[0,0])
        testing_fp.append(matrix[0,1])
        testing_fn.append(matrix[1,0])
        testing_tp.append(matrix[1,1])

    avg_training_tn = np.mean(training_tn)
    avg_training_fp = np.mean(training_fp)
    avg_training_fn = np.mean(training_fn)
    avg_training_tp = np.mean(training_tp)
    avg_testing_tn = np.mean(testing_tn)
    avg_testing_fp = np.mean(testing_fp)
    avg_testing_fn = np.mean(testing_fn)
    avg_testing_tp = np.mean(testing_tp)

    avg_training_matrix = [[avg_training_tn, avg_training_fp],[avg_training_fn,avg_training_tp]]
    avg_testing_matrix = [[avg_testing_tn, avg_testing_fp], [avg_testing_fn, avg_testing_tp]]

    return([avg_training_matrix, avg_testing_matrix, [training_num, testing_num]])

def average_metrics(average_cm):

    training_matrix = average_cm[0]
    training_num = average_cm[2][0]
    testing_matrix = average_cm[1]
    testing_num = average_cm[2][1]

    metrics1 = metric_computer(training_matrix, training_num)
    metrics2 = metric_computer(testing_matrix, testing_num)
    return([metrics1, metrics2], [training_num, testing_num])

def metric_computer(matrix, num):

    tn = matrix[0][0]
    fp = matrix[0][1]
    fn = matrix[1][0]
    tp = matrix[1][1]

    def safe_divide(numerator, denominator):

        if denominator == 0:
            return None
        return numerator / denominator

    # Scores
    accuracy = safe_divide(tn + tp, num)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    # F1 can uniquely fail if precision or recall is None.
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = safe_divide(2 * precision * recall, precision + recall)

    # Rates
    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)

    metrics = [tn, fp, fn, tp, accuracy, precision, recall, specificity, f1, fpr, fnr]

    return(metrics)

def difference_computer(avg_metrics1, avg_metrics2):

    training1_num = avg_metrics1[1][0]
    testing1_num = avg_metrics1[1][1]
    training2_num = avg_metrics2[1][0]
    testing2_num = avg_metrics2[1][1]

    training1_col = avg_metrics1[0][0] + [training1_num]
    testing1_col = avg_metrics1[0][1] + [testing1_num]
    training2_col = avg_metrics2[0][0] + [training2_num]
    testing2_col = avg_metrics2[0][1] + [testing2_num]

    metric_names = [
        "tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "specificity", "f1", "fpr", "fnr", "num_observations"
    ]

    metrics_df = pd.DataFrame(
        {
            "training1": training1_col,
            "training2": training2_col,
            "testing1": testing1_col,
            "testing2": testing2_col,
        },
        index = metric_names
    )

    metrics_df["tt1_diff"] = metrics_df["training1"] - metrics_df["testing1"]
    metrics_df["tt2_diff"] = metrics_df["training2"] - metrics_df["testing2"]

    metrics_df["training_diff"] = metrics_df["training1"] - metrics_df["training2"]
    metrics_df["testing_diff"] = metrics_df["testing1"] - metrics_df["testing2"]

    metrics_df["combined_overall_diff"] = metrics_df["tt1_diff"] - metrics_df["tt2_diff"]

    return metrics_df.round(4)

# Used to evaluate details and relations within a given DAG topology.
def dag_metrics(dag):
    # Node Count
    num_nodes = dag.number_of_nodes()

    # Edge Count
    num_edges = dag.number_of_edges()

    # DAG Validity
    is_dag = nx.is_directed_acyclic_graph(dag)

    if not is_dag:
        raise ValueError("Graph Contains a Directed Cycle.")

    # Topological Ordering
    topo_sort = list(nx.topological_sort(dag))

    # Maximum In-Degree
    max_in_node, max_in_deg = max(dag.in_degree(), key = lambda x: x[1], default = (None, 0))

    # Maximum Out-Degree
    max_out_node, max_out_deg = max(dag.out_degree(), key = lambda x: x[1], default = (None, 0))

    # Average Total Degree
    total_degree = 2 * num_edges / num_nodes if num_nodes else 0

    # Density
    density = nx.density(dag)

    # Weakly Connected Components
    num_wcc = nx.number_weakly_connected_components(dag)

    # Isolated Nodes
    num_isolates = nx.number_of_isolates(dag)

    # Isolated Node List
    isolated_nodes = list(nx.isolates(dag))

    diagnostics = {
        "Node Count": num_nodes,
        "Edge Count": num_edges,
        "DAG Validity": is_dag,
        "Topological Ordering": topo_sort,
        "Max In-Degree Value": max_in_deg,
        "A Max In-Degree Node": max_in_node,
        "Max Out-Degree Value": max_out_deg,
        "A Max Out-Degree Node": max_out_node,
        "Density": density,
        "Number of Weakly Connected Components": num_wcc,
        "Number of Isolated Nodes": num_isolates,
        "List of Isolated Nodes": isolated_nodes
    }

    return diagnostics

# DEPENDENT FUNCTIONS

def metric_computer(matrix, num):
    tn = matrix[0, 0]
    fp = matrix[0, 1]
    fn = matrix[1, 0]
    tp = matrix[1, 1]

    def safe_divide(numerator, denominator):
        if denominator == 0:
            return None
        return numerator / denominator

    accuracy = safe_divide(tn + tp, num)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = (
        safe_divide(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )

    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "num_observations": num
    }

def dependent_results_dataframe(training_metrics, testing_metrics):
    results = pd.DataFrame({
        "training": training_metrics,
        "testing": testing_metrics
    })
    return results.round(2)