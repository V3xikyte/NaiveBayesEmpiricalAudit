
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# I need to create a synthetic dataset function for testing NB classifiers, specifically Bernoulli for now.
# Existing generators don't actually make binary values.
# n_observations: Number of observations/rows to make.
# feature_names: The names of the features granted within the given observations.
# class_proportions: A dictionary of features and their proportions, given a specific class.
# rng: The preset rng from main.py

# Generate a dataset with:
# - Exact right amount of observations from n_observations
# - As close as possible to the proportions of class frequencies
# - Each feature is its explicit proportion from its class dictionary

# This synthesizer generates conditionally independent datasets.
def independent_bernoulli_synthesizer(n_observations, feature_names, class_proportions, rng):

    # Sorting for predictability. First item is the greatest.
    sorted_frequencies = dict(sorted(class_proportions.items(), key = lambda item: item[1]["frequency"], reverse = True))

    # List of the class's frequencies.
    class_frequencies = []
    for key in sorted_frequencies:
        class_frequencies.append(sorted_frequencies[key]["frequency"])

    # This gives us a list of the number of observations each class needs.
    observations = n_observations
    class_quantities = []
    for freq in class_frequencies:
        row_count = math.floor(n_observations * freq)
        class_quantities.append(row_count)
        observations = observations - row_count

    # We'll work an assumption. We'll just stuff the most common proportion for the remainder cases.
    # We'll also assume the number of remaining cases is very small.
    # Add remaining cases to whatever the most common class is.
    # The most common class is the one in the first index.
    if (observations != 0): class_quantities[0] = class_quantities[0] + observations

    # Create n amount of dataframes given the class counts from before, with n being the number of classes.
    # This is a list of dataframes.
    dataframes = []
    for class_count in class_quantities:
        df = pd.DataFrame(
            index = range(class_count),
            columns = feature_names + ["Class"]
        )
        dataframes.append(df)

    # Fill the dataframes with their appropriate values.
    # Features are columns, the value in each column is its corresponding feature proportion given the class.
    class_names = list(sorted_frequencies.keys())
    for i in range(len(dataframes)):
        current_dataframe = dataframes[i]
        for feature in feature_names:
            # current_dataframe[feature] = sorted_frequencies[class_names[i]][feature]
            current_dataframe[feature] = rng.binomial(n = 1, p = sorted_frequencies[class_names[i]][feature], size = class_quantities[i])

    for i in range(len(dataframes)):
        dataframes[i]["Class"] = class_names[i]
        

    # Concatenate all of the dataframes together into one dataframe.
    full_dataframe = pd.concat(dataframes)

    # Scramble the dataframe rows.
    full_dataframe = full_dataframe.sample(frac = 1, random_state = rng).reset_index(drop = True)

    return full_dataframe

# Let's think. I need the following:
# - Generate multiple datasets with same settings but different seeds.
# - From those datasets, find mean of means of their evaluations.
# - Every dataset is getting its own model, and the results are being averaged.

# - This is done on TWO different model settings, or two different dataset settings.
# - Those two setting differences are compared for differences.

# - All of this is represented on a dataset result.
# - The first and second columns are the average metric results.
# - The third column are the differences.
# - We aren't listing the individual model results since this may be over 20 datasets and models.
# - We'll store the independent results separately for all of the generated models.

# The parameters we're giving?
# The model parameters and dataset for Model 1, and the model parameters and dataset for Model2.
# At the end, it makes two datasets. One for the individual models, one for the averages and differences.

# We can use our independent_bernoulli_synthesizer repeatedly.

def generate_seeded_dataframes(num_datasets, num_observations, feature_names, class_proportions):

    dataframes = []
    for seed in range(num_datasets):
        rng = np.random.default_rng(seed)
        df = independent_bernoulli_synthesizer(num_observations, feature_names, class_proportions, rng)
        dataframes.append(df)
    return dataframes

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

def bernoulli_models_run(num_datasets, num_observations1, num_observations2, feature_names, class_proportions,
                         model1, model2, classifier, t_size, r_state, negative_label, positive_label):
    
    dataframes1 = generate_seeded_dataframes(num_datasets, num_observations1, feature_names, class_proportions)
    dataframes2 = generate_seeded_dataframes(num_datasets, num_observations2, feature_names, class_proportions)
    matrices1 = models_and_matrices(dataframes1, model1, classifier, t_size, r_state, negative_label, positive_label)
    matrices2 = models_and_matrices(dataframes2, model2, classifier, t_size, r_state, negative_label, positive_label)
    avg_cm1 = average_matrices(matrices1)
    avg_cm2 = average_matrices(matrices2)
    avg_metrics1 = average_metrics(avg_cm1)
    avg_metrics2 = average_metrics(avg_cm2)
    final_df = difference_computer(avg_metrics1, avg_metrics2)

    return final_df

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