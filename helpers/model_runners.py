
from helpers.independent_generators import generate_seeded_dataframes
from helpers.score_computers import models_and_matrices, average_matrices, average_metrics, difference_computer, metric_computer, dependent_results_dataframe
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# [===================================================================================================]

# The main function wrapper used in model_tests/bernoulli_independent.py
# Retrieves a series of parameters to synthesize data across a range of seeds, fit models, and average model results
# Designed to compare two model settings rather than just two self-standing models to attempt so one seed doesn't represent all

# Example: Both models use 10000 observations and a 0.2 TT Split, but have different smoothings.

# | num_datasets: Integer number of datasets to be averaged over for both model requests
# | num_observations1: Integer number of observations for the first settings demand
# | num_observations2: Integer number of observations for the second settings demand (Same as num_observations1 if some other setting is being tested)
# | feature_names: List of the names of the features across both classes* (Assumes both dictionaries for Spam and Not Spam address all possible features between them)
# | class_proportions: Dictionary containing a class dictionary for Spam and Not Spam* (Includes a "frequency" key for the class prior of that class dictionary)
# | model1: The BernoulliNB model object for the first settings demand
# | model2: The BernoulliNB model object for the second settings demand (May be the same as model1 if smoothing and other model parameters are the same)
# | classifier: The string of the column name that contains the class of the observation (often just "Class")
# | t_size: The float training-test split value for BOTH models (Ex: 0.2 for if 80/20 is the Training/Testing split)
# | r_state: The integer random_state provided to the TT initialization for models_and_matrices's train and test variables.
# | negative_level: The string label considered to be negative within the confusion matrix (For this project: "Spam")
# | positive_label: The string label considered to be positive within the confusion matrix (For this project: "Not Spam")

# model1, model2, num_observations1 and num_observations2 are where differentiation between settings is outlined.
# All other variables are shared between the two setting demands

# Returns a dataframe containing the final evaluation results of the two models, both independent of one another and their differences in confusion matrix metrics.

def independent_models_run(num_datasets, num_observations1, num_observations2, feature_names, class_proportions,
                         model1, model2, classifier, t_size, r_state, negative_label, positive_label):

    # generate_seeded_dataframes is a function in helpers/data_generators.py
    dataframes1 = generate_seeded_dataframes(num_datasets, num_observations1, feature_names, class_proportions)
    dataframes2 = generate_seeded_dataframes(num_datasets, num_observations2, feature_names, class_proportions)

    # All functions here are present in helpers/score_computers.py
    # The setting demands are computed separately, with their own function calls (1 and 2), until the final step when their results converge into one evaluation dataframe.
    matrices1 = models_and_matrices(dataframes1, model1, classifier, t_size, r_state, negative_label, positive_label)
    matrices2 = models_and_matrices(dataframes2, model2, classifier, t_size, r_state, negative_label, positive_label)
    avg_cm1 = average_matrices(matrices1)
    avg_cm2 = average_matrices(matrices2)
    avg_metrics1 = average_metrics(avg_cm1)
    avg_metrics2 = average_metrics(avg_cm2)
    final_df = difference_computer(avg_metrics1, avg_metrics2)

    return final_df

# [===================================================================================================]

# Given model and dataframe parameters, returns a dataframe of performance metrics.
# Commonly used within model_tests/bernoulli_dependent.py
# Datasets are generated or created with a conditional dependence in mind, rather than independence.
# The means of which the dataset is generated may differ, but it is still composed of 0/1 binary features and a given class.

# | model: The BernoulliNB model object for the first settings demand
# | df: The dataframe containing the 0/1 binary dataset and given class
# | t_size: The float training-test split value for the model (Ex: 0.2 for if 80/20 is the Training/Testing split)
# | r_state: The integer random_state provided to the training testing split
# | classifier: The string of the column name that contains the class of the observation (often just "Class")
# | negative_level: The string label considered to be negative within the confusion matrix (For this project: "Spam")
# | positive_label: The string label considered to be positive within the confusion matrix (For this project: "Not Spam")

# Output is a dataframe with two columns: One for the model's training scores, and one for the model's testing scores.
# The metrics in the independent_models_run() are also used here, but no difference columns are present.
# This is a SINGLE model evaluation, not a comparative model evaluation.

def dependent_model_run(model, df, t_size, r_state, classifier, negative_label, positive_label):
    # Train-Test Split and Setup
    X = df.drop(columns = [classifier])
    y = df[classifier]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = t_size, random_state = r_state, stratify = y
    )

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    training_matrix = confusion_matrix(y_train, y_train_pred, labels = [negative_label, positive_label])
    testing_matrix = confusion_matrix(y_test, y_test_pred, labels = [negative_label, positive_label])

    # Metric computer is ran to compute the various performance scores and metrics for performance evaluation
    # Testing and training have their scores computed separately, and then combined within a final dataframe
    training_metrics = metric_computer(training_matrix, len(y_train))
    testing_metrics = metric_computer(testing_matrix, len(y_test))

    return dependent_results_dataframe(training_metrics, testing_metrics)
