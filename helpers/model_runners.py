
from helpers.data_generators import generate_seeded_dataframes
from helpers.score_computers import models_and_matrices, average_matrices, average_metrics, difference_computer, metric_computer, dependent_results_dataframe
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

def independent_models_run(num_datasets, num_observations1, num_observations2, feature_names, class_proportions,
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

    training_metrics = metric_computer(training_matrix, len(y_train))
    testing_metrics = metric_computer(testing_matrix, len(y_test))

    return dependent_results_dataframe(training_metrics, testing_metrics)
