
from helpers.data_generators import generate_seeded_dataframes
from helpers.score_computers import models_and_matrices, average_matrices, average_metrics, difference_computer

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