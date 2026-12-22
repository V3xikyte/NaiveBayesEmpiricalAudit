
from helpers.feature_helpers import retrieve_feature_names, normalize_features
from helpers.model_runners import independent_models_run
from pathlib import Path
from proportion_dictionaries.independent_proportions import class_proportions
from sklearn.naive_bayes import BernoulliNB

a_model = BernoulliNB(
    alpha = 0.1,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

b_model = BernoulliNB(
    alpha = 1.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

Path("results/independent_results").mkdir(parents = True, exist_ok = True)

# 1: Let's observe the 100 vs 10000 differences.

final_df = independent_models_run(25, 100, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_first_simple.csv", index = True)

# 2: Let's observe the 1000 vs 10000 differences.

final_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_second_simple.csv", index = True)

# 3: Let's render all features to a coin flip.

final_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_inert_proportions"),
                                class_proportions["simple_inert_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_inert_simple.csv", index = True)

# 4: Let's try the same observation difference, but there are overwhelmingly more non-spam messages than spam.

final_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_scarcity_simple.csv", index = True)

# 4: How about the scarce proportions again, but with a 50/50 TT split?

final_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.5, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_balanced_scarcity_simple.csv", index = True)

# 5: Low vs Laplace Smoothing, given a Simple Dataset?

final_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/smoothing_simple.csv", index = True)

# 6: Low vs Laplace Smoothing for more overt, complex feature observations?

normalize_features(class_proportions, "overt_class_proportions")
normalize_features(class_proportions, "covert_class_proportions")
normalize_features(class_proportions, "scarce_covert_class_proportions")

final_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "overt_class_proportions"),
                                class_proportions["overt_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/overt_smoothing_boosted.csv", index = True)

# 6: Low vs Laplace Smoothing for more covert, complex feature observations?

normalize_features(class_proportions, "covert_class_proportions")

final_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/covert_smoothing_boosted.csv", index = True)

# 7: Results from the prior two were somehow perfect. Let's compare observations for covert.

normalize_features(class_proportions, "covert_class_proportions")

final_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/obs_covert_smoothing_boosted.csv", index = True)

# 8: Scarcity for Covert, hypothesis is that the higher amount of discriminative features will make up for the scarcity nearly or truly perfectly

final_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "scarce_covert_class_proportions"),
                                class_proportions["scarce_covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("data/independent_datasets/scarce_covert.csv", index = True)
