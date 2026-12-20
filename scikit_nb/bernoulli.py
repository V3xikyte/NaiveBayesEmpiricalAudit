
from sklearn.naive_bayes import BernoulliNB
from helpers.comparative import bernoulli_models_run, retrieve_feature_names, normalize_features
from modelSettings.bernoulli_proportions import class_proportions
from pathlib import Path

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

Path("results").mkdir(parents = True, exist_ok = True)

# 1: Let's observe the 100 vs 10000 differences.

final_df = bernoulli_models_run(25, 100, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_first_simple.csv", index = True)

# 2: Let's observe the 1000 vs 10000 differences.

final_df = bernoulli_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_second_simple.csv", index = True)

# 3: Let's render all features to a coin flip.

final_df = bernoulli_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_inert_proportions"),
                                class_proportions["simple_inert_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_inert_simple.csv", index = True)

# 4: Let's try the same observation difference, but there are overwhelmingly more non-spam messages than spam.

final_df = bernoulli_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_scarcity_simple.csv", index = True)

# 4: How about the scarce proportions again, but with a 50/50 TT split?

final_df = bernoulli_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.5, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_balanced_scarcity_simple.csv", index = True)

# 5: Low vs Laplace Smoothing, given a Simple Dataset?

final_df = bernoulli_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/smoothing_simple.csv", index = True)

# 6: Low vs Laplace Smoothing for more overt, complex feature observations?

normalize_features(class_proportions, "overt_class_proportions")
normalize_features(class_proportions, "covert_class_proportions")
normalize_features(class_proportions, "scarce_covert_class_proportions")

final_df = bernoulli_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "overt_class_proportions"),
                                class_proportions["overt_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/overt_smoothing_boosted.csv", index = True)

# 6: Low vs Laplace Smoothing for more covert, complex feature observations?

normalize_features(class_proportions, "covert_class_proportions")

final_df = bernoulli_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/covert_smoothing_boosted.csv", index = True)

# 7: Results from the prior two were somehow perfect. Let's compare observations for covert.

normalize_features(class_proportions, "covert_class_proportions")

final_df = bernoulli_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/obs_covert_smoothing_boosted.csv", index = True)

# 8: Scarcity for Covert, hypothesis is that the higher amount of discriminative features will make up for the scarcity nearly or truly perfectly

final_df = bernoulli_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "scarce_covert_class_proportions"),
                                class_proportions["scarce_covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
final_df.to_csv("independent_results/scarce_covert.csv", index = True)

# CONDITIONALLY DEPENDENT TESTS

