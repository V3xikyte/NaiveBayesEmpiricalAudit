
from helpers.feature_helpers import retrieve_feature_names, normalize_features
from helpers.model_runners import independent_models_run
from pathlib import Path
from sklearn.naive_bayes import BernoulliNB

# Contains all class_proportion dictionaries used in this file.
from data.proportion_dictionaries.independent_proportions import class_proportions

# [===================================================================================================]

# A BernoulliNB model with 0.1 smoothing.
a_model = BernoulliNB(
    alpha = 0.1,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

# A BernoulliNB model with 1 [Laplace] smoothing.
b_model = BernoulliNB(
    alpha = 1.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

# [===================================================================================================]

# independent_results receives the datasets generated in this file.
# This file is testing BernoulliNB using conditionally independent datasets.
Path("results/independent_results").mkdir(parents = True, exist_ok = True)

# [===================================================================================================]

# BERNOULLI_NB TESTING: How does model performance differ when one aspect is adjusted?
# Datasets are generated with a Binomial distribution for each feature prior.
# Datasets are seeded based on an integer parameter
# Confusion matrix results are averaged over all seed-generated datasets.

# [===================================================================================================]

# SIMPLE TESTS: 5 Relatively Discriminative Features
# | Default Class Priors: 60% is Not Spam, 40% is Spam

# TEST 1: With a 0.2 TT Split, 100 vs 10000 observations.
# Training is 80%, Testing is 20%.

model_results_df = independent_models_run(25, 100, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test01.csv", index = True)

# TEST 2: Same as Test 1, but 100 is shifted to 1000.
# 1000 vs 10000 observations.

model_results_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test02.csv", index = True)

# TEST 3: Test 2's observation difference [1000 vs 10000], but all features and class priors are 0.5.
# This is a test where all features and priors are ambivalent; there is no discriminatory evidence.
# An inert version of simple_proportions is used.

model_results_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_inert_proportions"),
                                class_proportions["simple_inert_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test03.csv", index = True)

# TEST 4: Scarcity Proposition: Using Test 2's [1000 vs 10000] observations, but Spam is only 1% of the dataset.

model_results_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test04.csv", index = True)

# TEST 5: Scarcity Proposition: Using Test 4's setup, but the TT split is 50% for training and testing.

model_results_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "simple_scarce_proportions"),
                                class_proportions["simple_scarce_proportions"],
                                b_model, b_model, "Class", 0.5, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test05.csv", index = True)

# TEST 6: Testing 0.1 Smoothing vs 1.0 [Laplace] Smoothing.
# 10000 vs 10000 observations, a 0.2 TT Split.

model_results_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "simple_proportions"),
                                class_proportions["simple_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test06.csv", index = True)

# [===================================================================================================]

# FEATURE EXPANSION: More features, more discriminatory features
# | Default Class Priors: 60% is Not Spam, 40% is Spam
# | overt proportions have feature priors generally closer to 1 than the covert proportions.

# | covert proportions have 21/34 shared features between classes.
# | overt proportions have 8/42 shared features between classes.

# | Shared proportions in both dictionaries are mixed between strong and ambiguous feature priors.
# | All proportions were selected by the programmer, not through generative means.

# [===================================================================================================]

# Portions of the features are not shared between classes, so normalization is in order.

normalize_features(class_proportions, "overt_class_proportions")
normalize_features(class_proportions, "covert_class_proportions")
normalize_features(class_proportions, "scarce_covert_class_proportions")

# [===================================================================================================]

# TEST 7: Overt Proportions: 0.1 Smoothing vs 1 [Laplace] Smoothing
# 10000 observations each, 0.2 TT Split

model_results_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "overt_class_proportions"),
                                class_proportions["overt_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test07.csv", index = True)

# TEST 8: Covert Proportions: 0.1 Smoothing vs 1 [Laplace] Smoothing
# 10000 observations each, 0.2 TT Split

model_results_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                a_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test08.csv", index = True)

# TEST 9: Covert Proportions: 1000 vs 10000 observations
# 1 [Laplace] Smoothing, 0.2 TT Split
# The results returned from Test 6 and Test 7 were nearly or virtually perfect, despite differing in smoothing.
# We're evaluating if perhaps it has to do with the features themselves, or the observation count.

model_results_df = independent_models_run(25, 1000, 10000,
                                retrieve_feature_names(class_proportions, "covert_class_proportions"),
                                class_proportions["covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test09.csv", index = True)

# TEST 10: Covert Proportions: Scarce Standard, with 1% Spam and 99% Spam for Class Priors.
# Hypothesis is that because of the dominant influence of the discriminative features, results may be more acceptable than when there were only 5 features.
# BernoulliNB, when conditional independence is present, appears to improve in performance when the quantity of discriminative features is increased.
# May also apply to the differences in feature priors between classes as well, not just pure presence and absence.

model_results_df = independent_models_run(25, 10000, 10000,
                                retrieve_feature_names(class_proportions, "scarce_covert_class_proportions"),
                                class_proportions["scarce_covert_class_proportions"],
                                b_model, b_model, "Class", 0.2, 5, "Not Spam", "Spam")
model_results_df.to_csv("results/independent_results/independent_test10.csv", index = True)

# ALL RESULTS IN THIS TESTING FILE USED SYNTHETIC CONDITIONALLY INDEPENDENT DATASETS, GIVEN THE CLASS.
