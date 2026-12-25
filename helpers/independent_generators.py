
import math
import numpy as np
import pandas as pd

# Generates a given number of dataframes with the same parameters, but varying seeds.
# The result is processed by other functions into average metrics across its dataframes.

# num_datasets: The integer number of seeded dataframes that will be used to represent a given settings demand
# num_observations: The integer number of observations each seeded dataframe will have.
# feature_names: The list of feature_names shared among both Spam and Not Spam classes
# class_proportions: The dictionary containing the Spam and Not Spam's feature and class priors
# Returns a list of dataframes generated with various seeds. Number of dataframes in the list is based on num_datasets.

def generate_seeded_dataframes(num_datasets, num_observations, feature_names, class_proportions):

    dataframes = []
    for seed in range(num_datasets):
        rng = np.random.default_rng(seed)
        # independent_bernoulli_synthesizer generates a single dataframe with the seed and given parameters.
        df = independent_bernoulli_synthesizer(num_observations, feature_names, class_proportions, rng)
        dataframes.append(df)
    return dataframes

# n_observations: Number of observations/rows to make.
# feature_names: The names of the features granted within the given observations.
# class_proportions: A dictionary of features and their proportions, given a specific class.
# rng: The preset rng from main.py

# Generate a dataframe with:
# - Exact right amount of observations from n_observations
# - As close as possible to the proportions of class frequencies
# - Each feature is its explicit proportion from its class dictionary

# This synthesizer generates conditionally independent datasets.

def independent_bernoulli_synthesizer(n_observations, feature_names, class_proportions, rng):

    # Sorting for predictability. First item is the greatest.
    sorted_frequencies = dict(sorted(class_proportions.items(), key = lambda item: item[1]["frequency"], reverse = True))

    # List of the class's feature proportions.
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

    # We'll work an assumption. We'll use the most common proportion for the remainder cases.
    # We'll also assume the number of remaining cases is very small, so this methodology decision isn't highly impactful.
    # Add remaining cases to whatever the most common class is.
    # The most common class is the one in the first index.
    if (observations != 0): class_quantities[0] = class_quantities[0] + observations

    # Create n amount of dataframes given the class counts from before, with n being the number of classes.
    dataframes = []
    for class_count in class_quantities:
        df = pd.DataFrame(
            index = range(class_count),
            columns = feature_names + ["Class"]
        )
        dataframes.append(df)

    # Fill the dataframes with their appropriate feature values.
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
