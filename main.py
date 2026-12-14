
from helpers.synthetic import bernoulli_synthesizer
from numpy.random import default_rng
import pandas as pd

rng = default_rng(seed = 5)

class_proportions = {
    "Spam": {
        "Winner": 0.98,
        "Money": 0.55,
        "Free": 0.66,
        "Meeting": 0.2,
        "Drink": 0.1,
        "frequency": 0.4
    },
    "Not Spam": {
        "Winner": 0.05,
        "Money": 0.1,
        "Free": 0.33,
        "Meeting": 0.75,
        "Drink": 0.2,
        "frequency": 0.6
    }
}

feature_names = ["Winner", "Money", "Free", "Meeting", "Drink"]

df = bernoulli_synthesizer(10000, feature_names, class_proportions, rng)

print(df)
print(df.shape)
print(df.dtypes)

df.to_csv("generated_data.csv", index = False)

# Some Verifiers
classes = ["Not Spam", "Spam"]
for classifier in classes:
    print(f"The Classifier is [{classifier}].\n")
    for feature in feature_names:
        class_df = df[df["Class"] == classifier]
        print(f"{feature}'s proportion is [{(class_df[feature].sum() / len(class_df)):.2f}]")
