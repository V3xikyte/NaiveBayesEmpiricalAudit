
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.naive_bayes import BernoulliNB
from helpers.diagnostic import diagnostics

# Set up a bedrock slate for BernoulliNB
blank_model1 = BernoulliNB(
    alpha = 0.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

# Load the dataset
bernoulli01 = pd.read_csv("data/bernoulli01.csv")

# Test 1: 10000 observations, no smoothing
diagnostics(blank_model1, bernoulli01, "Class", 0.2, 5, "Not Spam", "Spam")