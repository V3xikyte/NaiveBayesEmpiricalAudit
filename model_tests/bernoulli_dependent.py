
from pathlib import Path
from proportion_dictionaries.dependent_proportions import spam_cpt, not_spam_cpt
from sklearn.naive_bayes import BernoulliNB

# Preparation

b_model = BernoulliNB(
    alpha = 1.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

Path("dependent_results").mkdir(parents = True, exist_ok = True)

not_spam_prior = 0.6
spam_prior = 0.4

# 