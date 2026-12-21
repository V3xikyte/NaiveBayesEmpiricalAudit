
def retrieve_feature_names(class_proportions, proportions):
    all_keys = []
    for key in class_proportions[proportions]:
       all_keys.extend(class_proportions[proportions][key].keys())
    return sorted(set(all_keys) - {"frequency"})

def normalize_features(class_proportions, proportions):
    spam_keys = set(class_proportions[proportions]["Spam"].keys()) - {"frequency"}
    ham_keys = set(class_proportions[proportions]["Not Spam"].keys()) - {"frequency"}

    missing_features = spam_keys ^ ham_keys

    for feature in missing_features:
        class_proportions[proportions]["Spam"].setdefault(feature, 0.0)
        class_proportions[proportions]["Not Spam"].setdefault(feature, 0.0)
    return class_proportions