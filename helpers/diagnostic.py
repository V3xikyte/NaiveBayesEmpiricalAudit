
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

def bernoulliOverview(model):
    print("\n")
    print("[==========] BERNOULLI CLASSIFIER RESULTS [==========]\n")
    print(f"| Model Name: {type(model).__name__}\n")
    print(f"| Model Parameters: {model.get_params()}\n")
    print(f"| Smoothing Value: {model.alpha}\n")
    print("\n")

def classReview (X_partition, y_partition, model, negative_label, positive_label):
    y_pred = model.predict(X_partition)
    cm = confusion_matrix(y_partition, y_pred, labels = [negative_label, positive_label])

    # Confusion Matrix Values
    tn = cm[0,0]
    fp = cm[0,1]
    fn = cm[1,0]
    tp = cm[1,1]
    num_tests = len(y_partition)

    def safe_divide(numerator, denominator):
        if denominator == 0:
            return None
        return numerator / denominator

    # Scores
    accuracy = safe_divide(tn + tp, num_tests)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    # F1 can uniquely fail if precision or recall is None.
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = safe_divide(2 * precision * recall, precision + recall)

    # Rates
    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)

    def formatMetric(value):
        if value is None:
            return "Undefined"
        return f"{value:.2%}"

    print("\n")
    print("[=======] OVERVIEW [=======]\n")
    print(f"| Number of Observations: {len(X_partition)}\n")
    print(f"| Number of Features: {X_partition.shape[1]}\n")
    print(f"| Unique Complete Observations: {len(X_partition.drop_duplicates())}\n")

    print("\n")
    print("[=======] CONFUSION MATRIX [=======]\n")
    print(f"| True Negative: {cm[0,0]}\n")
    print(f"| [T1] False Positive: {cm[0,1]}\n")
    print(f"| [T2] False Negative: {cm[1,0]}\n")
    print(f"| True Positive: {cm[1,1]}\n")

    print("\n")
    print("[=======] GENERAL [=======]\n")
    print(f"| Accuracy: {formatMetric(accuracy)}\n")
    print(f"| Precision: {formatMetric(precision)}\n")
    print(f"| Recall: {formatMetric(recall)}\n")
    print(f"| Specificity: {formatMetric(specificity)}\n")
    print(f"| F1 Score: {formatMetric(f1)}\n")
    print(f"| False Positive Rate: {formatMetric(fpr)}\n")
    print(f"| False Negative Rate: {formatMetric(fnr)}\n")
    print("\n")

def diagnostics(model, df, classifier, t_size, r_state, negative_label, positive_label):

    # Train-Test Split and Setup
    X = df.drop(columns = [classifier])
    y = df[classifier]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = t_size, random_state = r_state, stratify = y
    )

    # Model Fitting
    model.fit(X_train, y_train)

    # Result Prints
    bernoulliOverview(model)
    print("| TRAINING RESULTS\n")
    classReview(X_train, y_train, model, negative_label, positive_label)

    print("\n")
    print("| TESTING RESULTS\n")
    classReview(X_test, y_test, model, negative_label, positive_label)