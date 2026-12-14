
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB

# Set up a bedrock slate for BernoulliNB
blank_model1 = BernoulliNB(
    alpha = 1.0,
    force_alpha = True,
    binarize = None,
    fit_prior = True,
    class_prior = None
)

# Load the dataset
bernoulli01 = pd.read_csv("data/bernoulli01.csv")

# Define the feature columns and the class column
X = bernoulli01.drop(columns = ["Class"])
y = bernoulli01["Class"]

# Define a train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 5, stratify = y
)

# Generate the model
blank_model1.fit(X_train, y_train)

# Generate model metrics
y_pred = blank_model1.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Examine Metrics
print("\n")
print(f"[ACCURACY: {accuracy:.2%}]\n")

cm = confusion_matrix(y_test, y_pred)
print(cm)

display1 = ConfusionMatrixDisplay(
    confusion_matrix = cm,
    display_labels = blank_model1.classes_
)

display1.plot()
plt.show()