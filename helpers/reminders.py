
import pandas as pd
from numpy.random import default_rng

# Dictionary class_proportions example
class_proportions = {
    "Spam": {
        "Winner": 1.0,
        "Free": 0.66,
        "Meeting": 0.0
    },
    "Not Spam": {
        "Winner": 0.0,
        "Free": 0.33,
        "Meeting": 1.0
    }
}

# Returns outer keys
class_proportions.keys()
# This gives dict_keys(["Spam", "Not Spam"])

# Feature names from one class
class_proportions["Spam"].keys()
# Returns dict_keys(["Winner", "Free", "Meeting"])

# Wrap into a list
feature_names = list(class_proportions["Spam"].keys())
# Now it's just a normal list: ["Winner", "Free", "meeting"]

# Using names as DF columns
df = pd.DataFrame(columns = feature_names)

# Adding target column too
df = pd.DataFrame(columns = feature_names + ["Class"])
# Returns a structure with column order Winner | Free | Meeting | Class

# Dictionary class_frequencies example
class_frequencies = {
    "Spam": 0.4,
    "Not Spam": 0.6
}

# How to retrieve from a dictionary
# This retrieves 0.66, which is P(Free = 1 | Y = Spam) = 0.66
class_proportions["Spam"]["Free"]

# How to set up a dictionary of lists
data = {
    "Winner": [1,0,1,1],
    "Free": [0,1,1,0],
    "Meeting": [0,0,1,1],
    "Class": ["Spam", "Not Spam", "Spam", "Not Spam"]
}

# Making a data frame
df = pd.DataFrame(data)

# Making a data frame with columns
df = pd.DataFrame(columns = ["Winner", "Free", "Meeting", "Class"])

# Accessing a column
# Returns the entire Winner column as a Pandas Series
df["Winner"]

# Returns a Data Frame with both columns
df[["Winner", "Free"]]

# Access by row/column labels
df.loc[0]

# Access by integer position
df.iloc[0]

# Selects a specific cell, given row and column
df.loc[0, "Winner"]
df.iloc[0,0]

# Modify by Label
df.loc[0, "Winner"] = 0

# Modify by Position
df.iloc[0,0] = 0

# Fill a whole column
df["Winner"] = [1,0,1,0]

# Assign a value to a whole column
df["Winner"] = 1

# Append rows
new_row = pd.DataFrame([{
    "Winner": 1,
    "Free": 0,
    "Meeting": 1,
    "Class": "Spam"
}])

# Ignore Index gives the DF a fresh sequential index
df = pd.concat([df, new_row], ignore_index = True)

# Loop Traversal
for index, row in df.interrows():
    print(index, row["Winner"])

# Saving/Loading CSV Files
df.to_csv("synthetic_dataset.csv", index = False)
df = pd.read_csv("synthetic_dataset.csv")

# Return the head, or a portion of it
df.head()
df.head(10)

class_values = [1, 2]

class_frequencies = {
    "Spam": 0.4,
    "Not Spam": 0.6
}

class_proportions = {
    "Spam": {
        "Winner": 0.98,
        "Money": 0.55,
        "Free": 0.66,
        "Meeting": 0.2,
        "Drink": 0.1,
        "frequency": 0.4,
    },
    "Not Spam": {
        "Winner": 0.05,
        "Money": 0.1,
        "Free": 0.33,
        "Meeting": 0.75,
        "Drink": 0.2,
        "frequency": 0.6,
    }
}