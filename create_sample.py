import pandas as pd
from pathlib import Path


# -------------------------------------------------
# Paths
# -------------------------------------------------

INPUT_FILE = Path(
    "data/raw/creditcard.csv"
)

OUTPUT_FILE = Path(
    "data/sample/sample6.csv"
)


# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

df = pd.read_csv(INPUT_FILE)


# -------------------------------------------------
# Separate Fraud and Normal Transactions
# -------------------------------------------------

fraud_df = df[df["Class"] == 1]

normal_df = df[df["Class"] == 0]


# -------------------------------------------------
# Select Samples
# -------------------------------------------------

# Select 20 fraud transactions
fraud_sample = fraud_df.sample(
    n=100,
    random_state=42
)


# Select 80 normal transactions
normal_sample = normal_df.sample(
    n=0,
    random_state=42
)


# -------------------------------------------------
# Combine Samples
# -------------------------------------------------

sample_df = pd.concat(
    [
        fraud_sample,
        normal_sample
    ]
)


# Shuffle rows

sample_df = sample_df.sample(
    frac=1,
    random_state=42
)


# -------------------------------------------------
# Save File
# -------------------------------------------------

sample_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "Sample dataset created successfully"
)

print(
    f"Total Records : {len(sample_df)}"
)

print(
    f"Fraud Records : {(sample_df['Class']==1).sum()}"
)

print(
    f"Normal Records : {(sample_df['Class']==0).sum()}"
)