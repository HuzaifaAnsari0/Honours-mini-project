import pandas as pd
from sklearn.model_selection import train_test_split

# Load the twitter_training.csv
df = pd.read_csv("../dataset/twitter_training.csv", header=None)

# The file has columns: ID, Topic, Sentiment, Text
df.columns = ["ID", "Topic", "label", "Text"]

# Normalize sentiment labels to lowercase
df["label"] = df["label"].str.lower()

# Check unique labels
print("Unique labels:", df["label"].unique())
print("Label distribution:\n", df["label"].value_counts())

# Split: 70% train, 15% val, 15% test
train, temp = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=42)

# Select only the Text and label columns for training
train_data = train[["Text", "label"]]
val_data = val[["Text", "label"]]
test_data = test[["Text", "label"]]

# Save to CSV
train_data.to_csv("train_data.csv", index=False)
val_data.to_csv("val_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print("\nData split complete!")
print(f"Train: {len(train_data)} samples")
print(f"Val: {len(val_data)} samples")
print(f"Test: {len(test_data)} samples")

# Verify label distribution in each split
print("\nTraining set label distribution:\n", train_data["label"].value_counts(normalize=True))
print("\nValidation set label distribution:\n", val_data["label"].value_counts(normalize=True))
print("\nTest set label distribution:\n", test_data["label"].value_counts(normalize=True))
