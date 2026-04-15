import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import os

print("=" * 60)
print("STEP 1: Loading and splitting twitter_training.csv")
print("=" * 60)

# Load the twitter_training.csv (4 columns: ID, Topic, Sentiment, Text)
df = pd.read_csv("../dataset/twitter_training.csv", header=None)
df.columns = ["ID", "Topic", "label", "Text"]

# Normalize sentiment labels to lowercase
df["label"] = df["label"].str.lower()

# Remove rows with NaN/empty Text values
df = df.dropna(subset=["Text"])
df = df[df["Text"].str.strip() != ""]

print(f"Total samples (after cleaning): {len(df)}")
print(f"Unique labels: {df['label'].unique()}")
print(f"\nLabel distribution:\n{df['label'].value_counts()}\n")

# Split: 70% train, 15% val, 15% test
train, temp = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=42)

# Keep only Text and label columns
train_data = train[["Text", "label"]]
val_data = val[["Text", "label"]]
test_data = test[["Text", "label"]]

# Save to CSV
train_data.to_csv("train_data.csv", index=False)
val_data.to_csv("val_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print(f"✓ Train set: {len(train_data)} samples")
print(f"✓ Val set: {len(val_data)} samples")
print(f"✓ Test set: {len(test_data)} samples")

print("\n" + "=" * 60)
print("STEP 2: Training SVM with new data")
print("=" * 60)

# Preprocess using TF-IDF with bigrams
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    lowercase=True,
    strip_accents='unicode'
)
X_train = vectorizer.fit_transform(train_data["Text"])
X_val = vectorizer.transform(val_data["Text"])
X_test = vectorizer.transform(test_data["Text"])

y_train = train_data["label"]
y_val = val_data["label"]
y_test = test_data["label"]

# Train SVM
model = SVC(kernel='linear', class_weight='balanced', probability=True)
model.fit(X_train, y_train)

# Save model and vectorizer
joblib.dump(model, "svm_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("✓ Model and vectorizer saved!")

# Evaluate
train_pred = model.predict(X_train)
val_pred = model.predict(X_val)
test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, train_pred)
val_acc = accuracy_score(y_val, val_pred)
test_acc = accuracy_score(y_test, test_pred)

print(f"\n{'Accuracy Results':^60}")
print(f"{'-' * 60}")
print(f"Train Accuracy: {train_acc:.2%}")
print(f"Val Accuracy:   {val_acc:.2%}")
print(f"Test Accuracy:  {test_acc:.2%}")
print(f"{'-' * 60}")

print("\n✓ Training complete! Model is ready to use.")
print("  Restart your FastAPI backend to load the new model:")
print("  uvicorn main:app --reload")
