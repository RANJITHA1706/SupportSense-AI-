import pandas as pd
import joblib

from utils import clean_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =====================================================
# LOAD DATASET
# =====================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv("data/customer_support_tickets.csv")

# =====================================================
# DATA PREPROCESSING
# =====================================================

df = df[df["language"] == "en"]

df["subject"] = df["subject"].fillna("")

df["ticket_text"] = df["subject"] + " " + df["body"]

df["ticket_text"] = df["ticket_text"].apply(clean_text)

print(f"Total English Tickets : {len(df)}")

# =====================================================
# CREATE A SINGLE TF-IDF VECTORIZER
# =====================================================

print("\n" + "=" * 60)
print("CREATING TF-IDF VECTORIZER")
print("=" * 60)

vectorizer = TfidfVectorizer(max_features=6000)

X = vectorizer.fit_transform(df["ticket_text"])

print(f"Feature Size : {X.shape}")

# =====================================================
# FUNCTION TO TRAIN MODELS
# =====================================================

def train_model(target_column, model_name):

    print("\n" + "=" * 60)
    print(f"TRAINING : {model_name}")
    print("=" * 60)

    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")

    joblib.dump(model, f"models/{model_name}.pkl")

    print(f"Saved : models/{model_name}.pkl")

# =====================================================
# TRAIN ALL MODELS
# =====================================================

train_model("type", "type_classifier")

train_model("priority", "priority_classifier")

train_model("queue", "queue_classifier")

# =====================================================
# SAVE TF-IDF
# =====================================================

joblib.dump(vectorizer, "models/vectorizer.pkl")
print("\n" + "=" * 60)
print("ALL MODELS SAVED SUCCESSFULLY")
print("=" * 60)

print("Saved : models/type_classifier.pkl")
print("Saved : models/priority_classifier.pkl")
print("Saved : models/queue_classifier.pkl")
print("Saved : models/vectorizer.pkl")