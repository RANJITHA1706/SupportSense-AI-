import pandas as pd

from utils import clean_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.naive_bayes import MultinomialNB
import joblib
# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("data/customer_support_tickets.csv")

# =====================================
# KEEP ONLY ENGLISH TICKETS
# =====================================

df = df[df["language"] == "en"]

# =====================================
# HANDLE MISSING VALUES
# =====================================

df["subject"] = df["subject"].fillna("")

# =====================================
# CREATE INPUT TEXT
# =====================================

df["ticket_text"] = df["subject"] + " " + df["body"]

# =====================================
# CLEAN TEXT
# =====================================

df["ticket_text"] = df["ticket_text"].apply(clean_text)

# =====================================
# FEATURES & LABELS
# =====================================

X = df["ticket_text"]
y = df["priority"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)
print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# =====================================
# TF-IDF VECTORIZATION
# =====================================

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n" + "=" * 60)
print("TF-IDF SHAPE")
print("=" * 60)
print(f"Training Matrix : {X_train_tfidf.shape}")
print(f"Testing Matrix  : {X_test_tfidf.shape}")

# =====================================
# TRAIN LOGISTIC REGRESSION MODEL
# =====================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\n" + "=" * 60)
print("PRIORITY MODEL TRAINED SUCCESSFULLY")
print("=" * 60)

# =====================================
# MAKE PREDICTIONS
# =====================================

y_pred = model.predict(X_test_tfidf)

print("\n" + "=" * 60)
print("PREDICTIONS COMPLETED")
print("=" * 60)

print("\nFirst 5 Predictions\n")

for actual, predicted in zip(y_test.iloc[:5], y_pred[:5]):
    print(f"Actual: {actual:<10} Predicted: {predicted}")
# =====================================
# MODEL EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix\n")
print(confusion_matrix(y_test, y_pred))

# =====================================
# MULTINOMIAL NAIVE BAYES
# =====================================

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)
nb_accuracy = accuracy_score(y_test, nb_predictions)

print("\n" + "=" * 60)
print("MULTINOMIAL NAIVE BAYES RESULTS")
print("=" * 60)

print(f"Accuracy : {nb_accuracy:.4f}")

print("\nClassification Report\n")
print(classification_report(y_test, nb_predictions))
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"Logistic Regression Accuracy : {accuracy:.4f}")
print(f"Naive Bayes Accuracy         : {nb_accuracy:.4f}")

if accuracy > nb_accuracy:
    print("\n Logistic Regression performs better.")
else:
    print("\nNaive Bayes performs better.")
# =====================================
# SAVE MODEL AND VECTORIZER
# =====================================

joblib.dump(model, "models/priority_classifier.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\n" + "=" * 60)
print("PRIORITY MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("Saved: models/priority_classifier.pkl")
print("Saved: models/vectorizer.pkl")