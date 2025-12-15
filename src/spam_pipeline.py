import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =========================
# LOAD DATA (LOCAL PATHS)
# =========================
train1_path = "data/spam_train1.csv"
train2_path = "data/spam_train2.csv"
test_path   = "data/spam_test.csv"

df1 = pd.read_csv(train1_path)
df2 = pd.read_csv(train2_path)
df_test = pd.read_csv(test_path)

# =========================
# STEP 1 — DATA PREPROCESSING
# =========================

# Clean spam_train1.csv
df1 = df1[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})

# Clean spam_train2.csv
if 'label' in df2.columns and 'text' in df2.columns:
    df2 = df2[['label', 'text']]
else:
    df2['label'] = df2['label_num'].map({0: "ham", 1: "spam"})
    df2 = df2[['label', 'text']]

# Combine datasets
df = pd.concat([df1, df2], ignore_index=True)

# Convert labels to numeric
df['label_num'] = df['label'].map({
    "ham": 0,
    "spam": 1,
    "Ham": 0,
    "Spam": 1
})

# Clean test set
df_test = df_test.rename(columns={'message': 'text'})

# Train / validation split
X_train_text, X_val_text, y_train, y_val = train_test_split(
    df['text'].values,
    df['label_num'].values,
    test_size=0.2,
    random_state=42,
    stratify=df['label_num'].values
)

# TF-IDF vectorization
tfidf = TfidfVectorizer(
    stop_words='english',
    lowercase=True,
    min_df=3
)

X_train_tfidf = tfidf.fit_transform(X_train_text)
X_val_tfidf   = tfidf.transform(X_val_text)
X_test_tfidf  = tfidf.transform(df_test['text'].values)

print("Preprocessing complete.\n")

# =========================
# STEP 2 — BASELINE SVM MODEL
# =========================
svm_clf = LinearSVC(C=1.0, max_iter=5000)
svm_clf.fit(X_train_tfidf, y_train)

y_pred = svm_clf.predict(X_val_tfidf)

print("=== BASELINE SVM PERFORMANCE ===")
print("Accuracy :", accuracy_score(y_val, y_pred))
print("Precision:", precision_score(y_val, y_pred))
print("Recall   :", recall_score(y_val, y_pred))
print("F1 Score :", f1_score(y_val, y_pred))
print("\nClassification Report:\n", classification_report(y_val, y_pred))

# =========================
# STEP 3 — HYPERPARAMETER TUNING
# =========================
param_grid = {
    "C": [0.5, 1.0, 2.0, 5.0]
}

best_svm = GridSearchCV(
    LinearSVC(max_iter=5000),
    param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

best_svm.fit(X_train_tfidf, y_train)

print("\n=== BEST SVM PARAMS ===")
print(best_svm.best_params_)
print("Best CV F1 Score:", best_svm.best_score_)

print("\nCross-validation done using 5-fold CV during GridSearch.\n")

# =========================
# STEP 4 — TRAIN FINAL MODEL
# =========================
tfidf_final = TfidfVectorizer(
    stop_words='english',
    lowercase=True,
    min_df=3
)

X_all_tfidf = tfidf_final.fit_transform(df['text'].values)

final_svm = LinearSVC(
    C=best_svm.best_params_['C'],
    max_iter=5000
)

final_svm.fit(X_all_tfidf, df['label_num'].values)

# Transform test set
X_test_final = tfidf_final.transform(df_test['text'].values)

# Predict test labels
test_predictions = final_svm.predict(X_test_final)

# Save predictions
output_path = "output/spam_predictions.txt"
np.savetxt(output_path, test_predictions, fmt="%d")

print("\n======================================================")
print("Final predictions saved to:", output_path)
