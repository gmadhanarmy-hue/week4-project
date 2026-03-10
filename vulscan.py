# ===============================
# STEP 0 : Libraries import
# ===============================
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ===============================
# STEP 1 : Dataset load
# ===============================
df = pd.read_csv("/content/python_vulnerability_dataset.csv")

# only required columns
df = df[['code', 'label']]


# ===============================
# STEP 2 : CLEAN LABEL COLUMN
# (CSV comma issue fix)
# ===============================

df['label'] = pd.to_numeric(df['label'], errors='coerce')

# NaN rows remove
df = df.dropna()

# label -> integer (0 / 1)
df['label'] = df['label'].astype(int)

# confirm
print("Label count:")
print(df['label'].value_counts())


# ===============================
# STEP 3 : INPUT & OUTPUT
# ===============================
X = df['code']      # Python code (text)
y = df['label']     # 0 = Safe, 1 = Vulnerable


# ===============================
# STEP 4 : TF-IDF (Text -> Numbers)
# ===============================
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),   # single + double words
    min_df=1
)

X_tfidf = vectorizer.fit_transform(X)

print("TF-IDF shape:", X_tfidf.shape)


# ===============================
# STEP 5 : Train / Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)


# ===============================
# STEP 6 : Logistic Regression Model
# ===============================
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)

model.fit(X_train, y_train)


# ===============================
# STEP 7 : Prediction & Evaluation
# ===============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))



