# -------------------------------------------
# EMAIL SPAM FILTER PROJECT (READY TO RUN)
# -------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# -------------------------------------------
# 1. LOAD DATASET
# (You can download spam.csv from Kaggle)
# -------------------------------------------
print("Loading dataset...")

import pandas as pd

# Load file and remove BOM from column name
df = pd.read_csv("spam.csv", encoding="latin-1")
df.rename(columns={'ï»¿v1': 'v1'}, inplace=True)

# Keep only columns v1 and v2
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels to numeric
df['label'] = df['label'].map({'ham': 0, 'spam': 1})


# -------------------------------------------
# 2. SPLIT DATA
# -------------------------------------------
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------
# 3. BUILD PIPELINE (TF-IDF + Model)
# -------------------------------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words='english')),
    ("clf", MultinomialNB())
])

# -------------------------------------------
# 4. TRAIN MODEL
# -------------------------------------------
print("Training model...")
model.fit(X_train, y_train)

# -------------------------------------------
# 5. EVALUATE
# -------------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# -------------------------------------------
# 6. SAVE MODEL
# -------------------------------------------
joblib.dump(model, "spam_filter_model.pkl")
print("Model saved as spam_filter_model.pkl")

# -------------------------------------------
# 7. PREDICT FUNCTION
# -------------------------------------------
def classify_email(text):
    prediction = model.predict([text])[0]
    return "SPAM" if prediction == 1 else "NOT SPAM"

# -------------------------------------------
# 8. SIMPLE TERMINAL UI
# -------------------------------------------
print("\n--- EMAIL SPAM FILTER ---")
while True:
    user_input = input("\nEnter email text (or type exit): ")
    if user_input.lower() == "exit":
        break
    result = classify_email(user_input)
    print("Prediction:", result)
