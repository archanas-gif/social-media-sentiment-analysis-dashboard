import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import clean_text

# =========================
# ✅ BASE DIRECTORY (FIXED)
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "sentiment_data.csv")
model_path = os.path.join(BASE_DIR, "models", "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")
output_dir = os.path.join(BASE_DIR, "outputs")

# Create folders if not exist
os.makedirs(os.path.dirname(model_path), exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# =========================
# 📊 LOAD DATA
# =========================
df = pd.read_csv(data_path)

print("📊 Original Data Shape:", df.shape)

# =========================
# 🔥 CLEAN DATA (FIX NaN)
# =========================
df = df.dropna()
df = df[df['text'].astype(str).str.strip() != ""]

df['sentiment'] = df['sentiment'].str.lower().str.strip()

valid_labels = ['positive', 'negative', 'neutral']
df = df[df['sentiment'].isin(valid_labels)]

df = df.reset_index(drop=True)

print("✅ Cleaned Data Shape:", df.shape)
print("\n🔍 Missing values:\n", df.isnull().sum())

# =========================
# 🔹 PREPROCESS TEXT
# =========================
df['cleaned'] = df['text'].apply(clean_text)

# =========================
# 🔹 TF-IDF (IMPROVED)
# =========================
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000
)

X = vectorizer.fit_transform(df['cleaned'])
y = df['sentiment']

# =========================
# 🔹 SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 🔥 MODEL
# =========================
model = MultinomialNB()
model.fit(X_train, y_train)

# =========================
# 📈 EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\n🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# =========================
# 💾 SAVE MODEL
# =========================
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

with open(vectorizer_path, 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model saved!")

# =========================
# 📊 SAVE CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred, labels=valid_labels)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=valid_labels,
            yticklabels=valid_labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

cm_path = os.path.join(output_dir, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

print("✅ Confusion matrix saved at:", cm_path)

# =========================
# 📊 SAVE SENTIMENT CHART
# =========================
df['sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")

chart_path = os.path.join(output_dir, "sentiment_distribution.png")
plt.savefig(chart_path)
plt.close()

print("✅ Chart saved at:", chart_path)