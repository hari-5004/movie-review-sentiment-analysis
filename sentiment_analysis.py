# 🎬 Movie Review Sentiment Analysis
# Author: Your Name

# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
import re

# Step 2: Download stopwords (only first time)
nltk.download('stopwords')
from nltk.corpus import stopwords

# Step 3: Load dataset
data = pd.read_csv("IMDB Dataset.csv").sample(2000, random_state=42)
print("✅ Dataset Loaded Successfully!")
print(data.head())

# Step 4: Clean the text
def clean_text(text):
    text = re.sub('<.*?>', '', text)   # remove HTML tags
    text = re.sub('[^a-zA-Z]', ' ', text)  # remove numbers/punctuation
    text = text.lower()  # lowercase
    text = text.split()
    text = [word for word in text if word not in stopwords.words('english')]
    return ' '.join(text)

print("🧹 Cleaning text (this may take a minute)...")
data['clean_review'] = data['review'].apply(clean_text)

# Step 5: Feature Extraction
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data['clean_review']).toarray()
y = data['sentiment'].map({'positive': 1, 'negative': 0})

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Train the Model
model = LogisticRegression()
model.fit(X_train, y_train)
print("🤖 Model Training Complete!")

# Step 8: Evaluate
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# Step 9: Test with a custom review
review = ["The movie was absolutely fantastic! Loved every bit of it."]
review_clean = [clean_text(r) for r in review]
review_vec = vectorizer.transform(review_clean)
prediction = model.predict(review_vec)[0]
print("\n🎥 Custom Review Sentiment:", "Positive" if prediction == 1 else "Negative")
