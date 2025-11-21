import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

# Download required NLTK resources (only needed once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('stemmers/porter_test')
except LookupError:
    nltk.download('punkt')

# Sample email data (replace with your actual dataset)
data = {
    'subject': [
        "Free iPhone 15!",
        "Important bank statement",
        "Meeting reminder",
        "Claim your prize now!",
        "Project update"
    ],
    'body': [
        "Congratulations! You've won a free iPhone 15. Click here to claim it!",
        "Please find attached your bank statement for the month.",
        "This is a reminder about our meeting tomorrow at 10 AM.",
        "You are the lucky winner! Claim your prize by clicking this link.",
        "Here's the latest update on the project progress."
    ],
    'sender': [
        "spam@example.com",
        "bank@example.com",
        "john.doe@company.com",
        "prize@example.com",
        "jane.smith@company.com"
    ],
    'is_spam': [1, 0, 0, 1, 0]  # 1 for spam, 0 for not spam
}

df = pd.DataFrame(data)

# 1. Preprocessing
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = text.lower()  # Lowercase
    text = [stemmer.stem(word) for word in text.split() if word not in stop_words]  # Remove stopwords and stem
    return ' '.join(text)

df['processed_subject'] = df['subject'].apply(preprocess_text)
df['processed_body'] = df['body'].apply(preprocess_text)

# Combine subject and body for feature extraction
df['combined_text'] = df['processed_subject'] + ' ' + df['processed_body']

# 2. Feature Extraction (TF-IDF)
tfidf_vectorizer = TfidfVectorizer(max_features=1000)  # Limit features for demonstration
X = tfidf_vectorizer.fit_transform(df['combined_text'])
y = df['is_spam']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training (Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Prediction and Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print(classification_report(y_test, y_pred))