import os
print(os.getcwd())
print(os.path.exists(r"C:\Users\disha\Downloads\archive (2)\news_dataset.csv"))

import pandas as pd
from src.data_preprocessing import clean_text
from src.feature_extraction import tfidf_features
from src.train_model import train_model


# Load dataset
data = pd.read_csv(r"C:\Users\disha\Downloads\archive (2)\news_dataset.csv")

# FIX: Convert FAKE/REAL → 1/0
data['label'] = data['label'].map({'FAKE': 1, 'REAL': 0})
data = data.dropna(subset=['label'])

# Preprocess text
data['clean_text'] = data['text'].apply(clean_text)


# Feature extraction
X, vectorizer = tfidf_features(data['clean_text'])
y = data['label']


# Train model
f1_score = train_model(X, y)


print('Average F1-Score:', f1_score) 
print(data['label'].value_counts()) 