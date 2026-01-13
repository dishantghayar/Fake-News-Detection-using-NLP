from sklearn.feature_extraction.text import TfidfVectorizer




def tfidf_features(corpus):
    vectorizer = TfidfVectorizer(max_df=0.7, stop_words='english')
    X = vectorizer.fit_transform(corpus)
    return X, vectorizer 