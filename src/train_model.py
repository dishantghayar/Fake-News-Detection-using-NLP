from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import joblib




def train_model(X, y):
    model = LogisticRegression(max_iter=1000)
    f1 = cross_val_score(model, X, y, cv=5, scoring='f1')
    model.fit(X, y)
    joblib.dump(model, 'models/fake_news_model.pkl')
    return f1.mean() 