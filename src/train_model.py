import joblib
from sklearn.linear_model import LinearRegression

def train_model(X, y):
    # Flatten X if 3D
    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)

    model = LinearRegression()
    model.fit(X, y)
    return model

def save_model(model, path="models/model.pkl"):
    joblib.dump(model, path)
    return path

def load_model(path="models/model.pkl"):
    return joblib.load(path)
