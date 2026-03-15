from sklearn.ensemble import GradientBoostingClassifier
import joblib
from data import load_data, split_data

def fit_model(X_train, y_train):
    """
    Train a Gradient Boosting Classifier and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    """
    gb_classifier = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_classifier.fit(X_train, y_train)
    joblib.dump(gb_classifier, "../ml_model/wine_model.pkl")

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    fit_model(X_train, y_train)