from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

def load_data():
    """
    Load the Wine dataset and return the features and target values.
    Returns:
        X (numpy.ndarray): The features of the Wine dataset.
        y (numpy.ndarray): The target values of the Wine dataset.
    """
    data = load_wine()

    X = data.data
    feature_names = data.feature_names
    # Four representative features for lab purposes
    selected_features = ["alcohol", "malic_acid", "ash", "flavanoids"]
    feature_indices = [list(feature_names).index(f) for f in selected_features]
    X_selected = X[:, feature_indices]

    y = data.target

    return X_selected, y

def split_data(X, y):
    """
    Split the data into training and testing sets.
    Args:
        X (numpy.ndarray): The features of the dataset.
        y (numpy.ndarray): The target values of the dataset.
    Returns:
        X_train, X_test, y_train, y_test (tuple): The split dataset.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    return X_train, X_test, y_train, y_test