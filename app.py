import os
import joblib
import numpy as np
import sklearn
from flask import Flask, render_template, request
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

knn_path = os.path.join(BASE_DIR, 'knn_model.pkl')
nb_path = os.path.join(BASE_DIR, 'nb_model.pkl')

# Function to train and save models
def train_and_save_models():
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # KNN
    knn_model = KNeighborsClassifier(n_neighbors=3)
    knn_model.fit(X_train, y_train)
    joblib.dump(knn_model, knn_path)

    # Naive Bayes
    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)
    joblib.dump(nb_model, nb_path)

    # Save sklearn version info
    with open(os.path.join(BASE_DIR, 'sklearn_version.txt'), 'w') as f:
        f.write(sklearn.__version__)

    print("Models trained and saved successfully!")

# Check if models exist and sklearn version matches
retrain_needed = False
if not os.path.exists(knn_path) or not os.path.exists(nb_path):
    retrain_needed = True
else:
    # Check saved sklearn version
    version_file = os.path.join(BASE_DIR, 'sklearn_version.txt')
    if not os.path.exists(version_file):
        retrain_needed = True
    else:
        with open(version_file, 'r') as f:
            saved_version = f.read().strip()
        if saved_version != sklearn.__version__:
            retrain_needed = True

if retrain_needed:
    train_and_save_models()

# Load models
knn_model = joblib.load(knn_path)
nb_model = joblib.load(nb_path)

# Prepare test metrics
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# KNN metrics
knn_preds = knn_model.predict(X_test)
knn_metrics = {
    'accuracy': round(accuracy_score(y_test, knn_preds), 2),
    'precision': round(precision_score(y_test, knn_preds, average='macro'), 2),
    'recall': round(recall_score(y_test, knn_preds, average='macro'), 2),
    'f1': round(f1_score(y_test, knn_preds, average='macro'), 2)
}

# Naive Bayes metrics
nb_preds = nb_model.predict(X_test)
nb_metrics = {
    'accuracy': round(accuracy_score(y_test, nb_preds), 2),
    'precision': round(precision_score(y_test, nb_preds, average='macro'), 2),
    'recall': round(recall_score(y_test, nb_preds, average='macro'), 2),
    'f1': round(f1_score(y_test, nb_preds, average='macro'), 2)
}

@app.route('/')
def home():
    return render_template('index.html', knn_metrics=knn_metrics, nb_metrics=nb_metrics)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])
        model_type = request.form['model']

        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        if model_type == 'KNN':
            prediction = knn_model.predict(features)[0]
        else:
            prediction = nb_model.predict(features)[0]

        iris_classes = ['Setosa', 'Versicolor', 'Virginica']
        result = iris_classes[prediction]

        return render_template(
            'index.html',
            result=f'Predicted Iris Species: {result}',
            knn_metrics=knn_metrics,
            nb_metrics=nb_metrics
        )
    except Exception as e:
        return render_template('index.html', result=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)
