import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Function to load initial graph
def load_initial_graph(dataset, ax):
    if dataset == "Binary":
        X, y = make_blobs(n_features=2, centers=2, random_state=6)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='rainbow')
        return X, y
    elif dataset == "Multiclass":
        X, y = make_blobs(n_features=2, centers=3, random_state=2)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='rainbow')
        return X, y

# Function for meshgrid
def draw_meshgrid(X):
    a = np.arange(start=X[:, 0].min() - 1, stop=X[:, 0].max() + 1, step=0.01)
    b = np.arange(start=X[:, 1].min() - 1, stop=X[:, 1].max() + 1, step=0.01)
    XX, YY = np.meshgrid(a, b)
    input_array = np.array([XX.ravel(), YY.ravel()]).T
    return XX, YY, input_array

# Streamlit UI
plt.style.use('fivethirtyeight')
st.sidebar.markdown("# Logistic Regression Classifier")

dataset = st.sidebar.selectbox('Select Dataset', ('Binary', 'Multiclass'))

penalty = st.sidebar.selectbox('Regularization', ('l2', 'l1', 'elasticnet', 'none'))

solver = st.sidebar.selectbox(
    'Solver',
    ('newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga')
)

c_input = float(st.sidebar.number_input('C', value=1.0))

max_iter = int(st.sidebar.number_input('Max Iterations', value=100))

multi_class = st.sidebar.selectbox('Multi Class', ('auto', 'ovr', 'multinomial'))

# l1_ratio only shown when needed
if penalty == "elasticnet" and solver == "saga":
    l1_ratio = float(st.sidebar.slider("l1 Ratio", 0.0, 1.0, 0.5))
else:
    l1_ratio = None

# Plot initial data
fig, ax = plt.subplots()
X, y = load_initial_graph(dataset, ax)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
orig = st.pyplot(fig)

if st.sidebar.button('Run Algorithm'):
    orig.empty()

    # Build LogisticRegression params safely
    params = {
        "penalty": penalty,
        "C": c_input,
        "solver": solver,
        "max_iter": max_iter,
        "multi_class": multi_class
    }

    # Add l1_ratio only when allowed
    if penalty == "elasticnet" and solver == "saga":
        params["l1_ratio"] = l1_ratio

    # Create and train model
    clf = LogisticRegression(**params)
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)

    # Draw boundaries
    XX, YY, input_array = draw_meshgrid(X)
    labels = clf.predict(input_array)

    fig, ax = plt.subplots()
    ax.contourf(XX, YY, labels.reshape(XX.shape), alpha=0.5, cmap='rainbow')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='rainbow')

    plt.xlabel("Col1")
    plt.ylabel("Col2")

    st.pyplot(fig)
    st.subheader("Accuracy for Logistic Regression: " + str(round(accuracy_score(y_test, y_pred), 2)))
