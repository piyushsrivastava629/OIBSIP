import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Same data split and model as the notebook
iris = load_iris()
x_train, x_test, y_train, y_test = train_test_split(
    iris.data, iris.target, train_size=0.8, stratify=iris.target, random_state=42)
model = LogisticRegression()
model.fit(x_train, y_train)

st.title("🌸 Iris Flower Predictor")

# User inputs
sl = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8)
sw = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0)
pl = st.slider("Petal length (cm)", 1.0, 7.0, 4.0)
pw = st.slider("Petal width (cm)", 0.1, 2.5, 1.2)

# Prediction
data = [[sl, sw, pl, pw]]
species = iris.target_names[model.predict(data)[0]]
st.success(f"Predicted species: {species.title()}")

# Confidence for each species
st.bar_chart(dict(zip(iris.target_names, model.predict_proba(data)[0])))
