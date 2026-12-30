
import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺"
)

st.title("Breast Cancer Classification")
st.write("RCA Project - Logistic Regression")
st.write(
    "Enter the 30 cell measurement features "
    "to predict Benign or Malignant."
)

# Load dataset
data = load_breast_cancer(as_frame=True)
df = data.frame

X = df.drop("target", axis=1)
y = (df["target"] == 0).astype(int)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

model.fit(X_train, y_train)

st.success("Classification model is ready!")

st.subheader("Enter Input Features")

inputs = {}

for feature in X.columns:
    inputs[feature] = st.number_input(
        feature,
        min_value=float(X[feature].min()),
        max_value=float(X[feature].max()),
        value=float(X[feature].median())
    )

if st.button("Predict"):
    input_df = pd.DataFrame([inputs])

    probability = model.predict_proba(input_df)[0, 1]
    prediction = int(probability >= 0.5)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Predicted Class: Malignant")
    else:
        st.success("Predicted Class: Benign")

    st.write(
        f"Malignant Probability: {probability:.2%}"
    )
