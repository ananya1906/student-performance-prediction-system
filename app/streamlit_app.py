import streamlit as st
import pandas as pd
import joblib

st.title("Student Performance Prediction System")

study = st.slider("Study Hours per Day", 0, 10, 4)
attendance = st.slider("Attendance (%)", 0, 100, 85)
previous = st.slider("Previous Score", 0, 100, 70)
sleep = st.slider("Sleep Hours", 0, 12, 7)
internet = st.slider("Internet Hours", 0, 10, 2)

extra = st.selectbox("Extra Activities", ["Yes", "No"])
parent = st.selectbox("Parent Education", ["High School", "Graduate", "Post Graduate"])

# Encode these exactly like in model.py
extra_encoded = 1 if extra == "Yes" else 0

parent_map = {
    "High School": 0,
    "Graduate": 1,
    "Post Graduate": 2
}
parent_encoded = parent_map[parent]

if st.button("Predict Performance"):
    reg = joblib.load("reg_model.pkl")
    clf = joblib.load("clf_model.pkl")

    X = [[
        study,
        attendance,
        previous,
        sleep,
        internet,
        extra_encoded,
        parent_encoded
    ]]

    predicted_score = reg.predict(X)[0]
    pass_fail = clf.predict(X)[0]

    st.write("Predicted Score:", round(predicted_score, 2))
    st.write("Pass/Fail:", "Pass" if pass_fail == 1 else "Fail")
