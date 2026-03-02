import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

st.title("Titanic Survival Prediction - ML Pipeline App")

# ----------------------------
# Create Dataset
# ----------------------------

data = pd.DataFrame({
    'age': [22, 38, 26, 35, 28, 42],
    'fare': [7.25, 71.28, 8.05, 53.1, 8.46, 26.55],
    'gender': ['male', 'female', 'female', 'female', 'male', 'male'],
    'class': ['3rd', '1st', '3rd', '1st', '3rd', '2nd'],
    'survived': [0, 1, 1, 1, 0, 0]
})

X = data[['age', 'fare', 'gender', 'class']]
y = data['survived']

# ----------------------------
# Define Features
# ----------------------------

numeric_features = ['age', 'fare']
categorical_features = ['gender', 'class']

numeric_transformer = Pipeline([
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('encoder', OneHotEncoder())
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline([
    ('preprocess', preprocessor),
    ('classifier', LogisticRegression())
])

# ----------------------------
# Train Model
# ----------------------------

model.fit(X, y)

st.success("Model trained successfully!")

# ----------------------------
# Sidebar Input
# ----------------------------

st.sidebar.header("Enter Passenger Details")

age = st.sidebar.slider("Age", 1, 80, 30)
fare = st.sidebar.number_input("Fare", 0.0, 100.0, 20.0)
gender = st.sidebar.selectbox("Gender", ["male", "female"])
pclass = st.sidebar.selectbox("Class", ["1st", "2nd", "3rd"])

# ----------------------------
# Prediction
# ----------------------------

if st.button("Predict Survival"):

    new_data = pd.DataFrame({
        'age': [age],
        'fare': [fare],
        'gender': [gender],
        'class': [pclass]
    })

    prediction = model.predict(new_data)

    if prediction[0] == 1:
        st.success("Passenger is likely to SURVIVE ✅")
    else:
        st.error("Passenger is NOT likely to survive ❌")

# ----------------------------
# GridSearch Section
# ----------------------------

st.header("Hyperparameter Tuning")

if st.button("Run GridSearchCV"):

    param_grid = {
        'classifier__C': [0.1, 1, 10]
    }

    grid = GridSearchCV(model, param_grid, cv=3)
    grid.fit(X, y)

    st.write("Best Parameter:", grid.best_params_)
    st.write("Best Accuracy:", round(grid.best_score_, 4))