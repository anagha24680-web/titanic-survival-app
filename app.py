import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Estimator", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model(path: str = "model.joblib"):
    return joblib.load(path)


def validate_inputs(pclass: int, sex: str, age: int, fare: float) -> list[str]:
    errors = []
    if pclass not in (1, 2, 3):
        errors.append("Ticket class must be 1, 2, or 3.")
    if sex not in ("female", "male"):
        errors.append("Sex selection is invalid.")
    if not (1 <= age <= 80):
        errors.append("Age must be between 1 and 80.")
    if not (0.0 <= fare <= 500.0):
        errors.append("Fare paid must be between $0 and $500.")
    return errors


st.title("Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list.")

pclass = st.selectbox("Ticket class", options=[1, 2, 3])
sex = st.radio("Sex", options=["female", "male"], horizontal=True)
age = st.slider("Age", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid", min_value=0, max_value=500, value=30)

if st.button("Predict"):
    errs = validate_inputs(pclass, sex, age, float(fare))
    if errs:
        for e in errs:
            st.error(e)
        st.stop()

    try:
        loaded_model = load_model("model.joblib")
    except FileNotFoundError:
        st.error("The model file is missing. Train and save it first.")
        st.stop()
    except Exception:
        st.error("Could not load the saved model. Please check model.joblib.")
        st.stop()

    row = pd.DataFrame(
        [[pclass, 1 if sex == "female" else 0, age, float(fare)]],
        columns=FEATURES,
    )
    chance = float(loaded_model.predict_proba(row)[0][1])
    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.caption("A learning exercise. It describes a historical dataset and is not advice.")
