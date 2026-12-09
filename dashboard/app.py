import streamlit as st
import pandas as pd
import joblib
import os

# Load saved model
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

model = joblib.load(os.path.join(BASE_DIR, "models", "rf_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "models", "features.pkl"))
training_medians = joblib.load(os.path.join(BASE_DIR, "models", "training_medians.pkl"))

st.set_page_config(page_title="SNAD Dashboard")

st.title("Suspicious Network Activity Detection")
st.write("Upload network traffic data to detect suspicious activity.")

st.divider()

mode = st.radio(
    "Select Detection Mode",
    ["CSV Upload", "Manual Detection"],
    horizontal=True
)

if mode == "CSV Upload":

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")
            st.dataframe(df.head())

            if st.button("Detect Activity"):

                missing = [f for f in features if f not in df.columns]

                if missing:
                    st.error(f"Missing required columns: {missing}")

                else:
                    X_new = df[features].copy()

                    # Convert features to numeric; invalid values become NaN
                    X_new = X_new.apply(pd.to_numeric, errors="coerce")

                    # Replace missing/invalid values using medians learned from training data
                    X_new = X_new.fillna(training_medians.reindex(features))

                    if X_new.isnull().any().any():
                        st.error("Some features could not be imputed. Check the saved training medians.")

                    else:
                        X_scaled = scaler.transform(X_new)

                        predictions = model.predict(X_scaled)

                        df["Prediction"] = predictions
                        df["Status"] = df["Prediction"].map({
                            0: "Normal",
                            1: "Suspicious"
                        })

                        st.subheader("Detection Results")
                        st.dataframe(df)

                        normal = (predictions == 0).sum()
                        suspicious = (predictions == 1).sum()

                        col1, col2 = st.columns(2)

                        col1.metric("Normal Traffic", int(normal))
                        col2.metric("Suspicious Traffic", int(suspicious))

                        st.subheader("Traffic Analysis")
                        st.bar_chart(df["Status"].value_counts())

                        st.download_button(
                            "Download Results",
                            df.to_csv(index=False),
                            file_name="SNAD_Results.csv"
                        )

        except Exception as e:
            st.error(f"Error processing CSV: {e}")


# ---------------- MANUAL DETECTION ----------------

elif mode == "Manual Detection":

    st.header("Manual Traffic Detection")

    st.write("Enter network traffic details manually.")

    protocol_features = [f for f in features if f.startswith("protocol_")]

    protocol = st.selectbox(
        "Protocol",
        [f.replace("protocol_", "") for f in protocol_features]
    ) if protocol_features else None

    input_data = {}

    for feature in features:

        if feature.startswith("protocol_"):
            input_data[feature] = int(feature == f"protocol_{protocol}")

        else:
            input_data[feature] = st.number_input(
                feature.replace("_", " ").title(),
                value=0.0
            )

    if st.button("Check Traffic"):

        input_df = pd.DataFrame([input_data], columns=features)

        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]

        if prediction == 1:
            st.error("Suspicious Traffic Detected!")
        else:
            st.success("Normal Traffic Detected!")