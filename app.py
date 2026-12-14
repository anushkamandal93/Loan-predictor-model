"""Loan Default Prediction - Streamlit app (Naive Bayes + KNN)

Run:  streamlit run app.py
Mirrors the notebook: dropna -> drop applicant_id -> one-hot encode ->
label-encode loan_status -> train/test split -> SMOTE -> GaussianNB & KNN.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET = "loan_status"
ID_COL = "applicant_id"
DEFAULT_CSV = "loan_data (1).csv"

st.set_page_config(page_title="Loan Default Prediction", page_icon="🏦", layout="wide")


# ---------------------------------------------------------------- data / model
@st.cache_data(show_spinner=False)
def load_data(file_or_path) -> pd.DataFrame:
    df = pd.read_csv(file_or_path)
    return df.dropna().reset_index(drop=True)


@st.cache_resource(show_spinner="Training models...")
def train(df: pd.DataFrame, test_size: float, k: int, use_smote: bool):
    data = df.drop(columns=[ID_COL], errors="ignore")
    cat_cols = list(data.select_dtypes(include="object").columns.drop(TARGET))
    num_cols = [c for c in data.columns if c not in cat_cols + [TARGET]]

    encoded = pd.get_dummies(data, columns=cat_cols, dtype=int, drop_first=True)
    le = LabelEncoder()
    y = le.fit_transform(encoded[TARGET])
    X = encoded.drop(columns=TARGET)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    if use_smote:
        X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

    nb = GaussianNB().fit(X_train, y_train)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)

    results = {}
    for name, model, Xt in [("Naive Bayes", nb, X_test), ("KNN", knn, X_test_s)]:
        pred = model.predict(Xt)
        results[name] = {
            "pred": pred,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "cm": confusion_matrix(y_test, pred),
            "report": classification_report(y_test, pred, zero_division=0),
        }

    return dict(nb=nb, knn=knn, scaler=scaler, le=le, columns=list(X.columns),
                cat_cols=cat_cols, num_cols=num_cols, y_test=y_test,
                results=results, n_train=len(X_train), n_test=len(X_test))


def plot_cm(cm, labels, title):
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Truth")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- sidebar
st.title("🏦 Loan Default Prediction")
st.caption("Naïve Bayes & KNN classifiers trained on your loan dataset")

with st.sidebar:
    st.header("⚙️ Settings")
    upload = st.file_uploader("Upload loan CSV", type="csv")
    test_size = st.slider("Test size", 0.1, 0.5, 0.33, 0.01)
    k = st.slider("KNN neighbors (k)", 1, 25, 3)
    use_smote = st.checkbox("Balance classes with SMOTE", value=True)

if upload is not None:
    df = load_data(upload)
elif os.path.exists(DEFAULT_CSV):
    df = load_data(DEFAULT_CSV)
else:
    st.info(f"👈 Upload your loan CSV to begin (or place `{DEFAULT_CSV}` next to app.py).")
    st.stop()

if TARGET not in df.columns:
    st.error(f"CSV must contain a `{TARGET}` column. Found: {list(df.columns)}")
    st.stop()

M = train(df, test_size, k, use_smote)
labels = [str(c) for c in M["le"].classes_]

tab_eda, tab_eval, tab_predict = st.tabs(["📊 Data & EDA", "🧪 Model Evaluation", "🔮 Predict"])

# ------------------------------------------------------------------------- EDA
with tab_eda:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (after dropna)", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Train / Test", f"{M['n_train']:,} / {M['n_test']:,}")

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Target distribution")
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.countplot(data=df, x=TARGET, ax=ax)
        st.pyplot(fig)
    with right:
        st.subheader("Statistical summary")
        st.dataframe(df.describe(), use_container_width=True)

    if len(M["num_cols"]) > 1:
        st.subheader("Correlation heatmap (numeric)")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df[M["num_cols"]].corr(), cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig)

# ------------------------------------------------------------------ Evaluation
with tab_eval:
    st.subheader("Model comparison")
    summary = pd.DataFrame(
        {n: {m: r[m] for m in ("accuracy", "precision", "recall", "f1")}
         for n, r in M["results"].items()}
    ).T
    st.dataframe(summary.style.format("{:.3f}"), use_container_width=True)

    cols = st.columns(2)
    for col, (name, r) in zip(cols, M["results"].items()):
        with col:
            st.markdown(f"**{name}**")
            st.pyplot(plot_cm(r["cm"], labels, f"Confusion Matrix – {name}"))
            with st.expander("Classification report"):
                st.code(r["report"])

    st.subheader("Actual vs Predicted (first 10 test rows)")
    st.dataframe(pd.DataFrame({
        "Actual": M["y_test"][:10],
        "Naive Bayes": M["results"]["Naive Bayes"]["pred"][:10],
        "KNN": M["results"]["KNN"]["pred"][:10],
    }), use_container_width=True)
    st.caption("Class encoding: " + ", ".join(f"{i} = {l}" for i, l in enumerate(labels)))

# ------------------------------------------------------------------- Predict
with tab_predict:
    st.subheader("Predict for a new applicant")
    feature_df = df.drop(columns=[ID_COL, TARGET], errors="ignore")
    inputs = {}
    form_cols = st.columns(3)
    for i, col in enumerate(feature_df.columns):
        with form_cols[i % 3]:
            if col in M["cat_cols"]:
                inputs[col] = st.selectbox(col, sorted(feature_df[col].unique()))
            else:
                s = feature_df[col]
                is_int = pd.api.types.is_integer_dtype(s)
                cast = int if is_int else float
                inputs[col] = st.number_input(
                    col,
                    min_value=cast(s.min()),
                    max_value=cast(s.max()),
                    value=cast(s.median()),
                    step=cast(1) if is_int else None,
                )

    model_choice = st.radio("Model", ["Naive Bayes", "KNN"], horizontal=True)

    if st.button("Predict", type="primary"):
        row = pd.get_dummies(pd.DataFrame([inputs]), columns=M["cat_cols"], dtype=int)
        row = row.reindex(columns=M["columns"], fill_value=0)
        if model_choice == "Naive Bayes":
            model, x = M["nb"], row
        else:
            model, x = M["knn"], M["scaler"].transform(row)

        pred = int(model.predict(x)[0])
        proba = model.predict_proba(x)[0]
        label = labels[pred]

        st.success(f"Predicted **{TARGET}: {label}**")
        st.bar_chart(pd.DataFrame({"probability": proba}, index=labels))
