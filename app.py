import streamlit as st
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import tempfile
import os

st.set_page_config(page_title="Internet Data Usage - Quick Model", layout="wide")

st.title("Internet Data Usage — Quick Regression App")

st.markdown("Upload a CSV or use the default `internet_users.csv` in the workspace.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"]) 
use_default = False
if uploaded_file is None:
    default_path = "internet_users.csv"
    if os.path.exists(default_path):
        use_default = st.checkbox(f"Use workspace file: {default_path}", value=True)
    else:
        st.warning("No default CSV found in workspace; please upload a CSV.")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_default:
    df = pd.read_csv(default_path)
else:
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head())

# Offer columns and target selection
cols = df.columns.tolist()
st.write("Columns:", cols)

preferred_targets = [c for c in ["Data_Usage", "Users (CIA)"] if c in cols]
if preferred_targets:
    default_target = preferred_targets[0]
else:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    default_target = numeric_cols[0] if numeric_cols else None

target_col = st.selectbox("Select target column", options=cols, index=cols.index(default_target) if default_target in cols else 0)

# Preprocess options
st.sidebar.subheader("Preprocessing")
impute_strategy = st.sidebar.selectbox("Imputer strategy", ["mean", "median"], index=0)
scale_option = st.sidebar.checkbox("Standard scale features", value=True)
test_size = st.sidebar.slider("Test set fraction", 0.05, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", min_value=0, value=42)

if st.button("Prepare & Train Model"):
    # prepare target
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    y = df[target_col]
    non_missing = y.notna()
    if not non_missing.all():
        dropped = (~non_missing).sum()
        st.warning(f"Dropping {dropped} rows due to missing target values")
        df = df.loc[non_missing].reset_index(drop=True)
        y = df[target_col]

    # prepare X
    X = df.drop(columns=[target_col])
    # try numeric conversion
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')

    # keep numeric features only
    X_numeric = X.select_dtypes(include=[np.number])
    if X_numeric.shape[1] == 0:
        # fallback to one-hot encode
        X_dummies = pd.get_dummies(X, dummy_na=False, drop_first=True)
        if X_dummies.shape[1] > 0:
            X_numeric = X_dummies
            st.info("Converted categorical columns to one-hot encoded features.")
        else:
            X_numeric = pd.DataFrame({'index_feature': np.arange(len(df))})
            st.warning("No usable features found; using index as a feature.")

    # drop columns that are entirely missing
    X_numeric = X_numeric.dropna(axis=1, how='all')

    if X_numeric.shape[0] == 0 or y.shape[0] == 0:
        st.error("Empty X or y after preprocessing — cannot train")
        st.stop()

    st.write("Final features shape:", X_numeric.shape)

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_numeric.values, y.values, test_size=test_size, random_state=int(random_state)
    )

    # impute
    imputer = SimpleImputer(strategy=impute_strategy)
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    # scale
    if scale_option:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_imputed)
        X_test_scaled = scaler.transform(X_test_imputed)
    else:
        X_train_scaled = X_train_imputed
        X_test_scaled = X_test_imputed

    # model train
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.success(f"Trained LinearRegression — test MSE: {mse:.4g}, R2: {r2:.4f}")

    # show coefficients (if feature names available)
    try:
        feature_names = X_numeric.columns
        coef_df = pd.DataFrame({"feature": feature_names, "coef": model.coef_})
        st.subheader("Model coefficients")
        st.dataframe(coef_df)
    except Exception:
        st.write("Model coefficients not available")

    # allow download
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.joblib')
    joblib.dump({"model": model, "imputer": imputer, "scaler": (scaler if scale_option else None), "features": X_numeric.columns.tolist()}, tmp.name)
    tmp.close()
    with open(tmp.name, 'rb') as f:
        st.download_button("Download trained model (.joblib)", data=f, file_name='trained_model.joblib')
    os.unlink(tmp.name)

    st.info("You can re-run training with different options on the left sidebar.")

# small help section
st.markdown("---")
st.markdown("**Notes:** This app auto-converts columns to numeric where possible, drops fully-missing feature columns, imputes missing values with the selected strategy, and scales features before training.")

st.caption("Built with Streamlit — loads `internet_users.csv` by default if present in the workspace.")
