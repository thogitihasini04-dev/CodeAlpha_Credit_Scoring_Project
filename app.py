import streamlit as st
import pandas as pd
import numpy as np
from src.preprocessing import load_and_preprocess_data, prepare_datasets
from src.model import train_random_forest
from sklearn.metrics import accuracy_score, roc_auc_score

# ====================================================
# 1. PAGE INITIALIZATION & CONFIGURATION
# ====================================================
st.set_page_config(page_title="AI Credit Scoring Dashboard", page_icon="💳", layout="wide")

# Initialize the history memory log if it doesn't exist yet
if "history_log" not in st.session_state:
    st.session_state.history_log = []

# ====================================================
# 2. BACKEND ENGINE: DATA LOADING & MODEL TRAINING (CACHED)
# ====================================================
@st.cache_resource
def load_trained_pipeline():
    DATASET_PATH = "data/credit_risk_dataset.csv"
    TARGET_COLUMN = "loan_status"
    
    # Preprocess raw dataset
    processed_df = load_and_preprocess_data(DATASET_PATH)
    X_raw = processed_df.drop(columns=[TARGET_COLUMN])
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test, feature_names = prepare_datasets(
        processed_df, target_column=TARGET_COLUMN
    )
    
    # Train the Machine Learning Model
    model = train_random_forest(X_train, y_train)
    
    # Generate evaluation metrics for the diagnostics panel
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)
    
    return model, feature_names, acc, auc, X_raw

# Safely load the background processing engine
try:
    model, feature_names, model_acc, model_auc, X_raw = load_trained_pipeline()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error("⚠️ Error loading dataset. Please check that 'credit_risk_dataset.csv' is saved within your 'data/' directory.")

# ====================================================
# 3. FRONTEND USER INTERFACE
# ====================================================
if data_loaded:
    st.title("AI Credit Scoring Dashboard")
    st.write("An interactive interface to analyze applicant credit risk using Machine Learning.")
    
    st.markdown("---")
    
    # --- SECTION A: MODEL PERFORMANCE DIAGNOSTICS ---
    st.subheader("📊 How Accurate is this AI?")
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.metric(label="Overall Accuracy Score", value=f"{model_acc * 100:.1f}%")
        with st.expander("👉 Click to see what Accuracy means"):
            st.write(f"This indicates that the AI correctly predicts the final status for **{model_acc * 100:.1f} out of every 100** lending profiles evaluated against historical records.")
            
    with col_m2:
        st.metric(label="Model Confidence Level (ROC-AUC)", value=f"{model_auc:.2f}")
        with st.expander("👉 Click to see what Confidence Level means"):
            st.write("This scales from 0.5 to 1.0 and measures how accurately the model separates reliable candidates from high-risk applications. Higher values mean lower decision error rates.")

    st.markdown("---")
    
    # --- SECTION B: BULK DATA PROCESSING DESK ---
    # --- SECTION B: BULK DATA PROCESSING DESK ---
    st.subheader("📁 Bulk Processing Desk")
    uploaded_file = st.file_uploader("Drop an applicant spreadsheet (.csv) here to execute batch prediction streams:", type=["csv"])
    
    if uploaded_file is not None:
        # 1. Read the uploaded spreadsheet
        bulk_df = pd.read_csv(uploaded_file)
        st.success("✅ Spreadsheet parsed successfully!")
        
        # 2. Create a working copy for engineering math
        processing_df = bulk_df.copy()
        
        # Calculate calculated banking ratios automatically
        processing_df["Debt_to_Income_Ratio"] = processing_df["loan_amnt"] / (processing_df["person_income"] + 1)
        processing_df["Income_per_Year_Age"] = processing_df["person_income"] / processing_df["person_age"]
        
        # Handle specific categorical string mappings if present in the upload
        if "cb_person_default_on_file" in processing_df.columns:
            processing_df["cb_person_default_on_file_Y"] = np.where(processing_df["cb_person_default_on_file"] == "Yes", 1, 0)
            
        if "person_home_ownership" in processing_df.columns:
            for status in ["RENT", "MORTGAGE", "OWN", "OTHER"]:
                processing_df[f"person_home_ownership_{status}"] = np.where(processing_df["person_home_ownership"] == status, 1, 0)

        if "loan_intent" in processing_df.columns:
            for intent in ["EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]:
                processing_df[f"loan_intent_{intent}"] = np.where(processing_df["loan_intent"] == intent, 1, 0)

        if "loan_grade" in processing_df.columns:
            for grade in ["A", "B", "C", "D", "E", "F", "G"]:
                processing_df[f"loan_grade_{grade}"] = np.where(processing_df["loan_grade"] == grade, 1, 0)
        
        # 🔥 CRITICAL FIX: Ensure EVERY SINGLE COLUMN the model expects exists!
        # If any column is missing, we create it and fill it with 0
        for col in X_raw.columns:
            if col not in processing_df.columns:
                processing_df[col] = 0
        
        # Rearrange the columns to exactly match the feature order the model expects
        final_input_features = processing_df[X_raw.columns]
        
        # 3. Predict risk for all rows at once
        bulk_probabilities = model.predict_proba(final_input_features)[:, 1]
        
        # 4. Append clean, readable results back onto the display dataframe
        bulk_df["AI Risk Level"] = [f"{prob * 100:.1f}%" for prob in bulk_probabilities]
        bulk_df["Underwriting Status"] = np.where(
            bulk_probabilities <= 0.25, "APPROVED", 
            np.where(bulk_probabilities <= 0.60, "MANUAL REVIEW", "DECLINED")
        )
        
        # 5. Display the calculated results table on the screen
        st.write("🎯 **Batch Generation Results:** Below are the calculated risk scores assigned to each applicant:")
        st.dataframe(bulk_df, use_container_width=True)
        
        # 6. Provide a download button for the completed report
        csv_buffer = bulk_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Completed Credit Risk Report",
            data=csv_buffer,
            file_name="processed_credit_results.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.markdown("---")

    # --- SECTION C: MANUAL EVALUATION DESK (SPLIT INTERFACE) ---
    left_column, right_column = st.columns([1.2, 1])
    
    with left_column:
        st.subheader("👤 Enter Applicant Details")
        
        with st.form("input_form"):
            col_a, col_b = st.columns(2)
            
            with col_a:
                age = st.slider("Applicant's Age", min_value=18, max_value=80, value=30)
                income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=5000)
                emp_length = st.slider("Years at Current Job", min_value=0, max_value=40, value=5)
                
            with col_b:
                loan_amount = st.number_input("Requested Loan Amount ($)", min_value=0, value=15000, step=1000)
                default_hist = st.selectbox("Has a history of defaulting on loans?", ["No", "Yes"])
                home_ownership = st.selectbox("Housing Status", ["RENT", "MORTGAGE", "OWN", "OTHER"])
                
            st.markdown("<br>", unsafe_allow_html=True)
            submit_button = st.form_submit_button(label="🚀 Calculate Credit Risk", use_container_width=True)
            
    with right_column:
        st.subheader("🎯 Final Decision Output")
        
        if submit_button:
            # Map simple inputs into tabular structure matching features schema
            input_data = pd.DataFrame(0, index=[0], columns=X_raw.columns)
            if "person_age" in input_data.columns: input_data["person_age"] = age
            if "person_income" in input_data.columns: input_data["person_income"] = income
            if "person_emp_length" in input_data.columns: input_data["person_emp_length"] = emp_length
            if "loan_amnt" in input_data.columns: input_data["loan_amnt"] = loan_amount
            
            # Formulating behind-the-scenes engineering variables
            dti = loan_amount / (income + 1)
            if "Debt_to_Income_Ratio" in input_data.columns: input_data["Debt_to_Income_Ratio"] = dti
            if "Income_per_Year_Age" in input_data.columns: input_data["Income_per_Year_Age"] = income / age
                
            # Categorical flag matching
            if "cb_person_default_on_file_Y" in input_data.columns and default_hist == "Yes": 
                input_data["cb_person_default_on_file_Y"] = 1
            home_col = f"person_home_ownership_{home_ownership}"
            if home_col in input_data.columns: 
                input_data[home_col] = 1
                
            # Run inference using the cached Random Forest core model
            risk_percentage = model.predict_proba(input_data)[:, 1][0] * 100
            
            # Display risk progress tracking bar
            st.write(f"**Calculated Risk Level:** `{risk_percentage:.1f}%` default probability.")
            st.progress(int(risk_percentage))
            
            # Map numerical probability to distinct categorical underwriting actions
            if risk_percentage <= 25:
                status = "APPROVED"
                st.success("🟢 **APPLICATION STATUS: APPROVED**")
                st.write("This profile is highly secure. The candidate qualifies for automated processing paths.")
                
            elif risk_percentage <= 60:
                status = "REVIEW"
                st.warning("🟡 **APPLICATION STATUS: MANUAL REVIEW REQUIRED**")
                st.write("This profile exhibits mixed variables. Asset values require manual validation by an underwriter.")
                
            else:
                status = "DECLINED"
                st.error("❌ **APPLICATION STATUS: DECLINED**")
                st.write("This profile presents a high risk of default. The system recommends rejecting this credit request.")
                
            # Store data fields into current session audit cache state
            st.session_state.history_log.append({
                "Age": age,
                "Income": f"${income:,}",
                "Loan Requested": f"${loan_amount:,}",
                "Risk Rating": f"{risk_percentage:.1f}%",
                "Assigned Status": status
            })
        else:
            st.info("💡 Fill out the form fields on the left and click **Calculate Credit Risk** to test application parameters.")

    # --- SECTION D: INTERACTIVE GLOBAL FEATURE WEIGHT CHART ---
    st.markdown("---")
    st.subheader("💡 What does the AI look at most?")
    with st.expander("📊 View the AI's Decision Matrix"):
        st.write("This live analytical chart maps feature importance assignments computed by the Random Forest algorithm during model validation training:")
        
        # Calculate model importance distribution values
        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            "Financial Detail": feature_names,
            "Importance Rating": importances
        }).sort_values(by="Importance Rating", ascending=True)
        
        # Render clean vertical distribution tracking chart
        st.bar_chart(data=importance_df, x="Financial Detail", y="Importance Rating")

    # --- SECTION E: DYNAMIC SESSION AUDIT TRAIL LOG ---
    if st.session_state.history_log:
        st.markdown("---")
        st.subheader("📋 Session History Log")
        st.write("Running chronological audit trail tracking profiles evaluated within this active browser session:")
        
        # Pull records out of session memory arrays and project as clean grid layout
        st.dataframe(pd.DataFrame(st.session_state.history_log), use_container_width=True)