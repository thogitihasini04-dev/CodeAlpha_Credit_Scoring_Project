#  AI-Powered Credit Scoring System

## 📌 Project Summary
This project is an end-to-end Machine Learning and FinTech application that automates credit risk assessment by predicting an individual's creditworthiness based on historical financial attributes. The system analyzes key features—such as income, outstanding debt, employment history, and prior defaults—to classify applicants. 

To bridge the gap between backend data science and real-world banking operations, the underlying predictive model is wrapped in an interactive, user-friendly web interface designed for credit risk analysts.



## ⚙️ Core Components

### 1. Data Preprocessing & Feature Engineering
* **Automated Data Cleaning:** Dynamically handles missing values across numerical metrics (using medians) and categorical fields (using modes) to ensure data pipeline integrity.
* **Domain-Specific Feature Engineering:** Computes critical banking metrics on the fly to boost predictive power:
  * **Debt-to-Income (DTI) Ratio:** Measures immediate debt burden by evaluating requested loan volume against annual revenue bounds (`Loan Amount / Annual Income`).
  * **Income-per-Age Index:** Assesses financial stability relative to career stage (`Annual Income / Age`).
* **Categorical Realignment:** Automatically creates dummy variables via One-Hot Encoding, ensuring input structures align perfectly with the model's blueprint requirements.

### 2. Predictive Machine Learning Engine
* **Algorithm Selection:** Utilizes a **Random Forest Classifier** to naturally handle non-linear financial relationships and multi-feature interactions without requiring extensive data scaling.
* **Imbalance Management:** Employs balanced class weighting (`class_weight='balanced'`) to offset heavily skewed financial datasets where defaults represent a minority class, preventing the model from ignoring high-risk profiles.
* **Evaluation Framework:** Evaluates operational reliability using **Precision, Recall, F1-Score, and ROC-AUC**, specifically optimizing to minimize False Negatives (untracked high-risk borrowers).

### 3. Deployment Layer (Streamlit Dashboard)
* **Model Diagnostics Panel:** Displays high-level evaluation stats with built-in, collapsible explanation boxes (`st.expander`) to clarify complex metrics like Model Accuracy and ROC-AUC only when clicked.
* **Dynamic Bulk Processing Desk:** Features a robust drag-and-drop CSV file uploader to handle batch-processing streams for multiple applicants simultaneously. It features auto-alignment architecture to dynamically handle missing category structures and generates a downloadable results report on the fly.
* **Manual Evaluation Workspace:** Includes intuitive numeric inputs and slider controls allowing credit analysts to input individual applicant profiles on the fly.
* **Tiered Underwriting Engine:** Translates calculated numerical risk probabilities into a simplified 3-tier status layout: `🟢 APPROVED`, `🟡 MANUAL REVIEW REQUIRED`, or `❌ DECLINED`, paired with a live visual progress tracking bar.
* **Decision Matrix Visualization:** Automatically renders an interactive global feature importance bar chart showing exactly which metrics the AI weighted most heavily during training.
* **Session History Log:** Maintains a live running database table that logs and records every applicant profile evaluated during the active browser session.

