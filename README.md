# a. Project Title
Telecommunication Customer Churn Prediction (End-to-End ML Project)

# b. Business Problem
Customer churn directly impacts recurring revenue in the telecommunications industry. Retaining an existing subscriber is typically much more cost-effective than acquiring a new one. This project builds a predictive machine learning system to flag high-risk customers early so retention teams can intervene proactively.

# c. Project Objectives
- Explore customer demographics, service usage, and billing patterns driving churn.
- Clean, engineer, and select the most informative features without data leakage.
- Build, compare, tune, and cross-validate multiple classification models.
- Package the winning model in a production-ready Scikit-Learn `Pipeline` and deploy a Streamlit web app.

# d. Dataset Source
- IBM Telco Customer Churn Dataset (Kaggle: `blastchar/telco-customer-churn`, 7,043 rows, 21 columns).

# e. Tools and Technologies
- Python, Google Colab, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn, XGBoost, Joblib, Streamlit, GitHub.

# f. ML Problem Type
- Supervised Binary Classification (`Churn`: 1 = Yes, 0 = No).

# g. Data Cleaning and Preprocessing
- Converted `TotalCharges` from object to float and imputed 11 blank records (`tenure == 0` new customers) with `0.0`.
- Standardized redundant labels (`No internet service` and `No phone service` → `No`).
- Dropped the unique `customerID` identifier column.
- Engineered domain features: `TotalServices`, `TenureGroup`, and `ChargePerService`.
- Applied `StandardScaler` to numerical features and `OneHotEncoder(drop='first', handle_unknown='ignore')` to categorical features inside a `ColumnTransformer`.

# h. EDA Findings
- Month-to-month contract customers churn at a much higher rate than 1-year or 2-year contract holders.
- Fiber optic internet users and customers paying via electronic check show elevated churn.
- Shorter tenure (0–12 months) and higher monthly charges are strongly associated with churn risk.

# i. Algorithms Used
- DummyClassifier (Baseline), Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.

# j. Model Comparison
- Full comparison metrics are saved in `model_comparison_results.csv` in this repository.
- Top performers on the test set: **Gradient Boosting** (0.8077 accuracy) and **Logistic Regression** (0.7999 accuracy).

# k. Evaluation Results
- Primary metrics: ROC-AUC, Recall, Precision, F1-Score, and Confusion Matrix (prioritized over raw accuracy due to class imbalance).
- Final Classification Report (Gradient Boosting): Precision = 0.83 (Stayed) / 0.66 (Churned), Weighted Avg Precision = 0.79.

# l. Best Model Selection
- Selected **Gradient Boosting Classifier** as the final model based on test performance and cross-validation stability.

# m. Hyperparameter Tuning
- Performed 5-fold `GridSearchCV` optimizing `roc_auc` across `C` / `class_weight` for Logistic Regression and `n_estimators` / `learning_rate` / `max_depth` for Gradient Boosting.

# n. Model Interpretation
- Statistical tests (Chi-Square & ANOVA) and Random Forest feature importance highlight `ChargePerService` (1285.68 F-score), `tenure` (997.26 F-score), `TotalCharges`, `MonthlyCharges`, and `Contract` as the strongest churn drivers.

# o. Deployment Screenshots
- Add screenshots of the running Streamlit web application or Colab outputs here.

# p. How to Run the Application
1. Clone the repository: `git clone https://github.com/zeher01111111/telco-customer-churn-ml.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebook `telco_churn_colab.ipynb` in Google Colab or launch `streamlit run app.py`.

# q. Limitations and Future Improvements
- The dataset is a static snapshot without time-series usage trends (e.g., dropped calls, support ticket volume).
- Future improvements: add SHAP explainability per customer, optimize decision thresholds based on retention offer ROI, and deploy to Streamlit Community Cloud.
