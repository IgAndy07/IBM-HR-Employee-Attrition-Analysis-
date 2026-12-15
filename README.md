# IBM HR Employee Attrition Analysis

**Business question:** Which factors are associated with employees leaving, and what can HR do to reduce attrition?

## Overview
Exploratory analysis and machine learning on the IBM HR Analytics Employee Attrition & Performance dataset. The project finds the factors linked to attrition and compares three classification models using a leak-free pipeline.

## Dataset
- **Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle)
- **Size:** 1,470 employees, 35 columns, no missing values
- **Target:** `Attrition` (16.1% of employees left)
- **Note:** a public, synthetic practice dataset created by IBM data scientists, not real company data

## Approach
1. Load the data and drop constant or ID columns (`Over18`, `EmployeeNumber`, `EmployeeCount`, `StandardHours`)
2. EDA: attrition rate by overtime, travel, age, income, job level, marital status, stock options and job role
3. One-hot encode categorical features
4. Single stratified 80/20 train/test split, done before any resampling or scaling
5. Handle class imbalance with SMOTE inside the pipeline (training data only)
6. Train Logistic Regression, Random Forest and Gradient Boosting
7. Evaluate with 5-fold cross-validation and a hold-out test set, using recall, precision, F1 and ROC-AUC for the employees who left

## Key findings
Overall attrition is 16.1%.

| Factor | Attrition rate |
|---|---|
| Works overtime | 30.5% (vs 10.4% without) |
| Age 18-25 | 35.8% (vs 9.2% at 36-45) |
| Lowest income quartile | 29.3% (vs about 10% in the top two) |
| Job Level 1 | 26.3% (vs 4.7-9.7% at Levels 2, 4, 5) |
| Travels frequently | 24.9% (vs 8.0% non-travel) |
| Single | 25.5% (vs 12.5% married, 10.1% divorced) |
| No stock options | 24.4% (vs 7.6-9.4% at levels 1-2) |
| Sales Representative role | 39.8% (vs 2.5% Research Director) |

These are associations, not proven causes.

![Attrition by factor](images/attrition_by_factor.png)

## Model results (hold-out test set: 294 employees, 47 who left)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.776 | 0.373 | 0.596 | 0.459 | 0.785 |
| Random Forest | 0.830 | 0.452 | 0.298 | 0.359 | 0.746 |
| Gradient Boosting | 0.850 | 0.543 | 0.404 | 0.463 | 0.766 |

Baseline accuracy (predict that everyone stays) is 0.840, so accuracy alone is misleading. Precision, recall and F1 are for the "left" class. Logistic Regression finds the most leavers, and Gradient Boosting is the most balanced.

![Confusion matrices](images/confusion_matrices.png)
![Feature importance](images/feature_importance.png)

Top Random Forest features: `StockOptionLevel`, `MonthlyIncome`, `JobSatisfaction`, `MaritalStatus_Married`, `YearsWithCurrManager`, `EnvironmentSatisfaction`.

## Recommendations
1. Review overtime and workload (30.5% vs 10.4% attrition).
2. Invest in early-career retention: mentoring, onboarding and promotion paths.
3. Run a pay review for entry-level and lower-income roles.
4. Reassess travel demands for frequent travelers.
5. Look at stock option eligibility.
6. Use the model to prioritize manager check-ins, not to make employment decisions.

## Limitations
- Synthetic, public data, so real-world results may differ
- Only 47 leavers in the test set, so metrics are noisy
- No hyperparameter or threshold tuning
- Correlations only; age, gender and marital status should not drive real employment decisions

## Methodology note
An earlier version of this project reported 98% Random Forest accuracy because of train/test leakage (two different splits were mixed). It was fixed by using one stratified split with SMOTE and scaling inside the pipeline.

## How to run
```bash
git clone https://github.com/IgAndy07/IBM-HR-Employee-Attrition-Analysis-.git
cd IBM-HR-Employee-Attrition-Analysis-
pip install -r requirements.txt
jupyter notebook IBM_HR_Attrition_Analysis.ipynb
```
Python 3.10+ recommended. The dataset CSV must be in the same folder as the notebook.

## Repository structure
```
├── IBM_HR_Attrition_Analysis.ipynb
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── requirements.txt
├── images/
└── README.md
```

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn

## Author
Anand Bhadade | [LinkedIn](https://www.linkedin.com/in/anandbhadade)
