# 👩‍💼 Employee Attrition Prediction Using Stacking Classifier

**Author:** Adrija Kundu  
**Course:** B.Tech CSE, 5th Semester

## 📌 Overview
Employee attrition costs an organisation money in hiring and training, delays work and takes experience out of teams. This project predicts whether an employee is likely to leave, so that retention steps can be taken early. It combines in-depth exploratory analysis with stacking and other ensemble models.

## ❓ Problem Statement
Given an employee's demographic, job, salary and satisfaction details, predict **Attrition** (Yes = 1, No = 0). This is a supervised binary classification problem on imbalanced data.

## 🎯 Objectives
1. Identify the groups with a high risk of leaving.
2. Build Simple and Nested Stacking classifiers.
3. Compare them with Gradient Boosting, Random Forest, AdaBoost, XGBoost, LightGBM and a Logistic Regression baseline.
4. Evaluate using precision, recall, F1, ROC-AUC and PR-AUC.
5. Suggest retention actions.

## 📂 Repository Structure
```
Employee-Attrition-Prediction/
├── Employee_Attrition_Using_Stacking.ipynb   # analysis, models and interpretations
├── HR Employee Attrition.csv                 # dataset
└── README.md                                 # project documentation
```

## 📊 Dataset
IBM HR Employee Attrition data (a fictional dataset created by IBM): 1470 employees, 35 columns, no missing values or duplicates. 237 employees (16.1%) left.

| Group | Features |
|---|---|
| Demographics | Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome |
| Job and tenure | Department, JobRole, JobLevel, JobInvolvement, OverTime, BusinessTravel, TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked, TrainingTimesLastYear |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction, WorkLifeBalance |
| Pay and performance | MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, PerformanceRating, StockOptionLevel |
| Dropped | EmployeeCount, EmployeeNumber, StandardHours, Over18 |

## 🛠️ Tech Stack
Python, pandas, NumPy, SciPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, LightGBM, Jupyter Notebook / Google Colab

## 🔄 Workflow
1. **Data check:** missing values, duplicates and constant columns.
2. **EDA:** distributions, group-wise attrition rates, two-factor interactions, violin and pair plots, statistical tests and correlation.
3. **Feature engineering:** IncomePerWorkingYear, YearsPerCompany, PromotionGapRatio and AvgSatisfaction.
4. **Preprocessing:** one-hot encoding, scaling and a stratified 75:25 split.
5. **Imbalance handling:** SMOTE applied only to training folds, to avoid data leakage.
6. **Tuning:** randomised search with 5-fold cross-validation.
7. **Evaluation:** decision threshold chosen on training data, then tested on 368 unseen employees.

## 🧩 Model Architecture
**Simple Stacking**
- Level 0: Random Forest, Gradient Boosting, LightGBM, XGBoost
- Level 1: Logistic Regression

**Nested Stacking**
- Level 2: the simple stack above
- Level 3: SVM using the stack's prediction and the original features

## 📈 Results (test data)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Simple Stacking** | 0.870 | 0.596 | 0.576 | 0.586 | 0.829 |
| Nested Stacking | 0.851 | 0.537 | 0.492 | 0.513 | 0.793 |
| AdaBoost | 0.875 | 0.644 | 0.492 | 0.558 | 0.840 |
| XGBoost | 0.826 | 0.469 | 0.644 | 0.543 | 0.826 |
| LightGBM | 0.872 | 0.615 | 0.542 | 0.577 | 0.825 |
| Gradient Boosting | 0.829 | 0.473 | 0.593 | 0.526 | 0.823 |
| Random Forest | 0.859 | 0.561 | 0.542 | 0.552 | 0.820 |
| Logistic Regression | 0.848 | 0.525 | 0.525 | 0.525 | 0.815 |

- Simple Stacking has the best F1 score, a balance of precision and recall.
- AdaBoost has the highest ROC-AUC.
- Nested Stacking does not improve on Simple Stacking.
- Logistic Regression has the highest cross-validation ROC-AUC, so the added complexity gives only limited gain.

## 🔍 Key Findings
- Overtime workers leave at 30.5%, against 10.4% for others.
- 56.1% of employees earning up to 3000 who work overtime left.
- Attrition is 34.9% for those with 0-1 years at the company.
- Sales Representatives have the highest attrition by job role (39.8%).
- Low job level, no stock options and low satisfaction are also linked with leaving.

## 💡 Retention Suggestions
- Monitor and limit regular overtime.
- Strengthen onboarding and mentoring in the first year.
- Review entry-level pay and stock options.
- Follow up on low satisfaction ratings.

## ▶️ How to Run
1. Keep the notebook and the CSV in the same folder.
2. Install the libraries:
   ```bash
   pip install pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm jupyter
   ```
3. Open the notebook and run all cells. In Google Colab, upload the CSV first. Training takes a few minutes.

## ⚠️ Limitations
The dataset is small, imbalanced and fictional, so findings need checking on real company data. Gender, age and marital status are model inputs; a real system needs a fairness review before using them for decisions about people.

## 🚀 Future Scope
- SHAP explanations for individual predictions
- Probability calibration
- A simple web app for HR teams
