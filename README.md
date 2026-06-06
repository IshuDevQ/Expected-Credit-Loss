# Expected Credit Loss Modeling using PD, LGD, and EAD

## Overview

This project builds an end-to-end **Expected Credit Loss (ECL)** modeling framework using real-world LendingClub loan data.

The objective is to estimate credit loss at both the **customer level** and **portfolio level** using three core credit risk components:

\[
\text{Expected Credit Loss} = \text{PD} \times \text{LGD} \times \text{EAD}
\]

Where:

- **PD** = Probability of Default
- **LGD** = Loss Given Default
- **EAD** = Exposure at Default

This project simulates a practical credit risk analytics workflow used in banking, fintech lending, portfolio risk monitoring, and credit risk model development.

---

## Business Problem

Financial institutions need to estimate how much money they may lose from a loan portfolio due to borrower defaults.

A simple default prediction model answers only one question:

> Will the borrower default or not?

However, real credit risk management requires a more complete answer:

> If the borrower defaults, how much money are we expected to lose?

This project addresses that broader problem by estimating expected credit loss using PD, LGD, and EAD models.

The final framework helps identify:

- High-risk borrowers
- Customer-level expected credit loss
- Portfolio-level expected credit loss
- Exposure concentration
- Risk-band distribution
- Accounts contributing most to expected loss

---

## Dataset

This project uses the **LendingClub accepted loans dataset**.

Dataset details:

```text
Dataset: All Lending Club loan data
Source: Kaggle
Slug: wordsforthewise/lending-club
File used: accepted_2007_to_2018Q4.csv
```

Place the dataset in the following location:

```text
data/raw/accepted_2007_to_2018Q4.csv
```

The dataset contains historical consumer loan records, including borrower attributes, loan characteristics, credit grades, FICO score ranges, repayment information, recovery amounts, and final loan status.

---

## Project Structure

```text
expected-credit-loss-modeling/
│
├── data/
│   ├── raw/
│   │   └── accepted_2007_to_2018Q4.csv
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       └── ecl_predictions.csv
│
├── models/
│   ├── pd_model.pkl
│   ├── lgd_model.pkl
│   └── ead_model.pkl
│
├── reports/
│   ├── metrics.json
│   ├── portfolio_summary.csv
│   └── pd_threshold_analysis.csv
│
├── dashboard/
│   └── app.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── features.py
│   ├── preprocess.py
│   ├── train_pd.py
│   ├── train_lgd.py
│   ├── train_ead.py
│   ├── calculate_ecl.py
│   └── threshold_analysis.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Data Preprocessing

The raw LendingClub dataset is cleaned and transformed into model-ready features.

Main preprocessing steps include:

- Selecting relevant borrower, loan, credit history, and repayment variables
- Cleaning percentage fields such as interest rate and revolving utilization
- Converting loan term and employment length into numeric variables
- Creating a binary default flag from loan status
- Engineering borrower affordability and credit exposure ratios
- Creating proxy targets for LGD and EAD
- Splitting the data into training and testing sets

The modeling sample used in this project contains:

```text
Training records: 240,000
Testing records: 60,000
```

---

### 2. PD Model — Probability of Default

The PD model estimates the probability that a borrower will default.

This is a binary classification problem.

Target variable:

```text
default_flag
```

Where:

```text
1 = defaulted loan
0 = non-defaulted loan
```

Default statuses include:

```text
Charged Off
Default
Late (31-120 days)
Does not meet the credit policy. Status:Charged Off
```

The PD model uses an **XGBoost classifier** followed by probability calibration using `CalibratedClassifierCV`.

Probability calibration is important because ECL uses predicted probabilities directly. A model may rank borrowers well but still produce poorly calibrated probabilities. Since expected loss is calculated by multiplying PD, LGD, and EAD, uncalibrated PD estimates can significantly inflate or deflate portfolio loss estimates.

---

### 3. LGD Model — Loss Given Default

The LGD model estimates the percentage of exposure expected to be lost if a borrower defaults.

This is a regression problem trained only on defaulted loans.

LGD is approximated as:

```text
LGD = 1 - Recovery Rate
```

Where:

```text
Recovery Rate = Recoveries / Funded Amount
```

The LGD target is clipped between 0 and 1.

Because LendingClub loans are unsecured consumer loans, recoveries are often low. As a result, LGD values tend to be high.

---

### 4. EAD Model — Exposure at Default

The EAD model estimates the outstanding exposure amount at the time of default.

This is a regression problem trained only on defaulted loans.

In this project, EAD is approximated as:

```text
EAD = Funded Amount - Total Principal Received
```

The model predicts an EAD ratio:

```text
EAD Ratio = EAD / Funded Amount
```

Final predicted EAD is calculated as:

```text
Predicted EAD = Predicted EAD Ratio × Funded Amount
```

---

### 5. Expected Credit Loss Calculation

After training the three models, customer-level expected credit loss is calculated as:

```text
Expected Credit Loss = Predicted PD × Predicted LGD × Predicted EAD
```

The customer-level results are aggregated to calculate:

- Total predicted exposure
- Total expected credit loss
- Portfolio expected loss rate
- Expected loss by risk band
- Loss contribution by risk segment

---

## Features Used

The model uses the following feature groups.

### Loan Features

- Loan amount
- Funded amount
- Term
- Interest rate
- Installment
- Loan purpose

### Borrower Features

- Annual income
- Employment length
- Home ownership
- Verification status
- Debt-to-income ratio

### Credit History Features

- Average FICO score
- Delinquencies in the last 2 years
- Inquiries in the last 6 months
- Open accounts
- Public records
- Revolving balance
- Revolving utilization
- Total accounts
- Credit history length

### Engineered Features

- Installment-to-income ratio
- Loan-to-income ratio
- Revolving-balance-to-income ratio
- Credit history in months

---

## Model Results

### PD Model Performance

```text
PD ROC-AUC: 0.7381
Actual default rate: 0.1299
Average predicted PD: 0.1299
```

The average predicted PD closely matches the observed default rate, indicating that the calibrated PD model is suitable for expected loss estimation.

Classification report at threshold 0.50:

```text
              precision    recall  f1-score   support

           0       0.87      1.00      0.93     52206
           1       0.59      0.01      0.02      7794

    accuracy                           0.87     60000
   macro avg       0.73      0.50      0.47     60000
weighted avg       0.84      0.87      0.81     60000
```

The recall for default at a 0.50 threshold is low because a 50% PD threshold is too high for most credit-risk decisioning use cases. In lending, borrowers with 15%, 20%, or 30% default probability may already be considered risky. Therefore, threshold analysis is included separately.

---

### LGD Model Performance

```text
LGD MAE:  0.0644
LGD RMSE: 0.0958
LGD R2:   0.0126
```

The LGD model has low absolute error but weak R². This suggests that borrower-level public features explain only a small portion of recovery variation.

This limitation is expected because LGD depends on factors such as collection strategy, collateral, legal recovery process, borrower assets, recovery timing, and servicing costs. These variables are not fully available in the public LendingClub dataset.

---

### EAD Model Performance

```text
EAD MAE:  0.1572
EAD RMSE: 0.1974
EAD R2:   0.1929
```

The EAD model captures some variation in exposure at default and is suitable as a practical approximation for this public-data project.

---

## Portfolio Expected Credit Loss Results

The final portfolio-level results on the test set are:

```text
Total predicted EAD:          619,242,140.21
Total expected credit loss:    81,302,909.06
Portfolio expected loss rate:        13.13%
```

Interpretation:

```text
For every $100 of predicted exposure, the model estimates approximately $13.13 of expected credit loss.
```

This loss rate is plausible for an unsecured consumer lending portfolio with meaningful default risk and high loss severity.

---

## Dashboard

A Streamlit dashboard is included to monitor the portfolio.

The dashboard shows:

- Total predicted EAD
- Total expected credit loss
- Average PD
- Portfolio loss rate
- Expected loss by risk band
- Exposure concentration by risk band
- Customer-level PD vs expected loss
- Top 50 highest expected loss accounts



## Key Learnings

This project demonstrates:

- Credit risk feature engineering
- Probability of Default modeling
- Probability calibration for expected loss estimation
- LGD modeling using recovery information
- EAD modeling using repayment and funded amount information
- Customer-level expected loss calculation
- Portfolio-level risk aggregation
- Risk-band segmentation
- Credit risk threshold analysis
- Dashboarding for portfolio monitoring

---

## Limitations

This project uses public LendingClub data as a proxy for real banking credit risk data.

Important limitations:

- LGD is approximated using recoveries and funded amount.
- EAD is approximated using funded amount and total principal received.
- The dataset lacks detailed collateral, collection, legal recovery, servicing cost, and macroeconomic information.
- LendingClub loans are unsecured consumer loans, so results may not generalize to secured lending, mortgage lending, or corporate credit portfolios.
- This is not a regulatory IFRS 9, CECL, or Basel production model.
- The project is intended to demonstrate a practical credit risk analytics workflow, not to support real lending decisions.




