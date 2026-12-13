# Insurance Purchase Predictor

A Streamlit app that estimates how likely an existing insurance customer is to buy a vehicle insurance policy, built on a real customer dataset from an Indian insurer. Enter six details about the customer and get a probability and a plain-language verdict.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)

## Table of Contents
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Inputs and Output](#inputs-and-output)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features
- One form, one answer: the customer's details go in, the purchase probability comes out.
- Five classifiers (Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting) compared with GridSearchCV; the best is chosen on cross-validated ROC-AUC.
- Leakage-safe preprocessing: scaling and encoding sit inside the scikit-learn pipeline.
- Honest reporting: train, cross-validation and test scores are printed side by side.
- Trains itself on first launch if no saved model is found.

## Project Structure
```
insurance_purchase_predictor/
├── app.py                  # Streamlit interface
├── train.py                # preprocessing, model comparison, tuning, evaluation
├── src/
│   ├── __init__.py
│   └── model.py            # features, pipeline, candidate models
├── data/
│   └── insurance_customers.csv
├── models/                 # model.joblib and metrics.json are created by training
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation
```bash
git clone https://github.com/Aditya-Sonwane/Insurance-Purchase-Predictor.git
cd insurance_purchase_predictor
python -m venv .venv
source .venv/bin/activate        
pip install -r requirements.txt
```

## Usage
```bash
python train.py          
streamlit run app.py
```

## Inputs and Output
| Input | Meaning |
| --- | --- |
| Age | Customer's age in years |
| Gender | Female or Male |
| Vehicle age | Under 1 year, 1-2 years, over 2 years |
| Annual premium paid today (₹) | What the customer pays each year for the current policy |
| Vehicle damaged in the past | Yes or No |
| Already has vehicle insurance | Yes or No |

The output is the probability that the customer buys, shown as unlikely, might buy or likely to buy, together with how often similar held-out customers actually bought.

## Dataset
- **Source:** the *Health Insurance Cross-Sell* customer data published for an Indian insurer's campaign: customers who already hold a health policy were asked whether they would also buy vehicle insurance. Premiums are in rupees.
- **Size:** 381,109 customers in the original file; 269 exact duplicates were removed and a stratified random sample of **30,000 customers** is stored in `data/` so the repository stays light and training stays fast. The sample keeps the original 12.3% purchase rate.
- **Target:** `interested` (1 = bought, 0 = declined).
- **Columns used:** age, gender, vehicle age, past vehicle damage, already insured, annual premium. The customer id, region code, sales-channel code, days-as-customer and driving-licence flag were dropped: the id and days-as-customer carry no useful signal, region and channel codes are anonymised and a user could not type them, and 99.8% of customers hold a licence.
- **Missing values:** none. About 17% of customers share the same minimum premium (₹2,630), which looks like a pricing floor rather than an error.
- This is a **vehicle-insurance cross-sell** problem, not travel insurance. It is a real, large dataset with the same binary "will the customer buy a policy" task.

## Methodology
1. **Cleaning:** drop the identifier, remove exact duplicates, check for missing values, standardise labels (Yes/No, gender, vehicle-age bands).
2. **EDA:** purchase rate by each feature (see below) and by age band.
3. **Preprocessing (inside the pipeline):** age standardised, premium log-transformed then standardised, categories one-hot encoded.
4. **Split:** 80/20 stratified train/test (24,000 / 6,000). The test set is touched once.
5. **Model comparison:** GridSearchCV with 3-fold stratified CV, scored on ROC-AUC (accuracy is misleading when 88% of customers decline).
6. **Selection:** the simplest model within 0.002 CV AUC of the best is chosen. Random Forest (0.8431) is within that margin of Gradient Boosting (0.8438).
7. **Threshold:** for the chosen model, the decision threshold is picked on out-of-fold training predictions to maximise F1, never on the test set.
8. **Final model:** refit on all 30,000 rows. Reported scores come from the held-out split.

**What drives purchase (EDA, 30,000 customers):**
| Feature | Purchase rate |
| --- | --- |
| Already has vehicle insurance: No / Yes | 22.7% / 0.1% |
| Past vehicle damage: Yes / No | 23.9% / 0.5% |
| Vehicle age: under 1 year / 1-2 years / over 2 years | 4.2% / 17.5% / 29.7% |
| Gender: Female / Male | 10.5% / 13.7% |
| Age band: 20-29 / 30-39 / 40-49 / 50-59 / 60+ | 3.9% / 20.2% / 21.8% / 17.3% / 9.8% |

## Results
### Model comparison (GridSearchCV, ROC-AUC)
Precision, recall and F1 are measured on the test set when each model flags the 25% of customers it scores highest, so the five models are compared on the same footing. At the default 0.5 threshold every model predicts "no" for almost everyone, so accuracy there is just the 87.7% base rate and precision and recall are zero.

| Model | Best parameters | Train AUC | CV AUC | Test AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | C=0.1 | 0.835 | 0.835 | 0.845 | 0.796 | 0.335 | 0.675 | 0.448 |
| Decision Tree | depth 8, leaf 100 | 0.850 | 0.837 | 0.847 | 0.772 | 0.317 | 0.743 | 0.445 |
| **Random Forest (chosen)** | depth 6, leaf 20 | 0.856 | 0.843 | 0.849 | 0.798 | 0.340 | 0.690 | 0.456 |
| SVM (RBF) | C=2 | 0.770 | 0.755 | 0.676 | 0.699 | 0.153 | 0.322 | 0.208 |
| Gradient Boosting | 100 trees, depth 2, lr 0.05 | 0.850 | 0.844 | 0.853 | 0.787 | 0.329 | 0.709 | 0.450 |

**Why Random Forest:** Random Forest, Gradient Boosting, the tree and logistic regression are within a point of each other, so the choice is not a big one. Random Forest has the best F1 and, with Gradient Boosting, the best CV AUC; its train-to-CV gap is small (0.013), so it is not overfitting. The RBF SVM performed clearly worst and was the slowest to train.

### Chosen model on the held-out test set (6,000 customers)
Threshold 0.24, picked on training data. ROC-AUC **0.849**.

| | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Declined (0) | 0.96 | 0.77 | 0.86 | 5,264 |
| Bought (1) | 0.32 | 0.76 | 0.45 | 736 |
| Accuracy | | | 0.77 | 6,000 |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted decline | Predicted buy |
| --- | --- | --- |
| **Actual decline** | 4,061 | 1,203 |
| **Actual buy** | 173 | 563 |

The model finds about three of every four buyers while contacting 29% of customers. Accuracy (77%) is below the 87.7% of always answering "no", which is expected: the goal is to find buyers, not to maximise accuracy.

### Feature importance (drop in test AUC when a feature is shuffled)
| Feature | AUC drop |
| --- | --- |
| Already has vehicle insurance | 0.082 |
| Past vehicle damage | 0.074 |
| Age | 0.052 |
| Vehicle age | 0.017 |
| Gender | 0.001 |
| Annual premium | 0.000 |

### Risk bands in the app
| Band | Probability | Share of customers | Actual purchase rate |
| --- | --- | --- | --- |
| Unlikely to buy | under 5% | 48% | 0.3% |
| Might buy | 5% to 25% | 23% | 12.1% |
| Likely to buy | 25% or more | 29% | 32.0% |

## Limitations
- Two features (already insured, past damage) do most of the work. The model mainly separates customers who need a policy from those who already have one.
- Moderate discrimination: AUC 0.85, precision 0.32 on buyers. It is a ranking aid for outreach, not a decision on any one person.
- Trained on 30,000 of 381,109 customers. Scores are from one 80/20 split.
- The data comes from one insurer's campaign; it may not transfer to other insurers, regions or years. Region and sales channel were excluded, so any effect they have is not captured.
- Premium and gender add almost nothing. Do not read the gender gap as causal.
- Inputs far outside the training range (premium above about ₹73,000, age under 20 or over 85) trigger a warning in the app.

## Tech Stack
Python, scikit-learn, pandas, NumPy, Streamlit, joblib.


