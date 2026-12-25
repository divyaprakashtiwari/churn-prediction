# Telecom Customer Churn Prediction

A model that estimates how likely a telecom customer is to leave, shows which things push that risk up, and suggests a retention action. A Streamlit app lets you try it on one customer or upload a CSV and score many.

This is my Week 1 (Machine Learning) project, ML-04, for the Bleep Education internship.

Domain: telecommunications
Dataset: IBM Telco Customer Churn
Task: binary classification (will the customer churn or not)

## What I was trying to do

A telecom company would rather keep a customer than win a new one, so it helps to know who is likely to leave. My goals:

- compare three classification models on the same data
- handle the fact that far fewer customers churn than stay
- report recall, precision, F1 and ROC-AUC honestly, on data the model never saw
- find the main reasons for churn and turn them into retention suggestions
- put the final model in a small app

## Dataset

IBM Telco Customer Churn, from Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

It has 7,043 customers and 21 columns (account details, services, contract and billing, and a Churn column). About 26.5% of the customers churned. Save the file as `data/telco_churn.csv` if you want to rerun the notebook.

## How it works

1. Cleaning: `customerID` is dropped. `TotalCharges` has 11 blank values for brand-new customers with no billing yet, which I set to 0. `Churn` is turned into 0 and 1.
2. The data is split 80/20 into train (5,634) and test (1,409), stratified, with the split done before anything is fitted.
3. Preprocessing sits inside a scikit-learn Pipeline: standard scaling for tenure and charges, one-hot encoding for the rest.
4. The imbalance is handled with class weights for logistic regression and random forest, and `scale_pos_weight` for XGBoost. I did not use SMOTE.
5. The three models were compared with 5-fold stratified cross-validation on the training data only.
6. Logistic regression and XGBoost were tuned with grid search on ROC-AUC. The best XGBoost setting (200 trees, depth 2, learning rate 0.05) had a slightly higher cross-validated ROC-AUC than the best logistic regression (C = 10): 0.849 against 0.846. So XGBoost was used.
7. The decision threshold was chosen from out-of-fold predictions on the training data, by maximising F1. That gave 0.57.
8. The test set was used once at the end.
9. SHAP was run on the final model to see which features matter.

The code for steps 1 to 9 is in `notebooks/01_churn_analysis.ipynb`, which I ran in Google Colab. The app code is in `app.py` and `src/`.

## Results

Cross-validation on the training data, before tuning:

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.801 | 0.517 | 0.628 | 0.846 |
| Random forest | 0.471 | 0.636 | 0.541 | 0.822 |
| XGBoost | 0.773 | 0.533 | 0.631 | 0.844 |

Random forest was clearly the weakest. It missed more than half the churners. Logistic regression and XGBoost are almost the same, which suggests this dataset is mostly linear.

Final test set (1,409 customers, XGBoost, threshold 0.57):

| | Precision | Recall | F1 |
|---|---|---|---|
| Stayed | 0.89 | 0.78 | 0.83 |
| Churned | 0.55 | 0.75 | 0.63 |

ROC-AUC is 0.845, accuracy 0.77, and average precision 0.66. The confusion matrix has 807 true negatives, 228 false positives, 95 false negatives and 279 true positives. The test F1 (0.63) matches the cross-validated F1 (0.639), so I do not think the model is overfitting.

Error analysis: the model missed 95 churners. Of those, 55% were on month-to-month contracts and 36% on one-year contracts. Their median tenure was 28 months, against 8 months for all churners. So it finds new customers who leave quite well, but long-standing customers who leave look loyal to it and slip through.

What the SHAP plot shows, roughly in order of importance: a month-to-month contract raises churn risk, short tenure raises it, fiber optic internet raises it, having no online security or no tech support raises it, a two-year contract lowers it, and paying by electronic check and high monthly charges raise it.

## Retention suggestions

The app uses simple rules based on those drivers, not a second model:

| Situation | Suggestion |
|---|---|
| Month-to-month contract | discounted 1-year or 2-year plan |
| Tenure of 12 months or less | onboarding and loyalty programme |
| Fiber optic with no security or no tech support | free trial of Online Security and Tech Support |
| Electronic check | small discount for switching to auto-pay |
| Monthly charges above $80 | bundle or loyalty discount |

I have not tested whether these suggestions actually reduce churn.

## Screenshots

![EDA](results/eda_overview.png)
![Test evaluation](results/evaluation.png)
![SHAP summary](results/shap_summary.png)
![App, predict tab](results/screenshots/predict.png)
![App, batch tab](results/screenshots/batch.png)

## Project layout

```
app.py                   Streamlit app (Predict, Model Comparison, Insights, Batch)
src/predict.py           loads the saved model and predicts
src/recommend.py         risk level and retention rules
tests/test_pipeline.py   pytest tests
notebooks/               analysis and training notebook (Colab)
results/                 saved model, metrics and charts
data/                    dataset notes and sample files
reports/                 PDF project report
```

The model is saved as two files, `results/pre.joblib` (the preprocessing) and `results/xgb_model.json` (XGBoost). Saving the whole pipeline in one file gave me a "corrupted input" error when I loaded it on my laptop, so I split it.

## Setup

I used Python 3.13 on Windows.

```
git clone https://github.com/divyaprakashtiwari/churn-prediction.git
cd churn-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux, activate with `source venv/bin/activate`. Keep scikit-learn and xgboost at the versions in `requirements.txt`. The saved preprocessing file is tied to the scikit-learn version it was made with. No API keys are needed.

## Run

```
streamlit run app.py
```

It opens at http://localhost:8501. Fill in the sidebar to score one customer. For many customers, use the Batch tab and upload a CSV with the same columns as the Telco file (`data/sample_100.csv` works as an example).

Tests:

```
python -m pytest -v
```

To retrain, open the notebook in Colab, upload `telco_churn.csv`, run all cells, and copy the saved files into `results/`.

## Limitations

- It is one public dataset from one company, so I would not trust the numbers on another operator's customers.
- The model misses long-tenure customers who leave. Usage, complaints or support history would probably help, and the data has none of that.
- The threshold of 0.57 maximises F1. A real business would set it from the cost of losing a customer against the cost of a wasted offer.
- The Low, Medium and High bands in the app (below 0.30, below 0.60, and above) are fixed cutoffs. The probabilities come from a model trained with class weights and are not calibrated, so the percentages should be read as scores more than true chances.
- SHAP is shown for the model overall only. The app does not yet explain a single customer's score.
- Everything comes from one train/test split.
- This is an educational project and should not be used to make decisions about individual customers.

## Ideas for later

- Per-customer SHAP explanations in the app
- Calibrated probabilities
- Choose the threshold from a cost estimate
- Repeat the split with different seeds to see how much the scores move

## Credits

Data from IBM's sample dataset, shared on Kaggle by blastchar. Thanks to Bleep Education for the project brief. Built with pandas, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Plotly and Streamlit.

## References

- IBM Telco Customer Churn sample data, Kaggle (blastchar).
- Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD 2016.
- Lundberg, S. and Lee, S. (2017). A unified approach to interpreting model predictions. NeurIPS 2017.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12.