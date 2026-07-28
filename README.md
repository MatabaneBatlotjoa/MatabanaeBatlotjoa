# E-Commerce Delivery Timeliness Prediction

Predicting whether an e-commerce shipment will **arrive late** using order, product, and customer-service features. I Built an end-to-end in a single Jupyter notebook just not included the deployment: I did data cleaning → hypothesis testing → EDA → feature engineering → model selection → hyperparameter tuning → evaluation.

## Dataset

* **Source:** `E\_Commerce.csv`
* **Size:** 10,999 rows, 12 columns, no missing values, no duplicates
* **Target:** `Reached.on.Time\_Y.N` (renamed to `Not\_reach\_on\_time` for clarity) — `1` = late, `0` = on time
* **Class balance:** \~60% late / \~40% on time

|Column|Description|
|-|-|
|`Warehouse\_block`|Warehouse the order shipped from (A–F)|
|`Mode\_of\_Shipment`|Flight, Ship, or Road|
|`Customer\_care\_calls`|Number of calls made about this shipment|
|`Customer\_rating`|Company's rating of the customer, 1 (worst) – 5 (best)|
|`Cost\_of\_the\_Product`|Product cost in USD|
|`Prior\_purchases`|Number of prior purchases by the customer|
|`Product\_importance`|Low / Medium / High|
|`Gender`|Customer gender|
|`Discount\_offered`|Discount offered on the product|
|`Weight\_in\_gms`|Shipment weight|

## Project Structure

```
.
├── E\_Commerce.csv          # raw dataset
├── Main\_Script\_now.ipynb   # full analysis + modeling notebook
└── README.md
```

## Methodology

### 1\. Data Cleaning

* Verified no nulls and no duplicate rows.
* Standardized inconsistent casing in `Product\_importance` (`low/medium/high` → `Low/Medium/High`).
* Renamed the target column to `Not\_reach\_on\_time` for a clearer, consistent naming convention.

### 2\. Hypothesis Testing

Tested whether shipment mode affects delivery timeliness using a chi-square test of independence:

* **H0:** Mode of Shipment has no effect on delivery timeliness
* **Ha:** Mode of Shipment has an effect on delivery timeliness
* **Result:** χ² = 0.743, p = 0.690 (dof = 2) → **fail to reject H0**. No statistically significant relationship between shipping mode and lateness.

### 3\. Exploratory Data Analysis

Distributions, boxplots, correlation heatmaps, and target breakdowns across all features. Key visual findings:

* `Discount\_offered` and `Weight\_in\_gms` show the clearest separation between on-time and late shipments.
* `Warehouse\_block`, `Mode\_of\_Shipment`, and `Gender` show little to no difference in late-delivery rate across categories.
* `Customer\_rating` shows no relationship with `Prior\_purchases` or with the target — likely uninformative.

### 4\. Feature Engineering

* Label-encoded `Warehouse\_block`, `Mode\_of\_Shipment`, `Product\_importance`.
* One-hot encoded `Gender` (`drop\_first=True`).
* Combined `Cost\_of\_the\_Product` and `Discount\_offered` into a single `overall\_cost` feature.

### 5\. Feature Importance

A baseline Random Forest was used to rank feature importance:

|Feature|Importance|
|-|-|
|`Weight\_in\_gms`|0.406|
|`overall\_cost`|0.247|
|`Prior\_purchases`|0.067|
|`Customer\_rating`|0.065|
|`Warehouse\_block`|0.064|
|`Customer\_care\_calls`|0.056|
|`Mode\_of\_Shipment`|0.035|
|`Product\_importance`|0.034|
|`Gender\_M`|0.025|

`Gender` showed negligible importance and was dropped from modeling to avoid adding bias/noise without predictive value.

### 6\. Model Selection

Five models were compared with 10-fold stratified cross-validation, each wrapped in a pipeline with `StandardScaler` + `SMOTE` (applied per-fold to avoid leakage):

|Model|Accuracy|Precision|Recall|F1|
|-|-|-|-|-|
|Logistic Regression|0.634|0.735|0.604|0.663|
|Decision Tree|0.639|0.703|0.685|0.694|
|Random Forest|0.664|0.773|0.620|0.688|
|KNN|0.632|0.738|0.594|0.658|
|**XGBoost**|0.657|0.759|0.625|0.685|

**XGBoost was selected** as the primary model — a strong, competitive baseline across all metrics with room to improve via tuning, and well-suited to the outliers present in the numeric features.

### 7\. Hyperparameter Tuning

`RandomizedSearchCV` (150 iterations, 10-fold stratified CV, F2 score — weights recall above precision since missed late deliveries are costlier than false alarms) optimized:

```
n\_estimators, max\_depth, learning\_rate, subsample, colsample\_bytree,
min\_child\_weight, gamma, reg\_alpha, reg\_lambda, scale\_pos\_weight
```

**Best CV F2 score:** 0.744

### 8\. Final Evaluation (held-out test set, n=2,200)

|Class|Precision|Recall|F1|
|-|-|-|-|
|0 (On time)|0.56|0.47|0.51|
|1 (Late)|0.68|0.75|0.71|

* **Accuracy:** 0.64
* **ROC AUC:** 0.745

The tuned model catches 75% of late deliveries (recall on class 1), reflecting the F2-weighted tuning objective that prioritizes minimizing missed late shipments over minimizing false alarms.

## Overall this may not be the best of Work but it is my real first Challenge and I am sure to improve greatly from this.

