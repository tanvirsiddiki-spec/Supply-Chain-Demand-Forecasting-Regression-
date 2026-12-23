# Supply Chain Demand Forecasting: A Regression Approach

Predicting daily units sold per SKU and warehouse, to support stocking and reorder decisions.

**Course:** MIS444, Predictive Analytics in Business
**Author:** Tanvir Siddiki | **ID:** 23303021 | **Section:** 01

## Overview

Too little stock loses sales and too much ties up cash. Both depend on a reliable estimate of daily demand. This project treats `Units_Sold` as a regression target and compares eight models against two baselines.

**Headline result:** Gradient Boosting, selected by 5-fold cross-validation, reaches a test R² of 0.919. Its error is about 13% lower than that of the existing `Demand_Forecast` column.

## Dataset

[High-Dimensional Supply Chain Inventory Dataset](https://www.kaggle.com/datasets/ziya07/high-dimensional-supply-chain-inventory-dataset) (Kaggle), file `supply_chain_dataset1.csv`.

- 91,250 rows and 15 columns, one row per SKU × warehouse × day
- 50 SKUs, 5 warehouses, 10 suppliers, 4 regions
- 1 January to 30 December 2024
- No missing values or duplicate rows

| Column | Description |
|---|---|
| `Date` | Day of the record (month/day/year) |
| `SKU_ID`, `Warehouse_ID`, `Supplier_ID`, `Region` | Identifiers and location |
| `Units_Sold` | Units sold that day (**target**) |
| `Inventory_Level` | Units in stock |
| `Supplier_Lead_Time_Days` | Supplier delivery time |
| `Reorder_Point` | Stock level that triggers an order |
| `Order_Quantity` | Units ordered that day (0 = no order) |
| `Unit_Cost`, `Unit_Price` | Purchase cost and selling price |
| `Promotion_Flag` | 1 = promotion running |
| `Stockout_Flag` | 1 = stock-out (always 0 in this data) |
| `Demand_Forecast` | Existing demand forecast |

## Getting Started

### Requirements

Python 3 with Jupyter, or Google Colab.

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost ipython jupyter
```

### Run

1. Put `supply_chain_dataset1.csv` in the same folder as the notebook.
2. Open the notebook:
   ```bash
   jupyter notebook Tanvir_Siddiki_23303021_Supply_Chain.ipynb
   ```
3. Run all cells from top to bottom.

In Colab, the notebook asks you to upload the CSV if it cannot find it. Random Forest training and hyperparameter tuning are the slowest steps. The random seed is fixed at 42.

## Methodology

1. **Preprocessing:** data quality checks, removal of the constant `Stockout_Flag`, and IQR outlier detection. Outliers were kept because they are valid business values.
2. **Feature engineering:** calendar, cyclical (sine/cosine), margin and inventory features, plus one-hot encoding.
3. **Split:** random 70/30 train/test (63,875 / 27,375 rows), made before scaling and feature selection.
4. **Exploratory analysis:** distributions, seasonality, promotion effect, correlations and replenishment behavior.
5. **Feature selection:** 83 candidates reduced to 10 using Pearson correlation and Random Forest importance on training data.
6. **Modeling:** Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting, XGBoost, KNN and SVR.
7. **Tuning:** `GridSearchCV` for Decision Tree, Random Forest, XGBoost and SVR.
8. **Validation:** cross-validation, residual analysis, permutation importance, ablation study and a time-based split.

**Selected features:** `Demand_Forecast`, `DOY_sin`, `DOY_cos`, `Day_of_Year`, `Month`, `Stock_Cover`, `Promotion_Flag`, `Inventory_Level`, `Inventory_Gap`, `Order_Quantity`

Lagged inventory features were deliberately left out. Stock follows `Inventory(t) = Inventory(t-1) - Units_Sold(t) + Order_Quantity(t)`, so they would leak the target.

## Results

Test set performance, using tuned versions where tuning was done:

| Model | MAE | RMSE | MAPE (%) | Test R² | CV R² |
|---|---|---|---|---|---|
| XGBoost (tuned) | 2.063 | 2.595 | 15.04 | 0.9190 | 0.9180 |
| **Gradient Boosting (selected)** | 2.066 | 2.597 | 15.08 | 0.9189 | 0.9181 |
| Random Forest (tuned) | 2.070 | 2.604 | 15.09 | 0.9185 | 0.9175 |
| SVR (tuned) | 2.071 | 2.605 | 15.10 | 0.9184 | 0.9180 |
| Linear Regression | 2.072 | 2.605 | 15.11 | 0.9184 | 0.9177 |
| Ridge Regression | 2.072 | 2.605 | 15.11 | 0.9184 | 0.9177 |
| Decision Tree (tuned) | 2.099 | 2.640 | 15.28 | 0.9162 | 0.9147 |
| KNN | 2.192 | 2.755 | 15.96 | 0.9087 | 0.9068 |
| *Baseline: existing forecast* | 2.376 | 2.992 | 16.44 | 0.8924 | n/a |
| *Baseline: mean* | 7.535 | 9.119 | 67.62 | -0.0001 | n/a |

MAPE excludes days with zero sales. SVR was trained on a 15,000-row subsample.

The top six models are practically tied, so a simpler model such as Linear Regression is a reasonable choice in practice.

### Robustness checks

- **Ablation (XGBoost):** forecast, promotion and calendar features alone give R² 0.919, so same-day stock and order data are not needed. Removing `Demand_Forecast` and `Stock_Cover` drops R² to 0.688.
- **Time-based split (XGBoost):** trained on January to September and tested on October to December, RMSE is 2.58 against 2.96 for the existing forecast. R² is 0.823.
- **Residuals (Gradient Boosting):** mean close to zero, and 94.6% of predictions fall within ±5 units.

## Business Insights

- **Demand drivers:** the existing forecast, seasonality and promotions. Region, warehouse, supplier, SKU, price and cost show no meaningful effect.
- **Seasonality:** demand peaks in March (29.9 units/day) and is lowest in September (10.2 units/day).
- **Promotions:** average unit sales are 27.7% higher on promotion days.
- **Safety stock:** at a 95% service level, the estimate falls from 13.9 to 12.1 units per SKU-warehouse pair. This is about $5,594 less inventory across 250 pairs.
- **Reorder points:** 35.6% of series would be below lead-time demand in their peak month, compared with 7.6% in an average month.

**Recommendations:** use seasonal reorder points, build stock ahead of promotions, size safety stock from forecast error, and reduce excess stock in low season.

## Limitations

- Only one year of data, so the yearly cycle cannot be validated across years.
- No recorded stock-outs, so stock-out risk cannot be modeled.
- Accuracy depends heavily on the existing `Demand_Forecast`.
- `Inventory_Level` and `Order_Quantity` are same-day values that would not be known in advance.
- No external factors such as holidays, weather or competitor prices.
- Orders arrive instantly in this data, so the reorder-point and safety-stock findings are illustrative.

## Project Structure

```
├── README.md
├── Tanvir_Siddiki_23303021_Supply_Chain.ipynb
└── supply_chain_dataset1.csv
```
