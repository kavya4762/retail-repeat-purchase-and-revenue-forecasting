# Repeat-Purchase Prediction & Weekly Revenue Forecasting (Online Retail II)

Decision tree and ARIMA analysis of a UK online gift-ware retailer, built for the *Fundamentals of Business Analytics* course (MSc Business Analytics, University of Sharjah, Fall 2026-27).

**Dataset:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): 1,067,367 transaction lines, Dec 2009 to Dec 2011.

## Business questions

1. **Part A:** Which customers will buy again in the next three months, so retention effort can be targeted?
2. **Part B:** Can ARMA/ARIMA forecast weekly revenue better than a naive "repeat last week" baseline?
3. **Part C:** What should the commercial manager do with the results?

## Approach

**Part A: Decision tree (scikit-learn)**
- Cleaned the data: removed 22.5k duplicated lines across the two sheets, cancellations and non-positive quantity/price, leaving about 1.02M sales lines.
- Built one row per customer from orders up to 30 Nov 2010 (4,266 customers) with four features: recency, frequency, total spend, average basket.
- Target: ordered again between 1 Dec 2010 and 28 Feb 2011 (33.1% of customers did).
- 70/30 stratified split; tuned `max_depth` (2-8) and `min_samples_leaf` (5-100) with 5-fold stratified CV.

**Part B: Time series (statsmodels)**
- Weekly revenue series (105 weeks), last 8 weeks held out.
- ADF stationarity tests, ACF/PACF, five candidate models compared by AIC/BIC and Ljung-Box residual tests, evaluated against a naive baseline.

## Key results

| Part A (test set, 1,280 customers) | Value |
|---|---|
| Accuracy | 74.7% (baseline 67.0%) |
| Precision | 67.9% |
| Recall | 44.4% |
| F1 | 0.537 |

- Frequency is the dominant feature (88.7% importance), then recency (7.3%). Total spend adds only 1.4%.
- Customers with 8 or more orders and a purchase in the last 49 days repurchased 83.9% of the time.
- The 21.6% of customers the tree flagged repurchased at 67.9% (a 2.05x lift over the 33.0% base rate) and covered 69.5% of Dec-Feb revenue.

| Part B (8-week holdout) | MAE | RMSE |
|---|---|---|
| ARIMA(1,0,0) | 112,702 | 127,668 |
| Naive (last value) | 44,238 | 50,925 |

The non-seasonal AR(1) model **lost to the naive baseline**: with only two Decembers in the data, it cannot anticipate the yearly Oct-Nov peak. Autumn weekly revenue ran about 1.85x the Jan-Sep average in both years, so the recommendation is to plan stock and staffing by calendar until a seasonal model can be estimated.

## Recommendations (Part C)

1. Focus retention spend on frequent, recently active customers; send low-cost automated emails to one-order lapsed customers (only 8.3% return).
2. Plan inventory and warehouse capacity at roughly 1.85x normal weekly volume from mid-October, and use the latest actual week as the short-term forecast.

## Limitations

- Only four behavioural features (no product, seasonality or customer-type information); recall is 44%.
- Single train/test split on one retailer, with wholesale-driven lumpy orders.
- Forecasting model is non-seasonal and is evidenced to underperform a naive baseline.

## Repository contents

```
├── README.md
├── report/online_retail_report.pdf
├── notebook/online_retail.ipynb      # export from Colab (File > Download > .ipynb)
└── figures/                         # optional: tree, ACF/PACF, forecast plots
```

The dataset is not included; download it from the UCI link above and update the file path at the top of the notebook.

## Tools

Python, pandas, NumPy, scikit-learn, statsmodels, matplotlib (Google Colab).

## Author

Kavya Govardanan, MSc Business Analytics, University of Sharjah.

*AI assistance disclosure: Claude (Anthropic) was used to help with structured analysis code and parts of the report.*
