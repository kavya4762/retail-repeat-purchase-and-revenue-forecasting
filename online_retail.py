# -*- coding: utf-8 -*-
"""

Online Retail II dataset link: https://archive.ics.uci.edu/dataset/502/online+retail+ii

"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, mean_absolute_error, mean_squared_error)
from google.colab import drive
drive.mount('/content/drive')

EXCEL_PATH = "/content/drive/MyDrive/UoS/Sem 1/Fund_BA/Case Study 2/online_retail_II.xlsx"
INPUT_FILES = [EXCEL_PATH]
OUT = os.path.join(os.path.dirname(EXCEL_PATH), "outputs")
SEED = 42
CUTOFF = pd.Timestamp("2010-11-30")
os.makedirs(OUT, exist_ok=True)

"""# 1. LOAD AND CLEAN

1a. Read every sheet of every file and stack them into one table.


"""

frames = []
for path in INPUT_FILES:
    sheets = pd.read_excel(path, sheet_name=None)
    for name, d in sheets.items():
        d["sheet"] = name
        frames.append(d)
raw = pd.concat(frames, ignore_index=True)
raw["Invoice"] = raw["Invoice"].astype(str)
print("Raw lines:", len(raw))
print("Missing Customer ID:", raw["Customer ID"].isna().sum())
print("Cancellation lines (Invoice starts with C):", raw["Invoice"].str.startswith("C").sum())

"""1b. Removing overlaps"""

in_old_sheet_overlap = raw["sheet"].str.contains("2009-2010") & (raw["InvoiceDate"] >= "2010-12-01")
df = raw[~in_old_sheet_overlap].copy()
print("After removing the overlap:", len(df))

"""1c. Real Sales: not a cancellation, quantity > 0 and price > 0."""

df["Revenue"] = df["Quantity"] * df["Price"]  # Quantity x UnitPrice
is_sale = (~df["Invoice"].str.startswith("C")) & (df["Quantity"] > 0) & (df["Price"] > 0)
sales = df[is_sale].copy()
print("Valid sales lines:", len(sales))

"""#2. PART A - DECISION TREE: WILL A CUSTOMER BUY AGAIN?
2a. Dropping rows without a Customer ID
"""

cust_sales = sales.dropna(subset=["Customer ID"])

"""2b. History = orders up to 30 Nov 2010."""

history = cust_sales[cust_sales["InvoiceDate"] < CUTOFF + pd.Timedelta(days=1)]
orders = (history.groupby(["Customer ID", "Invoice"])
                 .agg(order_date=("InvoiceDate", "max"),   # when the order happened
                      units=("Quantity", "sum"),           # items in the basket
                      value=("Revenue", "sum"))            # value of the order
                 .reset_index())
cust = (orders.groupby("Customer ID")
              .agg(last_order=("order_date", "max"),
                   frequency=("Invoice", "nunique"),       # no. of orders
                   total_spend=("value", "sum"),           # total value spent
                   avg_basket=("units", "mean")))          # avg units per order
cust["recency"] = (CUTOFF - cust["last_order"].dt.normalize()).dt.days   # days since last order

"""2c. Target: did the customer order between 1 Dec 2010 and 28 Feb 2011?"""

future = cust_sales[(cust_sales["InvoiceDate"] >= "2010-12-01") & (cust_sales["InvoiceDate"] < "2011-03-01")]
buyers = set(future["Customer ID"].unique())
cust["label"] = cust.index.isin(buyers).astype(int)
cust["future_revenue"] = future.groupby("Customer ID")["Revenue"].sum().reindex(cust.index).fillna(0)

FEATURES = ["recency", "frequency", "total_spend", "avg_basket"]
X, y = cust[FEATURES], cust["label"]
print("\nCustomers:", len(cust), "| share who buy again: %.3f" % y.mean())
print(cust[FEATURES].describe().round(1))

"""*   No missing values remain and there are no categorical columns, so no encoding is needed.
*   Spend is heavy-tailed, but a tree only uses the ORDER of values, so no log/scaling is needed.

2d. 70/30 split with a fixed seed (stratify keeps the 33% share equal in both parts).
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y)
print("Train:", X_train.shape, "Test:", X_test.shape)

"""2e. Max depth and min samples per leaf with 5-fold cross-validation"""

param_grid = {"max_depth": [2, 3, 4, 5, 6, 8],
              "min_samples_leaf": [5, 10, 20, 50, 100]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
search = GridSearchCV(DecisionTreeClassifier(random_state=SEED), param_grid, cv=cv, scoring="accuracy")
search.fit(X_train, y_train)
grid = pd.DataFrame(search.cv_results_)
print("\nCV accuracy by setting:")
print(grid.pivot(index="param_max_depth", columns="param_min_samples_leaf", values="mean_test_score").round(4))
print("Best setting:", search.best_params_, "| CV accuracy: %.4f" % search.best_score_)
tree = search.best_estimator_

"""2f. Evaluation on the untouched test set."""

pred = tree.predict(X_test)
cm = confusion_matrix(y_test, pred)        # rows = actual (0,1), columns = predicted (0,1)
print("\nConfusion matrix [[TN FP],[FN TP]]:\n", cm)
print("Accuracy : %.4f" % accuracy_score(y_test, pred))
print("Precision: %.4f" % precision_score(y_test, pred))
print("Recall   : %.4f" % recall_score(y_test, pred))
print("F1       : %.4f" % f1_score(y_test, pred))
print("Baseline accuracy (always predict 'no repurchase'): %.4f" % (1 - y_test.mean()))
print("Training accuracy: %.4f" % tree.score(X_train, y_train))

"""Accuracy table and Confusion matrix"""

from sklearn.metrics import ConfusionMatrixDisplay

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6),
                         gridspec_kw={"width_ratios": [1.5, 1, 1.1]})

# 1. CV accuracy table (training set)
ax1 = axes[0]; ax1.axis("off")
ax1.set_title("CV accuracy (training set)", loc="left", fontsize=10, fontweight="bold")
cv_tbl = grid.pivot(index="param_max_depth", columns="param_min_samples_leaf",
                    values="mean_test_score")
t1 = ax1.table(cellText=[[f"{v:.3f}" for v in row] for row in cv_tbl.values],
               rowLabels=[str(i) for i in cv_tbl.index],
               colLabels=[str(c) for c in cv_tbl.columns],
               cellLoc="center", loc="center")
t1.auto_set_font_size(False); t1.set_fontsize(9); t1.scale(1, 1.5)
# highlight the best setting
bi = list(cv_tbl.index).index(search.best_params_["max_depth"]) + 1
bj = list(cv_tbl.columns).index(search.best_params_["min_samples_leaf"])
t1[(bi, bj)].set_text_props(fontweight="bold")
t1[(bi, bj)].set_facecolor("lightgray")
ax1.text(0, -0.05, f"Best: depth {search.best_params_['max_depth']}, "
         f"min leaf {search.best_params_['min_samples_leaf']} "
         f"(CV accuracy {search.best_score_:.3f})",
         transform=ax1.transAxes, fontsize=8)

# 2. Confusion matrix (test)
ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(ax=axes[1], colorbar=False)
axes[1].set_title("Confusion matrix (test)", loc="left", fontsize=10, fontweight="bold")

# 3. Test metrics table
ax3 = axes[2]; ax3.axis("off")
ax3.set_title("Test metrics", loc="left", fontsize=10, fontweight="bold")
rows = [["Accuracy",          f"{accuracy_score(y_test, pred):.3f}"],
        ["Precision",         f"{precision_score(y_test, pred):.3f}"],
        ["Recall",            f"{recall_score(y_test, pred):.3f}"],
        ["F1",                f"{f1_score(y_test, pred):.3f}"],
        ["Baseline accuracy", f"{1 - y_test.mean():.3f}"]]
t3 = ax3.table(cellText=rows, colLabels=["Test-set metric", "Value"],
               cellLoc="center", loc="center", colWidths=[0.6, 0.3])
t3.auto_set_font_size(False); t3.set_fontsize(9); t3.scale(1, 1.5)

plt.tight_layout()
plt.savefig(f"{OUT}/A_cv_cm_metrics.png", dpi=200, bbox_inches="tight")
plt.show()

"""2g. Feature importance and plain-text rules."""

importance = pd.Series(tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature importance:\n", importance.round(4))
print("\nTree rules (first 3 levels):\n", export_text(tree, feature_names=FEATURES, max_depth=3))

"""2h. Decision tree plot, limited to depth 3"""

# Commented out IPython magic to ensure Python compatibility.
# %matplotlib inline
fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(tree, feature_names=FEATURES, class_names=["No repurchase", "Repurchase"],
          filled=True, rounded=True, max_depth=3, fontsize=9, impurity=False, ax=ax)
plt.tight_layout()
plt.savefig(f"{OUT}/A_tree_depth3.png", dpi=150)
plt.show()

"""2i. Support for the plain-English rules"""

def rule_report(mask, name):
    print(f"{name}: {mask.sum()} customers ({100*mask.mean():.1f}% of base), repurchase rate {cust.loc[mask,'label'].mean():.3f}")
rule_report((cust.frequency >= 8) & (cust.recency <= 49), "Rule 1: 8+ orders and last order <=49 days ago")
rule_report((cust.frequency == 1) & (cust.recency > 50), "Rule 2: one order and last order >50 days ago")
rule_report((cust.frequency.between(5, 7)) & (cust.recency <= 14), "Rule 3: 5-7 orders and last order <=14 days ago")

"""2j. Business value: how much future revenue sits with the customers the tree flags?"""

test_view = cust.loc[X_test.index].copy()
test_view["pred"] = pred
flagged = test_view[test_view.pred == 1]
print("\nFlagged as likely repeat buyers: %d of %d (%.1f%%)" % (len(flagged), len(test_view), 100*len(flagged)/len(test_view)))
print("Flagged customers' real repurchase rate: %.3f (base rate %.3f, lift %.2fx)" %
      (flagged.label.mean(), test_view.label.mean(), flagged.label.mean() / test_view.label.mean()))
print("Share of Dec-Feb revenue (test customers) from flagged group: %.3f" %
      (flagged.future_revenue.sum() / test_view.future_revenue.sum()))

"""# 3. PART B - ARMA / ARIMA ON WEEKLY REVENUE"""

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

"""3a. Weekly revenue: 7-day bins starting 1 Dec 2009 -> 105 full weeks"""

start = pd.Timestamp("2009-12-01")
week_no = (sales["InvoiceDate"].dt.normalize() - start).dt.days // 7
weekly = sales.groupby(week_no)["Revenue"].sum()
weekly = weekly.reindex(range(105), fill_value=0)
weekly.index = pd.DatetimeIndex([start + pd.Timedelta(days=7 * int(i)) for i in weekly.index], freq="7D")
print("\nWeekly series length:", len(weekly), "| from", weekly.index[0].date(), "to", weekly.index[-1].date())

"""3b. Train / test split: hold out the last 8 weeks."""

H = 8
train, test = weekly.iloc[:-H], weekly.iloc[-H:]
print("Train weeks:", len(train), "| Test weeks:", len(test))

"""3c. Plot the series and describe the trend."""

fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(train.index, train / 1e3, label="Training")
ax.plot(test.index, test / 1e3, color="black", label="Test")
ax.set_ylabel("Weekly revenue (£000)"); ax.legend(frameon=False)
plt.tight_layout();
plt.savefig(f"{OUT}/B_series.png", dpi=150);
plt.show()

yr1, yr2 = weekly.iloc[:52].mean(), weekly.iloc[52:104].mean()
print("Average weekly revenue year 1: %.0f | year 2: %.0f | change %.1f%%" % (yr1, yr2, 100 * (yr2 / yr1 - 1)))

"""3d. Stationarity: Augmented Dickey-Fuller test (H0: unit root / non-stationary)."""

def run_adf(series, label):
    stat, p, lag, nobs, crit, _ = adfuller(series, regression="c", autolag="AIC")
    print(f"ADF {label}: statistic {stat:.3f}, p-value {p:.5f}, lags used {lag}, nobs {nobs}")
run_adf(train, "level")     # small p = stationary = no differencing needed
run_adf(train.diff().dropna(), "first difference")
run_adf(train.drop(pd.Timestamp("2010-12-28")), "level without the zero Christmas week (sensitivity)")

"""3e. ACF and PACF to suggest model orders."""

fig, ax = plt.subplots(2, 2, figsize=(10, 5))
plot_acf(train, lags=16, ax=ax[0, 0], title="ACF, level")
plot_pacf(train, lags=16, ax=ax[1, 0], method="ywm", title="PACF, level")
plot_acf(train.diff().dropna(), lags=16, ax=ax[0, 1], title="ACF, 1st difference")
plot_pacf(train.diff().dropna(), lags=16, ax=ax[1, 1], method="ywm", title="PACF, 1st difference")
plt.tight_layout()
plt.savefig(f"{OUT}/B_acf_pacf.png", dpi=150)
plt.show()

"""3f. Fit several models and compare AIC.

ARMA(p,q) is ARIMA(p,0,q). AIC is only strictly comparable between models with the same d.
"""

candidates = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
rows, fitted = [], {}
for order in candidates:
    res = ARIMA(train, order=order).fit()     # d=0 includes a constant (mean) by default
    lb_p = acorr_ljungbox(res.resid, lags=[10], model_df=order[0] + order[2], return_df=True)["lb_pvalue"].iloc[0]
    rows.append({"order": order, "d": order[1], "aic": res.aic, "bic": res.bic, "ljung_box_p": lb_p})
    fitted[order] = res
table = pd.DataFrame(rows)
print("\nModel comparison:\n", table.round(3).to_string(index=False))

"""3g. Choosing the best model by AIC among the d=0 (stationary) candidates."""

best_order = table[table.d == 0].sort_values("aic").iloc[0]["order"]
best = fitted[best_order]
print("\nChosen model:", best_order)
print(best.summary())

"""3h. Residual check: residual plot and residual ACF"""

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(best.resid); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("Residuals")
plot_acf(best.resid, lags=16, ax=ax[1], title="Residual ACF")
plt.tight_layout()
plt.savefig(f"{OUT}/B_residuals.png", dpi=150)
plt.show()

"""3i. Forecast the 8 test weeks with a 95% prediction interval."""

fc = best.get_forecast(steps=H)
forecast = fc.predicted_mean
interval = fc.conf_int(alpha=0.05)
lower, upper = interval.iloc[:, 0], interval.iloc[:, 1]

"""3j. Naive baseline: repeaing the last observed training value."""

naive = pd.Series(train.iloc[-1], index=test.index)

"""3k. Accuracy: MAE and RMSE for the model and the baseline."""

def scores(actual, predicted):
    return mean_absolute_error(actual, predicted), np.sqrt(mean_squared_error(actual, predicted))
mae_m, rmse_m = scores(test, forecast)
mae_n, rmse_n = scores(test, naive)
print("\n%-22s MAE %10.0f  RMSE %10.0f" % (f"ARIMA{best_order}", mae_m, rmse_m))
print("%-22s MAE %10.0f  RMSE %10.0f" % ("Naive (last value)", mae_n, rmse_n))
print("Share of test weeks inside the 95%% interval: %.2f" % ((test >= lower) & (test <= upper)).mean())
print("Average forecast %.0f vs average actual %.0f" % (forecast.mean(), test.mean()))

"""3l. Forecast plot."""

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(weekly.iloc[-30:].index, weekly.iloc[-30:] / 1e3, color="black", label="Actual")
ax.plot(forecast.index, forecast / 1e3, color="tab:orange", marker="o", label=f"ARIMA{best_order} forecast")
ax.fill_between(forecast.index, lower / 1e3, upper / 1e3, color="tab:orange", alpha=.2, label="95% prediction interval")
ax.plot(naive.index, naive / 1e3, "g--", label="Naive")
ax.set_ylabel("Weekly revenue (£000)")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT}/B_forecast.png", dpi=150)
plt.show()

"""# 4. PART C - NUMBERS FOR THE MEMO
Autumn (mid-Oct to end-Nov) weekly average versus the Jan-Sep weekly average, each year.
"""

for yr in (2010, 2011):
    autumn = weekly[f"{yr}-10-11":f"{yr}-11-29"].mean()
    base = weekly[f"{yr}-01-12":f"{yr}-09-27"].mean()
    print(f"{yr}: autumn weekly avg {autumn:,.0f} | Jan-Sep weekly avg {base:,.0f} | ratio {autumn / base:.2f}")
print("Naive RMSE as a share of the average test-week revenue: %.1f%%" % (100 * rmse_n / test.mean()))
print("\nDone. Figures saved in the folder:", OUT)

