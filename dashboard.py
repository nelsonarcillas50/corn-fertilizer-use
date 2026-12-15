import streamlit as st

st.set_page_config(page_title="Corn Fertilizer Use", layout="wide")
st.title("Corn Fertilizer Use in the Philippines")
st.caption("Historical estimates for 2003-2025 and projections through 2030")

# Core libraries
import numpy as np
import pandas as pd

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd

def render_chart(container):
    figure = plt.gcf()
    container.pyplot(figure)
    plt.close(figure)


# Raw URL of the CSV dataset on GitHub
url = "https://raw.githubusercontent.com/andreanidar02-netizen/CORN_2003-2025/main/Corn_Fertilizer_Fully_Numerical_1_to_17%20-%20Corn-%20%20Estimated%20Inorganic%20Fert.csv"

# Load the CSV file directly into a pandas DataFrame
try:
    df = pd.read_csv(url)
except Exception as e:
    st.error(f"Could not load the fertilizer CSV: {e}")
    st.stop()

# Clean the data columns
cleaned_df = df.copy()
# Set the first row (index 0) as the column names
new_header = cleaned_df.iloc[0].copy()
new_header.iloc[0] = 'Region' # Rename first column to Region
cleaned_df.columns = new_header
cleaned_df = cleaned_df[1:].reset_index(drop=True)

# Filter numeric year columns (2003 to 2025)
year_cols = [col for col in cleaned_df.columns if str(col).strip().isdigit()]

# Convert values to numeric, forcing errors to NaN and filling them with 0
for col in year_cols:
    cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce').fillna(0)

# Calculate the sum of fertilizer use for each year
yearly_totals = cleaned_df[year_cols].sum()
years = [int(year) for year in yearly_totals.index]
values = yearly_totals.values

history_tab, classification_tab, forecasts_tab = st.tabs(
    ["Historical fertilizer use", "Classification models", "Forecasts for 2026-2030"]
)
annual_chart, trend_chart = history_tab.columns(2)
grade_charts = history_tab.container()

# Plot a bar chart showing descriptive analytics over the years
plt.figure(figsize=(12, 6))
sns.barplot(x=yearly_totals.index, y=yearly_totals.values, palette="viridis")
plt.title("Total Estimated Inorganic Fertilizer Use on Corn (2003-2025)", fontsize=14, fontweight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Total Fertilizer Amount", fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
render_chart(annual_chart)

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Prepare fertilizer_shares by grouping by fertilizer grade
temp_df = df.copy()

# Use .iloc to set column headers safely and avoid deprecated warnings
new_headers = temp_df.iloc[0].values.copy()
new_headers[0] = 'Region'
new_headers[1] = 'Grade'
temp_df.columns = new_headers
temp_df = temp_df[1:].reset_index(drop=True)

# Numeric year columns (2003 to 2025)
year_cols = [col for col in temp_df.columns if str(col).strip().isdigit()]

# Ensure clean numeric formats
for col in year_cols:
    temp_df[col] = pd.to_numeric(temp_df[col], errors='coerce').fillna(0)

# Clean Grade identifiers and map them as strings
temp_df['Grade'] = temp_df['Grade'].astype(str).str.strip()

# Group by Grade and sum up total fertilizer usage over all years
fertilizer_shares = temp_df.groupby('Grade')[year_cols].sum().sum(axis=1)

# Filter out entries that aren't numeric grades (like Region labels or headers)
valid_grades = [str(i) for i in range(1, 18)] # Grades 1 to 17
fertilizer_shares = fertilizer_shares[fertilizer_shares.index.isin(valid_grades)]

# Clip negative values (placeholder codes for missing values) to 0
fertilizer_shares = fertilizer_shares.clip(lower=0)

# Prepare data for minor grades
minor_grades = fertilizer_shares.drop('1', errors='ignore')

# Create a figure with two subplots side-by-side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Colors
colors_main = ['#6baed6', '#fc9272']
colors_minor = sns.color_palette("pastel", len(minor_grades))

# Plot 1: Main Share (Grade 1 vs. All Others Combined)
grade_1_val = fertilizer_shares.get('1', 0)
others_val = minor_grades.sum()

ax1.pie(
    [grade_1_val, others_val],
    labels=['Grade 1', 'All Other Grades Combined'],
    autopct='%1.3f%%',
    startangle=140,
    colors=colors_main,
    explode=(0, 0.2),
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)
ax1.set_title("Dominance of Grade 1 Fertilizer", fontsize=14, fontweight='bold')

# Plot 2: Detailed Breakdown of the Other Grades
ax2.pie(
    minor_grades.values,
    labels=[f"Grade {label}" for label in minor_grades.index],
    autopct='%1.1f%%',
    startangle=140,
    colors=colors_minor,
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)
ax2.set_title("Distribution Within Minor Grades (Excluding Grade 1)", fontsize=14, fontweight='bold')

plt.suptitle("Comprehensive Fertilizer Distribution Analysis (2003-2025)", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
render_chart(grade_charts)

# Create the scatterplot
plt.figure(figsize=(12, 6))
sns.scatterplot(x=years, y=values, s=100, color='darkblue', edgecolor='black', alpha=0.8)
# Add a trendline to help visualize the scatter pattern (fixed: changed 'width' to 'linewidth')
sns.regplot(x=years, y=values, scatter=False, color='red', line_kws={'linestyle': '--', 'linewidth': 1.5})

plt.title("Scatterplot of Annual Inorganic Fertilizer Use on Corn (2003-2025)", fontsize=14, fontweight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Total Fertilizer Amount", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.xticks(years, rotation=45)
plt.tight_layout()
render_chart(trend_chart)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

# Prepare features (X = Years) and binary target (y = 1 if above median, 0 otherwise)
X_cls = np.array(years).reshape(-1, 1)
median_value = np.median(values)
y_cls = np.array([1 if val > median_value else 0 for val in values])

# Standardize features for stable training
scaler = StandardScaler()
X_cls_scaled = scaler.fit_transform(X_cls)

classification_tab.caption(f"Historical median: {median_value:,.2f} | Low: {sum(y_cls == 0)} years | High: {sum(y_cls == 1)} years")

classifier_comparison = classification_tab.container()
logistic_tab, forest_tab, svm_tab, boosting_tab = classification_tab.tabs(
    ["Logistic Regression", "Random Forest", "Support Vector Machine", "Gradient Boosting"]
)

from sklearn.linear_model import LogisticRegression

# Initialize and train
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_cls_scaled, y_cls)

# Predictions & probabilities
y_pred_lr = lr_model.predict(X_cls_scaled)
y_prob_lr = lr_model.predict_proba(X_cls_scaled)[:, 1]

# Metrics
cm_lr = confusion_matrix(y_cls, y_pred_lr)
fpr_lr, tpr_lr, _ = roc_curve(y_cls, y_prob_lr)
roc_auc_lr = auc(fpr_lr, tpr_lr)

# Plotting
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Plot
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=ax[0], cbar=False,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax[0].set_title('Logistic Regression Confusion Matrix', fontsize=12, fontweight='bold')
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')

# ROC Curve Plot
ax[1].plot(fpr_lr, tpr_lr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc_lr:.2f})')
ax[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('Logistic Regression ROC Curve', fontsize=12, fontweight='bold')
ax[1].legend(loc="lower right")

plt.tight_layout()
render_chart(logistic_tab)

from sklearn.ensemble import RandomForestClassifier

# Initialize and train
rf_model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
rf_model.fit(X_cls_scaled, y_cls)

# Predictions & probabilities
y_pred_rf = rf_model.predict(X_cls_scaled)
y_prob_rf = rf_model.predict_proba(X_cls_scaled)[:, 1]

# Metrics
cm_rf = confusion_matrix(y_cls, y_pred_rf)
fpr_rf, tpr_rf, _ = roc_curve(y_cls, y_prob_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)

# Plotting
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Plot
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Oranges', ax=ax[0], cbar=False,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax[0].set_title('Random Forest Confusion Matrix', fontsize=12, fontweight='bold')
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')

# ROC Curve Plot
ax[1].plot(fpr_rf, tpr_rf, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_rf:.2f})')
ax[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('Random Forest ROC Curve', fontsize=12, fontweight='bold')
ax[1].legend(loc="lower right")

plt.tight_layout()
render_chart(forest_tab)

from sklearn.svm import SVC

# Initialize and train (enable probability estimation for ROC curve)
svm_model = SVC(kernel='rbf', probability=True, random_state=42)
svm_model.fit(X_cls_scaled, y_cls)

# Predictions & probabilities
y_pred_svm = svm_model.predict(X_cls_scaled)
y_prob_svm = svm_model.predict_proba(X_cls_scaled)[:, 1]

# Metrics
cm_svm = confusion_matrix(y_cls, y_pred_svm)
fpr_svm, tpr_svm, _ = roc_curve(y_cls, y_prob_svm)
roc_auc_svm = auc(fpr_svm, tpr_svm)

# Plotting
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Plot
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', ax=ax[0], cbar=False,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax[0].set_title('Support Vector Machine Confusion Matrix', fontsize=12, fontweight='bold')
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')

# ROC Curve Plot
ax[1].plot(fpr_svm, tpr_svm, color='green', lw=2, label=f'ROC curve (AUC = {roc_auc_svm:.2f})')
ax[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('SVM ROC Curve', fontsize=12, fontweight='bold')
ax[1].legend(loc="lower right")

plt.tight_layout()
render_chart(svm_tab)

from sklearn.ensemble import GradientBoostingClassifier

# Initialize and train
gb_model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
gb_model.fit(X_cls_scaled, y_cls)

# Predictions & probabilities
y_pred_gb = gb_model.predict(X_cls_scaled)
y_prob_gb = gb_model.predict_proba(X_cls_scaled)[:, 1]

# Metrics
cm_gb = confusion_matrix(y_cls, y_pred_gb)
fpr_gb, tpr_gb, _ = roc_curve(y_cls, y_prob_gb)
roc_auc_gb = auc(fpr_gb, tpr_gb)

# Plotting
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Plot
sns.heatmap(cm_gb, annot=True, fmt='d', cmap='Purples', ax=ax[0], cbar=False,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax[0].set_title('Gradient Boosting Confusion Matrix', fontsize=12, fontweight='bold')
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')

# ROC Curve Plot
ax[1].plot(fpr_gb, tpr_gb, color='purple', lw=2, label=f'ROC curve (AUC = {roc_auc_gb:.2f})')
ax[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
ax[1].set_xlim([0.0, 1.0])
ax[1].set_ylim([0.0, 1.05])
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('Gradient Boosting ROC Curve', fontsize=12, fontweight='bold')
ax[1].legend(loc="lower right")

plt.tight_layout()
render_chart(boosting_tab)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd

# Define a list of models and their corresponding predictions and probabilities
model_evals = []

models_data = [
    ("Logistic Regression", y_pred_lr, y_prob_lr),
    ("Random Forest", y_pred_rf, y_prob_rf),
    ("Support Vector Machine", y_pred_svm, y_prob_svm),
    ("Gradient Boosting", y_pred_gb, y_prob_gb)
]

for name, pred, prob in models_data:
    acc = accuracy_score(y_cls, pred)
    prec = precision_score(y_cls, pred, zero_division=0)
    rec = recall_score(y_cls, pred, zero_division=0)
    f1 = f1_score(y_cls, pred, zero_division=0)
    auc_val = roc_auc_score(y_cls, prob)

    model_evals.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc_val
    })

# Create and display comparison DataFrame
comparison_df = pd.DataFrame(model_evals)
classifier_comparison.subheader("Classifier comparison")
classifier_comparison.caption("Scores measure fit on the historical years used for training.")
classifier_comparison.dataframe(comparison_df, hide_index=True)

import matplotlib.pyplot as plt
import seaborn as sns



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

forecast_chart, regression_fit = forecasts_tab.columns([3, 2])

# 1. Prepare data (X = Year, y = Total Fertilizer Amount)
X = np.array(years).reshape(-1, 1)
y = np.array(values)

# Years to forecast into the future
future_years = np.array(range(2026, 2031)).reshape(-1, 1)
X_all = np.vstack((X, future_years))

# 2. Scale features (essential for SVR)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
X_all_scaled = scaler_X.transform(X_all)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# 3. Initialize the 4 models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Support Vector Regression (SVR)": SVR(kernel='rbf', C=1.0, epsilon=0.1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

# Store predictions and evaluation metrics
predictions = {}
evaluation_results = []

# 4. Train models and generate predictions
for name, model in models.items():
    if name == "Support Vector Regression (SVR)":
        # Train on scaled target
        model.fit(X_scaled, y_scaled)
        pred_all_scaled = model.predict(X_all_scaled)
        pred_all = scaler_y.inverse_transform(pred_all_scaled.reshape(-1, 1)).ravel()
        pred_train = scaler_y.inverse_transform(model.predict(X_scaled).reshape(-1, 1)).ravel()
    else:
        # Train on raw target
        model.fit(X, y)
        pred_all = model.predict(X_all)
        pred_train = model.predict(X)

    predictions[name] = pred_all

    # Calculate metrics on historical training data
    mae = mean_absolute_error(y, pred_train)
    rmse = np.sqrt(mean_squared_error(y, pred_train))
    r2 = r2_score(y, pred_train)

    evaluation_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R² Score": r2
    })

# Display model performance comparison table
metrics_df = pd.DataFrame(evaluation_results)
regression_fit.subheader("Regression fit on historical data")
regression_fit.caption("Forecast accuracy was not evaluated.")
regression_fit.dataframe(metrics_df, hide_index=True)

# 5. Visualize the predictions and future forecasts from all 4 models
plt.figure(figsize=(15, 8))

# Plot actual historical data
plt.scatter(years, values, color='black', s=120, zorder=5, label='Actual Historical Data')

# Plot predicted/forecast lines for each model
line_styles = ['-', '--', '-.', ':']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, (name, preds) in enumerate(predictions.items()):
    plt.plot(X_all.flatten(), preds, label=name, linestyle=line_styles[i], color=colors[i], linewidth=2.5)

plt.axvline(x=2025.5, color='gray', linestyle='--', alpha=0.7)
plt.text(2025.7, min(values), 'Forecast Period →', fontsize=12, color='gray', fontweight='bold')

plt.title("Comparison of 4 Prediction/Forecasting Models (2003-2030)", fontsize=16, fontweight='bold')
plt.xlabel("Year", fontsize=13)
plt.ylabel("Total Fertilizer Amount", fontsize=13)
plt.xticks(list(years) + list(range(2026, 2031)), rotation=45)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(fontsize=12, loc='upper left')
plt.tight_layout()
render_chart(forecast_chart)
