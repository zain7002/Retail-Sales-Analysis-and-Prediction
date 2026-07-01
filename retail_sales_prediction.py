import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# Load Dataset
# ==========================================
df = pd.read_csv(
    "retail_sales.csv",
    sep=';',
    encoding='latin1'
)

print("Dataset Shape:", df.shape)
print(df.head())

# ==========================================
# Check Missing Values
# ==========================================
print("\nMissing Values")
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# ==========================================
# Convert Date Column
# ==========================================
df["Date"] = pd.to_datetime(df["Date"])

# Create additional date features
df["Year"] = df["Date"].dt.year
df["Month_Number"] = df["Date"].dt.month
df["Day_Number"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek

# ==========================================
# Exploratory Data Analysis
# ==========================================

# Sales by Product Category
plt.figure(figsize=(8,5))
sns.barplot(
    x="Product Category",
    y="Total Amount",
    data=df,
    estimator=sum
)
plt.title("Total Sales by Product Category")
plt.xticks(rotation=45)
plt.show()

# Monthly Sales Trend
monthly_sales = df.groupby("Month_sort")["Total Amount"].sum()

plt.figure(figsize=(10,5))
monthly_sales.plot(marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.show()

# Gender Distribution
plt.figure(figsize=(6,6))
df["Gender"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)
plt.title("Customer Gender Distribution")
plt.ylabel("")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.show()

# ==========================================
# Encode Categorical Columns
# ==========================================
categorical_columns = [
    "Gender",
    "Product Category",
    "Day",
    "Month",
    "Age_Group",
    "Quantity_Category",
    "Weekday_flag"
]

encoder = LabelEncoder()

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

# ==========================================
# Features and Target
# ==========================================
X = df.drop(
    columns=[
        "Transaction ID",
        "Customer ID",
        "Date",
        "Total Amount"
    ]
)

y = df["Total Amount"]

# ==========================================
# Train Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Model Training
# ==========================================
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================
y_pred = model.predict(X_test)

# ==========================================
# Evaluation
# ==========================================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("------------------------")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# ==========================================
# Feature Importance
# ==========================================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(10,6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)
plt.title("Feature Importance")
plt.show()