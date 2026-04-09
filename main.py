import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("/kaggle/input/air-quality-2024/Air_Quality.csv")
df.head()

df.drop('Date', axis=1, inplace=True)
df.info()
df.isnull().sum()

per_null_value = (df['CO2'].isnull().sum()) / len(df) * 100
print(f"Percentage of null values in CO2: {per_null_value:.2f}%")

df.drop('CO2', axis=1, inplace=True)
df.columns
df['City'].value_counts()

sns.countplot(data=df, x='City')

cols = ['CO', 'NO2', 'SO2', 'O3', 'PM2.5', 'PM10', 'AQI']
corr = df[cols].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap: Pollutants & AQI')
plt.show()

df_encoded = pd.get_dummies(df, columns=['City'], drop_first=True)

X = df_encoded.drop('AQI', axis=1)
y = df_encoded['AQI']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=43, test_size=0.2)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=43
)

model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print(f"Train R² Score: {r2_score(y_train, y_train_pred):.2f}")
print(f"Test R² Score: {r2_score(y_test, y_test_pred):.2f}")
print(f"Train RMSE: {mean_squared_error(y_train, y_train_pred, squared=False):.2f}")
print(f"Test RMSE: {mean_squared_error(y_test, y_test_pred, squared=False):.2f}")
