import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
df = pd.read_csv("uber_data.csv")
print("Dataset Shape:", df.shape)
print(df.head())
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
df['hour'] = df['pickup_datetime'].dt.hour
df['day'] = df['pickup_datetime'].dt.day
df['month'] = df['pickup_datetime'].dt.month
df['weekday'] = df['pickup_datetime'].dt.day_name()
df = df[df['fare_amount'] > 0]
plt.figure(figsize=(10,5))
sns.countplot(x='hour', data=df)
plt.title("Ride Distribution by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Rides")
plt.show()
plt.figure(figsize=(10,5))
sns.countplot(x='weekday', data=df,order=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
plt.title("Ride Distribution by Day")
plt.xticks(rotation=45)
plt.show()
plt.figure(figsize=(8,5))
sns.histplot(df['fare_amount'], bins=50, kde=True)
plt.title("Fare Amount Distribution")
plt.xlabel("Fare Amount")
plt.show()
heatmap_data = df.groupby(['weekday','hour']).size().unstack()
plt.figure(figsize=(12,6))
sns.heatmap(heatmap_data, cmap="YlOrRd")
plt.title("Ride Density Heatmap (Day vs Hour)")
plt.show()
rides_per_hour = df.groupby(['day','hour']).size().reset_index(name='rides')
X = rides_per_hour[['hour']]
y = rides_per_hour['rides']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)
plt.figure(figsize=(8,5))
plt.scatter(X_test, y_test, label="Actual")
plt.scatter(X_test, y_pred, label="Predicted", color='red')
plt.title("Ride Demand Prediction")
plt.xlabel("Hour")
plt.ylabel("Number of Rides")
plt.legend()
plt.show()
print("Analysis Complete!")
