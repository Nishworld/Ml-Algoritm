import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# load dataset 
df = pd.read_csv(r"C:\Users\Nishant\Downloads\weather.csv")
# basic info 
print('first 5 rows: \n',df.head())
print('\n shape of dataset:',df.shape)
print('\n summary statistic:',df.describe())
print('\n missing values:\n',df.isnull().sum())

# convert 'Formatted Date to dateetime
df['Formatted Date'] = pd.to_datetime(df['Formatted Date'],errors='coerce')

# temperature trend 
plt.figure(figsize=(10,5))
plt.plot(df['Formatted Date'], df['Temperature (C)'], label='Temperature (C)')
plt.plot(df['Formatted Date'], df['Apparent Temperature (C)'], label='Feels Like (C)')
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.title("Temperature Trends Over Time")
plt.legend()
plt.show()

# humidity distribution 
sns.histplot(df['Humidity'],bins=30,kde=True)
plt.title('humidity distribution ')
plt.show()

# corelation heatmap 
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap='coolwarm')
plt.title('corelation heatmap ')
plt.show()

# example analysis 
print('\nhottest temp recorded:\n',df[df['Temperature (C)']==df['Temperature(C)'].max()])
print('\nhottest humidity recorded:\n',df[df['humidity (C)']==df['humidity(C)'].max()])

# monthly average temperature 
df['month'] = df['Formatted Date'].dt.month
monthly_avg = df.groupby('month')['Temperature (C)'].mean()
print("\n monthly average temperature :\n",monthly_avg)

monthly_avg.plot(kind='bar',title='average Temperature per month',figsize=(8,5))
plt.ylabel('Temperature (C)')
plt.show()
# simple prediction : predict temperature using apparent temperature 
X = df[['apparent Temperature (C)']]
y = df['Temperature (C)']
X_train ,X_test ,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(  X_train,y_train)

predicted = model.predict([[20]]) #if feels like 20c
print(f"\n predicted acutal Temperature when apparent temp =20c {predicted[0]:.2f}c")