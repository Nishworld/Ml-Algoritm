import numpy as np 
import  matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
# sample training data(area in square feet vs price in thousands)
area= np.array([[1000],[1500],[2000],[2500],[3000],[3500],[4500],[5000]])
price=np.array([10000,15000,20000,25000,30000,35000,40000,45000])

# create and train the model 
model=LinearRegression()
model.fit(area, price)

# predict the price for a new house of 2100 sq ft 
predicted_price=model.predict([[2100]])
print(f"predicted price  for 2100 sq ft = {predicted_price[0]:.2f}k")

# plotting 
plt.scatter(area,price,color='silver',label='Actual data')
plt.plot(area,model.predict(area),color='red',label='regression line')
plt.xlabel('area(sq ft)')
plt.ylabel('price(in thousand)')
plt.title('linear regression example')
plt.legend()
plt.grid(True)
plt.show()