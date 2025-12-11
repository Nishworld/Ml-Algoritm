import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# input (experiece)
X = np.array([[1],[2],[3],[4],[5],[6]])

# output (salary )
y=np.array([45,50,65,80,110,150])
# transfrom input features into polynomial features (degree =2)
poly = PolynomialFeatures(degree=2)
x_poly=poly.fit_transform(X)
# fit the polynomial regreession model 
model = LinearRegression()
model.fit(x_poly, y)
# /predict for 3.5 years experience 
test_value = 3.5
test_poly=poly.transform ([[test_value]])
prediction=model.predict(test_poly)

print(f'predicted salary for {test_value} years of experince = RS{prediction[0]:2f}k')

plt.scatter(X,y,color='blue',label='actual data')

# plot  polynomial regression curve 
X_curve =np.linspace (1,6,100).reshape(-1,1)
X_curve_poly = poly.transform(X_curve)
y_curve=model.predict(X_curve_poly)

plt.plot(X_curve,y_curve,color='red',label='polynomial regression curve')
plt.xlabel('experince (years)')
plt.ylabel('salary($000)')
plt.title('polynomial regression example')
plt.legend()
plt.grid(True)
plt.show()