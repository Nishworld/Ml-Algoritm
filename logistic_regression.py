import numpy as np 
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt 
#  study hours
x  = np.array([[1],[2],[3],[4],[5],[6]])
# target (0 =fail,1=pass)
y = np.array([0,0,1,1,1,1])
# create logistic regresion model 
model= LogisticRegression()
model.fit(x,y)
# predict for new value (eg,2 hours of study)
test_values=3.5
prediction = model.predict([[test_values]])
probability=model.predict_proba([[test_values]])
print(f'predicted class (pass=1/fail=0) for {test_values} hrs ={prediction[0]}' )
print(f'probability of passing ={probability[0][1]:.2f}')

# visualization 
x_test = np.linspace(0,7,100).reshape(-1,1)
y_prob = model.predict_proba(x_test)[:,1]

plt.scatter(x,y,color='blue',label='actual data')
plt.plot(x_test,y_prob,color='green',label='logistic curve')
plt.axvline(x=test_values,color='red',linestyle='--',label='test point')
plt.xlabel('study hour')
plt.ylabel('probability of passing ')
plt.title('logistic regression example')
plt.legend()
plt.grid()
plt.show()