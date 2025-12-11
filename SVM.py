import numpy as np 
import matplotlib.pyplot as plt
from sklearn.svm import SVC
# 1 create simple dataset (two classes  of points)
X = np.array([
    [1,2],[2,3],[3,3],
    [6,5],[7,7],[8,6]
])
y = np.array([0,0,0,1,1,1])

# 2 train a linear SVM 
model = SVC (kernel = 'linear')
model.fit(X,y)

# 3 plot points
plt.scatter(X[:,0],X[:,1],c=y,cmap='bwr',s=80,edgecolors='k')

# 4 plot decision boundary  
w = model.coef_[0]
b = model.intercept_[0]
x_points=np.linspace(0,9,30)
y_points=-(w[0]/w[1])*x_points - b/w[1]
plt.plot(x_points,y_points,'k-')

plt.xlabel('X1')
plt.ylabel('X2')
plt.title('simple SVM example ')
plt.show()

#  5 test prediction 
print('prediction for[4:4]:',model.predict([[4,4]]))