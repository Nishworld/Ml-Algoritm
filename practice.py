
# quartile 
# import numpy as np 
# values = [12,45,67,33,89,23,11,90]
# X = print(np.quantile(values,[0.25,0.50,0.75,1]))

# percentile 
# import numpy as np 
# values = [12,45,67,33,89,23,11,90]
# X = print(np.percentile(values,100))

# iqr range
# from scipy import stats 
# values = [12,45,67,33,89,23,11,90]
# X =print(stats.iqr(values))

# std 
# import numpy as np 
# values = [12,14,56,77]
# X = print(np.std(values))

# Import necessary libraries
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score
# import matplotlib.pyplot as plt
# from sklearn import tree
#  # Create a dataset
# data = {
# 'Age': [25, 30, 22, 28, 35, 31, 26, 21, 29, 32],
# 'Batting Average': [40, 50, 30, 35, 55, 45, 42, 33, 48, 41],
# 'Wickets Taken': [5, 10, 0, 8, 12, 7, 6, 0, 11, 9],
# 'Strike Rate': [120, 110, 130, 125, 100, 105, 115, 135, 108, 118],
# 'Is Captain': [1, 0, 0, 1, 0, 1, 0, 0, 0, 0],
# 'Selected': [1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
# }
# # Create DataFrame
# df = pd.DataFrame(data)
#  # Features and Target
# X = df[['Age', 'Batting Average', 'Wickets Taken', 'Strike Rate', 'Is Captain']]  # Features
# y = df['Selected']  # Target
#  # Split data into train and test sets
# X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.3, random_state=42)
#  # Create Decision Tree Classifier
# clf = DecisionTreeClassifier()
#  # Train the classifier
# clf.fit(X_train, y_train)
#  # Predict using the test data
# y_pred= clf.predict(X_test)
#  # Calculate accuracy
# accuracy = accuracy_score(y_test, y_pred)
# print(f"Accuracy: {accuracy * 100:.2f}%")
#  # Plot the decision tree
# plt.figure(figsize=(12,8))
# tree.plot_tree(clf, filled=True, feature_names=['Age', 'Batting Average', 'Wickets Taken', 
# 'Strike Rate', 'Is Captain'], class_names=['Not Selected', 'Selected'], rounded=True)
# plt.show()


# import pandas as pd 
# import matplotlib.pyplot as plt 
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrices import accuracy_score
# from sklearn.model_selection import train_test_split
# from sklearn import tree 

# data = {
# 'Age': [25, 30, 22, 28, 35, 31, 26, 21, 29, 32],
# 'Batting Average': [40, 50, 30, 35, 55, 45, 42, 33, 48, 41],
# 'Wickets Taken': [5, 10, 0, 8, 12, 7, 6, 0, 11, 9],
# 'Strike Rate': [120, 110, 130, 125, 100, 105, 115, 135, 108, 118],
# 'Is Captain': [1, 0, 0, 1, 0, 1, 0, 0, 0, 0],
# 'Selected': [1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
# }

# df = 

# from sklearn.datasets import load_iris
# iris = load_iris()

# X=iris.data
# Y=iris.target
# from sklearn.model_selection import train_test_split
# X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.4,random_state=1)
# from sklearn.naive_bayes import GaussianNB
# gnb=GaussianNB()
# gnb.fit(X_train,Y_train)
# Y_pred=gnb.predict(X_test)
# from sklearn import metrics
# print("Gaussian Naive Bayes model accuracy(in %):", metrics.accuracy_score(Y_test, Y_pred)*100)
# rows = int(input('enter the number'))
# for i in range(1,rows+1):
#     for j in range(0,i):
#         print('*',end="")
#     print('')
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Create a Neural Network with Keras
model = Sequential([
    Dense(32, activation='relu', input_shape=(10,)),  # input layer
    Dense(16, activation='relu'),                     # hidden layer
    Dense(1, activation='sigmoid')                    # output layer
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train model (X_train, y_train are training data)
model.fit(X_train, y_train, epochs=10, batch_size=32)
