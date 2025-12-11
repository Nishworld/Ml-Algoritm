from sklearn.neighbors import KNeighborsClassifier
X = [[10],[12],[2],[3]]
y =  ['sports','sports','music','music']

# create the KNN model 
knn = KNeighborsClassifier(n_neighbors = 3)
# train the model  
knn.fit(X,y)
# new student practice 6 hours 
new_student = [[16]]

# predict category
result = knn.predict (new_student)
print('predicted category :',result[0])