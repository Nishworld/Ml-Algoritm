# # from sklearn.preprocessing import OneHotEncoder
# # import numpy as np

# # categorical_feature = ['cat', 'dog', 'dog', 'cat', 'bird']

# # categorical_feature = np.array(categorical_feature).reshape(-1,1)

# # encoder = OneHotEncoder(sparse_output=False)

# # encoded_feature = encoder.fit_transform(categorical_feature)

# # print("OneHotEncoded feature:\n", encoded_feature)


# # Distribution-Based Clustering with Gaussian Mixture Model (GMM)


import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.cluster import KMeans 
data = {

    'customers':['C'+str(i) for i in range (1,21)],
    'age':[25,34,45,23,41,36,48,39,27,29,50,33,40,31,26,38,47,30,42,44],
    'salary':[25000,40000,60000,22000,55000,45000,75000,50000,27000,32000,80000,41000,52000,37000,28000,48000,77000,34000,62000,65000]
}

df=pd.DataFrame(data)

# extract features like age and  saalary for clustering
x=df[['age','salary']].values 

# apply k-means clustering with 3 clusters
kmeans=KMeans(n_clusters=3,random_state=42)
df['cluster']=kmeans.fit_predict(x)

# plot the cluster 
plt.figure(figsize=(8,6)) # define width and height 
plt.scatter(df['age'],df['salary'],c=df['cluster'],cmap='viridis',s=100,alpha=0.7,label='cluster')
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],
c='red',marker='X',s=200,label='centroids')
plt.xlabel('age')
plt.ylabel('salary')
plt.title('customers segmentation using k-means')
plt.legend()

plt.show()
print(df[['customer','age','salary','cluster']])
