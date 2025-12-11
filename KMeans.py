import numpy as np 
import  pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.cluster import KMeans
data = {
    'Customer': ['C' + str(i) for i in range(1, 21)],
    'Age': [25, 34, 45, 23, 41, 36, 48, 39, 27, 29, 50, 33, 40, 31, 26, 38, 47, 30, 42, 44],
    'Salary': [25000, 40000, 60000, 22000, 55000, 45000, 75000, 50000, 27000, 32000,
               80000, 41000, 52000, 37000, 28000, 48000, 77000, 34000, 62000, 65000]
}

df = pd.DataFrame(data)

# extract features like age and salary for clustering 
X = df[['Age','Salary']].values

# apply K-Means clustering with 3 clusters 
kmeans =KMeans(n_clusters = 3,random_state=42)
df['cluster'] = kmeans.fit_predict(X)

# plot the cluster 
plt.figure(figsize=(8,6)) #define width and height 
plt.scatter(df['Age'],df['Salary'],c=df['cluster'],cmap='viridis',s=100,alpha =0.7,label='customers')
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],c='red',marker='X',s=200,label='centroids')

plt.xlabel('Age')
plt.ylabel('salary')
plt.title('customer segmentation using k-means')
plt.legend()
plt.show()
print(df[['Cutomers','Age','Salary','Clusters']])