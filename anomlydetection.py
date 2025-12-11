import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.ensemble import IsolationForest 


# step 1: generate syntheitc 'normal' credit card transactions 
rng=np.random.RandomState(42)
normal_transactions =rng.normal(loc=2000,scale=800,size=(200, 1)) 
# mean $2000 ,sted deviation $800

# step 2: generate 'fraudlent' transcation (anomalies)
fraud_transactions = np.array([[50],[100000],[50000],[2],[80000]])
# combine into one dataset 
X = np.vstack((normal_transactions ,fraud_transactions))

# step 3: train isolation forest 
clf=IsolationForest(contamination=0.02,random_state=42)
clf.fit(normal_transactions)

# step 4 : predict anomalies 
y_pred = clf.predict(X)
# step 5: show results 
for amount,label in zip(X.flatten(),y_pred):
    status = 'Fraudlent' if label == -1 else 'normal'
    print(f'transaction:R{amount :.2f} -->{status}')

    # step 6: plot results 
plt.figure(figsize=(10,5))
colors = np.where (y_pred == -1,'red','blue')
plt.scatter(range(len(X)),X,c=colors,s=60,edgecolor='k')
plt.title('credit card transaction anomaly detection ')
plt.xlabel('trasnsaction index')
plt.ylabel('transaction amount (R)')
plt.show()