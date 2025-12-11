import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
data = {
    'Age':[22,25,47,52,46,56,55,60,23,24,48,50,49,57,58,61],
     'Salary': [20000, 25000, 50000, 52000, 49000, 60000, 58000, 65000,
               22000, 24000, 51000, 53000, 50000, 62000, 60000, 70000],
    'Purchased': [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]  # 0 = No, 1 = Yes
}

df=pd.DataFrame(data)
X  = df[['Age','Salary']]
y=df['Purchased']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators = 100,random_state=42)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)
print(f'accuracy:{accuracy:2f}')

print('\nconfusion matrix:')
print(confusion_matrix(y_test,y_pred))

print('\nclassification report:')
print(classification_report(y_test,y_pred))
new_person=scaler.transform([[30,40000]])
prediction = model.predict(new_person)
print(f'\nnow person prediction (age=30,salary=40000):{'purchased' if prediction[0]==1 else 'not purchased'}')