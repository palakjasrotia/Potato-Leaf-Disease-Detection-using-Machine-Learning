from ncafs import NCAFSR
import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


data1 = pd.read_csv(r"C:\Users\DELL\Desktop\Dataset\Early1.csv") 
data2 = pd.read_csv(r"C:\Users\DELL\Desktop\Dataset\Late1.csv")
data3 = pd.read_csv(r"C:\Users\DELL\Desktop\Dataset\Healthy1.csv")


for i in data3.columns[data3.isnull().any(axis=0)]:     
    data3[i].fillna(data3[i].mean(),inplace=True)
        

from sklearn import preprocessing
min_max_scaler = preprocessing.MinMaxScaler()

data1a=np.array(data1)
data1a= min_max_scaler.fit_transform(data1a)
for i in (0,30): 
    data1a[i] = (data1a[i] - data1a[i].min()) / (data1a[i].max() - data1a[i].min())  


data2a=np.array(data2)
data2a= min_max_scaler.fit_transform(data2a)
for i in (0,30): 
    data2a[i] = (data2a[i] - data2a[i].min()) / (data2a[i].max() - data2a[i].min())      


data3a=np.array(data3)
data3a= min_max_scaler.fit_transform(data3a)
for i in (0,30): 
    data3a[i] = (data3a[i] - data3a[i].min()) / (data3a[i].max() - data3a[i].min())  


data2a[:,29] = 1
data3a[:,29] = 2

data=np.concatenate((data1, data2, data3), axis=0)
np.random.shuffle(data)

X = data[:,0:29]
Y = data[:,29]
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)


fs_reg = NCAFSR()
fs_reg.fit(X, Y)
w = fs_reg.weights_


clf = RandomForestClassifier(n_estimators=100, max_leaf_nodes=20, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)


conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("Number of features:", X.shape[1])

