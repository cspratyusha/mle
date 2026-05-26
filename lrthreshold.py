from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
data=load_breast_cancer()
X=data.data
y=data.target
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=5000)
model.fit(X_train,y_train)
y_proba=model.predict_proba(X_test)[:,1]

threshold=0.3
y_pred=(y_proba>=threshold).astype(int)
print("Confusion Matrix:",confusion_matrix(y_test,y_pred))
print("Classification Report:",classification_report(y_test,y_pred))

plt.imshow(confusion_matrix(y_test,y_pred), cmap='Blues')
plt.colorbar()
plt.show()