from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
X,y=load_iris(return_X_y=True)
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)
accuracylist=[]
for depth in range(1,6):
    model=DecisionTreeClassifier(max_depth=depth,random_state=42)
    model.fit(X_train,y_train)
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    accuracylist.append(accuracy)
    print("Depth:",depth,"Accuracy:",accuracy)

plt.plot(range(1,6),accuracylist,marker='o')
plt.xlabel("Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Performance")
plt.show()
