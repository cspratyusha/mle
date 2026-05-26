import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report,accuracy_score

X,y = load_iris(return_X_y=True)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

model = GaussianNB()

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

acc=accuracy_score(y_test,y_pred)
cr=classification_report(y_test,y_pred)
print("Accuracy:",acc)
print("Classification Report:",cr)
cm = confusion_matrix(y_test,y_pred)
print(cm)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()