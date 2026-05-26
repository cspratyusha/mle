from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
X,y=make_classification(
    n_samples=1000,
    n_features=5,
    n_classes=2,
    weights=[0.9,0.1],
    random_state=42
)

smote=SMOTE(random_state=42)
X_resampled,y_resampled=smote.fit_resample(X,y)
X_train,X_test,y_train,y_test= train_test_split(X_resampled,y_resampled,test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=5000)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

print("Confusion Matrix:",confusion_matrix(y_test,y_pred))
print("Classification Report:",classification_report(y_test,y_pred))
plt.scatter(X_resampled[:,0],X_resampled[:,1],c=y_resampled)
plt.title("SMOTE Balanced Data")
plt.show()