from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd

data=load_diabetes()
df=pd.DataFrame(data.data,columns=data.feature_names)
X=df
y=data.target

X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

for i in range(len(X.columns)):
    print("coefficient",X.columns[i],":",model.coef_[i])

for i in range(X.shape[1]):
    vif = variance_inflation_factor(X.values, i)
    print("VIF for", X.columns[i], ":", vif)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print("Mean Squared Error:", mse)
print("R-squared:", r2)

plt.bar(X.columns,model.coef_)
plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.show()