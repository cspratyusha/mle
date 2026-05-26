import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
data = load_diabetes()

# Single feature
X = data.data[:, [2]]

# Target
y = data.target

# Split dataset
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

# Model
model = LinearRegression()

# Train
model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)

# Residuals
residuals = y_test - y_pred

# Regression graph
plt.scatter(X_test,y_test)

plt.plot(X_test,y_pred,color='red')

plt.show()

# Residual graph
plt.scatter(y_pred,residuals)

plt.axhline(y=0,color='red')

plt.show()