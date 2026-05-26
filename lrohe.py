from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd

df=pd.DataFrame({
    "gender":["male","female","male",'male',"female","female"],
    "city":["blr","mumbai","delhi","blr","mumbai","delhi"],
    "age":[25,30,22,28,35,32],
    "purchased":[0,1,0,1,0,1]
})
X=df.drop("purchased",axis=1)
y=df["purchased"]
cat_cols=["gender","city"]

preprocessor=ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), cat_cols)], remainder='passthrough'
)

model=Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("Predictions:",y_pred)
