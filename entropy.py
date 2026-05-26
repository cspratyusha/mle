import pandas as pd
import math

df=pd.DataFrame({
    "weather":["sunny","rainy","sunny","sunny","rainy"],
    "temperature":[30,20,25,28,22],
    "play":[1,0,1,1,0]
})

target=df["play"]
total=len(target)
y=(df["play"]==1).sum()
n=(target==0).sum()
py=y/total
pn=n/total
entropy=-(py*math.log2(py)+pn*math.log2(pn))

sunny=df[df["weather"]=="sunny"]
y_s=(sunny["play"]==1).sum()
n_s=(sunny["play"]==0).sum()
ts=len(sunny)
if y_s == 0 or n_s == 0:
    entropy_sunny = 0
else:
    p1 = y_s / ts
    p2 = n_s / ts

    entropy_sunny = -(p1 * math.log2(p1) +
                       p2 * math.log2(p2))

rainy=df[df["weather"]=="rainy"]
y_r=(rainy["play"]==1).sum()    
n_r=(rainy["play"]==0).sum()
tr=len(rainy)   
if y_r == 0 or n_r == 0:
    entropy_rainy = 0
else:
    p1 = y_r / tr
    p2 = n_r / tr

    entropy_rainy = -(p1 * math.log2(p1) +
                       p2 * math.log2(p2))

weighted_entropy=(ts/total)*entropy_sunny+(tr/total)*entropy_rainy
information_gain=entropy-weighted_entropy
print("information gain for weather:",information_gain)