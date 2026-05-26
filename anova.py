from scipy.stats import f_oneway
import numpy as np
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import pandas as pd

np.random.seed(5)
fastship=np.random.normal(24,3,40)
expressway=np.random.normal(22,3,40)
weee=np.random.normal(26,3,40)

company=(["fastship"]*40+["expressway"]*40+["weee"]*40)
delivery_time=np.concatenate((fastship,expressway,weee))

df=pd.DataFrame({"company":company,"delivery_time":delivery_time})
f,p=f_oneway(fastship,expressway,weee)

t=pairwise_tukeyhsd(df["delivery_time"], df["company"])
print("F-value:",f)
print("p-value:",p)
print(t)