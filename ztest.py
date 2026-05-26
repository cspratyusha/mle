from statsmodels.stats.weightstats import ztest
import scipy.stats as stats
import numpy as np

data=[10,20,15,17,34,59,45,67,89,90]
mu=50
z,p=ztest(data, value=mu)
mean=np.mean(data)
std=np.std(data,ddof=1)
n=len(data)
confidence_level=0.95
z_critical=stats.norm.ppf((1+confidence_level)/2)
margin=z_critical*(std/np.sqrt(n))
print("interval",mean-margin,mean+margin)
print("z-value:",z)
print("p-value:",p)