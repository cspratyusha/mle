from scipy.stats import ttest_ind
from statistics import variance
import numpy as np

a = [10,20,15,17,34,59,45,67,89,90]
b = [12,22,18,20,30,55,40,60,85,88]
print("Variance of a:", variance(a))
print("Variance of b:", variance(b))

t,p=ttest_ind(a,b)

#effect size
mean_diff=np.mean(a)-np.mean(b)
pooled_std=np.sqrt((np.var(a)+np.var(b))/2)

cohen_d=mean_diff/pooled_std
print("t-value:",t)
print("p-value:",p)
print("Cohen's d:", cohen_d)
