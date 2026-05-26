from scipy.stats import chi2_contingency
import numpy as np

tabel=np.array([[10,20,30],[15,25,35],[20,30,40]])
n=tabel.sum()

chi,p,dof,exp=chi2_contingency(tabel)
mindim=min(tabel.shape)-1
v=np.sqrt(chi/n*mindim)
print("Chi-squared value:",chi)
print("p-value:",p)
print("Degrees of freedom:",dof)
print("Expected frequencies:\n",exp)
print("Cramer's V:",v)