from sklearn.cluster import AgglomerativeClustering, KMeans
from scipy.cluster.hierarchy import dendrogram,linkage
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

data=load_iris()
X=data.data
linked=linkage(X,method='ward')
plt.figure(figsize=(10,7))
dendrogram(linked)
plt.show()
model1=AgglomerativeClustering(n_clusters=3)
h_labels=model1.fit_predict(X)
model2=KMeans(n_clusters=3,random_state=42)
k_labels=model2.fit_predict(X)

plt.scatter(X[:,0],X[:,1],c=h_labels)
plt.title("Hierarchical Clustering")
plt.show()
plt.scatter(X[:,0],X[:,1],c=k_labels)
plt.title("K-Means Clustering")
plt.show()
