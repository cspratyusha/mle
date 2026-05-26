from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
X,y= make_blobs(n_samples=300,centers=4,random_state=42)
wcss=[]

for i in range(1,11):
    kmeans=KMeans(n_clusters=i,random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11),wcss,marker='o')
plt.show()

kmeans=KMeans(n_clusters=4,random_state=42)
kmeans.fit(X)
labels=kmeans.labels_
s=silhouette_score(X,labels)
print("Silhouette Score:",s)

plt.scatter(X[:,0],X[:,1],c=labels)
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],marker='X',s=200)
plt.show()
