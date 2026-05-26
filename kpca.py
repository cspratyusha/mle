from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

X=load_iris(return_X_y=True)
pca=PCA(n_components=2)
kmeans=KMeans(n_clusters=3,random_state=42)
labels=kmeans.fit_predict(X)
X_pca=pca.fit_transform(X)

plt.scatter(X_pca[:,0],X_pca[:,1],c=labels)
plt.show()