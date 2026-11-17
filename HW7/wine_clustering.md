---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.5
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# **Assignment 7**

## **Task 1**: importing the dataset and getting summary of data
below I am importing the data and loading it as a data frame directly into my feature frame and target frame
using the `return_X_y` flag and the `as_frame` flag in the `loadwine()` import method
```python
from sklearn.datasets import load_wine
import numpy as np

X, y= load_wine(return_X_y=True, as_frame=True)

X.shape
```

Below, I am getting a statistical summary of the data using `info` and `describe`
```python
X.info()
```
```python
X.describe()
```
directly checking for null values before running through possible non null missing data
```python
X.isna().sum()
```
## Missing data
the UCI website explains says that there are no missing datapoints in this dataset
sklearn uses the same dataset as the UCI website so I trust that there is no missing data here
**Also** based on the results from the data summary of the features column, there is no suspicious 
data values in the features dataframe. So I have reason to believe that the UCI description is correct

**Features**
Quick check of the target frame to make sure everything is okay here
```python
y.describe()
```
Above appears fine to me

## Checking the skewedness of the features
```python
X.skew()
```
## Pipeline Creation
defining the pipeline

**Pipeline Attributes**
- The data present has to missing data values so there is no need for an imputer
- There is also only numerical data present so I see no need for a categorical pipeline
- I still want to use a pipeline, however, in order to prevent data leakage in any case

**Note:**
Later on I realized that putting the scaler in a pipeline doesn't really matter too much but I already did the work so I won't change it
I will just use this pipeline later on task 8
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.base import clone

## The columns names of the data
columns = list(X.columns)

## Numerical Pipeline Definition
pipe = Pipeline([
    ('scaler', StandardScaler())
])
preprocessPipe = ColumnTransformer([
    ('num', pipe, columns)
])

pipeline = clone(preprocessPipe)
```

## Data Scaling Comparison
Below, I am completing the following task in order
Below, I am entering the data into the pipeline to scale it accordingly. Unfortunately, the data comes out as a raw numpy array so I have to 
make the array into a dataframe so I can create the boxplot from it. This just uses the `.DataFrame` method to achieve this after entering the numpy array 
and the feature names from the pipeline I got when I ran `get_feature_names_out`. Then, I just plot the boxes after setting up the tables.
```python
import matplotlib.pyplot as plt
import pandas as pd

scaled = pipeline.fit_transform(X[columns])

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

names = pipeline.get_feature_names_out()

dfScaled = pd.DataFrame(scaled, columns=names)

X[columns].boxplot(ax=axes[0], rot=45, grid=False)
axes[0].set_title("Raw data")
axes[0].set_ylabel("Value")

dfScaled.boxplot(ax=axes[1], rot=45, grid=False)
axes[1].set_title("After scaler pipeline")
axes[1].set_ylabel("Scaled value")

fig.suptitle("Feature distributions: before vs. after scaling", fontsize=14)
plt.tight_layout()
plt.show()
```
- The left table shows how the proline data column contains much higher values than the rest of columns. 
This is where we see the affects of the scaler. 
12 of the data columns are so much smaller than the proline in comparison but after scaling, the data is evenly distributed.
This makes it significantly easier for the model to understand and train on the data. 

## **Task 2: ** k means clustering

**Part 1: Elbow Method**
Here, the are calculating the interatial value that leads to the 'elbow' of the plot where increasing 
the amount of clusters causes diminishing returns. This point is seen as k = 3 in the plot

**Part 2: Silhouette Score**
Here, we are calculating the mean silhouette coefficient accross the range of K values to measure
cluster cohesion and seperation
We find here that k = 3 is also the best value as it provides the highest mean silhouette score

**Code**
For both, we are using `n_init` to tell the imterpreter that we want 10 iterations 
We initialize `n_clusters = k` to say the value sent in by the for-each loop is the value of K we want
`random_state` is just to make the experiment reproducable
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

k_values = range(1, 11)
inertia = []

## Elbow Method
for k in k_values:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(dfScaled)
    inertia.append(kmeans_temp.inertia_)

sil_k_values = range(2, 11)
silhouette_scores = []

## silhouette method
for k in sil_k_values:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans_temp.fit_predict(dfScaled)
    silhouette_scores.append(silhouette_score(dfScaled, labels))

second_diff = np.diff(inertia, n=2)
elbow_k = list(k_values)[np.argmax(second_diff) + 1]

# Silhouette: k with the highest mean silhouette score
best_sil_k = list(sil_k_values)[int(np.argmax(silhouette_scores))]
```

## Plots
Below, we are plotting the findings on some tables. 
Both visualize the findings of the previous cell

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Elbow Method plot
ax1.plot(k_values, inertia, marker='o', color='b', linestyle='-')
ax1.axvline(elbow_k, color='r', linestyle='--', label=f'Elbow at k={elbow_k}')
ax1.set_title('The Elbow Method (Inertia)')
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia (Within-Cluster SSE)')
ax1.set_xticks(list(k_values))
ax1.legend()
ax1.grid(True)

# Silhouette Score plot
ax2.plot(sil_k_values, silhouette_scores, marker='s', color='g', linestyle='-')
ax2.axvline(best_sil_k, color='r', linestyle='--', label=f'Max at k={best_sil_k}')
ax2.set_title('Silhouette Scores for Various k')
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Mean Silhouette Score')
ax2.set_xticks(list(sil_k_values))
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()
```
Above, we see the Elbow plot begins to show less and less improvement around `k = 3` which also agrees 
with the silhouette plott where the highest means silhouette score is `~.28`
The Elbow plot flattens out because the higher the k value, the more clusters there are, causing less points to be placed in each cluster.
The reduction in variance is not enough past `k = 3` to justify dropping the mean silhouette score as the drop in cluster seperation 
from a higher k value would harm to results. 

**Print the optimal K value for each**
```python
print(f"\nOptimal k suggested by the Elbow Method:     {elbow_k}")
print(f"Optimal k suggested by Silhouette Analysis:  {best_sil_k}")
print(f"True number of wine cultivars:               3")
```

**Result:**
Both tests agree that `k = 3` is the optimal k value for this data set



## **Task 3: PCA**

**Reduce the 13 features down into 2 principle components:**
```python
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(dfScaled)

print("Explained variance ratio per component:")
print(f"  PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"  PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(f"  Total variance retained in 2D: {pca.explained_variance_ratio_.sum():.2%}")

```
**Results:**
- The first dimensional object created contains 36.20% of the variance of the dataset. 
- The second retained another 19.21%. In total, this makes 55.41% variance retained from the original dataset. 
- This isn't too bad considering it went from 13 features to 2 summary scores.


**Fit `k = 3` on to the 2d PCA space:**
```python
kmeans_2d = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_2d = kmeans_2d.fit_predict(X_pca)
centroids_2d = kmeans_2d.cluster_centers_

print("\nCluster sizes:", dict(zip(*np.unique(labels_2d, return_counts=True))))
print("\nCentroid coordinates (PC1, PC2):")
for i, c in enumerate(centroids_2d):
    print(f"  Cluster {i}: ({c[0]:.3f}, {c[1]:.3f})")
```
**Cluster Positions Displayed Above**



**create a `meshgrid` and predict the cluster for each grid point**
Below, I am getting the minimum and maximum of both the x axis and y axis (they are the same) and creating the grid in 2dspace using the `np.linspace()` function
Then, I create the cluster areas. the `.predit` call basically just plants random points across the grid and asks which cluster they belong to.
It creates the cluter areas in different colors with the answers of that 'which cluster?' question.
```python
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))

Z = kmeans_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
```

**Plot Voronoi regions, boundaries, samples, and centroids**
```python
plt.figure(figsize=(11, 7))

# Shaded Voronoi regions
plt.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap='viridis', alpha=0.25)

# Region borders
plt.contour(xx, yy, Z, levels=[0.5, 1.5], colors='k', linewidths=1)

# Wine samples colored by cluster
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_2d, cmap='viridis',
            s=50, edgecolor='k', alpha=0.85)

# Centroids
plt.scatter(centroids_2d[:, 0], centroids_2d[:, 1], marker='X', s=300,
            c='red', edgecolor='k', linewidths=1.5)

# Legend
cmap = plt.cm.viridis
legend_items = [Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(i / 2),
                       markeredgecolor='k', markersize=9, label=f'Cluster {i}')
                for i in range(3)]
legend_items.append(Line2D([0], [0], marker='X', color='w', markerfacecolor='red',
                           markeredgecolor='k', markersize=14, label='Centroids'))
plt.legend(handles=legend_items, loc='upper left', bbox_to_anchor=(1.02, 1))

plt.title('K-Means (k=3) Voronoi Decision Boundaries on 2D PCA Projection of Wine Data')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```
**Result**
- We see above the clutered regions. From just my eyes, it looks lke the 2nd cluster may be the largest, followed by the 0th cluster and lastly, the 1st.


## **Task 4**

```python
import seaborn as sns
from matplotlib.patches import Rectangle

kmeans_13d = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_13d = kmeans_13d.fit_predict(dfScaled)

# Distance from every sample to every centroid (178 x 3 matrix)
all_distances = kmeans_13d.transform(dfScaled)

# Margin between the nearest and second-nearest centroid
sorted_dist = np.sort(all_distances, axis=1)
margin = sorted_dist[:, 1] - sorted_dist[:, 0]
```
