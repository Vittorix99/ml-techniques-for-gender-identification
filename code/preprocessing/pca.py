import numpy as np
from dataset.dataset import Dataset
from utils.utils import *
class Pca:
    def __init__(self, dataset, n_components):
        self.n_components = n_components
        self.mean = None
        self.P = None
        self.dataset = dataset  
        self.explained_variance = None
        self.explained_variance_ratio = None
        self.fit(dataset.features)
        self.projected_features = None  




    
    def fit(self, X):
        """
        Fit the PCA model by computing the eigendecomposition of the covariance matrix of the data X.

        Args:
       
        """
        # Calculate the mean of each feature
        self.mean = compute_mean(X)

        # Center the data
        X_centered = X - self.mean
        # Calculate the covariance matrix

        covariance_matrix = compute_covariance_matrix(X_centered)
        eigenVectors, eigenValues, vh = np.linalg.svd(covariance_matrix)
        self.P = eigenVectors[:, 0:self.n_components]

    def transform(self)-> Dataset:
        """
        Transform the input data X using the fitted PCA model.

        Args:
        X (numpy.ndarray): The feature matrix from the Dataset object.

        Returns:
        numpy.ndarray: The transformed data.
        """
       
        projected = np.dot(self.P.T, self.dataset.features)
        self.projected_features = projected
          
        return Dataset(None, features=projected, labels=self.dataset.labels)
    

