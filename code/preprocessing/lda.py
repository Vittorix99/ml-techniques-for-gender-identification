import numpy as np
from dataset.dataset import Dataset
from utils.utils import *
from scipy.linalg import eigh
from utils.validation import *

  # Importa eigh da scipy.linalg, non da numpy.linalg


class Lda:
    def __init__(self, dataset, n_components):
        self.M = n_components
        self.dataset = dataset
        self.mean = None
        self.components = None
        self.Sw = None
        self.Sb = None
        self.fit(dataset.features, dataset.labels)
        self.eigenvectors = None
        self.projected_features = None
        self.labels = None
        self.treshold = None
        self.best_treshold = None


    
    def __computeSb(self, features, labels):
            num_classes = np.unique(labels).size
            mean = compute_mean(self.dataset.features)
            means_per_class = compute_mean_per_class(features, labels)
            features =features-mean
            #calculate SB 
            Sb = np.zeros((features.shape[0], features.shape[0]))
            for c in range(num_classes):
                  mean_class = means_per_class[c]
                  n = sum(labels == c)
                  Sb +=  n* (mean_class-mean).dot((mean_class-mean).T)


            Sb = (1 / features.shape[1]) * Sb
            self.Sb = Sb
      

    def __computeSw(self, features, labels):
            num_classes = np.unique(labels).size
            means_per_class = compute_mean_per_class(features, labels)

            Sw = np.zeros((features.shape[0], features.shape[0]))

            for c in range(num_classes):
                  
                  mean_class = means_per_class[c]
                  Sw += (labels == c).sum() * (1 / features[:, labels == c].shape[1]) * \
                        (features[:, labels == c] - mean_class).dot(
                        (features[:, labels == c] - mean_class).T)
            Sw = (1 / features.shape[1]) * Sw
            self.Sw = Sw

    def fit(self, X, y):
        """
        Fit the LDA model by finding the directions that maximize the separation between classes.

        Args:
        X (numpy.ndarray): The feature matrix from the Dataset object.
        y (numpy.ndarray): The label array from the Dataset object.
        """


        self.__computeSb(X, y)
        self.__computeSw(X, y)
        _, eigen_vectors =  eigh(self.Sb, self.Sw)
        eigen_vectors = eigen_vectors[:, ::-1][:, 0:self.M]
        self.components = eigen_vectors * -1
        self.components = self.orient_lda_matrix(X, y) 
        return eigen_vectors

        

        

    def transform(self) -> Dataset:
        """
        Transform the input data X using the fitted LDA model.

        Returns:
        Dataset: A new Dataset object with transformed features.
        """
        projected = np.dot(self.components.T, self.dataset.features)
        self.projected_features = projected
        self.labels = self.dataset.labels
        return Dataset(None, features=projected, labels=self.dataset.labels)
        


        
    

    @staticmethod
    def predict(X, treshold):
        """
        Predict the class labels for a given set of samples.

        Args:
        X (numpy.ndarray): The samples to predict.
        treshold (float): The threshold value to use for predictions.

        Returns:
        numpy.ndarray: The predicted class labels.
        """
        if treshold is None:
            raise ValueError("Threshold not provided. Please provide a valid treshold.")
        predicted_labels = (X > treshold).astype(int)
        return predicted_labels
    
    def orient_lda_matrix(self,samples,labels):
        U = self.components
        mean0 , mean1 = self.get_means(samples, labels)
    
        if mean0 >mean1:
            return -U
        return U
    def get_means(self, samples, labels):
        c1_mean = samples[:, labels == 0].mean()
        c2_mean = samples[:, labels == 1].mean()
        return c1_mean, c2_mean
        

    
        