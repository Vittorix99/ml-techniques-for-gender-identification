import numpy as np
from models.model import Model
from utils.utils import *
from utils.gaussian import *
from preprocessing.lda import *
from preprocessing.pca import *
from constants import *


class LdaClassifier(Model):

    def __init__(self,train_dataset,test_dataset, pca = False):
        super().__init__(train_dataset,test_dataset, pca=pca)
        self.U = None
        self.scores = None
        self.treshold_mean_dist = None
        self.best_treshold = None
        self.train_fetures_projected = None
        self.predictions = None
       
        self.P = None
       



    def fit(self,):

        train_dataset_lda = Lda(dataset=self.train_dataset, n_components=N_CLASSES-1)
        self.U = train_dataset_lda.fit(self.train_dataset.features, self.train_dataset.labels) 
        self.train_fetures_projected =  self.U.T @ self.train_dataset.features
       
    def fit_pca(self, m):

        
        train_dataset_pca = Pca(self.train_dataset, m)
        self.P = train_dataset_pca.P
        train_dataset_pca = train_dataset_pca.transform()

        lda_pca_train_dataset = Lda(train_dataset_pca, N_CLASSES-1)
        self.U = lda_pca_train_dataset.fit(train_dataset_pca.features, train_dataset_pca.labels)
        self.train_fetures_projected = self.U.T @ lda_pca_train_dataset.dataset.features

        
                
         
        self.U = self.orient_lda_matrix(self.train_fetures_projected, lda_pca_train_dataset.dataset.labels)



    def compute_llr(self,):
            

        
        if self.pca:
            test_features_pca = self.P.T @ self.test_dataset.features
        
            test_features_pca_lda = self.U.T @ test_features_pca
            self.scores = test_features_pca_lda




           
        else: self.scores = self.U.T @ self.test_dataset.features


    def compute_treshold_mean_dist(self):
        """
        Compute the threshold for the LDA model.

        Returns:
        float: The threshold value.
        """
        threshold = (self.train_fetures_projected[0,self.train_dataset.labels == 0].mean() + self.train_fetures_projected[0,self.train_dataset.labels == 1].mean()) / 2
        self.treshold_mean_dist = threshold
        return threshold
    
    def compute_best_treshold(self, start, end):
        """
        Change the threshold value for the LDA model.

        Args:
        start (float): The start value of the threshold.
        end (float): The end value of the threshold.
        """

        thresholds = np.linspace(start, end, num=2000)
        
        best_accuracy = 0
        for treshold in thresholds:
            predicted_labels = self.predict(self.train_fetures_projected, treshold)
            accuracy=compute_treshold_accuracy(predicted_labels, self.train_dataset.labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.best_treshold = treshold
                
                
        
        return self.best_treshold, best_accuracy

    def predict(self,X, threshold):
     
        
        predicted_labels = (X > threshold).astype(int)
        self.predictions = predicted_labels
        return predicted_labels

        

    def predict_best_treshold(self):
        self.best_treshold , _ = self.compute_best_treshold(-1, 1)
        predictions =  self.predict(self.scores, self.best_treshold)
        return predictions

    
    
    def predict_mean_threshold(self):
        self.treshold_mean_dist = self.compute_treshold_mean_dist()
        predictions = self.predict(self.scores, self.treshold_mean_dist)
        return predictions


    def orient_lda_matrix(self,samples,labels):
        U = self.U
        mean0 , mean1 = self.get_means(samples, labels)
    
        if mean0 >mean1:
            return -U
        return U
    def get_means(self, samples, labels):
        c1_mean = samples[:, labels == 0].mean()
        c2_mean = samples[:, labels == 1].mean()
        return c1_mean, c2_mean
    
    
 
    
        
       


