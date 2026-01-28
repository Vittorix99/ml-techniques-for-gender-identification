import numpy as np
from models.model import Model
from utils.utils import *
from utils.gaussian import *
from preprocessing.pca import Pca


class TiedMVG(Model):

    def __init__(self,train_data,test_data,pca=False, p1=None, Cfn=None, Cfp=None,):
            super().__init__(train_data,test_data,pca=pca,p1=p1, Cfn=Cfn, Cfp=Cfp,)
            self.means = None
            self.cov_matrix = None
            self.scores = None
            self.predictions = None
           
         
            



    def fit(self):

      
        self.means = compute_mean_per_class(self.train_dataset.features, self.train_dataset.labels,)
        covariances = compute_covariance_matrices_for_classes(self.train_dataset.features, self.train_dataset.labels)
        C = np.zeros((covariances[0].shape[0], covariances[0].shape[0]))
       
       
        for i in range(len(covariances)):
            C += (self.train_dataset.labels == i).sum() * covariances[i]
        self.cov_matrix= [C/self.train_dataset.features.shape[1] for _ in range(len(covariances))]
          
    def fit_pca(self, m):
         if self.pca:
                pca = Pca(self.train_dataset, m)
                P_matrix = pca.P
                transformed_train = pca.transform()
                self.train_dataset.features = transformed_train.features
                self.test_dataset.features = np.dot(P_matrix.T, self.test_dataset.features)
                
                self.means = compute_mean_per_class(self.train_dataset.features, self.train_dataset.labels)
                covariances = compute_covariance_matrices_for_classes(self.train_dataset.features, self.train_dataset.labels)
                C = np.zeros((covariances[0].shape[0], covariances[0].shape[0]))
                for i in range(len(covariances)):
                    C += (self.train_dataset.labels == i).sum() * covariances[i]
                self.cov_matrix= [C/self.train_dataset.features.shape[1] for _ in range(len(covariances))]
              

    def compute_llr(self,  eval_features= None):
         features = self.test_dataset.features if eval_features is None else eval_features


         
         scores = Model.gaussian_scores(features, self.means, self.cov_matrix)
         self.scores = scores
         return scores
    
    

    def __str__(self):
            return "TiedMVG"
    
    

        


    
          
          
