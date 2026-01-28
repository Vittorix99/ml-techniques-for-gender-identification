import numpy as np
from models.model import Model
from dataset.dataset import Dataset
from utils.utils import *
from utils.gaussian import *    
from constants import *
import scipy
from models.gmm.gmm import GMM

class GMMDiagonal(GMM):
    def __init__(self, train_data:Dataset, test_data:Dataset, pca=False, p1=None, Cfn=None, Cfp=None, alpha=0.1, psi= 0.01, iterations_C0=6, iterations_C1=6):  
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp, alpha, psi, iterations_C0=iterations_C0, iterations_C1=iterations_C1)
    
    def compute_llr(self, eval_features= None):
        return super().compute_llr(eval_features)
    
    def fit_class(self, X, num_components):
        mu = compute_mean(X)
        sigma = compute_covariance_matrix(X)

        sigma = sigma * np.eye(X.shape[0])


        gmm = [
            (1, mu, self.smooth_covariance(sigma, self.psi))

        ]
        while len(gmm) < num_components:
            gmm = GMM.lbg_algorithm(gmm, self.alpha)
            gmm = GMM.em_algorithm(X, gmm, self.psi, "diagonal")
        gmm = GMMDiagonal.gmm_diagonal_func(gmm)
        return gmm

    def fit(self):
        gmm0 = self.fit_class(self.train_dataset.features[:, self.train_dataset.labels == 0], self.num_components_C0)
        gmm1 = self.fit_class(self.train_dataset.features[:, self.train_dataset.labels == 1], self.num_components_C1)
        self.gmm = [gmm0, gmm1]
       
      

    @staticmethod
    def gmm_diagonal_func(gmm):
        for g in range(len(gmm)):
            sigma = gmm[g][2] * np.eye(gmm[g][2].shape[0])
            gmm[g] = (gmm[g][0], gmm[g][1], sigma)
        return gmm
    def __str__(self):
        return "GMMDiagonal"