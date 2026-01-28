import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from models.model import Model
from utils.utils import *
from models.logreg.lr import LR



class QLR(LR):
    def __init__(self, train_dataset, test_dataset, pca=False, p1=None, Cfn=None, Cfp=None,lambd = None, use_weighted = False):
       super().__init__(train_dataset, test_dataset, pca=pca, p1=p1, Cfn=Cfn, Cfp=Cfp, lambd = lambd, use_weighted = use_weighted)
    
    def polinomial_transformation(self):
        n_train = self.train_dataset.features.shape[1]
        n_test = self.test_dataset.features.shape[1]
        n_features = self.train_dataset.features.shape[0]**2+ self.train_dataset.features.shape[0]
        new_train = np.zeros((n_features, n_train))
        new_test = np.zeros((n_features, n_test))

        for i in range(n_train):
            new_train[:,i:i+1] = self.stack_features(self.train_dataset.features[:,i:i+1])
        for i in range(n_test):
            new_test[:,i:i+1] = self.stack_features(self.test_dataset.features[:,i:i+1])
        
        self.train_dataset.features = new_train
        self.test_dataset.features = new_test
    
    def eval_plinomial_transform(self, eval_features):
        n_eval = eval_features.shape[1]
        n_features = eval_features.shape[0]**2+ eval_features.shape[0]
        new_eval = np.zeros((n_features, n_eval))
        for i in range(n_eval):
            new_eval[:,i:i+1] = self.stack_features(eval_features[:,i:i+1])
        return new_eval
    


    def fit(self):
        self.polinomial_transformation()
        return super().fit()   
       
    def compute_llr(self, eval_features= None):
      if eval_features is not None:
            eval_features = self.eval_plinomial_transform(eval_features)
          
      scores =   super().compute_llr(eval_features)
      self.scores = scores
      return scores


    def stack_features(self, array):
        n_features = array.shape[0]
        product = np.dot(array, array.T)
        column = np.zeros((n_features**2+n_features, 1))

        for i in range(n_features):
            column[i*n_features:i*n_features+n_features] = product[:,i:i+1]
        column[n_features**2: n_features**2 + n_features] = array
        return column
        
    def __str__(self):
        return "QLR"