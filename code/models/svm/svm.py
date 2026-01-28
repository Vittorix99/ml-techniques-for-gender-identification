import numpy as np
from models.model import Model
from dataset.dataset import Dataset
from utils.utils import *
from scipy.optimize import fmin_l_bfgs_b

class SVM(Model):
    def __init__(self, train_data:Dataset, test_data:Dataset, pca=False,p1=None, Cfn=None, Cfp=None, K = 1.0, C = 1.0 ):
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp,)
        self.K = K
        self.C = C
        self.w = None
        self.b = None
        self.alpha_star = None




    
    def fit(self):
        z = self.train_dataset.labels * 2 - 1
        d_hat = np.vstack([self.train_dataset.features, np.ones(self.train_dataset.features.shape[1])*self.K])
        H = np.dot(d_hat.T, d_hat) * v_col(z) * v_row(z)

        def dual_obj_with_grad(alpha):
            Ha = H @ v_col(alpha)
            loss = 0.5 * (v_row(alpha) @ Ha).ravel() -alpha.sum()
            grad = Ha.ravel() - np.ones(alpha.size)
            return loss, grad
        
        alpha_star ,_, _ = fmin_l_bfgs_b(dual_obj_with_grad, 
                                         np.zeros(d_hat.shape[1]),
                                        bounds=[(0, self.C) for i in self.train_dataset.labels],
                                        factr=1.0
                                        )
        self.alpha_star = alpha_star

        w_hat = (v_row(alpha_star) * v_row(z)* d_hat).sum(1)
        w,b = (
            w_hat[0: self.train_dataset.features.shape[0]],
            w_hat[-1]*self.K
        )
        self.w = w
        self.b = b


    def compute_llr(self, eval_features=None):
            features = self.test_dataset.features if eval_features is None else eval_features
            scores = (v_row(self.w) @ features + self.b).ravel()
            self.scores = scores
            return scores
    def __str__(self):
        return "SVM"
    
        

        











