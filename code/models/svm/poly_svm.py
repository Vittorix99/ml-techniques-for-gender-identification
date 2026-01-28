import numpy as np
from models.svm.svm import SVM
from utils.utils import *
from scipy.optimize import fmin_l_bfgs_b


class PolySvm(SVM):
    def __init__(self, train_data, test_data, pca=False, p1=None, Cfn=None, Cfp=None, K=1.0, C=1.0,c=1, d=2, eps=0):
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp, K, C)
        self.d = d
        self.c = c
        self.eps = eps

    
    def fit(self):
        z = self.train_dataset.labels * 2 - 1
        k_dtr = ((np.dot(self.train_dataset.features.T, self.train_dataset.features) + self.C) ** self.d) + self.eps
        H_hat = v_col(z) * v_row(z) * k_dtr
        def dual_obj_with_grad(alpha):
            Ha = H_hat @ v_col(alpha)
            loss = 0.5 * (v_row(alpha) @ Ha).ravel() - alpha.sum()
            grad = Ha.ravel() - np.ones(alpha.size)
            return loss, grad
        alpha_star, _, _ = fmin_l_bfgs_b(dual_obj_with_grad,
                                         np.zeros(self.train_dataset.features.shape[1]),
                                         bounds=[(0, self.C) for i in self.train_dataset.labels],
                                         factr=1.0
                                         )
        self.alpha_star = alpha_star

    def compute_llr(self, eval_features=None):
        features = self.test_dataset.features if eval_features is None else eval_features
        z = self.train_dataset.labels * 2 - 1
        K = (np.dot(self.train_dataset.features.T, features) + self.C) ** self.d
        scores = (
            v_col(self.alpha_star) * v_col(z) * K
        ).sum(0).ravel()
        self.scores = scores
      
        return scores
    
    def __str__(self):
        return f"PolySVM-c={self.c}-d={self.d}"

    