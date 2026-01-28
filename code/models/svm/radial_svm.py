import numpy as np
from models.svm.svm import SVM
from utils.utils import *
from scipy.optimize import fmin_l_bfgs_b


class RadialSvm(SVM):
    def __init__(self, train_data, test_data, pca=False, p1=None, Cfn=None, Cfp=None, K=1.0, C=1.0, gamma=1.0, eps= 1.0):
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp, K, C)
        self.gamma = gamma
    
    def fit(self):
        z = 2 * self.train_dataset.labels - 1
        k_dtr = np.zeros((self.train_dataset.features.shape[1], self.train_dataset.features.shape[1]))
        for i in range(self.train_dataset.features.shape[1]):
            for j in range( self.train_dataset.features.shape[1]):
                k_dtr[i, j] = np.exp(-self.gamma * np.linalg.norm(self.train_dataset.features[:, i] - self.train_dataset.features[:, j]) ** 2) + self.K ** 2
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
        dist = np.zeros((self.train_dataset.features.shape[1], features.shape[1]))
        z = 2 * self.train_dataset.labels - 1
        for i in range(self.train_dataset.features.shape[1]):
            for j in range(features.shape[1]):
                dist[i, j] += np.exp(-self.gamma * np.linalg.norm(self.train_dataset.features[:, i:i+1] - features[:, j:j+1]) ** 2) + self.K ** 2
        scores = np.sum(np.dot(self.alpha_star*v_row(z), dist), axis=0)
        self.scores = scores
        return scores
    def __str__(self):
        return f"RadialSVM"
    