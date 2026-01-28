import numpy as np
from scipy.optimize import fmin_l_bfgs_b

from models.model import Model
from utils.utils import *


class LR(Model):
    def __init__(self, train_dataset, test_dataset, pca=False, p1=None, Cfn=None, Cfp=None, lambd = None,  use_weighted = False):
        super().__init__(train_dataset, test_dataset, pca=pca, p1=p1, Cfn=Cfn, Cfp=Cfp)
        self.lambd = lambd
        self.w = None
        self.b = None
        self.use_weighted = use_weighted
    
    @staticmethod
    def logreg_grad(v, x_train, z_train, l, scores):
        w = v[:-1]
        G = -z_train/(1.0+np.exp(z_train*scores))
        dJw = (v_row(G)*x_train ).mean(1) + l*w.ravel()
        dJb = G.mean()
        return np.hstack([dJw, np.array([dJb])])
    def logreg_grad_weighted(v, x_train, z_train, l, scores, t_weight, f_weight):
        w = v[0:-1]
        G = -z_train/(1.0+np.exp(z_train*scores))
        G[z_train>0] *= t_weight
        G[z_train<0] *= f_weight
        dJw = (v_row(G)*x_train ).sum(1) + l*w.ravel()
        dJb = G.sum()
        return np.hstack([dJw, np.array([dJb])])
    


    def logistic_loss_function_weighted(self, eff_prior):
        z = 2* self.train_dataset.labels - 1
        t_weight = eff_prior/(z>0).sum()
        f_weight = (1-eff_prior)/(z<0).sum()
        def log_obj(v):
            w = v[:-1]
            b = v[-1]
            
            
            reg_term = (self.lambd/2) * (np.linalg.norm(w) ** 2)
            scores = (v_col(w).T @ self.train_dataset.features).ravel() + b
            loss = np.logaddexp(0, -z * scores)
            loss[z>0] *= t_weight
            loss[z<0] *= f_weight
            f = loss.sum() + reg_term
            grad = LR.logreg_grad_weighted(v, self.train_dataset.features, z, self.lambd, scores, t_weight, f_weight)
            
            return (f, grad)
        return log_obj
    
    
    def logistic_loss_function(self):
        z = 2* self.train_dataset.labels - 1
        def log_obj(v):
            w = v[:-1]
            b = v[-1]
            
            
            reg_term = (self.lambd/2) * (np.linalg.norm(w) ** 2)
            scores = (v_col(w).T @ self.train_dataset.features).ravel() + b
            f = reg_term+ np.logaddexp(0, -z * scores).mean()
            grad = LR.logreg_grad(v, self.train_dataset.features, z, self.lambd, scores)
            
            return (f, grad)
        return log_obj

    def fit(self):
       

        minimize_function = self.logistic_loss_function_weighted(self.eff_prior) if self.use_weighted else self.logistic_loss_function()

        minim, j , _= fmin_l_bfgs_b(minimize_function, 
                                 np.zeros((self.train_dataset.features.shape[0] + 1)), 

                                 
                                 approx_grad=False,
                                )
        self.w = minim[:-1]
        self.b = minim[-1]

    def compute_llr(self, eval_features=None):
        features = self.test_dataset.features if eval_features is None else eval_features
        scores = np.dot(self.w.T, features) + self.b

        if self.use_weighted:
            prior = self.eff_prior

        else:
            prior = self.train_dataset.labels[self.train_dataset.labels == 1].size / self.train_dataset.labels.size
            
        
        scores = scores - np.log(prior/(1-prior))
        self.scores = scores
        return scores
            
    def __str__(self):
        return "LR"
    
    