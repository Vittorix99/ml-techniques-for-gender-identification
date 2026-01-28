import numpy as np
from models.model import Model
from dataset.dataset import Dataset
from utils.utils import *
from utils.gaussian import *   
from constants import * 
import scipy



class GMM(Model):
    def __init__(self, train_data:Dataset, test_data:Dataset, pca=False, p1=None, Cfn=None, Cfp=None, alpha=0.1, psi= 0.01, iterations_C0=6, iterations_C1=6):
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp,)
        self.alpha = alpha
        self.psi = psi
        self.gmm = None
        self.num_components_C0 = 2**iterations_C0
        self.iterations_C0 = iterations_C0
        self.num_components_C1 = 2**iterations_C1
        self.iterations_C1 = iterations_C1



    def fit_class(self, X, num_components ):
       
        mu = compute_mean(X)
        sigma = compute_covariance_matrix(X)
        gmm = [
            (1, mu, self.smooth_covariance(sigma, self.psi))

        ]
        while len(gmm) < num_components:
            gmm = GMM.lbg_algorithm(gmm, self.alpha, )
            gmm = GMM.em_algorithm(X, gmm, self.psi, )
        self.gmm = gmm
        return gmm
    


    def fit(self):
        gmm0 = self.fit_class(self.train_dataset.features[:, self.train_dataset.labels == 0], self.num_components_C0)
        gmm1 = self.fit_class(self.train_dataset.features[:, self.train_dataset.labels == 1], self.num_components_C1)
        self.gmm = [gmm0, gmm1]
        
    @staticmethod
    def smooth_covariance( cov, psi):
        u, s, vh = np.linalg.svd(cov)
        s[s < psi] = psi
        return np.dot(u, np.dot(np.diag(s), u.T))

    def compute_llr(self, eval_features= None):
        features = self.test_dataset.features if eval_features is None else eval_features   
        llrs= GMM.logpdf_Gmm(features, self.gmm[1])[1] - GMM.logpdf_Gmm(features, self.gmm[0])[1]
        self.scores = llrs

        return llrs

        

        
    @staticmethod
    def lbg_algorithm(gmm,alpha,):
    
       
            
        gmm_new = []    
        for w, mu, C in gmm:
                
                u,s,_ = np.linalg.svd(C)
                d = u[:, 0:1] * s[0] ** 0.5 * alpha
                new_w = w / 2

                gmm_new.append((new_w, mu+d, C))
                gmm_new.append((new_w, mu-d, C))
      
        return gmm_new


    @staticmethod
    def em_algorithm ( X, start_gmm, psi, function=None):
        gmm = start_gmm
        ll_new = None
        ll_delta = None
        
        ll_old = GMM.logpdf_Gmm(X, gmm)[1].mean()
        while ll_delta is None or ll_delta > eps_ll :
            updated_gmm = GMM.em_step(X, gmm, psi, function)
            ll_new = GMM.logpdf_Gmm(X, updated_gmm)[1].mean()
            ll_delta = ll_new - ll_old
            gmm = updated_gmm
            ll_old = ll_new
        return gmm
    @staticmethod
    def em_step(X, gmm, psi, function=None):
        log_joint_densities, log_density = GMM.logpdf_Gmm(X, gmm)
        posterior = np.exp(log_joint_densities - log_density)






        
        new_gmm = []
        for i in range(len(gmm)):
            gamma = posterior[i]
            Z = gamma.sum()
            F = v_col((v_row(gamma)*X).sum(1))  
            S = (v_row(gamma)*X) @ X.T

            mu = F/Z
            sigma = S/Z - mu @ mu.T 
            w = Z/X.shape[1]
            if function is not None:
                if function == "diagonal":
                    sigma = np.diag(np.diag(sigma)) 
            new_gmm.append((w, mu, sigma))    
               

            new_gmm = [
                (w, mu, GMM.smooth_covariance(sigma, psi))
                for w, mu, sigma in new_gmm
            ]

        return new_gmm


    
               
            
    @staticmethod
    def logpdf_Gmm(X, gmm):
     log_joint_densities = []

     for weight, mean, covariance in gmm:
            logpdf_conditional = logpdf_GAU_ND_fast(X, mean, covariance)
            logpdf_joint = logpdf_conditional + np.log(weight)
            log_joint_densities.append(logpdf_joint)

     log_joint_densities = np.vstack(log_joint_densities)
     log_density = scipy.special.logsumexp(log_joint_densities, axis=0)

     return log_joint_densities, log_density    
              
        
    def __str__(self):
        return "GMM"
    


def lbg_algorithm(iterations, X, start_gmm, alpha, psi, fun_mod = None):
    """
    Applies the Linde-Buzo-Gray (LBG) algorithm to a Gaussian Mixture Model (GMM).

    Args:
        iterations (int): The number of iterations to perform.
        X (numpy.ndarray): The input data.
        start_gmm (list): The initial GMM.
        alpha (float): The scaling factor for the covariance matrix.
        psi (float): The minimum value for the singular values of the covariance matrix.
        fun_mod (function): A function to modify the initial GMM.

    Returns:
        list: The final GMM.
    """
    if fun_mod is not None:
        start_gmm = fun_mod(start_gmm, [X.shape[1]], X.shape[1])
    for i in range(len(start_gmm)):
        transformed_sigma = start_gmm[i][2]
        u, s, _ = np.linalg.svd(transformed_sigma)
        s[s < psi] = psi
        start_gmm[i] = (start_gmm[i][0], start_gmm[i][1], np.dot(u, v_col(s)*u.T))
    start_gmm = em_algorithm(X, start_gmm, psi, fun_mod)

    for i in range(iterations):
        gmm_new = list()
        for g in start_gmm:
            sigma_g = g[2]
            u, s, _ = np.linalg.svd(sigma_g)
            d = u[:, 0:1] * s[0]**0.5 * alpha
            new_w = g[0]/2
            gmm_new.append((new_w, g[1] + d, sigma_g))
            gmm_new.append((new_w, g[1] - d, sigma_g))
        start_gmm = em_algorithm(X, gmm_new, psi, fun_mod)
    return start_gmm


def em_algorithm(X, gmm, psi, fun_mod = None):
    """
    Expectation-Maximization algorithm for fitting a Gaussian Mixture Model (GMM) to data.

    Parameters
    ----------
    X : numpy.ndarray
        The data matrix of shape (n_features,n_sample).
    gmm : list of tuples
        The initial GMM parameters, where each tuple contains the weight, mean and covariance matrix of a Gaussian component.
    psi : float
        The minimum singular value allowed for the covariance matrices during the algorithm.
    fun_mod : callable, optional
        A function that modifies the GMM parameters after each iteration. The function should take as input the current
        GMM parameters, the vector of zero-order moments (i.e., the sum of the responsibilities for each component), and
        the total number of samples, and should return the modified GMM parameters.

    Returns
    -------
    list of tuples
        The final GMM parameters, where each tuple contains the weight, mean and covariance matrix of a Gaussian component.
    """
    
    ll_new = None
    ll_old = None
    while ll_old is None or ll_new - ll_old > 1e-6:
        ll_old = ll_new
        s_joint = np.zeros((len(gmm), X.shape[1]))
       #E-STEP 
        for g in range(len(gmm)):
            s_joint[g, :] = logpdf_GAU_ND(X, gmm[g][1], gmm[g][2]) + np.log(gmm[g][0])
        s_marginal = scipy.special.logsumexp(s_joint, axis=0)
        ll_new = s_marginal.sum() / X.shape[1]
        P = np.exp(s_joint - s_marginal)
        # M-Step 
        gmm_new = []
        z_vec = np.zeros(len(gmm))
        for g in range(len(gmm)):
            gamma = P[g, :]
            zero_order = gamma.sum()
            z_vec[g] = zero_order
            first_order = (v_row(gamma) * X).sum(1)
            second_order = np.dot(X, (v_row(gamma) * X).T)
            w = zero_order / X.shape[1]
            mu = v_col(first_order / zero_order)
            sigma = second_order / zero_order - np.dot(mu, mu.T)
            gmm_new.append((w, mu, sigma))

        if fun_mod is not None:
            gmm_new = fun_mod(gmm_new, z_vec, X.shape[1])

        for i in range(len(gmm)):
            transformed_sigma = gmm_new[i][2]
            u, s, _ = np.linalg.svd(transformed_sigma)
            s[s < psi] = psi
            gmm_new[i] = (gmm_new[i][0], gmm_new[i][1], np.dot(u, v_col(s)*u.T))
        gmm = gmm_new
    return gmm

class GMM2(Model):
    #gmm è un lista che ha due elementi
    #ognuno dei due elementi è un vettore di tuple contenenti ogni gaussiana relativa a quella classe
    #ogni tupla è composta da peso, media e covarianza


    def __init__(self, train_data:Dataset, test_data:Dataset, pca=False, p1=None, Cfn=None, Cfp=None, alpha=0.1, psi= 0.01, itearations=6):
        super().__init__(train_data, test_data, pca, p1, Cfn, Cfp,)
        self.alpha = alpha
        self.psi = psi
        self.iterations = itearations
        self.gmm = None



    def fit(self):
        gmm = list()

        for classes in range(np.unique(self.train_dataset.labels).size):
            mu = compute_mean(self.train_dataset.features[:, self.train_dataset.labels == classes])
            cov = compute_covariance_matrix(self.train_dataset.features[:, self.train_dataset.labels == classes])
            gmm.append(lbg_algorithm(self.iterations, self.train_dataset.features[:, self.train_dataset.labels == classes], [[1, mu, cov]], self.alpha, self.psi, None))
        self.gmm = gmm

    def compute_llr(self):
        self.scores = self.__compute_gmm_scores(self.test_dataset.features,  self.test_dataset.labels, self.gmm)
        return self.scores

    def __compute_gmm_scores(self, D, L, gmm):
        
        scores = np.zeros((np.unique(L).size, D.shape[1]))
        for classes in range(np.unique(L).size):
            scores[classes, :] = np.exp(self.__logpdf_gmm(D, gmm[classes]))
        llr = np.zeros(scores.shape[1])
        for i in range(scores.shape[1]):
            llr[i] = np.log(scores[1, i] / scores[0, i])
        return llr

    def __logpdf_gmm(self, X, gmm):
        s = np.zeros((len(gmm), X.shape[1]))
        for i in range(X.shape[1]):
            for g in range(len(gmm)):
                (w, mu, sigma) = gmm[g]
                s[g, :] = logpdf_GAU_ND(X, mu, sigma) + np.log(w)
        return scipy.special.logsumexp(s, axis=0)

    def __str__(self):
            return "GMM"
