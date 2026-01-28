import numpy as np  
from utils.utils import *

def compute_mu_C(D):
    mu = v_col(np.mean(D, axis=1))
    C = ((D-mu) @ (D-mu).T) / float(D.shape[1])
    return mu, C

def logpdf_GAU_ND_singleSample(x, mu, C):
    P = np.linalg.inv(C)
    return -0.5*x.shape[0]*np.log(np.pi*2) - 0.5*np.linalg.slogdet(C)[1] - 0.5 * ((x-mu).T @ P @ (x-mu)).ravel()


def logpdf_GAU_ND_fast(x, mu, C):
    P = np.linalg.inv(C)
    return -0.5*x.shape[0]*np.log(np.pi*2) - 0.5*np.linalg.slogdet(C)[1] - 0.5 * ((x-mu) * (P @ (x-mu))).sum(0)



def logpdf_GAU_ND(X, mu, C) -> np.ndarray:
    
    M = X.shape[0]
    densities = (-M/2)*np.log(2*np.pi) - 0.5*np.linalg.slogdet(C)[1]/2 - 0.5 * np.dot(np.dot((X-mu).T, np.linalg.inv(C)), (X-mu))
    return np.diag(densities)