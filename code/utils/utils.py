import numpy as np
import os


def v_col(x:np.ndarray) -> np.ndarray:
    return x.reshape((x.size, 1))

def v_row(x:np.ndarray) -> np.ndarray:
        return x.reshape(( 1, x.size))

def compute_mean(d: np.ndarray) -> np.ndarray:
      return v_col(d.mean(axis=1))


def compute_mean_per_class(d: np.ndarray, labels: np.ndarray) -> list:
      n_classes= np.unique(labels).size
      means = [compute_mean(d[:, labels == i]) for i in range(n_classes)]
      return means


def compute_std(d: np.ndarray) -> np.ndarray:
    return v_col(d.std(1))

def compute_covariance_matrix(d: np.ndarray) -> np.ndarray:
    mu = compute_mean(d)
 
    res = (1 / d.shape[1]) * np.dot((d - mu), (d - mu).T)
  
    return res

def compute_covariance_matrices_for_classes(dt: np.ndarray, lt: np.ndarray) -> list:
    n_classes = np.unique(lt).size
    cov_matrix = [compute_covariance_matrix(dt[:, lt == i]) for i in range(n_classes)]
    return cov_matrix



def eff_prior(pi, Cfn, Cfp):
     n_prior = 1- pi
     tpcfn = pi*Cfn
     return tpcfn/(tpcfn + n_prior*Cfp)


        




            
      
          
          

      

