
from utils.gaussian import *

class GaussianDataset:
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
        self.gaussian_features = None



    def gaussianized_dataset(self):
        mu = compute_mean(self.features)
        C = compute_covariance_matrix(self.features)
        P = []

        
        for dIdx in range(self.features.shape[0]):
            X_component = self.features[dIdx, :]   
            self.gaussian_features = logpdf_GAU_ND_fast(X_component, mu, C)
            P.append(self.gaussian_features)

        self.gaussian_features = np.vstack(P)
        return self.gaussian_features, self.labels     



            
    



            
        







