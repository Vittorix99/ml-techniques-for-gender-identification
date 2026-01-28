from abc import ABC, abstractmethod
import numpy as np
from utils.gaussian import *
from utils.validation import *
from utils.utils import *   



from utils.gaussian import *
class Model(ABC):
    def __init__(self, train_dataset, test_dataset, pca=False, p1=None, Cfn=None, Cfp=None):
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.pca = pca
      
        self.p1 = p1
                
        self.Cfn = Cfn
        self.Cfp = Cfp
        if self.p1 is not None and Cfn is not None and Cfp is not None:
            self.p0 = 1 - self.p1
            self.eff_prior = eff_prior(self.p1, self.Cfn, self.Cfp)
            self.threshold = self.compute_threshold()



        self.scores = None

    @abstractmethod
    def fit(self, ):
        pass

    @abstractmethod
    def compute_llr(self, ):
        pass

    def fit_pca(self, m):
        pass    



    def compute_error_rate(self, y_true, y_pred):
        return np.mean(y_true != y_pred)
    
    def compute_DCF_and_min_DCF(self, app_point= None):
        p1 = app_point[0] if app_point is not None else self.p1
        Cfn = app_point[1] if app_point is not None else self.Cfn
        Cfp = app_point[2] if app_point is not None else self.Cfp
        


        if Cfn is None or Cfp is None or p1 is None:
            raise ValueError("Cfn and Cfp must be provided")
        # Round p0 to one decimal place
        p1_rounded = round(p1, 1)

        # Compute DCF
        dcf = compute_act_DCF(self.scores, self.test_dataset.labels, p1, Cfp, Cfn)
        # Compute MinDCFs
        min_dcf = compute_min_DCF(self.scores, self.test_dataset.labels, p1, Cfp, Cfn)

        # Print the results with the requested format
        print(f"Model: {str(self)}, Application Point: (p1={p1_rounded}, Cfn={Cfn}, Cfp={Cfp})")
        print(f"Min Dcf = {min_dcf}, DCF = {dcf}")

        return dcf, min_dcf
    def save_data(self,scores,  title, labels = None, isTrain = True):
         if labels is None:
                labels = self.test_dataset.labels
         
         train = "train" if isTrain else "test"
         dir = f"./scores/{train}/{str(self)}"
         os.makedirs(dir, exist_ok=True)
         combined_data = np.column_stack((scores, labels))
         np.save(f"{dir}/{title}.npy", combined_data)
    
    def load_data(self, title, isTrain = True):
        train = "train" if isTrain else "test"
        dir = f"./scores/{train}/{str(self)}/{title}.npy"
        combined_data = np.load(dir)
       
        labels = combined_data[:, 1]
        
       
        scores = combined_data[:, 0]    
        return scores, labels
    

    
    



    def compute_threshold(self):
        threshold = -np.log(self.p1 / self.p0)
        return threshold
    def predict_trivial(self):
         predictions = np.where(self.scores>self.threshold, 1,0)
         self.predictions = predictions
         return predictions
    






    @staticmethod
    def gaussian_scores(X, mean, cov):
        SJoint = np.zeros((len(mean), X.shape[1]))
        for i in range(len(mean)):
            SJoint[i:i + 1, :] = np.exp(logpdf_GAU_ND_fast(X, mean[i], cov[i]))
        llr = np.zeros(SJoint.shape[1])
        for i in range(SJoint.shape[1]):
            llr[i] = np.log(SJoint[1, i] / SJoint[0, i])
        return llr
  
    
    
    @staticmethod
    def name_file(model, pca=False, m=None, params=None):
        center = model.train_dataset.center
        reduced = model.train_dataset.reduced_dataset
    # Assicurati che params sia un dizionario, altrimenti impostalo come vuoto
        params = params or {}

        # Converti model in stringa
        model_name = str(model)
        
        # Estrai i valori da app_point
        
        # Inizializza la stringa con il nome del modello e i componenti di app_point
        file_name = f"{model_name}_"
        
        # Aggiungi "PCA_m" se pca è True e se m è specificato
        if pca and m is not None:
            file_name += f"_PCA_{m}"
        elif pca:  # Solo PCA se m non è specificato
            file_name += "_PCA"
        if center:
            file_name += "_centered"
        if reduced:
            file_name += "_reduced_set"
        
        # Aggiungi i parametri ordinati per chiave nel formato "key_value"
        for key in sorted(params.keys()):
            value = params[key]
            file_name += f"_{key}_{value}"
        
        return file_name       
            
    



    
    