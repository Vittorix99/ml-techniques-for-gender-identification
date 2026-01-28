import numpy as np
from constants import *
from utils.gaussian import *
from utils.utils import *
class Dataset:
    def __init__(self, filepath=None, features=None, labels=None, test_size=0.2,):
        self.filepath = filepath
        self.test_size = test_size
        self.data = None
        self.features = features
        self.labels = labels
        self.train_features = None
        self.train_labels = None
        self.gaussian_features = None
        self.center = False
        self.reduced_dataset = False
       

        
        if filepath:
            self.load_data()
        elif features is not None and labels is not None:
            self.initialize_from_data(features, labels)
        else:
            raise ValueError("Must provide filepath or both features and labels.")

    def load_data(self):
        self.data = np.loadtxt(self.filepath, delimiter=',')
        self.features = self.data[:, :-1]
        self.labels = self.data[:, -1].astype(int)
        self.features = self.features.T 
    
    def initialize_from_data(self, features, labels):
        # Inizializzazione diretta da dati forniti
        self.features = features
        self.labels = labels
    
    def gaussianize_dataset(self):
        mu = compute_mean(self.features)
        C = compute_covariance_matrix(self.features)
        
        SJoint = np.zeros((len(mu), self.features.shape[1]))
        
        for i in range(len(mu)):

            d_feature = self.features[i, :]
            SJoint[i:i + 1, :] = np.exp(logpdf_GAU_ND(v_row(d_feature),mu, C ))

        self.gaussian_features = SJoint   
        return SJoint, self.labels

        
        
    def center_data(self):
        mean_values = compute_mean(self.features)
        self.features = self.features - mean_values
        self.center = True


    def reduce_set(self):
        self.features = self.features[:, ::REDUCED_DATASET]
        self.labels = self.labels[::REDUCED_DATASET]
        self.reduced_dataset = True


            
            
    

    def split_db_2to1(self, seed=0):
        nTrain = int(self.features.shape[1]*SPLIT_TEST_SIZE )

        np.random.seed(seed)
        idx = np.random.permutation(self.features.shape[1]) 
        idxTrain = idx[0:nTrain]
        idxTest = idx[nTrain:]
        DTR = self.features[:, idxTrain]
        DVAL = self.features[:, idxTest]
        LTR = self.labels[idxTrain]
        LVAL = self.labels[idxTest]
        self.train_features = DTR
        self.train_labels = LTR
        self.test_features = DVAL
        self.test_labels = LVAL
        return Dataset(None, features=DTR, labels=LTR), Dataset(None, features=DVAL, labels=LVAL)

        
    def print_detailed_statistics(self):
        """
        Prints detailed statistics for each feature, including mean, median, variance, and standard deviation.
        """
        features = self.features.T
        print("Detailed Statistics for Each Feature:")
        for i in range(features.shape[1]):
            feature_data = features[:, i]
            mean = np.mean(feature_data)
            median = np.median(feature_data)
            variance = np.var(feature_data)
            std_dev = np.std(feature_data)
            min_val = np.min(feature_data)
            max_val = np.max(feature_data)
            
            print(f"Feature {i+1}:")
            print(f"  Mean: {mean:.3f}")
            print(f"  Median: {median:.3f}")
            print(f"  Variance: {variance:.3f}")
            print(f"  Standard Deviation: {std_dev:.3f}")
            print(f"  Min: {min_val:.3f}")
            print(f"  Max: {max_val:.3f}")

   

    def summarize(self):
        features = self.features.T
        num_features = features.shape[1]
        num_samples = len(self.labels)
        num_genuine = np.sum(self.labels == 1)
        num_fake = np.sum(self.labels == 0)
        print("Riepilogo del dataset:")
        print(f"Numero di feature per sample: {num_features}")
        print(f"Numero totale di elementi (samples): {num_samples}")
        print(f"Numero di impronte genuine (1): {num_genuine}")
        print(f"Numero di impronte false (0): {num_fake}")

    def summarize_sets(self):
        if self.train_features is None or self.test_features is None:
            raise ValueError("I dati non sono stati ancora divisi in set di addestramento e test")
        num_train_samples = len(self.train_labels)
        num_test_samples = len(self.test_labels)
        num_train_genuine = np.sum(self.train_labels == 1)
        num_train_fake = np.sum(self.train_labels == 0)
        num_test_genuine = np.sum(self.test_labels == 1)
        num_test_fake = np.sum(self.test_labels == 0)
        print("Riepilogo dei set di addestramento e test:")
        print(f"Training set: {num_train_samples} samples (Genuine: {num_train_genuine}, Fake: {num_train_fake})")
        print(f"Test set: {num_test_samples} samples (Genuine: {num_test_genuine}, Fake: {num_test_fake})")

    

    








