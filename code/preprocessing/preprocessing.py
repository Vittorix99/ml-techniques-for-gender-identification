import enum

from abc import abstractmethod
from ML.utils import *



class Preprocessing(enum.Enum):
    PCA = 0
    LDA = 1
    ZSCORE = 2
    RAW = 3




class Preprocess :



    def __init__(self):
        self.M = None
        self.DataTrain = None
        self.LabelsTrain = None
        self.DataTest = None
        self. LabelsTest = None

    @abstractmethod
    def process(self):
            pass

    def set_attrs(self, dtr: np.ndarray, ltr: np.ndarray,  dte: np.ndarray = None,lte: np.ndarray= None):
            self.DataTrain = dtr
            self.LabelsTrain = ltr
            self.DataTest = dte
            self.LabelsTest = lte
            self.eigenvalues = None
            self.explained_variance = None
            self.num_classes = np.unique(self.LabelsTrain).size





class Pca(Preprocess):

      def __init__(self, m_eigenvecs:int):
            super().__init__()
            self.M = m_eigenvecs
       #m  è il numero di dimensioni dopo aver applicato la PCA
      def set_M(self, m):
           
           self.M = m

      def __compute_explained_variance(self):
           
           total_eigenvalue = np.sum(self.eigenvalues)

           self.explained_variance = self.eigenvalues/total_eigenvalue

           

      def process(self) -> tuple:
            
            mean = compute_mean(self.DataTrain)
            deviazione_standard = np.std(self.DataTrain)
            self.DataTrain = (self.DataTrain - mean)
            if self.DataTest is not None:
                self.DataTest = (self.DataTest - mean)
            
            c = compute_covariance_matrix(self.DataTrain)

            eigenValues , u = np.linalg.eigh(c)
            eigenValues = eigenValues[::-1][0:self.M]
            self.eigenvalues  = eigenValues
            p = u[:,::-1][:, 0:self.M] #seleziona in ordine decrescente i primi m autovettori della matrice u

            self.DataTrain = np.dot(p.T,self.DataTrain) #proietta il Data set nelle direzioni individuate dalla PCA

            if self.DataTest is not None:
                self.DataTest = np.dot(p.T,self.DataTest)
            
            
            self.__compute_explained_variance()
            return self.DataTrain, self.DataTest   

      def __str__(self):
        return "PCA_M_" + str(self.M)



            
class Lda(Preprocess):

      

      def __init__(self, m_eigen: int):
            super().__init__()
            self.M  = m_eigen
            self.Sw = None
            self.Sb = None


      
      def __computeSb(self):
            num_classes = np.unique(self.LabelsTrain).size
            mean = compute_mean(self.DataTrain)
            means_per_class = compute_mean_per_class(self.DataTrain, self.LabelsTrain)
            self.DataTrain =self.DataTrain-mean
            #calculate SB 
            Sb = np.zeros((self.DataTrain.shape[0], self.DataTrain.shape[0]))
            for c in range(num_classes):
                  mean_class = means_per_class[c]
                  n = sum(self.LabelsTrain == c)
                  Sb +=  n* (mean_class-mean).dot((mean_class-mean).T)


            Sb = (1 / self.DataTrain.shape[1]) * Sb
            self.Sb = Sb
      

      def __computeSw(self):
            num_classes = np.unique(self.LabelsTrain).size
            means_per_class = compute_mean_per_class(self.DataTrain, self.LabelsTrain)

            Sw = np.zeros((self.DataTrain.shape[0], self.DataTrain.shape[0]))

            for c in range(num_classes):
                  
                  mean_class = means_per_class[c]
                  Sw += (self.LabelsTrain == c).sum() * (1 / self.DataTrain[:, self.LabelsTrain == c].shape[1]) * \
                        (self.DataTrain[:, self.LabelsTrain == c] - mean_class).dot(
                        (self.DataTrain[:, self.LabelsTrain == c] - mean_class).T)
            Sw = (1 / self.DataTrain.shape[1]) * Sw
            self.Sw = Sw
            
      def __str__(self):
        return "LDA_M_" + str(self.M)
      def process(self) -> tuple:
            
           
            #Calcola autovettori e autovalori di Sw^-1*Sb
            self.__computeSb()
            self.__computeSw()
            _, eigen_vectors =  np.linalg.eigh(self.Sb, self.Sw)
            eigen_vectors = eigen_vectors[:, ::-1][:, 0:self.M]
            self.DataTrain = np.dot(eigen_vectors.T, self.DataTrain)

            if self.DataTest is not None:
                self.DataTest = np.dot(eigen_vectors.T, self.DataTest)
            return self.DataTrain, self.DataTest
      
      
class Zscore(Preprocess):

      def __init__(self):
                  super().__init__()
                  self.mean = None
                  self.deviation = None

      def process(self) -> tuple:
                  self.mean = compute_mean(self.DataTrain)
                  self.deviation = np.std(self.DataTrain)
                  self.DataTrain = (self.DataTrain - self.mean) / self.deviation
                  if self.DataTest is not None:
                        self.DataTest = (self.DataTest - self.mean) / self.deviation
                  return self.DataTrain, self.DataTest

      def __str__(self):
                  return "ZSCORE"
      
      




















                 
            




            






                  

                  


                  
                  

                  


            



     

      
        

      



                        