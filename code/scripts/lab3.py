from dataset.dataset import Dataset 
from graphics.dataset_plots import *
from preprocessing.pca import Pca
from constants import *
from preprocessing.lda import Lda
from utils.utils import *
from utils.validation import *
from utils.gaussian import *
from models.gaussian.mvg import MVG
from models.gaussian.tied_gaussian import *
from models.gaussian.nbg import NBG
from models.lda_classifier import LdaClassifier
from graphics.bayes_plots import *
from training.lr_train import *
from training.svm_train import *
from training.gmm_train import *
from training.fusion import *
from testing.evaluation import *
from testing.comparison import *
from training.lda_train import *


def lab3():
  
    # Caricamento e suddivisione dei dati

    dataset = Dataset('data/trainData.txt')
    train_dataset, test_dataset = dataset.split_db_2to1()


    # Caricamento e suddivisione dei dati
    dataset.load_data()

    # Creazione dell'oggetto pca
    pca = Pca(dataset,N_COMPONENTS)
    dataset_pca = pca.transform()

    plot_pca_histograms(dataset_pca)

    lda = Lda(dataset, N_CLASSES-1)
    lda.transform()


    plot_lda_histogram(lda)    

    lda_train(train_dataset, test_dataset)



