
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



def lab2():
    dataset = Dataset('data/trainData.txt')
    eval_dataset = Dataset('data/evalData.txt')

    # Caricamento e suddivisione dei dati
    dataset.load_data()

    dataset.summarize()
    dataset.print_detailed_statistics()

    plot_histograms(dataset)
    plot_scatter_plots(dataset)
