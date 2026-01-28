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


def lab10():
    dataset = Dataset('data/trainData.txt')
    eval_dataset = Dataset('data/evalData.txt')


    train_dataset, test_dataset = dataset.split_db_2to1()
    app_prior = (0.1, 1, 1)

    gmm_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior,)

    gmm_diag_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior,)

    gmm_bayes_plot(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, is_train=True,)

    lr_bayes_plot(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, is_train=True,)

    svm_bayes_plot(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, is_train=True,)