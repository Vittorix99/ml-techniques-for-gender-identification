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
from training.mvg_train import *

def lab5_6():
    dataset = Dataset('data/trainData.txt')
    train_dataset, test_dataset = dataset.split_db_2to1()
    p1 = 0.5
    Cfn = 1
    Cfp = 1

    error_rate_gaussians(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), p1)
    plot_cov_matrixes(copy.deepcopy(dataset))
    error_rate_gaussian_without_features_5_6(copy.deepcopy(dataset), p1)
    error_rate_gaussian_with_features_1_2(copy.deepcopy(dataset), p1)
    error_rate_gaussian_with_features_3_4(copy.deepcopy(dataset), p1)
    error_rate_gaussian_pca(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), p1)

    for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1), (0.5,1,9), (0.5,9,1)]:
        effective_prior = (prior[0]*prior[1])/(prior[0]*prior[1]+(1-prior[0])*prior[2])
        print(f"For Application ({prior[0]}, {prior[1]}, {prior[2]}) Effective prior: {effective_prior}")


    train_gaussian(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset),)
    train_gaussian_pca(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset))

    bayes_error_gaussian(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset),)