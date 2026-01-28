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


def lab8():
    dataset = Dataset('data/trainData.txt')
    eval_dataset = Dataset('data/evalData.txt')

    train_dataset, test_dataset = dataset.split_db_2to1()   
    app_prior = (0.1, 1, 1)

    lr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=False, )
    qlr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=False)

    lr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=True, description="Weighted Version")
    qlr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=True, description="Weighted Version")

    train_dataset, test_dataset = dataset.split_db_2to1()
    train_dataset.reduce_set()
    lr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=False, description="Reduced Set")
    qlr_train(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_prior, pca = False, use_pweights=False, description="Reduced Set")


    train_dataset, test_dataset = dataset.split_db_2to1()
    center_dataset = copy.deepcopy(train_dataset)
    center_dataset.center_data()

    lr_train(copy.deepcopy(center_dataset), copy.deepcopy(center_dataset), app_prior, pca = False, use_pweights=False,description="Centered Data")
    qlr_train(copy.deepcopy(center_dataset), copy.deepcopy(center_dataset), app_prior, pca = False, use_pweights=False,description="Centered Data")

