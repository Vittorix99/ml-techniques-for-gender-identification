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


def lab11():
    dataset = Dataset('data/trainData.txt')
    eval_dataset = Dataset('data/evalData.txt')

    train_dataset, test_dataset = dataset.split_db_2to1()
    app_point = (0.1, 1, 1)
    #Training Calibration

    lr_calibration(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=True, )

    svm_calibration(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=True, )

    gmm_calibration(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=True, )


    #Fusion
    fusion(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=True,p_w=(0.5,1,1), plot=True )
    fusion(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=False,p_w=(0.1,1,1) , plot=True )
    fusion(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, is_train=False,p_w=(0.9,1,1), plot=True  )

    #Evaluation
    evaluation_best_models(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), copy.deepcopy(eval_dataset), app_point, )
    evaluate_fusion(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), copy.deepcopy(eval_dataset), app_point,  )
    evaluation_delivered_system(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, )

    plot_bayes_plot_final(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), app_point, )
    gmm_comparison (copy.deepcopy(train_dataset), copy.deepcopy(test_dataset),copy.deepcopy(eval_dataset) ,app_point, )