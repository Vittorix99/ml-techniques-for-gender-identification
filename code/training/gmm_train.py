
import numpy as np
from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset

from constants import *
from graphics.bayes_plots import *
import copy
from models.gmm.gmm import GMM2
from models.gmm.gmm_diag import GMM

from models.gmm.gmm_diag import GMMDiagonal

from models.logreg.lr import LR
from training.k_fold import k_fold_validation_scores







def gmm_train(train_data:Dataset, test_data:Dataset, app_point, p1=None, Cfn=None, Cfp=None, alpha=0.1, psi= 0.01, itearations=5):

    for i_C0 in range(1, itearations+1):
        for i_C1 in range(1, itearations+1):
            print("Training GMM")
            model = GMM(copy.deepcopy(train_data), copy.deepcopy(test_data), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=alpha, psi=psi, iterations_C0=i_C0, iterations_C1=i_C1)
            model.fit()
            scores=  model.compute_llr()
            file_save = Model.name_file(model, pca=False, m= None, params={"components_C0":2**i_C0, "components_C1":2**i_C1 })
            model.save_data(scores, file_save, isTrain= True)
            print("========================================")
            print("Components C0: ", 2**i_C0, "Components C1: ", 2**i_C1)
            actDcf, minDcf= model.compute_DCF_and_min_DCF(app_point)
            print("========================================")

    


  
    


def gmm_diag_train(train_data:Dataset, test_data:Dataset, app_point, p1=None, Cfn=None, Cfp=None, alpha=0.1, psi= 0.01, itearations=5):
    

    for i_C0 in range(1, itearations+1):  
        for i_C1 in range(1, itearations+1):

            print("Training GMMDiagonal")
            model = GMMDiagonal(copy.deepcopy(train_data), copy.deepcopy(test_data), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=alpha, psi=psi, iterations_C0=i_C0, iterations_C1=i_C1)
            model.fit()
            scores=  model.compute_llr()
            file_save = Model.name_file(model, pca=False, m= None, params={"components_C0":2**i_C0, "components_C1":2**i_C1 })
            model.save_data(scores, file_save, isTrain= True)
            print("========================================")
            print("Components C0: ", 2**i_C0, "Components C1: ", 2**i_C1)
            actDcf, minDcf= model.compute_DCF_and_min_DCF(app_point)
            print("========================================")



def gmm_bayes_plot(train_dataset, test_dataset, prior, is_train=True, ):
    gmm = GMMDiagonal(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS_C0, iterations_C1=BEST_ITERATIONS_C1)
    file_gmm_scores = Model.name_file(gmm, pca=False, m=None, params={"components_C0": 2**BEST_ITERATIONS_C0, "components_C1": 2**BEST_ITERATIONS_C1})
    scores_gmm,_ = gmm.load_data(file_gmm_scores)
    plot_bayes_error(scores_gmm, test_dataset.labels, f"Bayes_Error_No_Calibr_{file_gmm_scores}",)


def gmm_calibration(train_dataset, test_dataset, prior, is_train=True, ):
    gmm = GMMDiagonal(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS_C0, iterations_C1=BEST_ITERATIONS_C1)
    file_gmm_scores = Model.name_file(gmm, pca=False, m=None, params={"components_C0": 2**BEST_ITERATIONS_C0, "components_C1": 2**BEST_ITERATIONS_C1})
    scores_gmm,labels = gmm.load_data(file_gmm_scores)
    for p_weight in APP_POINTS:
        scores_calibrated, labels_calibrated = k_fold_validation_scores( scores_gmm.reshape(1, -1),labels, pw=p_weight, )
        file_gmm_scores_calibrated = Model.name_file(gmm, pca=False, m=None, params={"components_C0": 2**BEST_ITERATIONS_C0, "components_C1": 2**BEST_ITERATIONS_C1, "calibrated":p_weight[0]})

        gmm.save_data(scores_calibrated, file_gmm_scores_calibrated, labels=labels_calibrated, )
        actDcf, minDcf= compute_DCF_and_min_DCF(scores_calibrated, labels_calibrated, prior)
        print("========================================")
        print("GMM Diagonal Calibrated")
        print("Calibration with prior_weight ", p_weight)
        print("App point: ", prior)
        print("Min DCF: ", minDcf)
        print("Act DCF: ", actDcf)
        print("========================================")
        title = f"Calibration_{file_gmm_scores}_LR_prior_{p_weight}"
        plot_bayes_error(scores_calibrated, labels_calibrated, f"Bayes_Error_Calibr_{title}", )


