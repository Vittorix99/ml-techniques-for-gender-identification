import numpy as np
from constants import *
from models.gmm.gmm_diag import GMMDiagonal
from models.gmm.gmm import GMM
from models.model import Model
from utils.utils import *
from utils.validation import *
import copy
from models.logreg.qlr import QLR
from models.svm.radial_svm import RadialSvm
from models.logreg.lr import LR
from graphics.bayes_plots import plot_bayes_error_more_models


def gmm_comparison(train_dataset, test_dataset, evaluation_dataset, app_point):

    labels = evaluation_dataset.labels
    for i_C0 in range(1, ITERATIONS+1):
        for i_C1 in range(1, ITERATIONS+1):
            gmm_diag = GMMDiagonal(train_dataset, test_dataset, pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=i_C0, iterations_C1=i_C1)
            gmm_diag.fit()
            scores = gmm_diag.compute_llr(evaluation_dataset.features)
            file_scores = Model.name_file(gmm_diag, pca=False, m=None, params={"components_C0":2**i_C0, "components_C1":2**i_C1})
            gmm_diag.save_data(scores, file_scores, labels, isTrain=False)
            actDcf, minDcf = compute_DCF_and_min_DCF(scores, labels, app_point)
            print("========================================")
            print("GMM Diagonal")
            print("App point: ", app_point)
            print("Components C0: ", 2**i_C0)
            print("Components C1: ", 2**i_C1)
            print("MinDcf: ", minDcf)
            print("========================================")
    for i_C0 in range(1, ITERATIONS+1):
        for i_C1 in range(1, ITERATIONS+1):
            gmm = GMM(train_dataset, test_dataset, pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=i_C0, iterations_C1=i_C1)
            gmm.fit()
            scores = gmm.compute_llr(evaluation_dataset.features)
            file_scores = Model.name_file(gmm, pca=False, m=None, params={"components_C0":2**i_C0, "components_C1":2**i_C1})
            gmm.save_data(scores, file_scores, labels, isTrain=False)
            actDcf, minDcf = compute_DCF_and_min_DCF(scores, labels, app_point)
            print("========================================")
            print("GMM")
            print("App point: ", app_point)
            print("Components C0: ", 2**i_C0)
            print("Components C1: ", 2**i_C1)
            print("MinDcf: ", minDcf)
            print("========================================")
    

def plot_bayes_error_best_models(train_dataset, test_dataset, app_point):
    gmm_model = GMMDiagonal(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS_C0, iterations_C1=BEST_ITERATIONS_C1)
    qlr_model = QLR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=BEST_LAMBDA, use_weighted=False)
    radial_svm_model = RadialSvm(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=BEST_C_VALUE, gamma=BEST_GAMMA)


    gmm_name = Model.name_file(gmm_model, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1, })
    qlr_name = Model.name_file(qlr_model, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA, })
    radial_svm_name = Model.name_file(radial_svm_model, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA , })
    

    scores_gmm, labels = gmm_model.load_data(gmm_name, isTrain=True)
    scores_qlr, labels = qlr_model.load_data(qlr_name, isTrain=True)
    scores_svm, labels = radial_svm_model.load_data(radial_svm_name, isTrain=True)
    model_scores = {
        "GMM Diagonal": scores_gmm,
        "QLR": scores_qlr,
        "Radial SVM": scores_svm,
    }

    plot_bayes_error_more_models(model_scores, labels, f"Bayes_Error_Training_Best_Models_", )
    

