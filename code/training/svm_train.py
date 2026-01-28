import numpy as np
from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset
from models.svm.poly_svm import PolySvm
from models.svm.svm import SVM
from models.svm.radial_svm import RadialSvm
from training.k_fold import k_fold_validation_scores    

from constants import *
from graphics.bayes_plots import *
import copy

def svm_train(train_data:Dataset, test_data:Dataset, app_point, description= None):


            print("Training SVM")
            if description is not None:
                print(f"{description}")

            for c in c_range:

                model = SVM(copy.deepcopy(train_data), copy.deepcopy(test_data), p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=c)
                model.fit()
                scores=  model.compute_llr()
                file_save = Model.name_file(model, pca=False, m= None, params={"C": c})
                model.save_data(scores, file_save, isTrain= True)

            
                print("========================================")
                print("C value ", c)
                model.compute_DCF_and_min_DCF(app_point)
                print("========================================")
            dcf_plots_wrapper(model, pca=False, m=None, is_train=True)

def poly_train(train_data:Dataset, test_data:Dataset, app_point,description= None):
            d = 2
            c=1
            
            print("Training PolySVM")
            if description is not None:
                print(f"{description}")
            for c_value in c_range:
              
                    model = PolySvm(copy.deepcopy(train_data), copy.deepcopy(test_data), p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=c_value,)
                    model.fit()
                    scores = model.compute_llr()
                    file_save = Model.name_file(model, pca=False, m=None, params={"C": c_value, })
                    model.save_data(scores, file_save, isTrain=True)
                    print("========================================")
                    print("C value ", c_value)
                    model.compute_DCF_and_min_DCF(app_point)
                    print("========================================")
            
            dcf_plots_wrapper(model, pca=False, m=None, is_train=True)


def radial_train(train_data:Dataset, test_data:Dataset, app_point, description= None):
            
        print("Training RadialSVM")
        if description is not None:
            print(f"{description}")
        for gamma in gamma_range:  
            for c_value in c_range_2:
              
                    model = RadialSvm(copy.deepcopy(train_data), copy.deepcopy(test_data), p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=c_value, gamma=gamma)
                    model.fit()
                    scores = model.compute_llr()
                    file_save = Model.name_file(model, pca=False, m=None, params={"C": c_value, "gamma": gamma})
                    model.save_data(scores, file_save, isTrain=True)
                    print("========================================")
                    print("C value ", c_value)
                    model.compute_DCF_and_min_DCF(app_point)
                    print("========================================")
            
        dcf_plots_wrapper(model, pca=False, m=None, is_train=True)

def svm_bayes_plot(train_dataset, test_dataset, prior, is_train=True):
        svm = RadialSvm(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], K=1.0,  C=BEST_C_VALUE, gamma=BEST_GAMMA)
        file_svm_scores = Model.name_file(svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA})
        scores_svm,_ = svm.load_data(file_svm_scores)
        plot_bayes_error(scores_svm, test_dataset.labels, f"Bayes_Error_No_Calibr_{file_svm_scores}", )


def svm_calibration(train_dataset, test_dataset, prior, is_train=True):
        svm = RadialSvm(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], K=1.0,  C=BEST_C_VALUE, gamma=BEST_GAMMA)
        file_svm_scores = Model.name_file(svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA})
        scores_svm, labels = svm.load_data(file_svm_scores)
        for p_weight in APP_POINTS:
                scores_calibrated, labels_calibrated = k_fold_validation_scores( scores_svm.reshape(1, -1), labels, pw=p_weight, )
                file_svm_scores_calibrated = Model.name_file(svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA, "calibrated": p_weight[0]})
                svm.save_data(scores_calibrated, file_svm_scores_calibrated, labels_calibrated, )
                actDcf, minDcf= compute_DCF_and_min_DCF(scores_calibrated, labels_calibrated, prior)
                print("========================================")
                print("RadialBasedSVM Calibration")
                print("Calibration with prior_weight ", p_weight)
                print("App point: ", prior)
                print("Min DCF: ", minDcf)
                print("Act DCF: ", actDcf)
                print("========================================")
                title = f"Calibration_{file_svm_scores}_LR_prior_{p_weight}"
                plot_bayes_error(scores_calibrated, labels_calibrated, f"Bayes_Error_Calibr_{title}",)
            
                



        






