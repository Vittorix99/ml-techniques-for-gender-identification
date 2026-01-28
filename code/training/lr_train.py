import numpy as np
from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset
from models.logreg.lr import LR
from models.logreg.qlr import QLR
from constants import *
from graphics.bayes_plots import *
import copy
from training.k_fold import k_fold_validation_scores
def lr_train(train_data:Dataset, test_data:Dataset, app_point, pca=False, pt = None ,  use_pweights=False,description=None):

    if pca is not True: 
        print("Training LR")
        if description is not None:
            print(f"{description}")
        for l in lambda_range:

           
            model = LR(copy.deepcopy(train_data), copy.deepcopy(test_data),p1=app_point[0], Cfn=app_point[1], Cfp= app_point[2],  pca=pca, lambd=l, use_weighted=use_pweights)
            model.fit()
            scores=  model.compute_llr()
            file_save = Model.name_file(model, pca=False, m= None, params={"prior_w":model.eff_prior if use_pweights else None,   "lambda": l,   })
            model.save_data(scores, file_save, isTrain= True)

        
            print("========================================")
            print("Lambda: ", l)
            model.compute_DCF_and_min_DCF(app_point)
            print("========================================")
        dcf_plots_wrapper(model, pca=False, m=None, is_train=True)
    


    
   

def qlr_train(train_data, test_data, app_point, pca=False, Cfn=None, Cfp=None, use_pweights= False, description= None): 
 
    if pca is not True: 
        print("Training QLR")
        if description is not None:
            print(f"{description}")
        for l in lambda_range:
            model = QLR(copy.deepcopy(train_data), copy.deepcopy(test_data), pca=pca, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=l, use_weighted=use_pweights)
            model.fit()
            scores=  model.compute_llr()
            file_save = Model.name_file(model, pca=False, m= None,params={"prior_w":model.eff_prior if use_pweights else None,   "lambda": l,  }, )
            model.save_data(scores, file_save, isTrain = True)
            print("========================================")
            print("Lambda: ", l)
            model.compute_DCF_and_min_DCF(app_point)
            print("========================================")
        dcf_plots_wrapper(model, pca=False, m=None, is_train=True)


def lr_bayes_plot(train_dataset, test_dataset, prior, is_train=True):
    lr = QLR(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], lambd=BEST_LAMBDA, use_weighted=False)
    file_lr_scores = Model.name_file(lr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA})
    scores_lr,_ = lr.load_data(file_lr_scores)
    plot_bayes_error(scores_lr, test_dataset.labels, f"Bayes_Error_No_Calibr_{file_lr_scores}", )

def lr_calibration(train_dataset, test_dataset, prior, is_train=True):
    lr = QLR(train_dataset, test_dataset, pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2], lambd=BEST_LAMBDA, use_weighted=False)
    file_lr_scores = Model.name_file(lr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA})
    scores_lr,labels = lr.load_data(file_lr_scores)
    for p_weight in APP_POINTS:
        scores_calibrated, labels_calibrated = k_fold_validation_scores( scores_lr.reshape(1, -1), test_dataset.labels, pw=p_weight, )

        file_lr_scores_calibrated = Model.name_file(lr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA, "calibrated": p_weight[0]})
        lr.save_data(scores_calibrated, file_lr_scores_calibrated,labels=labels_calibrated, isTrain= True)


        actDcf, minDcf= compute_DCF_and_min_DCF(scores_calibrated, labels_calibrated, prior)

        print("========================================")
        print("QLR Calibration")
        print("Calibration with prior_weight ", p_weight)
        print("App point: ", prior)
        print("Min DCF: ", minDcf)
        print("Act DCF: ", actDcf)
        print("========================================")
        title = f"Calibration_{file_lr_scores}_LR_prior_{p_weight}"
        plot_bayes_error(scores_calibrated, labels_calibrated, f"Bayes_Error_Calibr_{title}", )

    


