from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset
from models.logreg.lr import LR
from constants import *
from graphics.bayes_plots import *
import copy
from models.gmm.gmm_diag import GMMDiagonal
from models.logreg.qlr import QLR
from models.svm.radial_svm import RadialSvm
from training.k_fold import k_fold_validation_scores






def fusion(train_dataset,test_dataset, app_point, is_train=True, p_w= (0.5,1,1), plot=False, ):
    print("Fusion")


    qlr = QLR(train_dataset, test_dataset, pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=BEST_LAMBDA, use_weighted=True)
    file_qlr_scores = Model.name_file(qlr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA,  })
    scores_qlr,labels1 = qlr.load_data(file_qlr_scores)

    radial_svm = RadialSvm(train_dataset, test_dataset, pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=BEST_C_VALUE, gamma=BEST_GAMMA)
    file_svm_scores = Model.name_file(radial_svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA})
    scores_svm, labels2 = radial_svm.load_data(file_svm_scores)

    gmmdiag = GMMDiagonal(train_dataset, test_dataset, pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS, iterations_C1=BEST_ITERATIONS)
    file_gmmdiag_scores = Model.name_file(gmmdiag, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1})
    scores_gmmdiag, labels3 = gmmdiag.load_data(file_gmmdiag_scores)

    if  np.array_equal(labels1, labels2) and np.array_equal(labels2, labels3):

        #Fusion GMM, QLR, SVM
        scores = np.array(np.vstack([ scores_qlr, scores_svm, scores_gmmdiag]))
        labels = labels1
        scores_fusion1, labels_fusion1=  k_fold_validation_scores(scores, labels, K=5, seed=27, pw=p_w)
        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion1, labels_fusion1, app_point,)
        print("========================================")
        print("Fusion GMM, QLR, SVM")
        print("App point: ", app_point)
        print("LR calibration: ", p_w)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")
        if plot:
            plot_bayes_error(scores_fusion1, labels_fusion1, f"Bayes_Error_Fusion_GMM_QLR_SVM_LR_prior_{p_w}", )

        #Fusion GMM, QLR
        scores = np.array(np.vstack([ scores_qlr, scores_gmmdiag]))
        scores_fusion2, labels_fusion2=  k_fold_validation_scores(scores, labels, K=5, seed=27, pw=p_w)
        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion2, labels_fusion2, app_point,)
        print("========================================")
        print("Fusion GMM, QLR")
        print("LR calibration: ", p_w)

        print("App point: ", app_point)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")
        if plot:
            plot_bayes_error(scores_fusion2, labels_fusion2, f"Bayes_Error_Fusion_GMM_QLR_LR_{p_w}", )

        #Fusion GMM, SVM
        scores = np.array(np.vstack([ scores_svm, scores_gmmdiag]))
        scores_fusion3, labels_fusion3=  k_fold_validation_scores(scores, labels, K=5, seed=27, pw=p_w)
        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion3, labels_fusion3, app_point,)
        print("========================================")
        print("Fusion GMM, SVM")
        print("LR calibration: ", p_w)

        print("App point: ", app_point)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")
        if plot:
            plot_bayes_error(scores_fusion3, labels_fusion3, f"Bayes_Error_Fusion_GMM_SVM_LR_{p_w}", )

        #Fusion QLR, SVM
        scores = np.array(np.vstack([ scores_qlr, scores_svm]))
        scores_fusion4, labels_fusion4=  k_fold_validation_scores(scores, labels, K=5, seed=2, pw=p_w)
        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion4, labels_fusion4, app_point,)
        print("========================================")
        print("Fusion QLR, SVM")
        print("LR calibration: ", p_w)

        print("App point: ", app_point)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")
        if plot:
            plot_bayes_error(scores_fusion4, labels_fusion4, f"Bayes_Error_Fusion_QLR_SVM_LR_{p_w}", )












    else:
        print("Labels are not equal")
        raise ValueError("Labels are not equal")    











    
    
   
