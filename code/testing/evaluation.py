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

import copy




def evaluation_best_models(train_dataset, test_dataset,  eval_dataset, app_point):




    gmm_diagonal = GMMDiagonal(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS_C0, iterations_C1=BEST_ITERATIONS_C1)
    qlr = QLR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=BEST_LAMBDA, use_weighted=False)
    radial_svm = RadialSvm(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=BEST_C_VALUE, gamma=BEST_GAMMA)
    labels = test_dataset.labels
    
    gmm_diagonal.fit()
    scores_gmm = gmm_diagonal.compute_llr()
    gmm_name = Model.name_file(gmm_diagonal, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1})
    gmm_diagonal.save_data(scores_gmm,gmm_name, labels=labels, isTrain=True)

    qlr.fit()
    scores_qlr = qlr.compute_llr()
    qlr_name = Model.name_file(qlr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA})
    qlr.save_data(scores_qlr, qlr_name, labels, )

    radial_svm.fit()
    scores_svm = radial_svm.compute_llr()
    radial_svm_name = Model.name_file(radial_svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA})
    radial_svm.save_data(scores_svm, radial_svm_name,  labels, )
    
    
    
    eval_scores_svm = radial_svm.compute_llr(copy.deepcopy(eval_dataset.features))
    radial_svm.save_data(eval_scores_svm, radial_svm_name, eval_dataset.labels, isTrain=False)

    eval_scores_gmm = gmm_diagonal.compute_llr(copy.deepcopy(eval_dataset.features))
    gmm_diagonal.save_data(eval_scores_gmm, gmm_name, labels=eval_dataset.labels, isTrain=False)
    
    eval_scores_qlr = qlr.compute_llr(copy.deepcopy(eval_dataset.features))
    qlr.save_data(eval_scores_qlr, qlr_name, labels=eval_dataset.labels, isTrain=False)

    labels_eval = eval_dataset.labels

    eval_calibrated_gmm =  eval_calibration(v_row(scores_gmm), v_row(eval_scores_gmm), labels, labels_eval, BEST_CAL_GMMDIAG)
    eval_calibrated_qlr= eval_calibration(v_row(scores_qlr), v_row(eval_scores_qlr), labels, labels_eval, BEST_CAL_QLR)
    eval_calibrated_radial = eval_calibration(v_row(scores_svm), v_row(eval_scores_svm), labels, labels_eval, BEST_CAL_RADIAL)

    eval_calibrated_gmm_name = Model.name_file(gmm_diagonal, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1, "calibrated":BEST_CAL_GMMDIAG[0]})
    eval_calibrated_qlr_name = Model.name_file(qlr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA, "calibrated":BEST_CAL_QLR[0]})
    eval_calibrated_radial_name = Model.name_file(radial_svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA, "calibrated":BEST_CAL_RADIAL[0]})

    gmm_diagonal.save_data(eval_calibrated_gmm, eval_calibrated_gmm_name, labels=labels_eval, isTrain=False)
    qlr.save_data(eval_calibrated_qlr, eval_calibrated_qlr_name, labels_eval, isTrain=False)
    radial_svm.save_data(eval_calibrated_radial, eval_calibrated_radial_name, labels_eval, isTrain=False)


    print("========================================")
    print(f"The best models for the given application point {app_point}")
    print("Radial SVM with the following parameters:")
    print(f"C: {BEST_C_VALUE}, gamma: {BEST_GAMMA}")
    print("Quadratic Logistic Regression with the following parameters:")
    print(f"Lambda: {BEST_LAMBDA}")
    print("GMM Diagonal with the following parameters:")
    print(f"Components C0: {2**BEST_ITERATIONS_C0}, Components C1: {2**BEST_ITERATIONS_C1}")
    print("Best calibration parameters")
    print("GMM Diagonal: ", BEST_CAL_GMMDIAG)
    print("QLR: ", BEST_CAL_QLR)
    print("Radial SVM: ", BEST_CAL_RADIAL)
    print("The Best Fusion is the following:")
    print("Fusion GMM, QLR, SVM with the following parameters:")
    print(f"LR calibration: {BEST_FUSION_CAL}")
    print("========================================")




    print("========================================")
    print("Evaluation Best Models")
    print("App point: ", app_point)
    print("========================================")
    actDcf, minDcf = compute_DCF_and_min_DCF(eval_calibrated_gmm, labels_eval, app_point)    
    print("GMM Diagonal")
    print("MinDcf: ", minDcf)
    print("ActDcf: ", actDcf)
    print("========================================")
    actDcf, minDcf = compute_DCF_and_min_DCF(eval_calibrated_qlr, labels_eval, app_point)
    print("QLR")
    print("MinDcf: ", minDcf)
    print("ActDcf: ", actDcf)
    print("========================================")
    actDcf, minDcf = compute_DCF_and_min_DCF(eval_calibrated_radial, labels_eval, app_point)
    print("Radial SVM")
    print("MinDcf: ", minDcf)
    print("ActDcf: ", actDcf)
    print("========================================")

def evaluate_fusion(train_dataset, test_dataset, eval_dataset, app_point,):
    print("Fusion Evaluation")
    qlr = QLR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=BEST_LAMBDA, use_weighted=False)
    file_qlr_scores = Model.name_file(qlr, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA, "calibrated":BEST_CAL_QLR[0] })
    scores_qlr,labels1 = qlr.load_data(file_qlr_scores)
    
    eval_scores_qlr, labels_eval1 = qlr.load_data(file_qlr_scores, isTrain=False)

    radial_svm = RadialSvm(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=BEST_C_VALUE, gamma=BEST_GAMMA)
    file_svm_scores = Model.name_file(radial_svm, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA, "calibrated":BEST_CAL_RADIAL[0]})
    scores_svm, labels2 = radial_svm.load_data(file_svm_scores)
    
    eval_scores_svm, labels_eval2 = radial_svm.load_data(file_svm_scores, isTrain=False)




    gmmdiag = GMMDiagonal(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS, iterations_C1=BEST_ITERATIONS)
    file_gmmdiag_scores = Model.name_file(gmmdiag, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1, "calibrated":BEST_CAL_GMMDIAG[0]})
    scores_gmmdiag, labels3 = gmmdiag.load_data(file_gmmdiag_scores)
    eval_scores_gmmdiag, labels_eval3 = gmmdiag.load_data(file_gmmdiag_scores, isTrain=False)

    if  np.array_equal(labels1, labels2) and np.array_equal(labels2, labels3):

        #Fusion GMM, QLR, SVM
        print("========================================")
        print("Fusion GMM, QLR, SVM")
        
        scores = np.array(np.vstack([ scores_qlr, scores_svm, scores_gmmdiag]))
        eval_scores = np.array(np.vstack([ eval_scores_qlr, eval_scores_svm, eval_scores_gmmdiag]))
        labels = labels1
        labels_eval = labels_eval1
        model = LR(Dataset(features=scores ,labels=labels), Dataset(features=eval_scores, labels=labels_eval), p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)
        


        model.fit()
        scores_fusion1 = model.compute_llr()

        name_file = Model.name_file(model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_QLR_SVM"})
        model.save_data(scores_fusion1, name_file, labels_eval, isTrain=False)



        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion1, labels_eval, app_point)

        
        print("App point: ", app_point)
        print("LR calibration: ", BEST_FUSION_CAL)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")

        #Fusion GMM, QLR
        print("========================================")
        print("Fusion GMM, QLR")
        scores = np.array(np.vstack([ scores_qlr, scores_gmmdiag]))
        eval_scores = np.array(np.vstack([ eval_scores_qlr, eval_scores_gmmdiag]))
        model = LR(Dataset(features=scores ,labels=labels), Dataset(features=eval_scores, labels=labels_eval), p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)

        model.fit()
        scores_fusion2 = model.compute_llr()

        name_file = Model.name_file(model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_QLR"})
        model.save_data(scores_fusion2, name_file, labels_eval, isTrain=False)



        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion2, labels_eval, app_point)
        print("App point: ", app_point)
        print("LR calibration: ", BEST_FUSION_CAL)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")

        #Fusion GMM, SVM
        print("========================================")
        print("Fusion GMM, SVM")
        scores = np.array(np.vstack([ scores_svm, scores_gmmdiag]))
        eval_scores = np.array(np.vstack([ eval_scores_svm, eval_scores_gmmdiag]))
        model = LR(Dataset(features=scores ,labels=labels), Dataset(features=eval_scores, labels=labels_eval), p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)

        model.fit()
        scores_fusion3 = model.compute_llr()

        name_file = Model.name_file(model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_SVM"})
        model.save_data(scores_fusion3, name_file, labels_eval, isTrain=False)

        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion3, labels_eval, app_point)
        print("App point: ", app_point)
        print("LR calibration: ", BEST_FUSION_CAL)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")

        #Fusion QLR, SVM
        print("========================================")
        print("Fusion QLR, SVM")
        scores = np.array(np.vstack([ scores_qlr, scores_svm]))
        eval_scores = np.array(np.vstack([ eval_scores_qlr, eval_scores_svm]))

        model = LR(Dataset(features=scores ,labels=labels), Dataset(features=eval_scores, labels=labels_eval), p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)

        model.fit()
        scores_fusion4 = model.compute_llr()
        actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion4, labels_eval, app_point)
        name_file = Model.name_file(model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"QLR_SVM"})
        model.save_data(scores_fusion4, name_file, labels_eval, isTrain=False)

        print("App point: ", app_point)
        print("LR calibration: ", BEST_FUSION_CAL)
        print("MinDcf: ", minDcf)
        print("ActDcf: ", actDcf)
        print("========================================")
    else:
        print("Labels are not equal")
        return None
    







def eval_calibration(scores_sys, eval_scores, labels, labels_eval,  p_weight):
    model = LR(Dataset(features=scores_sys ,labels=labels), Dataset(features=eval_scores, labels=labels_eval), p1=p_weight[0], Cfn=p_weight[1], Cfp=p_weight[2], lambd=0, use_weighted= True)
    model.fit()
    scores_calibrated = model.compute_llr()
   
   
    return scores_calibrated




def plot_bayes_plot_final(train_dataset, test_dataset, app_point,):
    gmm_model = GMMDiagonal(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], alpha=0.1, psi=0.01, iterations_C0=BEST_ITERATIONS_C0, iterations_C1=BEST_ITERATIONS_C1)
    qlr_model = QLR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=BEST_LAMBDA, use_weighted=False)
    radial_svm_model = RadialSvm(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], K=1.0, C=BEST_C_VALUE, gamma=BEST_GAMMA)
    lr_model = LR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=app_point[0], Cfn=app_point[1], Cfp=app_point[2], lambd=0, use_weighted= True)


    gmm_name = Model.name_file(gmm_model, pca=False, m=None, params={"components_C0":2**BEST_ITERATIONS_C0, "components_C1":2**BEST_ITERATIONS_C1, "calibrated":BEST_CAL_GMMDIAG[0]})
    qlr_name = Model.name_file(qlr_model, pca=False, m=None, params={"prior_w":None, "lambda": BEST_LAMBDA, "calibrated":BEST_CAL_QLR[0]})
    radial_svm_name = Model.name_file(radial_svm_model, pca=False, m=None, params={"C": BEST_C_VALUE, "gamma": BEST_GAMMA , "calibrated":BEST_CAL_RADIAL[0]})
    fusion_gmm_qlr_svm = Model.name_file(lr_model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_QLR_SVM", })
    

    scores_gmm, labels = gmm_model.load_data(gmm_name, isTrain=False)
    scores_qlr, labels = qlr_model.load_data(qlr_name, isTrain=False)
    scores_svm, labels = radial_svm_model.load_data(radial_svm_name, isTrain=False)
    scores_fusion1, labels = lr_model.load_data(fusion_gmm_qlr_svm, isTrain=False)
    model_scores = {
        "GMM": scores_gmm,
        "QLR": scores_qlr,
        "Radial SVM": scores_svm,
        "GMM+QLR+SVM": scores_fusion1
    }

    plot_bayes_error_more_models(model_scores, labels, f"Bayes_Error_Evaluation_ALL_Models", )




def evaluation_delivered_system(train_dataset, test_dataset, app_point):
   
    lr_model = LR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)
    
  
    fusion_gmm_qlr_svm = Model.name_file(lr_model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_QLR_SVM"})
    scores_fusion1, labels = lr_model.load_data(fusion_gmm_qlr_svm, isTrain=False)
    actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion1, labels, app_point)
    print("========================================")
    print("Evaluation Delivered System")
    print("App point: ", app_point)
    print("LR calibration: ", BEST_FUSION_CAL)
    print("MinDcf: ", minDcf)
    print("ActDcf: ", actDcf)
    print("========================================")
    plot_bayes_error_more_models({"GMM+QLR+SVM": scores_fusion1}, labels, f"Bayes_Error_Evaluation_Delivered_System", )

    
def evaluation_delivered_system2(train_dataset, test_dataset, app_point):
   
    lr_model = LR(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=BEST_FUSION_CAL[0], Cfn=BEST_FUSION_CAL[1], Cfp=BEST_FUSION_CAL[2], lambd=0, use_weighted= True)
    
  
    fusion_gmm_svm = Model.name_file(lr_model, pca=False, m=None, params={"prior_w":BEST_FUSION_CAL, "lambda": 0, "fusion":"GMM_SVM"})
    scores_fusion1, labels = lr_model.load_data(fusion_gmm_svm, isTrain=False)
    actDcf, minDcf = compute_DCF_and_min_DCF(scores_fusion1, labels, app_point)
    print("========================================")
    print("Evaluation Delivered System")
    print("App point: ", app_point)
    print("LR calibration: ", BEST_FUSION_CAL)
    print("MinDcf: ", minDcf)
    print("ActDcf: ", actDcf)
    print("========================================")
    plot_bayes_error_more_models({"GMM+SVM": scores_fusion1}, labels, f"Bayes_Error_Evaluation", )


