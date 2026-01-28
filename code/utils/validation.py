
import numpy as np


def compute_treshold_accuracy(predictions, labels,):

    return (predictions == labels).sum() / len(labels) * 100
def compute_error_rate(predictions, labels):
    return (predictions != labels).sum() / len(labels)* 100


def compute_min_DCF(llr, L, pi, C_fp, C_fn):
    
    tres = np.array(llr).ravel()
    tres.sort()
    np.concatenate([np.array([-np.inf]),tres, np.array([np.inf])])
    DCF = []
    for (idx, t) in enumerate(tres):
       DCF.append(compute_act_DCF(llr, L, pi, C_fp, C_fn, th=t))
    
    return np.array(DCF).min()

def assign_labels(scores, pi, Cfn, Cfp, th=None):
    if th is None:
        th = -np.log(pi * Cfn) + np.log((1 - pi) * Cfp)
    P = scores > th
    return np.int32(P)    


def compute_DCF_conf_mat(conf_mat, pi, C_fp, C_fn):
    FNR = conf_mat[0][1] / (conf_mat[0][1] + conf_mat[1][1])
    FPR = conf_mat[1][0] / (conf_mat[1][0] + conf_mat[0][0])
    return (pi * C_fn * FNR + (1 - pi) * C_fp * FPR)/(min([pi * C_fn, (1 - pi) * C_fp]))




def confusion_matrix_binary(Lpred, LTE):
    C = np.zeros((2, 2))
    C[0, 0] = ((Lpred == 0) * (LTE == 0)).sum()
    C[0, 1] = ((Lpred == 0) * (LTE == 1)).sum()
    C[1, 0] = ((Lpred == 1) * (LTE == 0)).sum()
    C[1, 1] = ((Lpred == 1) * (LTE == 1)).sum()
    return C



def compute_act_DCF(scores, labels, pi, Cfp, Cfn, th=None):
    Pred = assign_labels(scores, pi, Cfn, Cfp, th=th)
    CM = confusion_matrix_binary(Pred, labels)
    return compute_normalized_emp_Bayes(CM, pi, Cfn, Cfp)


def compute_emp_Bayes_binary(CM, pi, Cfn, Cfp):
    fnr = CM[0, 1] / (CM[0, 1] + CM[1, 1])
    fpr = CM[1, 0] / (CM[0, 0] + CM[1, 0])
    return pi * Cfn * fnr + (1 - pi) * Cfp * fpr

def compute_normalized_emp_Bayes(CM, pi, Cfn, Cfp):
    empBayes = compute_emp_Bayes_binary(CM, pi, Cfn, Cfp)
    return empBayes / min(pi * Cfn, (1 - pi) * Cfp)


def compute_DCF_and_min_DCF(scores, labels, app_point):
    pi = app_point[0]
    Cfn = app_point[1]
    Cfp = app_point[2]
    min_dcf = compute_min_DCF(scores, labels, pi, Cfp, Cfn)
    

    act_dcf = compute_act_DCF(scores, labels, pi, Cfp, Cfn)
    return act_dcf, min_dcf