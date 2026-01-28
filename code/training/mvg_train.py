

from constants import *
from models.gaussian.mvg import MVG
from models.gaussian.nbg import NBG
from models.gaussian.tied_gaussian import TiedMVG
from graphics.dataset_plots import *

from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset
from utils.validation import *
import copy
import pandas as pd
from graphics.bayes_plots import *

def error_rate_gaussians(train_dataset:Dataset, test_dataset:Dataset, p1,):
    

    mvg = MVG(train_dataset, test_dataset,p1=p1, Cfn=1, Cfp=1) 
    mvg.fit()
    mvg.compute_llr()
    mvg.predict_trivial()

    error_rate = compute_error_rate(mvg.predictions, test_dataset.labels)
    print("Error rate on test set with MVG", error_rate, "%")

    tmvg = TiedMVG(train_dataset, test_dataset,p1=p1, Cfn=1, Cfp=1)
    tmvg.fit()
    tmvg.compute_llr()
    tmvg.predict_trivial()

    error_rate2 = compute_error_rate(tmvg.predictions, test_dataset.labels)
    print("Error rate on test set with TMVG", error_rate2, "%")


    nbg = NBG(train_dataset, test_dataset,p1=p1, Cfn=1, Cfp=1)
    nbg.fit()
    nbg.compute_llr()
    nbg.predict_trivial()
    error_rate3 = compute_error_rate(nbg.predictions, test_dataset.labels)

    print("Error rate on test set with NBG", error_rate3, "%")

    df0 = pd.DataFrame(mvg.cov_matrix[0])
    df1 = pd.DataFrame(mvg.cov_matrix[1])
    print("=========================================================")
    print("Covariance matrix for class 0")
    print(df0)
    print("=========================================================")
    print("Covariance matrix for class 1")
    print(df1)
    print("=========================================================")
def plot_cov_matrixes (dataset):
    cov_matrixes = compute_covariance_matrices_for_classes(dataset.features, dataset.labels)
    plot_heatmaps(dataset.features, dataset.labels, cov_matrix=cov_matrixes)
        


def error_rate_gaussian_without_features_5_6(dataset, p1):
    reduced_dataset = Dataset(features=dataset.features[0:4, :], labels=dataset.labels)
    train_dataset_reduced, test_dataset_reduced = reduced_dataset.split_db_2to1()

    print("=========================================================")
    print("Make classification without feature 5 6")

    mvg2 = MVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    mvg2.fit()
    mvg2.compute_llr()
    mvg2.predict_trivial()
    error = compute_error_rate( mvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with MVG", error, "%")

    tmvg2 = TiedMVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    tmvg2.fit()
    tmvg2.compute_llr()
    tmvg2.predict_trivial()
    error_rate2 = compute_error_rate( tmvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with Tied MVG", error_rate2, "%")

    nbg2 = NBG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    nbg2.fit()
    nbg2.compute_llr()
    nbg2.predict_trivial()
    error_rate3 = compute_error_rate( nbg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with NBG", error_rate3, "%")

def error_rate_gaussian_with_features_1_2(dataset, p1):
    reduced_dataset = Dataset(features=dataset.features[0:2, :], labels=dataset.labels)
    train_dataset_reduced, test_dataset_reduced = reduced_dataset.split_db_2to1()

    print("=========================================================")
    print("Reduce Dataset Statistics Features 1 2")
    reduced_dataset.print_detailed_statistics()
    print("=========================================================")

    print("Make classification with features 1 2")

    mvg2 = MVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    mvg2.fit()
    mvg2.compute_llr()
    mvg2.predict_trivial()
    error = compute_error_rate( mvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with MVG", error, "%")

    tmvg2 = TiedMVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    tmvg2.fit()
    tmvg2.compute_llr()
    tmvg2.predict_trivial()
    error_rate2 = compute_error_rate( tmvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with Tied MVG", error_rate2, "%")

    nbg2 = NBG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    nbg2.fit()
    nbg2.compute_llr()
    nbg2.predict_trivial()
    error_rate3 = compute_error_rate( nbg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with NBG", error_rate3, "%")

def error_rate_gaussian_with_features_3_4(dataset, p1):
    reduced_dataset = Dataset(features=dataset.features[2:4, :], labels=dataset.labels)
    train_dataset_reduced, test_dataset_reduced = reduced_dataset.split_db_2to1()


    print("=========================================================")
    print("Reduce Dataset Statistics Features 3 4")
    reduced_dataset.print_detailed_statistics()
    print("=========================================================")

    print("Make classification with features 3 4")

    mvg2 = MVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    mvg2.fit()
    mvg2.compute_llr()
    mvg2.predict_trivial()
    error = compute_error_rate( mvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with MVG", error, "%")

    tmvg2 = TiedMVG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    tmvg2.fit()
    tmvg2.compute_llr()
    tmvg2.predict_trivial()
    error_rate2 = compute_error_rate( tmvg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with Tied MVG", error_rate2, "%")

    nbg2 = NBG(train_dataset_reduced, test_dataset_reduced, p1=p1, Cfn=1, Cfp=1)
    nbg2.fit()
    nbg2.compute_llr()
    nbg2.predict_trivial()
    error_rate3 = compute_error_rate( nbg2.predictions, test_dataset_reduced.labels)
    print("Error rate on test set with NBG", error_rate3, "%")



def error_rate_gaussian_pca(train_dataset, test_dataset, p1):
    print("=========================================================")
    for i in range(1, N_COMPONENTS+1):
    

        mvg = MVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset),pca=True,p1=0.5, Cfn=1, Cfp=1)
        mvg.fit_pca(i)
        mvg.compute_llr()
        predictions=mvg.predict_trivial()
        error = compute_error_rate( predictions, test_dataset.labels)
        print(f"Error rate on test set with MVG + PCA {i}-> error:", error, "%")
    print("=========================================================")
    for i in range(1, N_COMPONENTS+1):

        tmvg = TiedMVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset),pca=True,p1=0.5, Cfn=1, Cfp=1)
        tmvg.fit_pca(i)
        tmvg.compute_llr()
        predictions=tmvg.predict_trivial()
        error = compute_error_rate( predictions, test_dataset.labels)
        print(f"Error rate on test set with TMVG + PCA {i}-> error:", error, "%")
    print("=========================================================")
    for i in range(1, N_COMPONENTS+1):

        nbg = NBG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=True,p1=0.5, Cfn=1, Cfp=1)
        nbg.fit_pca(i)
        nbg.compute_llr()
        predictions=nbg.predict_trivial()
        error = compute_error_rate( predictions, test_dataset.labels)
        print(f"Error rate on test set with NBG + PCA {i}-> error:", error, "%")

def train_gaussian(train_dataset, test_dataset):
    for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1), (0.5,1,9), (0.5,9,1)]:

        mvg = MVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
        mvg.fit()
        scores = mvg.compute_llr()
        mvg.save_data(scores, Model.name_file(mvg))
        mvg.compute_DCF_and_min_DCF()
    
    print("=========================================================")
    for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1), (0.5,1,9), (0.5,9,1)]:

        tmvg = TiedMVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
        tmvg.fit()
        scores = tmvg.compute_llr()
        tmvg.save_data(scores, Model.name_file(tmvg))


        tmvg.compute_DCF_and_min_DCF()
    print("=========================================================")    
    for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1), (0.5,1,9), (0.5,9,1)]:

        nbg = NBG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=False, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
        nbg.fit()
        scores = nbg.compute_llr()
        nbg.save_data(scores, Model.name_file(nbg))
        nbg.compute_DCF_and_min_DCF()

    print("=========================================================")


def train_gaussian_pca(train_dataset, test_dataset):
    best_mindcf_for_prior_mvg = {
        (0.5,1,1): float('inf'),
        (0.1,1,1): float('inf'),
        (0.9,1,1): float('inf'),
    }
    best_configuration_mvg = {
        (0.5,1,1): None,
        (0.1,1,1): None,
        (0.9,1,1): None,
    }
    print("=========================================================")

    for m in range(1,N_COMPONENTS+1):
        print(f"Pca with m={m}:")
        for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1)]:

            
            mvg = MVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=True, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
            mvg.fit_pca(m)
            scores_mvg= mvg.compute_llr()
            mvg.save_data(scores_mvg,Model.name_file(mvg,pca=True, m=m))



            act_dcf, min_dcf= mvg.compute_DCF_and_min_DCF()
            if min_dcf < best_mindcf_for_prior_mvg[prior]:
                best_mindcf_for_prior_mvg[prior] = min_dcf
                best_configuration_mvg[prior] = Model.name_file(mvg,pca=True, m=m)

        
        

        
    print("=========================================================")
    best_mindcf_for_prior_tmvg = {
        (0.5,1,1): float('inf'),
        (0.1,1,1): float('inf'),
        (0.9,1,1): float('inf'),
    }
    best_configuration_tmvg = {
        (0.5,1,1): None,
        (0.1,1,1): None,
        (0.9,1,1): None,
    }

    for m in range(1,N_COMPONENTS+1):
        print(f"Pca with m={m}:")
        for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1),]:

            
            tmvg = TiedMVG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=True, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
            tmvg.fit_pca(m)
            scores_tmvg = tmvg.compute_llr()
            tmvg.save_data(scores_tmvg, Model.name_file(tmvg,pca=True, m=m))
            act_dcf, min_dcf= tmvg.compute_DCF_and_min_DCF()
            if min_dcf < best_mindcf_for_prior_tmvg[prior]:
                best_mindcf_for_prior_tmvg[prior] = min_dcf
                best_configuration_tmvg[prior] = Model.name_file(tmvg,pca=True, m=m)
        

        
    print("=========================================================")
    best_mindcf_for_prior_nbg = {
        (0.5,1,1): float('inf'),
        (0.1,1,1): float('inf'),
        (0.9,1,1): float('inf'),
    }
    best_configuration_nbg = {
        (0.5,1,1): None,
        (0.1,1,1): None,
        (0.9,1,1): None,
    }

    for m in range(1,N_COMPONENTS+1):
        print(f"Pca with m={m}:")
        for prior in [(0.5,1,1), (0.9, 1, 1), (0.1, 1, 1)]:


            
            nbg = NBG(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=True, p1=prior[0], Cfn=prior[1], Cfp=prior[2])
            nbg.fit_pca(m)
            scores_nbg= nbg.compute_llr()
            nbg.save_data(scores_nbg,Model.name_file(nbg,pca=True, m=m))

            act_dcf, min_dcf= nbg.compute_DCF_and_min_DCF()
            if min_dcf < best_mindcf_for_prior_nbg[prior]:
                best_mindcf_for_prior_nbg[prior] = min_dcf
                best_configuration_nbg[prior] = Model.name_file(nbg,pca=True, m=m)
            
    print("=========================================================")

    print("Best configuration for MVG")
    for prior, conf in best_configuration_mvg.items():
        print(f"Prior: {prior} -> {conf}")
        print(f"MinDCF: {best_mindcf_for_prior_mvg[prior]}")
    print("=========================================================")   
    print("Best configuration for TMVG")
    for prior, conf in best_configuration_tmvg.items():
        print(f"Prior: {prior} -> {conf}")
        print(f"MinDCF: {best_mindcf_for_prior_tmvg[prior]}")
    print("=========================================================")
    print("Best configuration for NBG")
    for prior, conf in best_configuration_nbg.items():
        print(f"Prior: {prior} -> {conf}")
        print(f"MinDCF: {best_mindcf_for_prior_nbg[prior]}")
    print("=========================================================") 

def bayes_error_gaussian(train_dataset, test_dataset):
    configurations = [(0.5, 1, 1), (0.9, 1, 1), (0.1, 1, 1)]
    mvg = MVG(train_dataset, test_dataset, pca=False, )
    file_mvg_scores = Model.name_file(mvg)
    scores_mvg = mvg.load_data(file_mvg_scores)
    plot_bayes_error(scores_mvg[0], test_dataset.labels, f"Bayes_Error_No_Calibr_{file_mvg_scores}",)
    

    tmvg = TiedMVG(train_dataset, test_dataset, pca=False,)
    file_tmvg_scores = Model.name_file(tmvg)
    scores_tmvg = tmvg.load_data(file_tmvg_scores)
    plot_bayes_error(scores_tmvg[0], test_dataset.labels, f"Bayes_Error_No_Calibr_{file_tmvg_scores}", )


    nbg = NBG(train_dataset, test_dataset, pca=False, )
    file_nbg_scores = Model.name_file(nbg)
    scores_nbg = nbg.load_data(file_nbg_scores)
    plot_bayes_error(scores_nbg[0], test_dataset.labels, f"Bayes_Error_No_Calibr_{file_nbg_scores}",)

