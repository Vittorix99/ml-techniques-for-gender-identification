
import numpy as np
import matplotlib.pyplot as plt
from utils.utils import *
from utils.validation import *
import seaborn as sns
import pandas as pd
from constants import *
from models.logreg.lr import LR
from models.logreg.qlr import QLR
from models.model import Model
from models.svm.svm import SVM
from models.svm.poly_svm import PolySvm
from models.svm.radial_svm import RadialSvm



def plot_bayes_error(score, labels, title=None, ):
    sns.set_theme(style="whitegrid")  # Set the aesthetic style of the plots

    # Prepare data
    score = score.ravel()
    n_points = 800
    eff_prior = np.linspace(-4, 4, n_points)
    dcf = np.zeros(n_points)
    min_dcf = np.zeros(n_points)
    
    for idx, prior_t in enumerate(eff_prior):
        pi = 1 / (1 + np.exp(-prior_t))
        dcf[idx] = compute_act_DCF(score, labels, pi, 1, 1)
        min_dcf[idx] = compute_min_DCF(score, labels, pi, 1, 1)
    
    # Create a DataFrame to facilitate plotting with seaborn
    data = np.vstack([eff_prior, dcf, min_dcf]).T
    df = pd.DataFrame(data, columns=["Effective Prior", "ACT-DCF", "MIN-DCF"])
    
    # Plot using seaborn
    plt.figure(figsize=(15, 10))
    plt.title(f"{title}")
    sns.lineplot(data=df, x="Effective Prior", y="ACT-DCF", label="ACT-DCF",color='blue' )
    sns.lineplot(data=df, x="Effective Prior", y="MIN-DCF", label="MIN-DCF",color='red' )
    
    plt.ylim([0, 1])
    plt.xlim([-4, 4])
    plt.ylabel("DCF")
    plt.xlabel("$log \\frac{ \\tilde{\pi}}{1-\\tilde{\pi}}$")
    plt.legend()
    
    # Save the plot
    plt.savefig(f"figures/models/bayes_plots/{title}.png")

    plt.show()
    plt.close()
    


def dcf_plots_wrapper(model, pca= False, m= None,is_train=True):

  
    app_point = [model.p1, model.Cfn, model.Cfp]
    if isinstance(model, LR) or isinstance(model, QLR):
        actDcfVec = []
        min_dcfVec = []

        range = lambda_range
        for l in range:
            params = {"prior_w": model.eff_prior if model.use_weighted else None, "lambda": l}
            name_file = Model.name_file(model, pca=False, m=None, params=params)
            scores, labels = model.load_data(name_file, is_train)
            actDcf, min_dcf,  = compute_DCF_and_min_DCF(scores,labels,app_point )
            actDcfVec.append(actDcf)
            min_dcfVec.append(min_dcf)
        plot_dcf(range, actDcfVec, min_dcfVec, model, app_point, params, pca, m, is_train)

    elif isinstance(model, RadialSvm):
        
        range = gamma_range
        gamma_actDcfVec = {}
        gamma_min_dcfVec = {}

        for gamma in range:
            actDcfVec = []
            min_dcfVec = []
            print("Gamma value =", gamma)    
            for c in c_range_2:
                params = { "C": c, "gamma": gamma}
                name_file = Model.name_file(model, pca=False, m=None, params=params)
                print("=============================")
                print("C = ", c)
                scores, labels = model.load_data(name_file, is_train)
                actDcf, min_dcf,  = compute_DCF_and_min_DCF(scores,labels,app_point )
                print("ActDcf = ", actDcf)
                print("Min_dcf = ", min_dcf)

                print("========================================")
                actDcfVec.append(actDcf)
                min_dcfVec.append(min_dcf)
            gamma_actDcfVec[gamma] = actDcfVec
            gamma_min_dcfVec[gamma] = min_dcfVec
        plot_radial_dcf(c_range_2, gamma_actDcfVec, gamma_min_dcfVec, model, app_point, params, pca, m, is_train, )
            





    elif isinstance(model, SVM):
        actDcfVec = []
        min_dcfVec = []

        range = c_range
        for c in range:
            params = {"C": c}
            name_file = Model.name_file(model, pca=False, m=None, params=params)
            scores, labels = model.load_data(name_file, is_train)
            actDcf, min_dcf,  = compute_DCF_and_min_DCF(scores,labels,app_point )
            actDcfVec.append(actDcf)
            min_dcfVec.append(min_dcf)
    


        plot_dcf(range, actDcfVec, min_dcfVec, model, app_point, params, pca, m, is_train)


def plot_radial_dcf(range_values, gamma_actDcfVec, gamma_min_dcfVec, model, app_point, params, pca=False, m=None, is_train=True):
    sns.set_theme(style="whitegrid")
    center = model.train_dataset.center
    reduced = model.train_dataset.reduced_dataset

    # Title components
    title = f"{str(model)} p1={app_point[0]}"
    if pca:
        title += f" PCA M={m}"
    if 'prior_w' in params and params['prior_w'] is not None:
        title += f" prior_w={params['prior_w']}"
    if center:
        title += " Centered Data"
    if reduced:
        title += " Reduced Data"

    # Plotting
    plt.figure(figsize=(15, 10))
    plt.title(title)
    plt.xlabel("C")
    plt.xscale('log')
    plt.ylabel("DCF")

    # Generating color maps
    blues = sns.color_palette("Blues", n_colors=len(gamma_actDcfVec))
    reds = sns.color_palette("Reds", n_colors=len(gamma_min_dcfVec))

    # Plot each gamma's actDCF with different shades of blue
    for i, gamma in enumerate(gamma_actDcfVec):
      
      sns.lineplot(x=range_values, y=gamma_actDcfVec[gamma], label=f"actDCF γ={gamma}", color=blues[i], linestyle='--')

# Plot dei DCF minimi per ogni gamma
    for i, gamma in enumerate(gamma_min_dcfVec):
      sns.lineplot(x=range_values, y=gamma_min_dcfVec[gamma], label=f"minDCF γ={gamma}", color=reds[i])

    plt.xlim(range_values[0], range_values[-1])
    plt.legend(title="Gamma Values")

    # Constructing the file name
    preprocess_descr = f"p1_{app_point[0]}_{model}"
    if "prior_w" in params:
        preprocess_descr += f"_prior_w_{params['prior_w']}"
    if pca:
        preprocess_descr += f"_PCA_M={m}"
    preprocess_descr = preprocess_descr.replace(" ", "")
    if center:
        preprocess_descr += "_centered"
    if reduced:
        preprocess_descr += "_reduced"    

    file_path = f"figures/models/{'train' if is_train else 'test'}/RadialSVM/{preprocess_descr}.png"
    
    plt.savefig(file_path)
    plt.show()
    plt.close()



def plot_bayes_error_more_models(models_scores, labels, title):
    sns.set_theme(style="whitegrid")
    n_points = 600
    eff_prior = np.linspace(-4, 4, n_points)
    
    plt.figure(figsize=(20, 12))
    plt.title(title)

    # Colors and styles for plotting
    colors = sns.color_palette("tab10", len(models_scores))
    line_styles = ['-', '--']  # Solid for ACT-DCF, dashed for MIN-DCF

    # To handle the plots without a full DataFrame, we iterate directly in the plotting loop
    for i, (model_name, scores) in enumerate(models_scores.items()):
        dcf = np.zeros(n_points)
        min_dcf = np.zeros(n_points)

        for idx, prior_t in enumerate(eff_prior):
            pi = 1 / (1 + np.exp(-prior_t))
            dcf[idx] = compute_act_DCF(scores, labels, pi, 1, 1)
            min_dcf[idx] = compute_min_DCF(scores, labels, pi, 1, 1)

        # Plotting ACT-DCF
        sns.lineplot(x=eff_prior, y=dcf, label=f"ACT-DCF {model_name}", color=colors[i], linestyle=line_styles[0])
        # Plotting MIN-DCF
        sns.lineplot(x=eff_prior, y=min_dcf, label=f"MIN-DCF {model_name}", color=colors[i], linestyle=line_styles[1])

    plt.ylim([0, 1])
    plt.xlim([-4, 4])
    plt.ylabel("DCF")
    plt.xlabel("$log \\frac{ \\tilde{\\pi}}{1-\\tilde{\\pi}}$")
    plt.legend(title='Model & Type', title_fontsize='13', fontsize='11')
    plt.savefig(f"figures/models/bayes_plots/{title}.png")
    plt.grid(True)

    plt.show()
    plt.close()

  

def plot_dcf(range_values, actDcfVec, min_dcfVec, model, app_point, params, pca=False, m=None, is_train=True):
    sns.set_theme(style="whitegrid")
    center = model.train_dataset.center
    reduced = model.train_dataset.reduced_dataset

    # Define colors
    act_dcf_color = 'blue'
    min_dcf_color = 'red'

    # Title components
    title = f"{str(model)} p1={app_point[0]}"
    if pca:
        title += f" PCA M={m}"
    if 'prior_w' in params and params['prior_w'] is not None:
        title += f" prior_w={params['prior_w']}"
    if center:
        title += " Centered Data"
    if reduced:
        title += " Reduced Data"

    

    

    # Extracting the x-axis label from params
    x_label = None
    for key in params:
        if key != "prior_w":
            x_label = key
            break

    # Extracting the x-axis values from range_values
    x_values = range_values

    # Plotting
    plt.figure()
    plt.title(title)
    plt.xlabel(f'${x_label}$')
    plt.xscale('log')
    plt.ylabel("DCF")

    sns.lineplot(x=x_values, y=actDcfVec, label="actDCF", color=act_dcf_color)
    sns.lineplot(x=x_values, y=min_dcfVec, label="minDCF", color=min_dcf_color)
    
    plt.xlim(x_values[0], x_values[-1])
    plt.legend()

    # Constructing the file name
    preprocess_descr = f"p1_{app_point[0]}_{model}"
    if "prior_w" in params:
        preprocess_descr += f"_prior_w_{params['prior_w']}"
    if pca:
        preprocess_descr += f"_PCA_M={m}"
    preprocess_descr = preprocess_descr.replace(" ", "")
    if center:
        preprocess_descr += "_centered"
    if reduced:
        preprocess_descr += "_reduced"    

    file_path = f"figures/models/{'train' if is_train else 'test'}/{str(model)}/{preprocess_descr}.png"
    
    plt.savefig(file_path)
    plt.show()
    plt.close()

    



      
     
        

        
    
    

    


    


       
    


