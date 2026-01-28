import matplotlib.pyplot as plt
import seaborn as sns
from constants import *
import numpy as np
from utils.gaussian import *
from utils.utils import *   
import scipy as sp




def plot_histograms(dataset):
    features = dataset.features  # Ogni colonna è un sample, ogni riga è una feature
    labels = dataset.labels
    feature_names = ['Feature 1', 'Feature 2', 'Feature 3', 'Feature 4', 'Feature 5', 'Feature 6']

    plt.figure(figsize=(12, 8))
    for i in range(features.shape[0]):  # Ciclo attraverso il numero di righe (features)
        plt.subplot(2, 3, i + 1)
        sns.histplot(data=features[i, labels == 1], color='blue', label='Genuine', kde=True, stat="density", linewidth=0)
        sns.histplot(data=features[i, labels == 0], color='red', label='Fake', kde=True, stat="density", linewidth=0)
        plt.title(feature_names[i])
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR_DATASET}/histograms.png')  # Assicurati che FIGURES_DIR_DATASET sia definito
    plt.show()
    plt.close()





def plot_scatter_plots(dataset):
    """
    Crea grafici di dispersione a coppie per le caratteristiche dell'oggetto dataset per osservare le relazioni
    tra di esse e come le classi sono distribuite l'una rispetto all’altra. Evita la creazione di grafici duplicati.

    Args:
    - dataset: oggetto Dataset che contiene `features` e `labels`.
    """
    features = dataset.features.T
    labels = dataset.labels
    num_features = features.shape[1]
    feature_names = [f'Feature {i + 1}' for i in range(num_features)]
    
    # Calcola il numero totale di subplot necessari senza duplicati
    num_plots = num_features * (num_features - 1) // 2
    # Imposta una griglia sufficientemente grande per ospitare tutti i subplot
    num_rows = (num_plots // 3) + (num_plots % 3 > 0)
    figsize = (15, 5 * num_rows)

    plt.figure(figsize=figsize)

    count = 1
    for i in range(num_features):
        for j in range(i + 1, num_features):  # j inizia da i + 1 per evitare duplicati
            plt.subplot(num_rows, 3, count)
            sns.scatterplot(x=features[:, i], y=features[:, j], hue=labels, style=labels,
                            palette={1: 'blue', 0: 'red'}, markers=['o', 'X'], alpha=0.5)
            plt.title(f'{feature_names[i]} vs {feature_names[j]}')
            plt.xlabel(feature_names[i])
            plt.ylabel(feature_names[j])
            count += 1

    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR_DATASET}/scatter_plots.png')
    plt.show()


def plot_pca_histograms(dataset):
    features = dataset.features  # Ora features è di shape (6, 6000)
    labels = dataset.labels
    # Aggiorna i nomi delle features per riflettere le componenti PCA
    feature_names = [f'PCA Component {i+1}' for i in range(features.shape[0])]

    plt.figure(figsize=(12, 8))
    for i in range(features.shape[0]):
        plt.subplot(2, 3, i + 1)  # Assumi 6 componenti PCA per ora, aggiusta secondo il numero reale
        # Accedi ai dati per componente: 'features[i, :]' seleziona tutti i samples per la i-esima componente
        sns.histplot(data=features[i, labels == 1], color='blue', label='Genuine', kde=True, stat="density", linewidth=0)
        sns.histplot(data=features[i, labels == 0], color='red', label='Fake', kde=True, stat="density", linewidth=0)
        plt.title(feature_names[i])
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR_DATASET}/pca_histograms.png')
    plt.show()
    plt.close()

def plot_lda_histogram(dataset):
    """
    Plot a histogram of the LDA-transformed features for two classes.
    
    Args:
    dataset (Dataset): The Dataset object containing the LDA-transformed features and labels.
    """
    features = dataset.projected_features  # Assumiamo che le features siano di shape (1, 6000)
    labels = dataset.labels
    feature_name = 'LDA Component 1'

    plt.figure(figsize=(8, 6))
    # Dato che abbiamo una sola direzione LDA, selezioniamo la prima riga delle features
    sns.histplot(data=features[0, labels == 1], color='blue', label='Genuine', kde=True, stat="density", linewidth=0)
    sns.histplot(data=features[0, labels == 0], color='red', label='Fake', kde=True, stat="density", linewidth=0)
    
    plt.title(feature_name)
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()

    plt.savefig(f'{FIGURES_DIR_DATASET}/lda_histogram.png')
    plt.show()
    plt.close()

def plot_gaussian_features(dataset):
    features = dataset.features
    labels = dataset.labels
    feature_names = ['Gaussian Feature 1', 'Gaussian Feature 2', 'Gaussian Feature 3',
                     'Gaussian Feature 4', 'Gaussian Feature 5', 'Gaussian Feature 6']
    
    
    
    plt.figure(figsize=(12, 8))
    colors = ['blue', 'red']  # Colori per Genuine e Fake

    plt.figure(figsize=(12, 8))
    for i in range(features.shape[0]):  # Ciclo attraverso il numero di righe (features)
        plt.subplot(2, 3, i + 1)
        sns.histplot(data=features[i, labels == 1], color='blue', label='Genuine', stat="density", linewidth=0)
        sns.histplot(data=features[i, labels == 0], color='red', label='Fake', stat="density", linewidth=0)

        mu_True , C_True = compute_mu_C(v_row(features[i, labels == 1]))
        mu_Fake , C_Fake = compute_mu_C(v_row(features[i, labels == 0]))

        y_True = np.exp(logpdf_GAU_ND_fast(v_row(features[i, labels == 1]), mu_True, C_True))
        y_Fake = np.exp(logpdf_GAU_ND_fast(v_row(features[i, labels == 0]), mu_Fake, C_Fake))
      
        plt.plot(features[i, labels == 1].ravel(), y_True, 'o', color='blue', markersize=1)
        plt.plot(features[i, labels == 0].ravel(), y_Fake, 'o', color='red', markersize=1)
        
        
        
                        


        plt.title(feature_names[i])
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

    plt.tight_layout()
    

        
    plt.savefig(f'{FIGURES_DIR_DATASET}/gaussianized_features.png')

    plt.show()
    plt.close()


def plot_heatmaps(D: np.ndarray, L: np.ndarray, cov_matrix):
        labels = {0: 'Fake', 1: 'True'}
        colors = {0: 'Reds', 1: 'Blues'}
        num_classes = np.unique(L).size

        
        for i in range(num_classes):
            corr = correlation_matrix(cov_matrix[i])

            descr = labels[i]
            color = colors[i]
            data_per_class = D[:, L == i]
            plt.figure()

            print("The correlation matrix is:")
            print(corr)
            sns.heatmap(corr, annot=True, cmap=color, xticklabels=np.arange(1, data_per_class.shape[0] + 1), 
                        yticklabels=np.arange(1, data_per_class.shape[0] + 1))
            plt.title('Heatmap of Pearson Correlation Coefficient for ' + descr)
            plt.savefig("figures/dataset/heatmaps_" + descr + ".png")
            plt.show()
            plt.close()

def correlation_matrix(cov_matrix):

    v = np.sqrt(np.diag(cov_matrix))
    outer_v = np.outer(v, v)
    correlation_matrix = cov_matrix / outer_v
    np.fill_diagonal(correlation_matrix, 1)
    return correlation_matrix

















