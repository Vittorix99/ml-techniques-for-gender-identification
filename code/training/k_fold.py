
import numpy as np
from models.model import Model
from utils.utils import *
from dataset.dataset import Dataset
from models.logreg.lr import LR
from constants import *
from sklearn.model_selection import KFold
from itertools import compress


def k_fold_validation_scores1(scores, labels, K=5, seed=27, pw=(0.5, 1, 1)):
    np.random.seed(seed)
    num_samples = scores.shape[1]
    indices = np.arange(num_samples)
    np.random.shuffle(indices)

    shuffle_scores = scores[:, indices]
    shuffle_labels = labels[indices]

    scores_res = []
    labels_res = []

    # Create arrays to store the original order of test and train indices
    original_order_indices = np.argsort(indices)

    for idx in range(K):
        test_indices = indices[idx::K]
        train_indices = np.delete(indices, slice(idx, num_samples, K))

        test_scores = shuffle_scores[:, test_indices]
        test_labels = shuffle_labels[test_indices]
        train_scores = shuffle_scores[:, train_indices]
        train_labels = shuffle_labels[train_indices]

        model = LR(Dataset(features=train_scores, labels=train_labels), Dataset(features=test_scores, labels=test_labels), p1=pw[0], Cfn=pw[1], Cfp=pw[2], lambd=0, use_weighted=True)
        model.fit()
        fold_scores = model.compute_llr()
        scores_res.append(fold_scores.reshape(1, -1))  # Ensure scores are 1-dimensional
        labels_res.append(test_labels)

    pooled_scores = np.hstack(scores_res).reshape(-1)  # Ensure pooled scores are 1-dimensional
    pooled_labels = np.hstack(labels_res)

    # Restore the original order of the features and labels
    ordered_pooled_scores = np.empty_like(pooled_scores)
    ordered_pooled_labels = np.empty_like(pooled_labels)

    ordered_pooled_scores[original_order_indices] = pooled_scores
    ordered_pooled_labels[original_order_indices] = pooled_labels

    return ordered_pooled_scores, ordered_pooled_labels

def k_fold_validation_scores(scores, labels, K=5, seed=27, pw=(0.5, 1, 1)):
                D, L, idx = split_data(scores, labels, K, seed)
                mask = np.array([False for _ in range(K)])
                scores = np.zeros(labels.shape[0])
                n_folds = labels.shape[0] // K
                labels_training = labels[idx]

                 
                # Setting up the folder name

                for i in range(K):

                    mask[i] = True
                
                    DTE = np.array(list(compress(D, mask))).reshape(-1, D[0].shape[1])
                    DTR = np.hstack(np.array(list(compress(D, ~mask))))
                    LTE = np.array(list(compress(L, mask))).ravel()
                    LTR = np.hstack(np.array(list(compress(L, ~mask))))

                    # Apply Preprocessing Step on Data


                    # Apply the model selected for the pipe with training and save the score
                    model = LR(Dataset(features=DTR, labels=LTR), Dataset(features=DTE, labels=LTE), p1=pw[0], Cfn=pw[1], Cfp=pw[2], lambd=0, use_weighted=True)
                    model.fit()
                    fold_scores = model.compute_llr()
                    start_index = i * n_folds
                    end_index = (i + 1) * n_folds

                    if end_index - start_index == len(model.scores):
                        scores[start_index:end_index] = model.scores       



                    mask[i] = False
                model.scores = scores
                return model.scores, labels_training
            
def split_data( DTR, LTR, K=5, seed=27):
        """
        Splits the data into K folds.

        Parameters:
        DTR (array-like): The training data.
        LTR (array-like): The training labels.
        K (int): The number of folds.
        seed (int): The seed for the random generator.

        Returns:
        D (list): The list of the K folds of data.
        L (list): The list of the K folds of labels.
        idx (list): The list of the K folds of indices.
        """
        np.random.seed(seed)
        idx = np.random.permutation(DTR.shape[1])
        D = np.array_split(DTR[:, idx], K, axis=1)
        L = np.array_split(LTR[idx], K)
        return D, L, idx