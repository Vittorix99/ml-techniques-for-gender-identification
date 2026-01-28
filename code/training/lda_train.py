from models.lda_classifier import LdaClassifier
from utils.validation import compute_treshold_accuracy
from constants import *
from utils.utils import compute_error_rate
import copy



def lda_train(train_dataset, test_dataset):
    lda_classifier = LdaClassifier(train_dataset, test_dataset, pca=False)

    lda_classifier.fit()

    lda_classifier.compute_llr()

    predictions = lda_classifier.predict_mean_threshold()
    accuracy = compute_treshold_accuracy(predictions, test_dataset.labels)
    print("========================================")
    print("LDA classifier with mean treshold: ", lda_classifier.treshold_mean_dist)
    print(f"Accuracy on test set for LDA: {accuracy}%")
    print(f"Error rate for LDA:  {100-accuracy}%")
    print("========================================")






    predictions = lda_classifier.predict_best_treshold()
    accuracy = compute_treshold_accuracy(predictions, test_dataset.labels)
    print("========================================")
    print(f"LDA classifier with best treshold: {lda_classifier.best_treshold}")
    print(f"Accuracy on test set fo: {accuracy}%")
    print(f"Error rate for LDA:  {100-accuracy}%")
    print("========================================")


    for m in range(1,N_COMPONENTS+1):



        lda_classifier= LdaClassifier(copy.deepcopy(train_dataset), copy.deepcopy(test_dataset), pca=True)
        lda_classifier.fit_pca(m)
        lda_classifier.compute_llr()
        predictions = lda_classifier.predict_mean_threshold()




        



        accuracy = compute_treshold_accuracy(predictions, test_dataset.labels)
        print("Accuracy on test set with PCA;", m, " components: ", accuracy, "%")
        #compute error rate
        error_rate = compute_error_rate(predictions, test_dataset.labels)
        print("Error rate on test set with PCA;", m, " components: ", error_rate, "%")
