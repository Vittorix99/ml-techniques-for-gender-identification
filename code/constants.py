import numpy as np
DATA_DIR = "./data"
FIGURES_DIR = "./figures"
FIGURES_DIR_DATASET = f"{FIGURES_DIR}/dataset"
MODELS_DIR = "./models"
lambda_range = np.logspace(-4, 2, 13)
c_range = np.logspace(-5, 0, 11)
c_range_2 = np.logspace(-3, 2, 11)

SPLIT_SEED = 42
SPLIT_TEST_SIZE = 2/3
SPLIT_VAL_SIZE = 0.2
N_COMPONENTS = 6
N_CLASSES = 2
REDUCED_DATASET= 50
gamma_range = [np.exp(-4), np.exp(-3), np.exp(-2), np.exp(-1),]
eps_ll = 1e-6
BEST_LAMBDA = 10**(-1.5)
BEST_ITERATIONS = 3
BEST_C_VALUE = 10**(1.5)
BEST_GAMMA = np.exp(-2)
APP_POINTS = [ (0.5, 1, 1), (0.1,1,1), (0.9,1,1)]
BEST_N_COMPONENTS_C0 = 8
BEST_N_COMPONENTS_C1 = 32
BEST_ITERATIONS_C0 = 3
BEST_ITERATIONS_C1 = 5
BEST_FUSION_CAL = (0.1, 1, 1)
ITERATIONS = 5
BEST_CAL_QLR = (0.5,1,1)
BEST_CAL_GMMDIAG = (0.1,1,1)
BEST_CAL_RADIAL = (0.1,1,1)


