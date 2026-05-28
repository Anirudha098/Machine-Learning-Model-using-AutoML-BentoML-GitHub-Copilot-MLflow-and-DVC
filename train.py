from pycaret.datasets import get_data
from pycaret.classification import *

data = get_data('iris')

clf = setup(data, target='species')

best_model = compare_models()

save_model(best_model, 'iris_model')