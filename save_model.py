import bentoml
from pycaret.classification import load_model

model = load_model('iris_model')
bentoml.sklearn.save_model("iris_model", model)