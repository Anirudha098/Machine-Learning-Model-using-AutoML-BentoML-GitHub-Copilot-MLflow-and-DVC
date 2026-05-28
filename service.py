import bentoml
import pandas as pd

model = bentoml.sklearn.get("iris_model:latest")

@bentoml.service
class IrisClassifier:

    @bentoml.api
    def predict(self, input_data: dict) -> dict:

        df = pd.DataFrame([input_data])

        prediction = model.load_model().predict(df)

        return {"prediction": str(prediction[0])}