"""Model serving utilities."""

class ModelServer:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None

    def load(self):
        from src.models.model_utils import load_model
        self.model = load_model(self.model_path)

    def predict(self, X):
        if self.model is None:
            self.load()
        return self.model.predict(X)
