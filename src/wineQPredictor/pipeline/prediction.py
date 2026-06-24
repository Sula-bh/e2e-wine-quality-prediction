from pathlib import Path

from wineQPredictor.utils.common import load_bin


class PredictionPipeline:
    def __init__(self, model_path: Path):
        self.pipeline = load_bin(model_path)

    def predict(self, data):
        return self.pipeline.predict(data)