from wineQPredictor.components.model_evaluation import ModelEvaluation


class ModelEvaluationTrainingPipeline:
    def __init__(self, config_manager):
        self.config = config_manager

    def main(self):
        model_evaluation_config = self.config.get_model_evaluation_config()

        model_evaluation = ModelEvaluation(config=model_evaluation_config)

        y_test, y_pred = model_evaluation.model_predict()

        model_evaluation.save_results(y_test, y_pred)