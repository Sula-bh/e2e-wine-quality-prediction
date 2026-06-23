from wineQPredictor.components.model_trainer import ModelTrainer


class ModelTrainerTrainingPipeline:
    def __init__(self, config_manager):
        self.config = config_manager

    def main(self):
        model_trainer_config = self.config.get_model_trainer_config()

        model_trainer = ModelTrainer(config=model_trainer_config)

        model_trainer.train_model()