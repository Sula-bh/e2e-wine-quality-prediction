from wineQPredictor.components.model_trainer import ModelTrainer


class ModelTrainerTrainingPipeline:
    def __init__(self, config_manager):
        self.config = config_manager

    def main(self):
        model_trainer_config = self.config.get_model_trainer_config()

        model_trainer = ModelTrainer(config=model_trainer_config)

        train_x, train_y = model_trainer.load_data()

        preprocessor = model_trainer.load_preprocessor()

        pipeline = model_trainer.create_pipeline(preprocessor)

        trained_pipeline = model_trainer.train_pipeline(pipeline, train_x, train_y)
        
        model_trainer.save_pipeline(trained_pipeline)
