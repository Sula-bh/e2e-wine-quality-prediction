from wineQPredictor import logger
from wineQPredictor.config.configuration import ConfigurationManager
from wineQPredictor.pipeline.stage_01_data_ingestion import (
    DataIngestionTrainingPipeline,
)
from wineQPredictor.pipeline.stage_02_data_validation import (
    DataValidationTrainingPipeline,
)
from wineQPredictor.pipeline.stage_03_data_transformation import (
    DataTransformationTrainingPipeline,
)
from wineQPredictor.pipeline.stage_04_model_trainer import (
    ModelTrainerTrainingPipeline,
)
from wineQPredictor.pipeline.stage_05_model_evaluation import (
    ModelEvaluationTrainingPipeline,
)

stages = [
    ("Data Ingestion", DataIngestionTrainingPipeline),
    ("Data Validation", DataValidationTrainingPipeline),
    ("Data Transformation", DataTransformationTrainingPipeline),
    ("Model Trainer", ModelTrainerTrainingPipeline),
    ("Model Evaluation", ModelEvaluationTrainingPipeline),
]

config_manager = ConfigurationManager()

for stage_name, pipeline_cls in stages:
    try:
        logger.info(f">>>>>> Stage {stage_name} started <<<<<<")

        pipeline = pipeline_cls(config_manager)
        pipeline.main()

        logger.info(
            f">>>>>> Stage {stage_name} completed <<<<<<\n\n"
        )

    except Exception as e:
        logger.exception(e)
        raise