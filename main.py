from wineQPredictor import logger
from wineQPredictor.pipeline.stage_01_data_ingestion import (
    DataIngestionTrainingPipeline,
)
from wineQPredictor.pipeline.stage_02_data_validation import (
    DataValidationTrainingPipeline,
)
from wineQPredictor.pipeline.stage_03_data_transformation import (
    DataTransformationTrainingPipeline,
)

stages = [
    ("Data Ingestion", DataIngestionTrainingPipeline),
    ("Data Validation", DataValidationTrainingPipeline),
    ("Data Transformation", DataTransformationTrainingPipeline),
]

for stage_name, pipeline_cls in stages:
    try:
        logger.info(f">>>>>> Stage {stage_name} started <<<<<<")

        pipeline = pipeline_cls()
        pipeline.main()

        logger.info(
            f">>>>>> Stage {stage_name} completed <<<<<<\n\n"
        )

    except Exception as e:
        logger.exception(e)
        raise