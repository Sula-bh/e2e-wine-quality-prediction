from wineQPredictor import logger
from wineQPredictor.pipeline.stage_01_data_ingestion import (
    DataIngestionTrainingPipeline,
)

stages = [
    ("Data Ingestion", DataIngestionTrainingPipeline),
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
        raise e