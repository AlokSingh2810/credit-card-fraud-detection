"""
Main Entry Point

Starts the complete Credit Card Fraud Detection
training workflow.

Author:
    Alok Singh
"""
print("main.py started")
from src.utils.logger import get_logger
from src.pipelines.training_pipeline import TrainingPipeline

logger = get_logger(__name__)


def main() -> None:
    """
    Execute the complete ML pipeline.
    """

    try:

        logger.info("=" * 60)
        logger.info("Credit Card Fraud Detection Pipeline Started")
        logger.info("=" * 60)

        pipeline = TrainingPipeline()

        pipeline.run_pipeline()

        logger.info("=" * 60)
        logger.info("Pipeline completed successfully")
        logger.info("=" * 60)

    except Exception as error:

        logger.exception(
            "Pipeline execution failed"
        )

        raise


if __name__ == "__main__":
    main()