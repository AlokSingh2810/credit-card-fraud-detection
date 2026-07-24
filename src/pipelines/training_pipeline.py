"""
Training Pipeline

This module controls the complete machine learning workflow
for Credit Card Fraud Detection.

Workflow:

1. Load configuration
2. Load dataset
3. Validate dataset
4. Preprocess data
5. Train models
6. Evaluate models
7. Save artifacts

Author:
    Alok Singh
"""


from typing import Any, Dict

from src.utils.config import ConfigLoader
from src.utils.logger import get_logger

from src.data.loader import DataLoader
from src.data.validator import DataValidator
from src.data.preprocessing import DataPreprocessor

from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator



logger = get_logger(__name__)




class TrainingPipeline:
    """
    Main training pipeline class.

    Handles complete execution flow
    of fraud detection model training.
    """


    def __init__(self) -> None:
        """
        Initialize training pipeline.
        """

        try:

            logger.info(
                "Initializing Training Pipeline"
            )


            self.config_loader = ConfigLoader()

            self.config = self.config_loader.get_all()


            logger.info(
                "Configuration loaded successfully"
            )


        except Exception as error:

            logger.exception(
                "Failed to initialize Training Pipeline"
            )

            raise error




    def get_config_value(
        self,
        *keys: str
    ) -> Any:
        """
        Safely fetch nested configuration values.

        Example:

        get_config_value(
            "data",
            "raw_data_path"
        )

        """

        value = self.config


        for key in keys:

            if key not in value:

                raise KeyError(
                    f"Missing configuration key: {key}"
                )

            value = value[key]


        return value




    def run_pipeline(self) -> None:
        """
        Execute complete training pipeline.
        """
        
        try:


            logger.info(
                "Starting training pipeline execution"
            )



            # ==================================================
            # STEP 1 : DATA LOADING
            # ==================================================


            logger.info(
                "Loading dataset"
            )


            dataset_path = self.get_config_value(
                "data",
                "raw_data_path"
            )


            logger.info(
                f"Dataset path: {dataset_path}"
            )


            data_loader = DataLoader(
                dataset_path
            )


            dataframe = data_loader.load_data()


            logger.info(
                f"Dataset loaded successfully. Shape: {dataframe.shape}"
            )





            # ==================================================
            # STEP 2 : DATA VALIDATION
            # ==================================================


            logger.info(
                "Starting data validation"
            )


            validator = DataValidator(
                dataframe=dataframe,
                config=self.config
            )


            validator.validate()


            logger.info(
                "Data validation completed successfully"
            )





            # ==================================================
            # STEP 3 : PREPROCESSING
            # ==================================================


            logger.info(
                "Starting preprocessing"
            )


            preprocessor = DataPreprocessor(
                dataframe=dataframe,
                config=self.config
            )


            (
                X_train,
                X_test,
                y_train,
                y_test,
            ) = preprocessor.process()



            logger.info(
                "Preprocessing completed successfully"
            )


            logger.info(
                f"Training data shape: {X_train.shape}"
            )


            logger.info(
                f"Testing data shape: {X_test.shape}"
            )






            # ==================================================
            # STEP 4 : MODEL TRAINING
            # ==================================================


            logger.info(
                "Starting model training"
            )



            trainer = ModelTrainer(
                config=self.config
            )


            best_model, training_results = trainer.train(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
            )

            logger.info(f"Trainer type: {type(trainer)}")
            logger.info(f"Trainer module: {trainer.__class__.__module__}")
            logger.info(f"Has train: {hasattr(trainer, 'train')}")
            logger.info(f"Train method: {trainer.train}")

            logger.info(
                "Model training completed"
            )





            # ==================================================
            # STEP 5 : MODEL EVALUATION
            # ==================================================


            logger.info(
                "Starting model evaluation"
            )



            evaluator = ModelEvaluator(
                config=self.config
            )



            evaluation_results = evaluator.evaluate()



            logger.info(
                "Evaluation completed successfully"
            )


            logger.info(
                f"Evaluation Results: {evaluation_results}"
            )





            # ==================================================
            # PIPELINE COMPLETE
            # ==================================================


            logger.info(
                "Training pipeline completed successfully"
            )



        except Exception as error:


            logger.exception(
                "Training pipeline failed"
            )


            raise error
        
# ==================================================
# Main
# ==================================================

def main():

    pipeline = TrainingPipeline()

    pipeline.run_pipeline()


if __name__ == "__main__":

    main()

    