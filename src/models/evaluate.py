"""
Model Evaluation Module

Responsible for:
- Loading trained model
- Loading preprocessing pipeline
- Loading test dataset
- Generating predictions
- Calculating evaluation metrics
- Saving reports and visualizations

Author:
    Alok Singh
"""


from pathlib import Path
from typing import Any, Dict, Tuple
from datetime import datetime

import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    roc_curve
)


from src.utils.config import ConfigLoader
from src.utils.logger import get_logger



# -------------------------------------------------
# Logger
# -------------------------------------------------

logger = get_logger(__name__)




# -------------------------------------------------
# Model Evaluator
# -------------------------------------------------


class ModelEvaluator:
    """
    Handles evaluation of trained fraud detection model.
    """


    def __init__(self, config=None):

        if config is None:
            config = ConfigLoader().get_all()

        self.config = config
        """
        Initialize evaluator.
        """

        try:

            self.config = config


            # -------------------------------
            # Model Path
            # -------------------------------

            self.model_path = (
                Path(
                    self.config
                    .get("model", {})
                    .get("save_directory", "models")
                    
                )
                /
                self.config
                .get("model", {})
                .get("best_model_name", "best_model.pkl")
            )
        


            # -------------------------------
            # Preprocessor Path
            # -------------------------------

            self.preprocessing_path = (
                Path(
                    self.config
                    .get("model", {})
                    .get("save_directory","models"
                    )
                )
                /
                self.config
                .get("model", {})
                .get(
                   "preprocessing_pipeline",
                   "preprocessor.pkl"
                )
            )


            # -------------------------------
            # Test Data Paths
            # -------------------------------

            self.X_test_path = Path(

                self.config
                .get("paths", {})
                .get(
                    "X_test_path",
                    "data/processed/X_test.csv"
                )

            )


            self.y_test_path = Path(

                self.config
                .get("paths", {})
                .get(
                    "y_test_path",
                    "data/processed/y_test.csv"
                )

            )



            # -------------------------------
            # Output Directory
            # -------------------------------

            self.report_directory = Path(

                self.config
                .get("evaluation", {})
                .get(
                    "reports_directory",
                    "outputs"
                )

            )


            self.report_directory.mkdir(
                parents=True,
                exist_ok=True
            )


            logger.info(
                "Model evaluator initialized successfully"
            )


        except Exception as error:

            logger.exception(
                "Evaluator initialization failed"
            )

            raise error
        
    # -------------------------------------------------
    # Load Model
    # -------------------------------------------------

    def load_model(self) -> Any:
        """
        Load trained machine learning model.

        Returns:
            Trained model object
        """

        try:

            logger.info(
                "Loading trained model"
            )


            if not self.model_path.exists():

                raise FileNotFoundError(
                    f"Model not found: {self.model_path}"
                )


            model = joblib.load(
                self.model_path
            )


            logger.info(
                "Model loaded successfully"
            )


            return model



        except Exception as error:

            logger.exception(
                "Model loading failed"
            )

            raise error



    # -------------------------------------------------
    # Load Preprocessor
    # -------------------------------------------------

    def load_preprocessor(self) -> Any:
        """
        Load saved preprocessing pipeline.

        Returns:
            Preprocessing pipeline
        """

        try:

            logger.info(
                "Loading preprocessing pipeline"
            )


            if not self.preprocessing_path.exists():

                raise FileNotFoundError(
                    f"Preprocessor not found: "
                    f"{self.preprocessing_path}"
                )


            preprocessor = joblib.load(
                self.preprocessing_path
            )


            logger.info(
                "Preprocessor loaded successfully"
            )


            return preprocessor



        except Exception as error:

            logger.exception(
                "Preprocessor loading failed"
            )

            raise error



    # -------------------------------------------------
    # Load Test Dataset
    # -------------------------------------------------

    def prepare_data(
        self
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load unseen test dataset.

        Returns:
            X_test and y_test
        """

        try:

            logger.info(
                "Loading test dataset"
            )


            if not self.X_test_path.exists():

                raise FileNotFoundError(
                    f"Missing X_test file: "
                    f"{self.X_test_path}"
                )


            if not self.y_test_path.exists():

                raise FileNotFoundError(
                    f"Missing y_test file: "
                    f"{self.y_test_path}"
                )


            X_test = pd.read_csv(
                self.X_test_path
            )


            y_test = pd.read_csv(
                self.y_test_path
            )



            # Handle target column format

            if "Class" in y_test.columns:

                y_test = y_test["Class"]



            else:

                y_test = y_test.iloc[:,0]



            logger.info(
                f"Test feature shape: {X_test.shape}"
            )


            logger.info(
                f"Test target shape: {y_test.shape}"
            )


            return (
                X_test,
                y_test
            )



        except Exception as error:

            logger.exception(
                "Test data preparation failed"
            )

            raise error



    # -------------------------------------------------
    # Transform Data
    # -------------------------------------------------

    def transform_data(
        self,
        preprocessor: Any,
        X: pd.DataFrame
    ) -> Any:
        """
        Apply saved preprocessing pipeline.

        SMOTE is ignored during evaluation.

        Args:
            preprocessor:
                Saved preprocessing object

            X:
                Test dataframe


        Returns:
            Transformed test data
        """

        try:

            logger.info(
                "Applying preprocessing transformation"
            )


            # ---------------------------------------
            # Pipeline containing SMOTE
            # ---------------------------------------

            if hasattr(
                preprocessor,
                "named_steps"
            ):


                logger.info(
                    f"Pipeline steps: "
                    f"{list(preprocessor.named_steps.keys())}"
                )


                steps = (
                    preprocessor.named_steps
                )


                # Example:
                # imputer
                # scaler
                # smote


                if "preprocessor" in steps:


                    transformer = steps[
                        "preprocessor"
                    ]


                    X_processed = (
                        transformer
                        .transform(X)
                    )


                    logger.info(
                        "Transformer applied successfully"
                    )


                    return X_processed



            # ---------------------------------------
            # Normal Transformer
            # ---------------------------------------

            X_processed = (
                preprocessor
                .transform(X)
            )


            logger.info(
                "Preprocessing completed"
            )


            return X_processed



        except Exception as error:

            logger.exception(
                "Data transformation failed"
            )

            raise error



    # -------------------------------------------------
    # Prediction
    # -------------------------------------------------

    def predict(
        self,
        model: Any,
        preprocessor: Any,
        X: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions.

        Returns:
            predictions,
            probabilities
        """

        try:

            X_processed = self.transform_data(
                preprocessor,
                X
            )


            logger.info(
                "Generating predictions"
            )


            predictions = model.predict(
                X_processed
            )



            # ---------------------------------------
            # Probability Handling
            # ---------------------------------------

            if hasattr(
                model,
                "predict_proba"
            ):


                probabilities = (
                    model
                    .predict_proba(
                        X_processed
                    )[:,1]
                )


            else:

                probabilities = (
                    model
                    .decision_function(
                        X_processed
                    )
                )



            logger.info(
                "Prediction completed"
            )


            return (
                predictions,
                probabilities
            )



        except Exception as error:

            logger.exception(
                "Prediction generation failed"
            )

            raise error
        
    # -------------------------------------------------
    # Calculate Metrics
    # -------------------------------------------------

    def calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        probabilities: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate model evaluation metrics.

        Fraud detection focuses more on:
        - Precision
        - Recall
        - F1
        - PR-AUC

        Args:
            y_true:
                Actual labels

            y_pred:
                Predicted labels

            probabilities:
                Fraud probabilities

        Returns:
            Dictionary containing metrics
        """

        try:

            logger.info(
                "Calculating evaluation metrics"
            )


            # ---------------------------------------
            # ROC-AUC Safety
            # ---------------------------------------

            try:

                roc_auc = roc_auc_score(
                    y_true,
                    probabilities
                )


            except ValueError:

                logger.warning(
                    "ROC-AUC calculation failed"
                )

                roc_auc = 0.0



            # ---------------------------------------
            # PR-AUC
            # ---------------------------------------

            try:

                pr_auc = average_precision_score(
                    y_true,
                    probabilities
                )


            except ValueError:

                logger.warning(
                    "PR-AUC calculation failed"
                )

                pr_auc = 0.0



            metrics = {


                "accuracy":
                    accuracy_score(
                        y_true,
                        y_pred
                    ),



                "precision":
                    precision_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),



                "recall":
                    recall_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),



                "f1_score":
                    f1_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),



                "roc_auc":
                    roc_auc,



                "pr_auc":
                    pr_auc

            }



            logger.info(
                f"Metrics calculated: {metrics}"
            )


            return metrics



        except Exception as error:

            logger.exception(
                "Metric calculation failed"
            )

            raise error



    # -------------------------------------------------
    # Save Metrics
    # -------------------------------------------------

    def save_metrics(
        self,
        metrics: Dict[str, float]
    ) -> None:
        """
        Save evaluation metrics as JSON.
        """

        try:

            path = (
                self.report_directory /
                "metrics.json"
            )


            with open(
                path,
                "w"
            ) as file:


                json.dump(
                    metrics,
                    file,
                    indent=4
                )


            logger.info(
                f"Metrics saved: {path}"
            )



        except Exception as error:

            logger.exception(
                "Metrics saving failed"
            )

            raise error



    # -------------------------------------------------
    # Classification Report
    # -------------------------------------------------

    def save_classification_report(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray
    ) -> None:
        """
        Save detailed classification report.
        """

        try:

            logger.info(
                "Generating classification report"
            )


            report = classification_report(
                y_true,
                y_pred,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(
                report
            ).transpose()

            csv_path = (
                self.report_directory /
                "classification_report.csv"
            )

            report_df.to_csv(
                csv_path,
                index = True
            )


            path = (
                self.report_directory /
                "classification_report.json"
            )


            with open(
                path,
                "w"
            ) as file:


                json.dump(
                    report,
                    file,
                    indent=4
                )



            logger.info(
                "Classification report saved"
            )



        except Exception as error:

            logger.exception(
                "Classification report failed"
            )

            raise error




    # -------------------------------------------------
    # Confusion Matrix
    # -------------------------------------------------

    def save_confusion_matrix(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray
    ) -> None:
        """
        Save confusion matrix image
        and JSON values.
        """

        try:

            logger.info(
                "Creating confusion matrix"
            )


            matrix = confusion_matrix(
                y_true,
                y_pred
            )



            # ---------------------------------------
            # Save Matrix JSON
            # ---------------------------------------

            matrix_values = {


                "true_negative":
                    int(matrix[0][0]),


                "false_positive":
                    int(matrix[0][1]),


                "false_negative":
                    int(matrix[1][0]),


                "true_positive":
                    int(matrix[1][1])

            }



            json_path = (
                self.report_directory /
                "confusion_matrix.json"
            )



            with open(
                json_path,
                "w"
            ) as file:


                json.dump(
                    matrix_values,
                    file,
                    indent=4
                )



            # ---------------------------------------
            # Save Image
            # ---------------------------------------

            plt.figure(
                figsize=(6,5)
            )


            plt.imshow(
                matrix,
                cmap="Blues"
            )

            plt.colorbar()


            plt.title(
                "Confusion Matrix"
            )


            plt.xlabel(
                "Predicted"
            )


            plt.ylabel(
                "Actual"
            )



            for row in range(
                matrix.shape[0]
            ):

                for column in range(
                    matrix.shape[1]
                ):


                    plt.text(
                        column,
                        row,
                        matrix[row,column],
                        ha="center",
                        va="center"
                    )



            image_path = (
                self.report_directory /
                "confusion_matrix.png"
            )


            plt.savefig(
                image_path,
                bbox_inches="tight"
            )


            plt.close()



            logger.info(
                "Confusion matrix saved successfully"
            )



        except Exception as error:

            logger.exception(
                "Confusion matrix creation failed"
            )

            raise error
        
    # -------------------------------------------------
    # ROC Curve
    # -------------------------------------------------

    def save_roc_curve(
        self,
        y_true: pd.Series,
        probabilities: np.ndarray
    ) -> None:
        """
        Generate and save ROC curve.

        Args:
            y_true:
                Actual labels

            probabilities:
                Predicted fraud probabilities
        """

        try:

            logger.info(
                "Generating ROC curve"
            )


            false_positive_rate, true_positive_rate, _ = (
                roc_curve(
                    y_true,
                    probabilities
                )
            )


            try:

                auc_score = roc_auc_score(
                    y_true,
                    probabilities
                )

            except ValueError:

                auc_score = 0.0



            plt.figure(
                figsize=(7,5)
            )


            plt.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"AUC = {auc_score:.4f}"
            )


            plt.plot(
                [0,1],
                [0,1],
                linestyle="--"
            )


            plt.xlabel(
                "False Positive Rate"
            )


            plt.ylabel(
                "True Positive Rate"
            )


            plt.title(
                "ROC Curve"
            )


            plt.legend()



            path = (
                self.report_directory /
                "roc_curve.png"
            )


            plt.savefig(
                path,
                bbox_inches="tight"
            )


            plt.close()


            logger.info(
                "ROC curve saved successfully"
            )



        except Exception as error:

            logger.exception(
                "ROC curve generation failed"
            )

            raise error
        
    # -------------------------------------------------
    # PR Curve
    # -------------------------------------------------

        
    def save_pr_curve(
       self,
       y_true: pd.Series,
       probabilities: np.ndarray
    ) -> None:

        precision, recall, _ = precision_recall_curve(
            y_true,
            probabilities
        )

        plt.figure(figsize=(7, 5))

        pr_auc = average_precision_score(
             y_true,
             probabilities
        )
        plt.plot(
            recall,
            precision,
            label=f"PR-AUC = {pr_auc:.4f}"
        )
         

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()

        path = (
            self.report_directory /
            "pr_curve.png"
        )

        plt.savefig(
            path,
            bbox_inches="tight"
        )

        plt.close()




    # -------------------------------------------------
    # Save Evaluation Metadata
    # -------------------------------------------------

    def save_metadata(
        self,
        metrics: Dict[str, float],
        X_test: pd.DataFrame
    ) -> None:
        """
        Save evaluation information.

        Useful for:
        - Reproducibility
        - Model tracking
        - Deployment monitoring
        """

        try:

            metadata = {


                "evaluation_date":
                    str(
                        datetime.now()
                    ),


                "model_path":
                    str(
                        self.model_path
                    ),


                "test_samples":
                    int(
                        X_test.shape[0]
                    ),


                "test_features":
                    int(
                        X_test.shape[1]
                    ),


                "metrics":
                    metrics

            }



            path = (
                self.report_directory /
                "evaluation_metadata.json"
            )


            with open(
                path,
                "w"
            ) as file:


                json.dump(
                    metadata,
                    file,
                    indent=4
                )


            logger.info(
                "Evaluation metadata saved"
            )



        except Exception as error:

            logger.exception(
                "Metadata saving failed"
            )

            raise error




    # -------------------------------------------------
    # Complete Evaluation Pipeline
    # -------------------------------------------------

    def evaluate(self) -> Dict[str, float]:
        """
        Execute complete model evaluation pipeline.

        Flow:

        Load Model
             |
        Load Preprocessor
             |
        Load Test Data
             |
        Transform Data
             |
        Predict
             |
        Calculate Metrics
             |
        Save Reports


        Returns:
            Evaluation metrics
        """

        try:

            logger.info(
                "Starting model evaluation"
            )


            # Load trained model

            model = self.load_model()



            # Load preprocessing pipeline

            preprocessor = (
                self.load_preprocessor()
            )



            # Load test dataset

            X_test, y_test = (
                self.prepare_data()
            )



            # Predictions

            predictions, probabilities = (
                self.predict(
                    model,
                    preprocessor,
                    X_test
                )
            )



            # Metrics

            metrics = (
                self.calculate_metrics(
                    y_test,
                    predictions,
                    probabilities
                )
            )



            # Save outputs

            self.save_metrics(
                metrics
            )


            self.save_classification_report(
                y_test,
                predictions
            )


            self.save_confusion_matrix(
                y_test,
                predictions
            )


            self.save_roc_curve(
                y_test,
                probabilities
            )


            self.save_pr_curve(
                y_test,
                probabilities
            )


            self.save_metadata(
                metrics,
                X_test
            )



            logger.info(
                "Model evaluation completed successfully"
            )


            return metrics



        except Exception as error:

            logger.exception(
                "Evaluation pipeline failed"
            )

            raise error




# -------------------------------------------------
# Main Function
# -------------------------------------------------

def main() -> None:
    """
    Main execution function.
    """

    try:

        evaluator = ModelEvaluator()


        results = evaluator.evaluate()



        logger.info(
            "========== MODEL EVALUATION RESULTS =========="
        )


        for metric, value in results.items():

            logger.info(
                f"{metric}: {value:.4f}"
            )



        logger.info(
            "=============================================="
        )



    except Exception as error:

        logger.exception(
            "Evaluation execution failed"
        )

        raise error




if __name__ == "__main__":

    main()