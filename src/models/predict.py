"""
Credit Card Fraud Prediction Pipeline

Production-ready prediction module.

Features
--------
- Single transaction prediction
- Batch prediction using pandas DataFrame
- Feature engineering
- Input validation
- Preprocessing pipeline
- Model inference
- Prediction explanation
- Logging
- Exception handling
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.utils.config import ConfigLoader
from src.utils.logger import get_logger


logger = get_logger(__name__)


class FraudPredictor:
    """
    Production-ready fraud prediction class.

    Responsibilities
    ----------------
    - Load trained model
    - Load preprocessing pipeline
    - Validate user input
    - Apply feature engineering
    - Apply preprocessing
    - Predict fraud
    - Batch prediction
    """

    def __init__(self) -> None:
        """
        Initialize predictor.
        """

        try:

            self.config = ConfigLoader()

            print(self.config.get_all())
            print(self.config.get("paths.model_path"))

            self.model = None
            self.preprocessor = None

            self.load_model()
            self.load_preprocessor()

            logger.info(
                "Fraud Predictor initialized successfully."
            )

        except Exception as error:

            logger.exception(
                "Failed to initialize Fraud Predictor."
            )

            raise

    # ==========================================================
    # Load Trained Model
    # ==========================================================

    def load_model(self) -> None:
        """
        Load trained ML model.
        """

        try:

            model_path_value = self.config.get(
                "paths.best_model_path"
            )

            if model_path_value is None:
                raise ValueError(
                    "Model path missing in config.yaml"
                )

            model_path = Path(
                model_path_value
            )
            

            if not model_path.exists():

                raise FileNotFoundError(
                    f"Model not found: {model_path}"
                )

            self.model = joblib.load(
                model_path
            )

            logger.info(
                "Model loaded successfully."
            )

        except Exception:

            logger.exception(
                "Unable to load model."
            )

            raise

    # ==========================================================
    # Load Preprocessor
    # ==========================================================

    def load_preprocessor(self) -> None:
        """
        Load preprocessing pipeline.
        """

        try:

            preprocessor_path = Path(
                self.config.get(
                    "paths.preprocessor_path"
                )
            )

            if not preprocessor_path.exists():

                raise FileNotFoundError(
                    f"Preprocessor not found: "
                    f"{preprocessor_path}"
                )

            self.preprocessor = joblib.load(
                preprocessor_path
            )

            logger.info(f"Preprocessor object type: {type(self.preprocessor)}")

            logger.info(
                f"Pipeline steps: {getattr(self.preprocessor, 'steps', 'No steps')}"
            ) 

            logger.info(
                f"Has transform: {hasattr(self.preprocessor, 'transform')}"
            )

            logger.info(
                f"Has predict: {hasattr(self.preprocessor, 'predict')}"
            )

            logger.info(
                "Preprocessing pipeline loaded successfully."
            )

        except Exception:

            logger.exception(
                "Unable to load preprocessing pipeline."
            )

            raise

    # ===================  =======================================
    # Validate Input Data
    # ==========================================================

    def validate_input(
        self,
        data: pd.DataFrame
    ) -> None:
        """
        Validate input transaction dataframe.

        Parameters
        ----------
        data:
            Transaction dataframe

        Raises
        ------
        ValueError
            If required columns are missing.
        """

        try:

            required_columns = [
                "Time",
                *[
                    f"V{i}"
                    for i in range(1, 29)
                ],
                "Amount"
            ]


            missing_columns = [
                column
                for column in required_columns
                if column not in data.columns
            ]


            if missing_columns:

                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )


            logger.info(
                "Input validation completed successfully."
            )


        except Exception:

            logger.exception(
                "Input validation failed."
            )

            raise



    # ==========================================================
    # Feature Engineering
    # ==========================================================

    def feature_engineering(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply feature engineering.

        Features created
        -----------------
        Hour
        Day
        Amount_Log
        Amount_Category


        Parameters
        ----------
        data:
            Raw transaction dataframe


        Returns
        -------
        pd.DataFrame
            Feature engineered dataframe
        """

        try:

            logger.info(
                "Feature engineering started."
            )


            df = data.copy()



            # -----------------------------
            # Time Features
            # -----------------------------

            if "Time" in df.columns:


                df["Hour"] = (
                    df["Time"] // 3600
                ) % 24


                df["Day"] = (
                    df["Time"] // 86400
                )



            # -----------------------------
            # Amount Features
            # -----------------------------

            if "Amount" in df.columns:


                df["Amount_Log"] = (

                    np.log1p(
                        df["Amount"]
                    )

                )


                df["Amount_Category"] = pd.cut(

                    df["Amount"],

                    bins=[
                        -1,
                        10,
                        100,
                        1000,
                        np.inf
                    ],

                    labels=[
                        "Low",
                        "Medium",
                        "High",
                        "Very_High"
                    ]

                )


                # Convert category
                # to string because
                # sklearn pipeline
                # expects consistent type

                df["Amount_Category"] = (
                    df["Amount_Category"]
                    .astype(str)
                )



            logger.info(
                "Feature engineering completed."
            )


            return df



        except Exception:

            logger.exception(
                "Feature engineering failed."
            )

            raise



    # ==========================================================
    # Apply Preprocessing
    # ==========================================================

    def transform(
        self,
        data: pd.DataFrame
    ):
        """
        Apply saved preprocessing pipeline.

        Parameters
        ----------
        data:
            Feature engineered dataframe


        Returns
        -------
        transformed features
        """

        try:

            logger.info(
                "Applying preprocessing."
            )


            transformed = (

                self.preprocessor
                .transform(data)

            )


            logger.info(
                "Preprocessing completed."
            )


            return transformed



        except Exception:

            logger.exception(
                "Preprocessing failed."
            )

            raise



    # ==========================================================
    # Prepare Model Input
    # ==========================================================

    def prepare_model_input(
        self,
        X_processed
    ):
        """
        Convert transformed array into dataframe.

        Required for LightGBM because the model
        was trained with feature names.

        Parameters
        ----------
        X_processed:
            Transformed numpy array


        Returns
        -------
        pd.DataFrame
        """

        try:


            if hasattr(
                self.model,
                "feature_name_"
            ):

                X_processed = pd.DataFrame(

                    X_processed,

                    columns=self.model.feature_name_

                )


            return X_processed



        except Exception:

            logger.exception(
                "Model input preparation failed."
            )

            raise

    # ==========================================================
    # Single Transaction Prediction
    # ==========================================================

    def predict(
        self,
        transaction: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Predict fraud for a single transaction.

        Parameters
        ----------
        transaction:
            Transaction dictionary


        Example
        -------
        {
            "Time": 406,
            "V1": 0.1,
            ...
            "V28": 0.5,
            "Amount": 149.62
        }


        Returns
        -------
        dict
            Prediction result
        """

        try:

            logger.info(
                "Single prediction started."
            )


            # Convert dictionary
            # into dataframe

            data = pd.DataFrame(
                [transaction]
            )


            self.validate_input(
                data
            )


            # Feature engineering

            data = self.feature_engineering(
                data
            )


            # Preprocessing

            X_processed = self.transform(
                data
            )


            # Prepare input

            X_processed = self.prepare_model_input(
                X_processed
            )


            # Prediction

            prediction = (

                self.model
                .predict(
                    X_processed
                )[0]

            )


            probability = (

                self.model
                .predict_proba(
                    X_processed
                )[0][1]

            )



            result = {

                "prediction":
                    (
                        "Fraud"
                        if prediction == 1
                        else
                        "Normal"
                    ),


                "fraud_probability":
                    round(
                        float(probability * 100),
                        4
                    )

            }



            logger.info(
                f"Prediction result: {result}"
            )


            return result



        except Exception:

            logger.exception(
                "Single prediction failed."
            )

            raise




    # ==========================================================
    # Batch Prediction
    # ==========================================================

    def predict_batch(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Predict multiple transactions.

        Used directly by Streamlit
        CSV upload feature.


        Parameters
        ----------
        data:
            Input transaction dataframe


        Returns
        -------
        pd.DataFrame
            Original data with predictions
        """

        try:

            logger.info(
                "Batch prediction started."
            )


            df = data.copy()



            # Remove target column
            # if uploaded dataset
            # contains it

            if "Class" in df.columns:

                df = df.drop(
                    columns=["Class"]
                )



            self.validate_input(
                df
            )



            # Feature engineering

            X = self.feature_engineering(
                df
            )



            # Transform

            X_processed = self.transform(
                X
            )



            X_processed = self.prepare_model_input(
                X_processed
            )



            # Predict

            predictions = (

                self.model
                .predict(
                    X_processed
                )

            )



            probabilities = (

                self.model
                .predict_proba(
                    X_processed
                )[:, 1]

            )



            # Add result columns

            result = df.copy()



            result["Prediction"] = np.where(

                predictions == 1,

                "Fraud",

                "Normal"

            )


            result["Fraud Probability (%)"] = (

                probabilities * 100

            ).round(4)



            logger.info(

                f"Batch prediction completed. "
                f"Records: {len(result)}"

            )


            return result



        except Exception:

            logger.exception(
                "Batch prediction failed."
            )

            raise

    # ==========================================================
    # Save Prediction Results
    # ==========================================================

    def save_predictions(
        self,
        dataframe: pd.DataFrame,
        output_path: str = "outputs/predictions.csv"
    ) -> None:
        """
        Save prediction dataframe as CSV.

        Parameters
        ----------
        dataframe:
            Prediction dataframe

        output_path:
            Output file path
        """

        try:

            output_file = Path(
                output_path
            )


            output_file.parent.mkdir(
                parents=True,
                exist_ok=True
            )


            dataframe.to_csv(
                output_file,
                index=False
            )


            logger.info(
                f"Prediction saved: {output_file}"
            )


        except Exception:

            logger.exception(
                "Saving predictions failed."
            )

            raise



    # ==========================================================
    # Prediction Explanation
    # ==========================================================

    def explain_prediction(
        self,
        probability: float
    ) -> str:
        """
        Generate explanation based on
        fraud probability.

        Parameters
        ----------
        probability:
            Fraud probability percentage


        Returns
        -------
        str
            Explanation message
        """

        try:

            if probability >= 80:

                return (

                    "High risk transaction. "
                    "Manual verification recommended."

                )


            elif probability >= 50:

                return (

                    "Medium risk transaction. "
                    "Additional checks required."

                )


            else:

                return (

                    "Transaction appears normal."

                )


        except Exception:

            logger.exception(
                "Explanation generation failed."
            )

            raise



# ==========================================================
# Testing / CLI Execution
# ==========================================================


def main() -> None:
    """
    Local testing function.

    Runs one sample prediction.
    """

    try:

        predictor = FraudPredictor()


        print(
            "\n================================"
        )

        print(
            " Credit Card Fraud Prediction "
        )

        print(
            "================================\n"
        )



        # Sample transaction

        sample_transaction = {


            "Time": 406,


            "Amount": 149.62,


            **{

                f"V{i}": 0

                for i in range(1, 29)

            }

        }



        result = predictor.predict(

            sample_transaction

        )



        result["explanation"] = (

            predictor.explain_prediction(

                result[
                    "fraud_probability"
                ]

            )

        )



        print(
            "Prediction Result\n"
        )


        print(
            result
        )



    except Exception:

        logger.exception(
            "Prediction execution failed."
        )

        raise



if __name__ == "__main__":

    main()