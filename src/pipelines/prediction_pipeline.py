"""
Production Prediction Pipeline

Loads trained ML model and performs
fraud prediction on new transactions.

Author:
    Alok Singh
"""


from pathlib import Path
from typing import Dict, Any


import numpy as np
import pandas as pd
import joblib


from src.utils.config import ConfigLoader
from src.utils.logger import get_logger

from datetime import datetime



logger = get_logger(__name__)




class FraudPredictor:
    """
    Credit Card Fraud Prediction Pipeline.
    """



    def __init__(self):

        try:

            self.config = ConfigLoader()


            self.model = None

            self.preprocessor = None


            self.load_model()

            self.load_preprocessor()


            logger.info(
                "Fraud predictor initialized successfully"
            )


        except Exception as error:

            logger.exception(
                "Prediction pipeline initialization failed"
            )

            raise error



    # -------------------------------------------------
    # Load Model
    # -------------------------------------------------


    def load_model(self):
        """
        Load trained ML model.
        """


        try:


            model_path = Path(

                self.config.get(

                    "model.save_directory"

                )

            ) / self.config.get(

                "model.best_model_name"

            )


            self.model = joblib.load(

                model_path

            )


            logger.info(

                "Model loaded successfully"

            )


        except Exception as error:


            logger.exception(

                "Model loading failed"

            )

            raise error



    # -------------------------------------------------
    # Load Preprocessor
    # -------------------------------------------------


    def load_preprocessor(self):
        """
        Load preprocessing pipeline.
        """


        try:


            path = Path(

                self.config.get(

                    "model.save_directory"

                )

            ) / self.config.get(

                "model.preprocessing_pipeline"

            )


            self.preprocessor = joblib.load(

                path

            )


            logger.info(

                "Preprocessor loaded successfully"

            )


        except Exception as error:


            logger.exception(

                "Preprocessor loading failed"

            )

            raise error
        
    # -------------------------------------------------
    # Feature Engineering
    # -------------------------------------------------


    def feature_engineering(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply same feature engineering
        used during training.

        Features created:
            - Hour
            - Day
            - Amount_Log
            - Amount_Category

        Args:
            data:
                input transaction dataframe

        Returns:
            transformed dataframe
        """


        try:


            logger.info(
                "Applying feature engineering"
            )


            df = data.copy()



            # -------------------------------
            # Time Features
            # -------------------------------


            if "Time" in df.columns:


                df["Hour"] = (

                    df["Time"] // 3600

                ).astype(int)



                df["Day"] = (

                    df["Time"] // 86400

                ).astype(int)



                if self.config.get(

                    "feature_engineering.remove_original_time"

                ):


                    df.drop(

                        columns=["Time"],

                        inplace=True

                    )



            # -------------------------------
            # Amount Log Transformation
            # -------------------------------


            if "Amount" in df.columns:


                df["Amount_Log"] = (

                    np.log1p(

                        df["Amount"]

                    )

                )



            # -------------------------------
            # Amount Categories
            # -------------------------------


            if "Amount" in df.columns:


                bins = [

                    -1,

                    10,

                    100,

                    500,

                    1000,

                    1000000

                ]


                labels = [

                    "Very_Low",

                    "Low",

                    "Medium",

                    "High",

                    "Very_High"

                ]


                df["Amount_Category"] = pd.cut(

                    df["Amount"],

                    bins=bins,

                    labels=labels

                )



            logger.info(

                "Feature engineering completed"

            )


            return df



        except Exception as error:


            logger.exception(

                "Feature engineering failed"

            )


            raise error



    # -------------------------------------------------
    # Input Validation
    # -------------------------------------------------


    def validate_input(
        self,
        data: pd.DataFrame
    ) -> bool:
        """
        Validate input transaction data.
        """


        try:


            required_columns = self.config.get(
                "data.feature_columns"
            )

            if required_columns is None:
                raise ValueError(
                    "data.feature_columns is missing from config.yaml"
                )


            missing = [

                column

                for column in required_columns

                if column not in data.columns

            ]



            if missing:


                raise ValueError(

                    f"Missing columns: {missing}"

                )



            if data.empty:


                raise ValueError(

                    "Input data is empty"

                )



            return True



        except Exception as error:


            logger.exception(

                "Input validation failed"

            )


            raise error



    # -------------------------------------------------
    # Transform Input
    # -------------------------------------------------


    def transform_data(
        self,
        data: pd.DataFrame
    ):
        """
        Apply preprocessing pipeline.
        """


        try:


            processed = (

                self.preprocessor

                .transform(data)

            )



            logger.info(

                "Data preprocessing completed"

            )



            return processed



        except Exception as error:


            logger.exception(

                "Data transformation failed"

            )


            raise error
        
    # -------------------------------------------------
    # Generate Prediction
    # -------------------------------------------------


    def predict(
        self,
        transaction: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Generate fraud prediction.

        Args:
            transaction:
                transaction dataframe

        Returns:
            prediction result dictionary
        """


        try:


            logger.info(

                "Prediction started"

            )


            # Feature Engineering

            engineered_data = (

                self.feature_engineering(

                    transaction

                )

            )

            # Validate input

            self.validate_input(

                transaction

            )

            # Preprocessing

            processed_data = (

                self.transform_data(

                    engineered_data

                )

            )



            # Prediction

            prediction = int(

                self.model.predict(

                    processed_data
                    
                    )[0]
            )



            # Probability

            probability = 0.0



            if hasattr(

                self.model,

                "predict_proba"

            ):


                probability = float(

                    self.model

                    .predict_proba(

                        processed_data

                    )[0][1]

                )

            else:

                probability = 0.0



          
            confidence = abs(probability - 0.5) * 2



            if probability >= 0.80:
                 risk_level = "HIGH"

            elif probability >= 0.40:
                 risk_level = "MEDIUM"

            else:
                 risk_level = "LOW"



            result = {

                    "transaction_id": 1,

                    "prediction":
                        "Fraud"
                     if prediction == 1
                         else "Normal",


                    "fraud_probability":
                        round(
                            float(probability),
                        4
                    ),


                    "risk_level":
                         risk_level,


                    "confidence_score":
                        round(
                            float(confidence),
                        4
                    ),

                    "model_version":
                         self.config.get(
                             "model.version"
                         ),

                    "timestamp":
                         datetime.now().strftime(
                             "%Y-%m-%d %H:%M:%S"
                         )

            }



            logger.info(

                f"Prediction result: {result}"

            )



            return result



        except Exception as error:


            logger.exception(

                "Prediction failed"

            )


            raise 




# =====================================================
# Testing Prediction Pipeline
# =====================================================


def main():


    predictor = FraudPredictor()



    sample_transaction = pd.DataFrame(

        {

            "Time": [40625],

            "Amount": [149.62],

            "V1": [-1.359807],

            "V2": [-0.072781],

            "V3": [2.536347],

            "V4": [1.378155],

            "V5": [-0.338321],

            "V6": [0.462388],

            "V7": [0.239599],

            "V8": [0.098698],

            "V9": [0.363787],

            "V10": [0.090794],

            "V11": [-0.5516],

            "V12": [-0.617801],

            "V13": [-0.99139],

            "V14": [-0.311169],

            "V15": [1.468177],

            "V16": [-0.470401],

            "V17": [0.207971],

            "V18": [0.025791],

            "V19": [0.403993],

            "V20": [0.251412],

            "V21": [-0.018307],

            "V22": [0.277838],

            "V23": [-0.110474],

            "V24": [0.066928],

            "V25": [0.128539],

            "V26": [-0.189115],

            "V27": [0.133558],

            "V28": [-0.021053]

        }

    )



    result = predictor.predict(

        sample_transaction

    )


    print("\nPrediction Result\n")

    logger.info(result)




if __name__ == "__main__":

    main()