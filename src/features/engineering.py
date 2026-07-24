"""
Feature Engineering Module.

Responsibilities:
- Create new features
- Transform existing features
- Prepare data for ML models
- Remove unnecessary columns

Author:
Credit Card Fraud Detection Project
"""


from typing import List

import numpy as np

import pandas as pd


from src.utils.logger import get_logger

from src.utils.config import config



# ==========================================================
# Logger
# ==========================================================

logger = get_logger(
    name=__name__
)



# ==========================================================
# Feature Engineering Class
# ==========================================================


class FeatureEngineer:
    """
    Performs feature engineering
    on credit card transaction data.

    """



    def __init__(self) -> None:
        """
        Initialize feature engineer.
        """


        self.target_column = config.get(
            "data.target_column"
        )



    # ------------------------------------------------------
    # Create Time Features
    # ------------------------------------------------------

    def create_time_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Creates time based features.

        Original:
            Time (seconds)

        Creates:
            Hour
            Day

        """


        try:


            logger.info(
                "Creating time features"
            )



            df = dataframe.copy()



            if "Time" in df.columns:


                # Convert seconds into hours

                df["Hour"] = (

                    df["Time"]

                    /

                    3600

                )



                # Approximate day

                df["Day"] = (

                    df["Hour"]

                    //

                    24

                )



            logger.info(
                "Time features created"
            )


            return df



        except Exception as error:


            logger.exception(
                "Time feature creation failed"
            )


            raise error



    # ------------------------------------------------------
    # Amount Feature Engineering
    # ------------------------------------------------------

    def create_amount_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Creates transaction amount features.

        """



        try:


            logger.info(
                "Creating amount features"
            )


            df = dataframe.copy()



            if "Amount" in df.columns:



                # Log transformation

                df["Amount_Log"] = (

                    np.log1p(
                        df["Amount"]
                    )

                )



                # Amount categories


                df["Amount_Category"] = pd.cut(

                    df["Amount"],

                    bins=[

                        -1,

                        10,

                        100,

                        500,

                        1000,

                        np.inf

                    ],

                    labels=[

                        "Very_Low",

                        "Low",

                        "Medium",

                        "High",

                        "Very_High"

                    ]

                )



            logger.info(
                "Amount features created"
            )


            return df



        except Exception as error:


            logger.exception(
                "Amount feature creation failed"
            )


            raise error



    # ------------------------------------------------------
    # Remove Unnecessary Features
    # ------------------------------------------------------

    def remove_unnecessary_columns(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Removes columns not useful for training.

        """



        try:


            logger.info(
                "Removing unnecessary columns"
            )



            df = dataframe.copy()



            columns_to_remove = [

                "Time"

            ]



            for column in columns_to_remove:


                if column in df.columns:


                    df.drop(

                        columns=[column],

                        inplace=True

                    )



            logger.info(
                "Unnecessary columns removed"
            )



            return df



        except Exception as error:


            logger.exception(
                "Column removal failed"
            )


            raise error



    # ------------------------------------------------------
    # Encode Categorical Features
    # ------------------------------------------------------

    def encode_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Encode categorical columns.

        """



        try:


            logger.info(
                "Encoding categorical features"
            )



            df = dataframe.copy()



            categorical_columns = (

                df.select_dtypes(

                    include=[
                        "category",
                        "object"
                    ]

                )
                .columns

            )



            if len(categorical_columns) > 0:


                df = pd.get_dummies(

                    df,

                    columns=
                    categorical_columns,

                    drop_first=True

                )



            logger.info(
                "Categorical encoding completed"
            )


            return df



        except Exception as error:


            logger.exception(
                "Encoding failed"
            )


            raise error



    # ------------------------------------------------------
    # Complete Feature Pipeline
    # ------------------------------------------------------

    def transform(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Execute complete feature engineering.

        """



        try:


            logger.info(
                "Feature engineering started"
            )



            df = dataframe.copy()



            df = self.create_time_features(
                df
            )


            df = self.create_amount_features(
                df
            )


            df = self.remove_unnecessary_columns(
                df
            )


            df = self.encode_features(
                df
            )



            logger.info(

                f"Feature engineering completed | "
                f"Shape: {df.shape}"

            )


            return df



        except Exception as error:


            logger.exception(
                "Feature engineering failed"
            )


            raise error



# ==========================================================
# Standalone Function
# ==========================================================


def engineer_features(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """
    Shortcut function.

    """


    engineer = FeatureEngineer()


    return engineer.transform(
        dataframe
    )



# ==========================================================
# Testing
# ==========================================================


if __name__ == "__main__":


    from src.data.loader import load_dataset



    df = load_dataset()



    print(
        "Original Shape:",
        df.shape
    )



    transformed_df = engineer_features(
        df
    )



    print(

        "\nAfter Feature Engineering:"

    )


    print(
        transformed_df.shape
    )


    print(

        transformed_df.head()

    )