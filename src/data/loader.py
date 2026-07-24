"""
Data Loading Module.

Responsibilities:
- Load raw dataset
- Validate dataset path
- Handle loading errors
- Logging integration

Dataset:
Kaggle Credit Card Fraud Detection Dataset

Author:
Credit Card Fraud Detection Project
"""


from typing import Optional

import pandas as pd


from src.utils.logger import get_logger
from src.utils.config import config
from src.utils.helper import validate_file_exists


# ==========================================================
# Logger
# ==========================================================

logger = get_logger(
    name=__name__
)



# ==========================================================
# Data Loader Class
# ==========================================================


class DataLoader:
    """
    Handles loading of project datasets.

    """



    def __init__(self, dataset_path) -> None:
        """
        Initialize Data Loader.
        """


        self.dataset_path = config.get(
            "data.raw_data_path"
        )



    # ------------------------------------------------------
    # Load Dataset
    # ------------------------------------------------------

    def load_data(self) -> pd.DataFrame:
        """
        Load dataset from CSV file.

        Returns
        -------
        pd.DataFrame
            Loaded dataset.

        Raises
        ------
        FileNotFoundError
            If dataset does not exist.

        Exception
            For other loading errors.

        """


        try:


            logger.info(
                "Dataset loading started"
            )



            # Validate dataset path

            if not validate_file_exists(
                self.dataset_path
            ):

                raise FileNotFoundError(

                    f"Dataset not found at: "
                    f"{self.dataset_path}"

                )



            # Load CSV

            dataframe = pd.read_csv(
                self.dataset_path
            )



            # Validate empty dataframe

            if dataframe.empty:


                raise ValueError(

                    "Dataset is empty"

                )



            logger.info(

                f"Dataset loaded successfully | "
                f"Shape: {dataframe.shape}"

            )



            return dataframe



        except FileNotFoundError as error:


            logger.exception(
                "Dataset file missing"
            )


            raise error



        except pd.errors.EmptyDataError as error:


            logger.exception(
                "CSV file is empty or corrupted"
            )


            raise error



        except Exception as error:


            logger.exception(

                "Unexpected error while loading dataset"

            )


            raise error



# ==========================================================
# Standalone Function
# ==========================================================


def load_dataset():
    dataset_path = config.get("data.raw_data_path")

    loader = DataLoader(dataset_path)

    return loader.load_data()



# ==========================================================
# Testing
# ==========================================================


if __name__ == "__main__":


    dataframe = load_dataset()


    print("\nDataset Loaded Successfully")

    print(
        dataframe.head()
    )


    print(
        "\nDataset Shape:",
        dataframe.shape
    )