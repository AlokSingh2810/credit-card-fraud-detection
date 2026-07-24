"""
Data Validation Module.

Responsibilities:
- Validate dataset quality
- Check missing values
- Check duplicate records
- Validate columns
- Validate target variable
- Generate validation report

Author:
Credit Card Fraud Detection Project
"""


from typing import Dict, List

import pandas as pd


from src.utils.logger import get_logger
from src.utils.config import ConfigLoader



# ==========================================================
# Logger
# ==========================================================

logger = get_logger(
    name=__name__
)



# ==========================================================
# Data Validator Class
# ==========================================================


class DataValidator:
    """
    Performs data quality validation.

    """



    def __init__(
        self,
        dataframe: pd.DataFrame,
        config: dict
    ) -> None:
        """
        Initialize validator.

        Parameters
        ----------
        dataframe :
        Input dataset.

        config :
        Project configuration dictionary.
        """
        self.dataframe = dataframe

        self.config = config


        self.target_column = (
            self.config
            .get("data", {})
            .get("target_column")
        )
        
        self.validation_report = {}


    # ------------------------------------------------------
    # Validate Empty Dataset
    # ------------------------------------------------------

    def validate_empty_dataframe(self) -> bool:
        """
        Check dataframe is empty.

        Returns
        -------
        bool
            True if valid.

        """


        try:


            is_valid = not self.dataframe.empty


            self.validation_report[
                "empty_dataframe"
            ] = is_valid



            if is_valid:

                logger.info(
                    "Dataset is not empty"
                )

            else:

                logger.error(
                    "Dataset is empty"
                )



            return is_valid



        except Exception as error:


            logger.exception(
                "Error checking empty dataframe"
            )


            raise error



    # ------------------------------------------------------
    # Validate Columns
    # ------------------------------------------------------

    def validate_columns(
        self,
        required_columns: List[str]
    ) -> bool:
        """
        Validate required columns.

        Parameters
        ----------
        required_columns :
            Expected columns.

        Returns
        -------
        bool
            Column validation result.

        """


        try:


            missing_columns = [

                column

                for column in required_columns

                if column not in self.dataframe.columns

            ]



            is_valid = len(
                missing_columns
            ) == 0



            self.validation_report[
                "missing_columns"
            ] = missing_columns



            if is_valid:


                logger.info(
                    "All required columns are present"
                )


            else:


                logger.error(
                    f"Missing columns: {missing_columns}"
                )



            return is_valid



        except Exception as error:


            logger.exception(
                "Column validation failed"
            )


            raise error



    # ------------------------------------------------------
    # Validate Target Column
    # ------------------------------------------------------

    def validate_target_column(self) -> bool:
        """
        Validate target variable.

        Returns
        -------
        bool
            Target column validation.

        """


        try:


            exists = (
                self.target_column
                in
                self.dataframe.columns
            )



            self.validation_report[
                "target_column_exists"
            ] = exists



            if exists:


                logger.info(
                    f"Target column found: "
                    f"{self.target_column}"
                )


            else:


                logger.error(
                    f"Target column missing: "
                    f"{self.target_column}"
                )



            return exists



        except Exception as error:


            logger.exception(
                "Target column validation failed"
            )


            raise error



    # ------------------------------------------------------
    # Missing Values Check
    # ------------------------------------------------------

    def check_missing_values(self) -> Dict:
        """
        Check missing values.

        Returns
        -------
        Dict
            Missing value information.

        """


        try:


            missing_values = (

                self.dataframe
                .isnull()
                .sum()
                .to_dict()

            )



            missing_count = sum(
                missing_values.values()
            )



            self.validation_report[
                "missing_values"
            ] = missing_values



            if missing_count == 0:


                logger.info(
                    "No missing values detected"
                )


            else:


                logger.warning(
                    f"Missing values found: "
                    f"{missing_count}"
                )



            return missing_values



        except Exception as error:


            logger.exception(
                "Missing value check failed"
            )


            raise error



    # ------------------------------------------------------
    # Duplicate Check
    # ------------------------------------------------------

    def check_duplicates(self) -> int:
        """
        Count duplicate records.

        Returns
        -------
        int
            Number of duplicates.

        """


        try:


            duplicates = (

                self.dataframe
                .duplicated()
                .sum()

            )



            self.validation_report[
                "duplicates"
            ] = duplicates



            if duplicates == 0:


                logger.info(
                    "No duplicate records found"
                )


            else:


                logger.warning(
                    f"Duplicate records: {duplicates}"
                )



            return duplicates



        except Exception as error:


            logger.exception(
                "Duplicate check failed"
            )


            raise error



    # ------------------------------------------------------
    # Data Type Check
    # ------------------------------------------------------

    def check_data_types(self) -> Dict:
        """
        Returns dataframe datatypes.

        """

        try:


            data_types = (

                self.dataframe
                .dtypes
                .astype(str)
                .to_dict()

            )


            self.validation_report[
                "data_types"
            ] = data_types



            logger.info(
                "Datatype validation completed"
            )


            return data_types



        except Exception as error:


            logger.exception(
                "Datatype validation failed"
            )


            raise error



    # ------------------------------------------------------
    # Complete Validation
    # ------------------------------------------------------

    def validate(
        self
    ) -> Dict:
        """
        Execute complete validation.

        Returns
        -------
        Dict
            Validation report.

        """


        try:


            logger.info("Data validation started")
            
            validation_config = self.config.get("validation", {})
            
            if validation_config.get("check_empty_dataset", True):
                self.validate_empty_dataframe()
                
            if validation_config.get("check_target_column", True):
                self.validate_target_column()
                
            if validation_config.get("check_missing_values", True):
                self.check_missing_values()
                
            if validation_config.get("check_duplicates", True):
                duplicates = self.check_duplicates()
                
                if (
                    duplicates > 0
                    and validation_config.get("remove_duplicates", False)
                ):
                    self.dataframe = self.dataframe.drop_duplicates()

                    logger.info(
                        f"Removed {duplicates} duplicate records"
                    )

            self.check_data_types()

            logger.info("Data validation completed")

            return self.validation_report



        except Exception as error:


            logger.exception(
                "Validation process failed"
            )


            raise error



# ==========================================================
# Standalone Function
# ==========================================================


def validate_dataset(
    dataframe: pd.DataFrame
) -> Dict:
    """
    Shortcut validation function.

    """

    config = ConfigLoader().get_all()

    validator = DataValidator(
        dataframe=dataframe,
        config=config
    )


    return validator.validate()



# ==========================================================
# Testing
# ==========================================================


if __name__ == "__main__":


    from src.utils.config import ConfigLoader
    from src.data.loader import DataLoader

    config = ConfigLoader().get_all()

    dataset_path = config["data"]["raw_data_path"]

    loader = DataLoader(dataset_path)

    df = loader.load_data()

    report = validate_dataset(df)


    print(
        "\nValidation Report\n"
    )


    for key, value in report.items():

        print(
            key,
            ":",
            value
        )