"""
Production Utility Helper Module.

Responsibilities:
- Create directories
- Save/load machine learning objects
- Save/load data files
- Validate files
- Common reusable functions

Author:
Credit Card Fraud Detection Project
"""


from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd


from src.utils.logger import get_logger



# ==========================================================
# Logger
# ==========================================================


logger = get_logger(
    name=__name__
)



# ==========================================================
# Directory Utilities
# ==========================================================


def create_directory(
    directory_path: str
) -> Path:
    """
    Creates directory if it does not exist.

    Parameters
    ----------
    directory_path : str
        Directory path.

    Returns
    -------
    Path
        Created directory path.

    """


    try:

        path = Path(
            directory_path
        )


        path.mkdir(
            parents=True,
            exist_ok=True
        )


        logger.info(
            f"Directory created/verified: {path}"
        )


        return path



    except Exception as error:


        logger.exception(
            "Failed creating directory"
        )


        raise error



# ==========================================================
# File Validation
# ==========================================================


def validate_file_exists(
    file_path: str
) -> bool:
    """
    Checks whether file exists.

    Parameters
    ----------
    file_path : str
        File location.

    Returns
    -------
    bool
        True if file exists.
    """


    path = Path(
        file_path
    )


    if path.exists():

        logger.info(
            f"File found: {file_path}"
        )

        return True


    logger.error(
        f"File not found: {file_path}"
    )


    return False



# ==========================================================
# Save Machine Learning Object
# ==========================================================


def save_object(
    obj: Any,
    file_path: str
) -> None:
    """
    Saves python object using joblib.

    Used for:
    - Models
    - Scalers
    - Pipelines

    Parameters
    ----------
    obj :
        Object to save.

    file_path :
        Destination path.

    """


    try:


        file = Path(
            file_path
        )


        create_directory(
            file.parent
        )


        joblib.dump(
            obj,
            file
        )


        logger.info(
            f"Object saved successfully: {file}"
        )



    except Exception as error:


        logger.exception(
            "Error while saving object"
        )


        raise error



# ==========================================================
# Load Machine Learning Object
# ==========================================================


def load_object(
    file_path: str
) -> Any:
    """
    Loads object using joblib.

    Parameters
    ----------
    file_path :
        Object location.

    Returns
    -------
    Any
        Loaded object.

    """


    try:


        if not validate_file_exists(
            file_path
        ):

            raise FileNotFoundError(

                f"Object not found: {file_path}"

            )



        obj = joblib.load(
            file_path
        )


        logger.info(
            f"Object loaded successfully: {file_path}"
        )


        return obj



    except Exception as error:


        logger.exception(
            "Error while loading object"
        )


        raise error



# ==========================================================
# Save DataFrame
# ==========================================================


def save_dataframe(
    dataframe: pd.DataFrame,
    file_path: str
) -> None:
    """
    Saves dataframe as CSV.

    Parameters
    ----------
    dataframe :
        Pandas dataframe.

    file_path :
        Output csv path.

    """


    try:


        file = Path(
            file_path
        )


        create_directory(
            file.parent
        )


        dataframe.to_csv(
            file,
            index=False
        )


        logger.info(
            f"Dataframe saved: {file}"
        )



    except Exception as error:


        logger.exception(
            "Failed saving dataframe"
        )


        raise error



# ==========================================================
# Load DataFrame
# ==========================================================


def load_dataframe(
    file_path: str
) -> pd.DataFrame:
    """
    Loads CSV file into dataframe.

    Parameters
    ----------
    file_path :
        CSV file path.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.

    """


    try:


        if not validate_file_exists(
            file_path
        ):

            raise FileNotFoundError(

                f"Dataset not found: {file_path}"

            )



        dataframe = pd.read_csv(
            file_path
        )


        logger.info(
            f"Dataset loaded: {file_path}"
        )


        return dataframe



    except Exception as error:


        logger.exception(
            "Failed loading dataframe"
        )


        raise error



# ==========================================================
# Get File Size
# ==========================================================


def get_file_size(
    file_path: str
) -> str:
    """
    Returns file size in MB.

    Parameters
    ----------
    file_path :
        File path.

    Returns
    -------
    str
        Size information.

    """


    try:


        size = Path(
            file_path
        ).stat().st_size


        size_mb = size / (
            1024 * 1024
        )


        return f"{size_mb:.2f} MB"



    except Exception as error:


        logger.exception(
            "Unable to calculate file size"
        )


        return "Unknown"



# ==========================================================
# Test Execution
# ==========================================================


if __name__ == "__main__":


    test_directory = "outputs/test"


    create_directory(
        test_directory
    )


    print(
        "Directory created successfully"
    )


    print(
        get_file_size(
            "data/raw/creditcard.csv"
        )
    )