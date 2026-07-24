"""
Model persistence module.

This module is responsible for saving and loading
machine learning models using joblib.
"""

from pathlib import Path
import joblib

from src.utils.logger import get_logger


logger = get_logger(__name__)


def save_model(
    model,
    model_path: str
) -> None:
    """
    Save trained model to disk.

    Parameters
    ----------
    model:
        Trained machine learning model.

    model_path : str
        Path where model will be saved.

    Returns
    -------
    None
    """

    try:

        path = Path(model_path)

        # Create directory if not exists
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            model,
            path
        )

        logger.info(
            f"Model saved successfully at {path}"
        )

    except Exception as error:

        logger.exception(
            "Error while saving model"
        )

        raise error



def load_model(
    model_path: str
):
    """
    Load saved machine learning model.

    Parameters
    ----------
    model_path : str
        Location of saved model.

    Returns
    -------
    model
        Loaded ML model.
    """

    try:

        path = Path(model_path)

        if not path.exists():

            raise FileNotFoundError(
                f"Model not found: {path}"
            )


        model = joblib.load(path)


        logger.info(
            "Model loaded successfully"
        )


        return model


    except Exception as error:

        logger.exception(
            "Error while loading model"
        )

        raise error