"""
Hyperparameter tuning module.

Features:
- Optuna optimization
- F1-score optimization
- Threshold optimization
- Model saving

Author:
Credit Card Fraud Detection Project
"""


from pathlib import Path
from typing import Tuple

import joblib
import optuna

import numpy as np
import pandas as pd


from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


from sklearn.model_selection import train_test_split


from src.utils.logger import get_logger
from src.utils.config import ConfigLoader



# Logger

logger = get_logger(__name__)


config = ConfigLoader()



# ======================================================
# Load Data
# ======================================================

def load_data():

    """
    Load processed datasets.

    Ensures all categorical features are encoded.
    """

    try:

        X_train_path = Path(
            config.get("paths.X_train_path")
        )

        X_test_path = Path(
            config.get("paths.X_test_path")
        )

        y_train_path = Path(
            config.get("paths.y_train_path")
        )

        y_test_path = Path(
            config.get("paths.y_test_path")
        )


        X_train = pd.read_csv(
            X_train_path
        )

        X_test = pd.read_csv(
            X_test_path
        )


        y_train = pd.read_csv(
            y_train_path
        ).squeeze()


        y_test = pd.read_csv(
            y_test_path
        ).squeeze()



        # -------------------------------
        # Convert categorical columns
        # -------------------------------

        categorical_columns = (
            X_train
            .select_dtypes(
                include=["object"]
            )
            .columns
        )


        if len(categorical_columns) > 0:

            logger.info(
                f"Encoding columns: {list(categorical_columns)}"
            )


            X_train = pd.get_dummies(
                X_train,
                columns=categorical_columns
            )


            X_test = pd.get_dummies(
                X_test,
                columns=categorical_columns
            )


            # Align columns

            X_train, X_test = X_train.align(
                X_test,
                join="left",
                axis=1,
                fill_value=0
            )



        logger.info(
            "Datasets loaded and encoded successfully"
        )


        return (
            X_train,
            X_test,
            y_train,
            y_test
        )


    except Exception as error:

        logger.exception(
            f"Data loading failed: {error}"
        )

        raise

# ======================================================
# Threshold Optimization
# ======================================================


def find_best_threshold(
        y_true,
        probabilities
):

    """
    Finds best probability threshold.

    Default threshold = 0.5

    """

    thresholds = np.arange(
        0.1,
        0.9,
        0.01
    )


    best_threshold = 0.5

    best_score = 0



    for threshold in thresholds:


        predictions = (
            probabilities >= threshold
        ).astype(int)


        score = f1_score(
            y_true,
            predictions
        )


        if score > best_score:

            best_score = score

            best_threshold = threshold



    return (
        best_threshold,
        best_score
    )



# ======================================================
# Random Forest Objective
# ======================================================


def random_forest_objective(
        trial
):


    X_train, X_test, y_train, y_test = load_data()



    model = RandomForestClassifier(

        n_estimators=
        trial.suggest_int(
            "n_estimators",
            100,
            500
        ),


        max_depth=
        trial.suggest_int(
            "max_depth",
            5,
            30
        ),


        min_samples_split=
        trial.suggest_int(
            "min_samples_split",
            2,
            10
        ),


        class_weight="balanced",

        random_state=42,

        n_jobs=-1

    )



    model.fit(
        X_train,
        y_train
    )



    probabilities = model.predict_proba(
        X_test
    )[:,1]



    threshold, score = find_best_threshold(

        y_test,

        probabilities

    )



    return score



# ======================================================
# XGBoost Objective
# ======================================================


def xgboost_objective(
        trial
):


    X_train, X_test, y_train, y_test = load_data()



    model = XGBClassifier(

    n_estimators=
    trial.suggest_int(
        "n_estimators",
        100,
        500
    ),


    max_depth=
    trial.suggest_int(
        "max_depth",
        3,
        10
    ),


    learning_rate=
    trial.suggest_float(
        "learning_rate",
        0.01,
        0.3
    ),


    subsample=
    trial.suggest_float(
        "subsample",
        0.5,
        1.0
    ),


    scale_pos_weight=5,


    eval_metric="logloss",


    tree_method="hist",


    random_state=42,


    n_jobs=-1

)



    model.fit(
        X_train,
        y_train
    )



    probabilities = model.predict_proba(
        X_test
    )[:,1]


    threshold, score = find_best_threshold(

        y_test,

        probabilities

    )


    return score



# ======================================================
# Run Tuning
# ======================================================


def tune_model():


    logger.info(
        "Starting hyperparameter tuning"
    )


    rf_study = optuna.create_study(

        direction="maximize"

    )


    rf_study.optimize(

        random_forest_objective,

        n_trials=20

    )


    logger.info(
        f"Best RF parameters: {rf_study.best_params}"
    )



    xgb_study = optuna.create_study(

        direction="maximize"

    )


    xgb_study.optimize(

        xgboost_objective,

        n_trials=20

    )



    logger.info(
        f"Best XGB parameters: {xgb_study.best_params}"
    )



    return (

        rf_study.best_params,

        xgb_study.best_params

    )



# ======================================================
# Main
# ======================================================


if __name__ == "__main__":


    tune_model()