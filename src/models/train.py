"""
Model Training Module

Responsibilities:
- Load preprocessed data
- Train multiple ML models
- Evaluate models
- Select best model
- Save trained model
- Save preprocessing pipeline

Models:
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Author:
    Alok Singh
"""


from pathlib import Path
from typing import Dict, Tuple, Any


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


from src.utils.logger import get_logger
from src.utils.helper import save_object

import json

# ======================================================
# Logger
# ======================================================

logger = get_logger(
    __name__
)



# ======================================================
# Custom Exception
# ======================================================

class ModelTrainingError(Exception):
    """
    Custom exception for training errors.
    """

    pass



# ======================================================
# Model Trainer
# ======================================================

class ModelTrainer:
    """
    Handles model training and saving.
    """


    def __init__(
        self,
        config
    ) -> None:

        try:

            self.config = config


            self.random_seed = (
                self.config
                .get(
                    "general",
                    {}
                )
                .get(
                    "random_seed",
                    42
                )
            )


            self.model_directory = Path(
                self.config
                .get(
                    "model",
                    {}
                )
                .get(
                    "save_directory",
                    "models"
                )
            )


            self.best_model_name = (
                self.config
                .get(
                    "model",
                    {}
                )
                .get(
                    "best_model_name",
                    "best_model.pkl"
                )
            )


            self.model_directory.mkdir(
                parents=True,
                exist_ok=True
            )


            logger.info(
                "Model trainer initialized"
            )


        except Exception as error:


            logger.exception(
                "Trainer initialization failed"
            )


            raise ModelTrainingError(
                error
            )

# ==================================================
# Create Models
# ==================================================

    def create_models(self) -> Dict[str, Any]:

        try:

            logger.info("Creating models")

            models = {}

            models_config = self.config.get("models", {})

            logger.info(f"Config keys: {list(self.config.keys())}")
            logger.info(f"Models config: {models_config}")
            logger.info(f"Logistic config: {models_config.get('logistic_regression')}")
            logger.info(f"Enabled: {models_config.get('logistic_regression', {}).get('enabled')}")

            # Logistic Regression
            lr = models_config.get("logistic_regression", {})
            if lr.get("enabled", False):

                models["Logistic Regression"] = LogisticRegression(
                    max_iter=lr.get("max_iter", 1000),
                    class_weight=lr.get("class_weight", "balanced"),
                    random_state=lr.get("random_state", self.random_seed)
                )

            # Random Forest
            rf = models_config.get("random_forest", {})
            if rf.get("enabled", False):

                models["Random Forest"] = RandomForestClassifier(
                    n_estimators=rf.get("n_estimators", 300),
                    max_depth=rf.get("max_depth"),
                    min_samples_split=rf.get("min_samples_split", 2),
                    min_samples_leaf=rf.get("min_samples_leaf", 1),
                    class_weight=rf.get("class_weight", "balanced"),
                    random_state=rf.get("random_state", self.random_seed),
                    n_jobs=rf.get("n_jobs", -1)
                )

            # XGBoost
            xgb = models_config.get("xgboost", {})
            if xgb.get("enabled", False):

                models["XGBoost"] = XGBClassifier(
                    n_estimators=xgb.get("n_estimators", 300),
                    learning_rate=xgb.get("learning_rate", 0.05),
                    max_depth=xgb.get("max_depth", 6),
                    subsample=xgb.get("subsample", 0.8),
                    colsample_bytree=xgb.get("colsample_bytree", 0.8),
                    random_state=xgb.get("random_state", self.random_seed),
                    eval_metric="logloss",
                    use_label_encoder=False,
                    n_jobs=-1
                )

            # LightGBM
            lgbm = models_config.get("lightgbm", {})
            if lgbm.get("enabled", False):

                models["LightGBM"] = LGBMClassifier(
                    n_estimators=lgbm.get("n_estimators", 300),
                    learning_rate=lgbm.get("learning_rate", 0.05),
                    num_leaves=lgbm.get("num_leaves", 31),
                    random_state=lgbm.get("random_state", self.random_seed),
                    verbosity=lgbm.get("verbosity", -1)
                )

            logger.info(f"Models created: {list(models.keys())}")

            return models

        except Exception as error:

            logger.exception("Model creation failed")
            raise ModelTrainingError(error)



    # ==================================================
    # Evaluate Model
    # ==================================================

    def evaluate_model(
        self,
        model,
        X_test,
        y_test
    ) -> Dict[str,float]:

        """
        Evaluate model performance.
        """


        try:

            predictions = model.predict(
                X_test
            )


            probabilities = model.predict_proba(
                X_test
            )[:,1]



            metrics = {


                "accuracy":
                    accuracy_score(
                        y_test,
                        predictions
                    ),


                "precision":
                    precision_score(
                        y_test,
                        predictions,
                        zero_division=0
                    ),


                "recall":
                    recall_score(
                        y_test,
                        predictions,
                        zero_division=0
                    ),


                "f1_score":
                    f1_score(
                        y_test,
                        predictions,
                        zero_division=0
                    ),


                "roc_auc":
                    roc_auc_score(
                        y_test,
                        probabilities
                    )

            }


            return metrics



        except Exception as error:


            logger.exception(
                "Evaluation failed"
            )


            raise ModelTrainingError(
                error
            )



    # ==================================================
    # Train Models
    # ==================================================

    def train_models(
        self,
        models,
        X_train,
        y_train,
        X_test,
        y_test
    ) -> Tuple[Any,Dict]:


        try:

            results = {}


            best_model = None


            best_score = 0



            for name, model in models.items():


                logger.info(
                    f"Training {name}"
                )


                model.fit(
                    X_train,
                    y_train
                )


                metrics = self.evaluate_model(
                    model,
                    X_test,
                    y_test
                )


                results[name] = metrics



                logger.info(
                    f"{name}: {metrics}"
                )



                if metrics["f1_score"] > best_score:


                    best_score = (
                        metrics["f1_score"]
                    )


                    best_model = model



            logger.info(
                f"Best F1 Score: {best_score}"
            )


            return (
                best_model,
                results
            )



        except Exception as error:


            logger.exception(
                "Training failed"
            )


            raise ModelTrainingError(
                error
            )



    # ==================================================
    # Save Model
    # ==================================================

    def save_model(
        self,
        model: Any
    )-> None:


        try:

            self.model_directory.mkdir(
                parents=True,
                exist_ok=True
            )


            path = (
                self.model_directory /
                self.best_model_name
            )


            save_object(
                model,
                str(path)
            )


            logger.info(
                f"Model saved: {path}"
            )



        except Exception as error:


            logger.exception(
                "Model saving failed"
            )

            raise error


    # ==================================================
    # Complete Training Pipeline
    # ==================================================

    def train(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ) -> Tuple[Any, Dict]:


        try:


            models = self.create_models()

            if not models:
                 raise ModelTrainingError(
                      "No models were created. Check config.yml."
                      )


            best_model, results = (
                self.train_models(

                    models,

                    X_train,

                    y_train,

                    X_test,

                    y_test,
                )
            )



            self.save_model(
                best_model
            )

            results_path = (
                 self.model_directory /
                 "training_results.json"
                 )
            
            with open(results_path, "w") as file:
                 
                 json.dump(results, file, indent=4)

            logger.info(

                f"Training results saved to {results_path}"
            )



            return best_model, results



        except Exception as error:


            logger.exception(
                "Complete training failed"
            )


            raise ModelTrainingError(
                error
            )






# ======================================================
# Main
# ======================================================

if __name__ == "__main__":

    logger.info(
        "Training module executed"
    )