"""
Production Data Preprocessing Pipeline.

Responsibilities:
- Feature engineering
- Train/Test split
- Scaling
- Encoding
- SMOTE handling
- Save preprocessing pipeline

Author:
    Alok Singh
"""


from pathlib import Path

from typing import Tuple, Any


import pandas as pd
import numpy as np


from sklearn.model_selection import train_test_split


from sklearn.compose import ColumnTransformer


from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)


from imblearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE



from src.utils.logger import get_logger

from src.utils.config import ConfigLoader

from src.utils.helper import save_object



# ======================================================
# Logger
# ======================================================

logger = get_logger(
    __name__
)



# ======================================================
# Exception
# ======================================================


class PreprocessingError(Exception):

    """
    Custom preprocessing exception.
    """

    pass



# ======================================================
# Data Preprocessor
# ======================================================


class DataPreprocessor:

    def __init__(self, dataframe, config):
        self.dataframe = dataframe
        self.config = config

        self.random_seed = (
            self.config
            .get("general", {})
            .get("random_seed", 42)
        )

        try:
            # -----------------------------
            # Data Configuration
            # -----------------------------

            self.test_size = (
                self.config
                .get("data", {})
                .get("test_size", 0.2)
            )

            self.target_column = (
                self.config
                .get("data", {})
                .get("target_column", "Class")
            )

            # -----------------------------
            # Preprocessing Configuration
            # -----------------------------
            preprocessing_config = (
                self.config
                .get("preprocessing", {})
            )

            self.numerical_columns = (
                preprocessing_config
                .get("numerical_columns", [])
            )

            self.categorical_columns = (
                preprocessing_config
                .get("categorical_columns", [])
            )

            self.handle_imbalance = (
                preprocessing_config
                .get("handle_class_imbalance", False)
            )

            # -----------------------------
            # Model Paths
            # -----------------------------
            model_config = (
                self.config
                .get("model", {})
            )

            self.model_directory = Path(
                model_config
                .get("save_directory", "models")
            )

            self.preprocessing_path = (
                self.model_directory
                /
                model_config
                .get("preprocessing_pipeline", "preprocessor.pkl")
            )

            # Create model directory safely
            self.model_directory.mkdir(
                parents=True,
                exist_ok=True
            )

            logger.info("Data preprocessor initialized successfully")

        except Exception as error:
            logger.exception("Preprocessor initialization failed")
            raise PreprocessingError(error)

    def process(self):
        """
        Execute preprocessing workflow.
        """
        return self.preprocess(self.dataframe)

        
    # ======================================================
    # Feature Engineering
    # ======================================================


    def create_features(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create fraud detection features.

        Features:
        - Hour
        - Day
        - Log transformed Amount
        - Amount category

        Parameters
        ----------
        dataframe:
            Raw dataframe

        Returns
        -------
        pd.DataFrame
            Feature engineered dataframe
        """

        try:

            logger.info(
                "Feature engineering started"
            )


            df = dataframe.copy()



            feature_config = (
                self.config.get(
                    "feature_engineering"
                )
            )



            # -----------------------------------
            # Time Features
            # -----------------------------------

            if feature_config.get(
                "create_time_features"
            ):


                if "Time" in df.columns:


                    df["Hour"] = (

                        df["Time"]
                        //
                        3600

                    ) % 24



                    df["Day"] = (

                        df["Time"]
                        //
                        (3600*24)

                    )



            # -----------------------------------
            # Amount Log Transformation
            # -----------------------------------

            if feature_config.get(
                "create_amount_log"
            ):


                if "Amount" in df.columns:


                    df["Amount_Log"] = np.log1p(
                        df["Amount"]
                    )



            # -----------------------------------
            # Amount Categories
            # -----------------------------------

            if feature_config.get(
                "create_amount_bins"
            ):


                if "Amount" in df.columns:


                    bins = (
                        self.config
                        .get("feature_engineering", {})
                        .get("amount_bins", {})
                        .get("bins")
                    )

                    labels = (
                        self.config
                        .get("feature_engineering", {})
                        .get("amount_bins", {})
                        .get("labels")
                    )

                    if bins is None or labels is None:

                        raise PreprocessingError(
                            "Amount bin configuration missing in config,yaml"
                        )


                    df["Amount_Category"] = pd.cut(

                        df["Amount"],

                        bins=bins,

                        labels=labels

                    )



                    # Convert category
                    # to string for encoder

                    df["Amount_Category"] = (
                        df["Amount_Category"]
                        .astype(str)
                    )



            # -----------------------------------
            # Remove Original Time
            # -----------------------------------

            if feature_config.get(
                "remove_original_time"
            ):


                if "Time" in df.columns:


                    df.drop(

                        columns=[
                            "Time"
                        ],

                        inplace=True

                    )



            logger.info(
                "Feature engineering completed"
            )


            return df



        except Exception as error:


            logger.exception(
                "Feature engineering failed"
            )


            raise PreprocessingError(
                error
            )



    # ======================================================
    # Build Column Transformer
    # ======================================================


    def build_preprocessor(self) -> ColumnTransformer:
        """
        Create preprocessing transformer.

        Applies:

        Numerical:
            StandardScaler

        Categorical:
            OneHotEncoder

        """

        try:


            logger.info(
                "Building column transformer"
            )


            transformers = []



            # -----------------------------------
            # Numerical Processing
            # -----------------------------------

            if self.numerical_columns:


                transformers.append(

                    (

                        "numerical",

                        StandardScaler(),

                        self.numerical_columns

                    )

                )



            # -----------------------------------
            # Categorical Processing
            # -----------------------------------

            if self.categorical_columns:


                transformers.append(

                    (

                        "categorical",

                        OneHotEncoder(

                            handle_unknown="ignore"

                        ),

                        self.categorical_columns

                    )

                )



            preprocessor = ColumnTransformer(

                transformers=transformers,

                remainder="passthrough"

            )



            logger.info(
                "Column transformer created"
            )



            return preprocessor



        except Exception as error:


            logger.exception(
                "Column transformer creation failed"
            )


            raise PreprocessingError(
                error
            )



    # ======================================================
    # Train Test Split
    # ======================================================


    def split_data(
        self,
        dataframe: pd.DataFrame
    ) -> Tuple:


        """
        Split dataset.

        Returns:

        X_train
        X_test
        y_train
        y_test

        """

        try:


            logger.info(
                "Splitting dataset"
            )



            X = dataframe.drop(

                columns=[
                    self.target_column
                ]

            )



            y = dataframe[
                self.target_column
            ]



            X_train, X_test, y_train, y_test = (

                train_test_split(

                    X,

                    y,

                    test_size=self.test_size,

                    random_state=self.random_seed,

                    stratify=y

                )

            )



            logger.info(

                f"X_train shape: {X_train.shape}"

            )


            logger.info(

                f"X_test shape: {X_test.shape}"

            )



            # -----------------------------------
            # Save Test Data
            # Required by evaluate.py
            # -----------------------------------


            for key in [
                "X_train_path",
                "X_test_path",
                "y_train_path",
                "y_test_path",
            ]:
                path = self.config.get("paths", {}).get(key)
                
                if path is None:
                     
                     raise PreprocessingError(f"Missing configuration: paths.{key}")
                
                Path(path).parent.mkdir(
                    parents=True,
                    exist_ok=True
                )


            X_train.to_csv(

                self.config.get("paths", {}).get("X_train_path"),

                index=False

            )



            X_test.to_csv(

                self.config.get("paths", {}).get("X_test_path"),

                index=False

            )



            y_train.to_csv(

                self.config.get("paths", {}).get("y_train_path"),

                index=False

            )



            y_test.to_csv(

                self.config.get("paths", {}).get("y_test_path"),

                index=False

            )



            logger.info(
                "Train and test datasets saved"
            )



            return (

                X_train,

                X_test,

                y_train,

                y_test

            )



        except Exception as error:


            logger.exception(
                "Train test split failed"
            )


            raise PreprocessingError(
                error
            )
        
    # ======================================================
    # Build Complete Pipeline
    # ======================================================


    def build_pipeline(self):
        """
        Create complete preprocessing pipeline.

        Pipeline:

        1. Column Transformer
        2. SMOTE (training only)

        Returns
        -------
        Pipeline

        """

        try:

            logger.info(
                "Creating preprocessing pipeline"
            )


            transformer = (
                self.build_preprocessor()
            )



            steps = [

                (
                    "preprocessor",
                    transformer
                )

            ]



            # -----------------------------------
            # Add SMOTE
            # -----------------------------------

            if self.handle_imbalance:

                smote_config = self.config.get(

                    "preprocessing", {}
                    
                ).get(

                    "smote", {}

                )

                steps.append(

                    (

                        "smote",

                        SMOTE(**smote_config)

                    )

                )



            pipeline = Pipeline(

                steps=steps

            )

            self.preprocessing_pipeline = pipeline

            logger.info(
                "Complete preprocessing pipeline created"
            )


            return pipeline



        except Exception as error:


            logger.exception(
                "Pipeline creation failed"
            )


            raise PreprocessingError(
                error
            )



    # ======================================================
    # Save Preprocessor
    # ======================================================


    def save_preprocessor(
        self,
        pipeline
    ) -> None:
        """
        Save preprocessing pipeline.

        Saves:

        models/preprocessor.pkl

        """

        try:


            self.model_directory.mkdir(

                parents=True,

                exist_ok=True

            )



            save_object(

                pipeline,

                str(
                    self.preprocessing_path
                )

            )



            logger.info(

                f"Preprocessor saved at "
                f"{self.preprocessing_path}"

            )



        except Exception as error:


            logger.exception(
                "Preprocessor saving failed"
            )


            raise PreprocessingError(
                error
            )



    # ======================================================
    # Apply Pipeline
    # ======================================================


    def apply_pipeline(
        self,
        pipeline,
        X_train,
        y_train,
        X_test,
        y_test
    ):
        """
        Apply preprocessing.

        Training:
            fit_transform + SMOTE

        Testing:
            only transform

        """

        try:


            logger.info(
                "Applying preprocessing pipeline"
            )



            # -----------------------------------
            # Training data
            # -----------------------------------


            X_train_processed, y_train_processed = (

                pipeline.fit_resample(

                    X_train,

                    y_train

                )

            )



            logger.info(

                f"Training data after SMOTE: "
                f"{X_train_processed.shape}"

            )



            # -----------------------------------
            # Testing data
            # -----------------------------------

            preprocessor = (

                pipeline
                .named_steps[
                    "preprocessor"
                ]

            )



            X_test_processed = (

                preprocessor.transform(

                    X_test

                )

            )

            y_test_processed = y_test



            logger.info(

                f"Testing data after transform: "
                f"{X_test_processed.shape}"

            )



            return (

                X_train_processed,

                X_test_processed,

                y_train_processed,

                y_test_processed              

            )



        except Exception as error:


            logger.exception(
                "Pipeline transformation failed"
            )


            raise PreprocessingError(
                error
            )
        
    # ======================================================
    # Complete Preprocessing Workflow
    # ======================================================


    def preprocess(
        self,
        dataframe: pd.DataFrame
    ) -> Tuple:
        """
        Execute complete preprocessing pipeline.

        Returns
        -------
        Tuple:

        X_train_processed
        X_test_processed
        y_train_processed
        y_test

        """

        try:

            logger.info(
                "Complete preprocessing started"
            )



            # -----------------------------------
            # Feature Engineering
            # -----------------------------------

            dataframe = self.create_features(
                dataframe
            )



            # -----------------------------------
            # Split Dataset
            # -----------------------------------

            (
                X_train,
                X_test,
                y_train,
                y_test

            ) = self.split_data(
                dataframe
            )



            # -----------------------------------
            # Create Pipeline
            # -----------------------------------

            pipeline = self.build_pipeline()



            # -----------------------------------
            # Apply Pipeline
            # -----------------------------------

            result = self.apply_pipeline(
                pipeline,

                X_train,

                y_train,

                X_test,

                y_test

            )
            
            (
                X_train_processed,
                X_test_processed,
                y_train_processed,
                y_test_processed,
                ) = result

            

            # -----------------------------------
            # Save Preprocessor only
            # -----------------------------------

            preprocessor = pipeline.named_steps["preprocessor"]

            self.save_preprocessor(preprocessor)



            logger.info(
                "Complete preprocessing finished"
            )



            return (

                X_train_processed,

                X_test_processed,

                y_train_processed,

                y_test_processed,

            )



        except Exception as error:


            logger.exception(
                "Preprocessing workflow failed"
            )


            raise PreprocessingError(
                error
            )



# ======================================================
# Standalone Function
# ======================================================


def preprocess_data(
    dataframe: pd.DataFrame
) -> Tuple:
    """
    Shortcut preprocessing function.

    """

    config = ConfigLoader().config

    processor = DataPreprocessor(
        dataframe=dataframe,
        config=config
    )


    return processor.preprocess(
        dataframe
    )

# ======================================================
# Testing
# ======================================================


if __name__ == "__main__":


    from src.data.loader import load_dataset



    try:


        logger.info(
            "Loading dataset"
        )


        dataframe = load_dataset()



        (
            X_train,
            X_test,
            y_train,
            y_test,

        ) = preprocess_data(
            dataframe
        )



        print(
            "\nPreprocessing Completed Successfully"
        )



        print(
            "\nTraining Data Shape:",
            X_train.shape
        )



        print(
            "Testing Data Shape:",
            X_test.shape
        )



        print(
            "\nClass Distribution After SMOTE:"
        )



        print(
            y_train.value_counts()
        )



        print(
            "\nPreprocessor saved successfully"
        )


    except Exception as error:


        logger.exception(
            "Preprocessing execution failed"
        )


        print(
            f"Error: {error}"
        )