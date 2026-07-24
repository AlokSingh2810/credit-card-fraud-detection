"""
Production Configuration Management Module.

Responsibilities:
- Load YAML configuration
- Validate configuration file
- Provide configuration access
- Handle configuration errors
- Integrate logging

Author:
Credit Card Fraud Detection Project
"""


from pathlib import Path
from typing import Any, Dict

import yaml


from src.utils.logger import get_logger



# ==========================================================
# Logger
# ==========================================================


logger = get_logger(
    name=__name__
)



# ==========================================================
# Custom Exception
# ==========================================================


class ConfigurationError(Exception):
    """
    Custom exception for configuration related errors.
    """

    pass



# ==========================================================
# Configuration Loader Class
# ==========================================================


class ConfigLoader:
    """
    Loads and manages project configuration.

    Parameters
    ----------
    config_path : str
        Path of yaml configuration file.

    """


    def __init__(
        self,
        config_path: str = "config/config.yaml"
    ) -> None:


        self.config_path = Path(
            config_path
        )


        self.config: Dict[str, Any] = {}


        self.load()



    # ------------------------------------------------------
    # Load YAML File
    # ------------------------------------------------------

    def load(self) -> None:
        """
        Load configuration from yaml file.

        Raises
        ------
        ConfigurationError
            If configuration file is missing
            or invalid.
        """


        try:


            # Check file exists

            if not self.config_path.exists():

                raise ConfigurationError(

                    f"Configuration file not found: "
                    f"{self.config_path}"

                )



            # Check empty file

            if self.config_path.stat().st_size == 0:

                raise ConfigurationError(

                    "Configuration file is empty"

                )



            # Read YAML

            with open(
                self.config_path,
                "r",
                encoding="utf-8"
            ) as file:
                
                print("Loading config from:", self.config_path.resolve())


                self.config = yaml.safe_load(
                    file
                )



            # Validate YAML content

            if not self.config:


                raise ConfigurationError(

                    "Configuration file contains no data"

                )



            logger.info(

                "Configuration loaded successfully"

            )



        except yaml.YAMLError as error:


            logger.exception(

                "Invalid YAML format"

            )


            raise ConfigurationError(

                "Invalid YAML configuration"

            ) from error



        except Exception as error:


            logger.exception(

                "Failed to load configuration"

            )


            raise ConfigurationError(

                str(error)

            ) from error



    # ------------------------------------------------------
    # Get Complete Configuration
    # ------------------------------------------------------

    def get_all(self) -> Dict[str, Any]:
        """
        Returns complete configuration.

        Returns
        -------
        Dict
            Configuration dictionary.

        """


        return self.config



    # ------------------------------------------------------
    # Get Nested Configuration
    # ------------------------------------------------------

    def get(
        self,
        key: str,
        default: Any = None
    ) -> Any:
        """
        Get configuration value using dot notation.

        Example
        -------
        config.get("data.raw_data_path")

        """


        try:


            value = self.config


            for item in key.split("."):


                value = value[item]


            return value



        except KeyError:


            logger.warning(

                f"Configuration key missing: {key}"

            )


            return default



    # ------------------------------------------------------
    # Check Key Exists
    # ------------------------------------------------------

    def exists(
        self,
        key: str
    ) -> bool:
        """
        Check whether configuration key exists.
        """


        try:

            self.get(key)

            return True


        except Exception:

            return False



# ==========================================================
# Create Global Configuration Object
# ==========================================================


config = ConfigLoader()



# ==========================================================
# Test Configuration Loader
# ==========================================================


if __name__ == "__main__":


    print(
        config.get_all()
    )


    print(
        config.get(
            "project.name"
        )
    )


    print(
        config.get(
            "data.raw_data_path"
        )
    )