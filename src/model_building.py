import logging
from abc import ABC,abstractmethod
from typing import Any

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO,format = "%(asctime)s - %(levelname)s - %(message)s")

class ModelBuildingStrategy(ABC):
    @abstractmethod
    def build_and_train_model(self,X_train: pd.DataFrame,y_train: pd.Series) -> RegressorMixin:

        """
        Abstract method to build and train a model.

        Parameters:
        X_train (pd.DataFrame): The training data features.
        y_train (pd.Series): The training data labels/target.

        Returns:
        RegressorMixin: A trained scikit-learn model instance.
        """ 
        pass

class LinearRegressionStrategy(ModelBuildingStrategy):
    def build_and_train_model(self,X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """
        Builds and trains a linear regression model using scikit-learn.

        Parameters:
        X_train (pd.DataFrame): The training data features.
        y_train (pd.Series): The training data labels/target.

        Returns:
        Pipeline: A scikit-learn pipeline with a trained Linear Regression model.
        """

        if not isinstance(X_train,pd.DataFrame):
            raise ValueError("X_trai must be pandas Dataframe")
        if not isinstance(y_train,pd.Series):
            raise ValueError("y_train must be pandas series")
        
        logging.info("Initializing linear regression model with scaling")

        # Creating a pipeline with standard scaling and linear regression
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),  ## Feature scaling,
                ("model", LinearRegression())  ## Linear regression model
            ]
        )

        logging.info("Training Linear regression model")
        pipeline.fit(X_train,y_train)

        logging.info("Model training Completed.")
        return pipeline
    
class ModelBuilder:
    def __init__(self,strategy: ModelBuildingStrategy):
        self._strategy = strategy

    def set_strategy(self,strategy: ModelBuildingStrategy):
        logging.info("Switching model building strategy")
        self._strategy = strategy

    def execute_strategy(self,X_train: pd.DataFrame, y_train: pd.Series) -> RegressorMixin:
        logging.info("Building and training model using the selected strategy")
        return self._strategy.build_and_train_model(X_train,y_train)
    

