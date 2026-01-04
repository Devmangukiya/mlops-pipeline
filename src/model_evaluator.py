import logging
from abc import ABC,abstractmethod
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import r2_score,mean_squared_error

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class ModelEvaluationStrategy(ABC):
    @abstractmethod
    def evaluate_model(
        self,model: RegressorMixin,X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict:
        
        pass

class RegressionModelEvaluationStrategy(ModelEvaluationStrategy):
    def evaluate_model(self,model:RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series) -> dict:

        logging.info("Predicting using the  trained model")
        y_pred = model.predict(X_test)

        logging.info("Calculating evaluation metrics")
        mse = mean_squared_error(y_pred,y_test)
        r2 = r2_score(y_pred, y_test)
        
        metrics = {"Mean Squared Error": mse, "R-Squared": r2}

        logging.info(f"Model evaluation metrics: {metrics}")
        return metrics
    

class ModelEvaluator:
    def __init__(self,strategy: ModelEvaluationStrategy):
        self._strategy = strategy

    def set_strategy(self,strategy: ModelEvaluationStrategy):
        self._strategy = strategy

    def execute_strategy(self,model:RegressorMixin,X_test:pd.DataFrame,y_test: pd.Series):
        logging.info("Evaluating the model using selected strategy")
        return self._strategy.evaluate_model(model,X_test,y_test)
    
    