import logging
from abc import ABC,abstractmethod
import pandas as pd


logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s")


class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self,df:pd.DataFrame) -> pd.DataFrame:
        pass

class DropMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self,axis=0,thresh=None):
        self.axis = axis  ## 0 for rows and 1 for columns
        self.thresh = thresh 

    def handle(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"Dropping missing value with axis {self.axis} and thresh = {self.thresh}")
        df_cleaned = df.dropna(axis=self.axis,thresh=self.thresh)
        logging.info("Missing value cleaned")
        return df_cleaned
    
class FillMissingValueStrategy(MissingValueHandlingStrategy):
    def __init__(self,method="mean",fill_value =None):
        self.method = method
        self.fill_value = fill_value

    def handle(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"Filling missing value using method : {self.method}")

        df_cleaned = df.copy()
        if self.method == "mean":
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].mean()
            )

        elif self.method == "median":
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].median()
            )

        elif self.method == "mode":
            for column in df_cleaned.columns:
                df_cleaned[column].fillna(
                    df[column].mode().iloc[0],inplace=True
                )
        elif self.method == "constant":
            df_cleaned = df_cleaned.fillna(self.fill_value)
        else: 
            logging.warning(f"Unknown method {self.method}. No Missing values handled")

        logging.info("Missing values filled")
        return df_cleaned
    
class MissingValueHandler:
    def __init__(self,strategy: MissingValueHandlingStrategy):
        self._strategy = strategy
    
    def set_strategy(self,strategy: MissingValueHandlingStrategy):
        self._strategy = strategy

    def execute_strategy(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info("Executing missing value handling strategy")
        return self._strategy.handle(df)
    
