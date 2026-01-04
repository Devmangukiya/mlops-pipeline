import logging
from abc import ABC,abstractmethod
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s")

class DataSplitterStrategy(ABC):
    @abstractmethod
    def split_data(self,df:pd.DataFrame,target_column: str):
        pass

class SimpleTrainTestStrategy(DataSplitterStrategy):
    def __init__(self,test_size=0.2,random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def split_data(self,df:pd.DataFrame,target_column: str):
        logging.info("Performing simple train-test split")
        X = df.drop(columns=[target_column])
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(X,y,
                                                            test_size = self.test_size,
                                                            random_state= self.random_state)
        
        logging.info("train-test split completed")
        return X_train,X_test,y_train,y_test
    
class DataSplitter:
    def __init__(self,strategy: DataSplitterStrategy):
        self._strategy = strategy

    def set_strategy(self,strategy: DataSplitterStrategy):
        self._strategy = strategy
    
    def execute_strategy(self,df:pd.DataFrame,target_column: str):
        return self._strategy.split_data(df,target_column) 