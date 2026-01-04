from typing import Tuple

import pandas as pd
from src.data_splitter import DataSplitter,SimpleTrainTestStrategy
from zenml import step

@step
def data_splitter_step(df:pd.DataFrame,target_column:str
) -> Tuple[pd.DataFrame,pd.DataFrame,pd.Series,pd.Series]:
    
    splitter = DataSplitter(strategy=SimpleTrainTestStrategy())
    X_train, X_test, y_train, y_test = splitter.execute_strategy(df,target_column)
    return X_train, X_test, y_train, y_test