import pandas as pd
from src.feature_engineering import (
    FeatureEngineer,
    LogTransformation,
    MinMaxScaling,
    StandardScaling,
    OneHotEncoding
)
from zenml import step

@step
def feature_engineering_step(
    df:pd.DataFrame,strategy: str = "log",features: list  = None
) -> pd.DataFrame:
    
    if features is None:
        features = [] ## Or an raise an error if feature are required

    if strategy == "log":
        engineer = FeatureEngineer(LogTransformation(features))
    elif strategy == "standard_scaling":
        engineer = FeatureEngineer(StandardScaling(features))
    elif strategy == "minmax_scaling":
        engineer = FeatureEngineer(MinMaxScaling(features))
    elif strategy == "onehot_encoding":
        engineer = FeatureEngineer(OneHotEncoding(features))
    else:
        raise ValueError(f"Unsupported feature engineering strategy: {strategy}")
    
    transformed_df = engineer.execute_strategy(df)
    return transformed_df