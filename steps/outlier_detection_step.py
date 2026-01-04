import pandas as pd
import logging
from src.outlier_detection import (
    OutlierDetector,
    ZScoreOutlierDetection,
    IQROutlierDetection
)

from zenml import step

@step
def outlier_detection_step(df:pd.DataFrame,column_name: str) -> pd.DataFrame:

    if df is None:
        logging.info("Received a Nontype Dataframe")
        raise ValueError("Input df must be non-null pandas framework")
    
    if not isinstance(df,pd.DataFrame):
        logging.error(f"Expected pandas DataFrame, got {type(df)} instead.")
        raise ValueError("Input df must be a pandas DataFrame.")
    
    if column_name not in df.columns:
        logging.error(f"Column '{column_name}' does not exist in the DataFrame.")
        raise ValueError(f"Column '{column_name}' does not exist in the DataFrame.")
        # Ensure only numeric columns are passed
    df_numeric = df.select_dtypes(include=[int, float])

    outlier_detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    outliers = outlier_detector.execute_strategy(df_numeric)
    df_cleaned = outlier_detector.handle_outliers(df_numeric,method="remove")
    return df_cleaned