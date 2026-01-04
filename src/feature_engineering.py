import logging
from abc import ABC,abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder,StandardScaler

logging.basicConfig(level=logging.INFO,format = "%(asctime)s - %(levelname)s - %(message)s")

class FeatureEngineerStrategy(ABC):
    @abstractmethod
    def apply_transformation(self,df:pd.DataFrame) -> pd.DataFrame:
        pass


class LogTransformation(FeatureEngineerStrategy):
    def __init__(self,features):
        self.features = features

    def apply_transformation(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"Applying log transformations to features: {self.features}")
        df_transformed = df.copy()
        for feature in self.features:
            df_transformed[feature] = np.log1p(
                df[feature]
            )
        logging.info("Log transformation completed")
        return df_transformed
    

class StandardScaling(FeatureEngineerStrategy):
    def __init__(self,features):
        self.features = features
        self.scaler = StandardScaler()

    def apply_transformation(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"applying standard scaling to features: {self.features}")
        df_transformed = df.copy()
        df_transformed[self.features] = self.scaler.fit_transform(df[self.features])
        logging.info("Standrd scaling completed")
        return df_transformed

class MinMaxScaling(FeatureEngineerStrategy):
    def __init__(self,features,feature_range = (0,1)):
        self.features=features
        self.scaler = MinMaxScaler(feature_range=feature_range)

    def apply_transformation(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"Applying min-max scaling to features: {self.features} with range {self.scaler.feature_range}")

        df_transformed = df.copy()
        df_transformed[self.features] = self.scaler.fit_transform(df[self.features])
        logging.info("Min-Max Scaling Completed")
        return df_transformed
    

class OneHotEncoding(FeatureEngineerStrategy):
    def __init__(self,features):
        self.features = features
        self.encoder= OneHotEncoder(sparse=False,drop="first")

    def apply_transformation(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info(f"Applying one-hot encoding to features: {self.features}")
        df_transformed= df.copy()
        encoded_df = pd.DataFrame(
            self.encoder.fit_transform(df[self.features]),
            columns=self.encoder.get_feature_names_out(self.features)
        )
        df_transformed = df_transformed.drop(columns=self.features).reset_index(drop=True)
        df_transformed = pd.concat([df_transformed,encoded_df],axis=1)
        logging.info("One-hot encoding completed.")
        return df_transformed
    

class FeatureEngineer:
    def __init__(self,strategy:FeatureEngineerStrategy):
        self._strategy = strategy

    def set_strategy(self,strategy: FeatureEngineerStrategy):
        self._strategy = strategy

    def execute_strategy(self,df:pd.DataFrame) -> pd.DataFrame:
        logging.info("Applying feature engineering strategy")
        return self._strategy.apply_transformation(df)