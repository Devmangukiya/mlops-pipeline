from abc import ABC,abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns



class MultivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self,df:pd.DataFrame):
        pass

class CorrelationHeatMap(MultivariateAnalysisStrategy):
    def analyze(self,df:pd.DataFrame):
        plt.figure(figsize=(12,10))
        sns.heatmap(df.corr(),annot=True,fmt=".2f",cmap="coolwarm",linewidths=0.5)
        plt.title("Correlation Heatmap")
        plt.show()


class PairPlot(MultivariateAnalysisStrategy):
    def analyze(self,df:pd.DataFrame):
        sns.pairplot(df)
        plt.title("Pair plot of select features", y=1.02)
        plt.show()

class MultiVariateAnalyzer:
    def __init__(self,strategy:MultivariateAnalysisStrategy):
        self._strategy = strategy

    def set_strategy(self,strategy: MultivariateAnalysisStrategy):
        self._strategy = strategy

    def execute_strategy(self,df: pd.DataFrame):
        self._strategy.analyze(df)