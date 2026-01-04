from abc import ABC,abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class MissingValueAnalysisTemplate(ABC):
    def analyze(self,df:pd.DataFrame):
        self.identify_missing_values(df)
        self.visualize_missing_values(df)
    
    @abstractmethod
    def identify_missing_values(self,df:pd.DataFrame):
        pass

    @abstractmethod
    def visualize_missing_values(self,df:pd.DataFrame):
        pass

class SimpleMissingValuesAnalysis(MissingValueAnalysisTemplate):
    def identify_missing_values(self, df:pd.DataFrame):

        print("\n Missing values count by columns")
        missing_values = df.isnull().sum()
        print(missing_values[missing_values > 0])

    def visualize_missing_values(self, df):
        print("\nVisualizing Missing values...")
        plt.figure(figsize=(12,8))
        sns.heatmap(df.isnull(),cbar=False,cmap="viridis")
        plt.title("Missing value heatmap")
        plt.show()


