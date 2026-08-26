import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
#lenmissing value duplicates
class DataAnalyzer:
    @staticmethod
    def get_dataset_summary(df: pd.DataFrame) -> Dict:
        return {
            'rows': len(df),
            'columns': len(df.columns),
            'missing_values': int(df.isna().sum().sum()),
            'duplicates': int(df.duplicated().sum()),
            'numeric_cols': df.select_dtypes(include=np.number).shape[1],
            'categorical_cols': df.select_dtypes(exclude=np.number).shape[1]
        }
#info of columns
    @staticmethod
    def get_column_info(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes.astype(str).values,
            'Non-Null': df.notna().sum().values,
            'Missing': df.isna().sum().values,
            'Unique Values': df.nunique().values
        })
#numeric summary
    @staticmethod
    def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
        numeric_df = df.select_dtypes(include=np.number)
        if numeric_df.empty:
            return pd.DataFrame()
        return numeric_df.describe().T.round(3)
#category summary
    @staticmethod
    def get_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
        categorical_df = df.select_dtypes(exclude=np.number)
        if categorical_df.empty:
            return pd.DataFrame()
        return categorical_df.describe().T
#datatime processing
    @staticmethod
    def detect_datetime_columns(df: pd.DataFrame) -> List[str]:
        datetime_cols = []
        for col in df.select_dtypes(include='object').columns:
            converted = pd.to_datetime(df[col], errors='coerce')
            if converted.notna().mean() >= 0.8:
                datetime_cols.append(col)
        return datetime_cols
#missing value
    @staticmethod
    def get_missing_data_insights(df: pd.DataFrame) -> Dict:
        numeric_df = df.select_dtypes(include=np.number)
        if numeric_df.empty:
            return {}

        missing = numeric_df.isna().sum()
        if missing.empty:
            return {}

        return {
            'column': missing.idxmax(),
            'count': missing.max()
        }
#catagory insight
    @staticmethod
    def get_categorical_insights(df: pd.DataFrame) -> Dict:
        categorical_df = df.select_dtypes(exclude=np.number)
        if categorical_df.empty:
            return {}

        col = categorical_df.columns[0]
        counts = categorical_df[col].fillna('Missing').value_counts()

        return {
            'column': col,
            'most_common': counts.index[0],
            'count': counts.iloc[0]
        }