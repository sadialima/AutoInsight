import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from typing import Tuple, Optional

class DataPreprocessor:
    # detecting regression or classification
    @staticmethod
    def detect_task_type(y: pd.Series) -> str:
        if y.dtype == 'object' or y.dtype.name == 'category':
            return 'Classification'
        if y.nunique() <= 10:
            return 'Classification'
        return 'Regression'

    @staticmethod
    def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
        numeric_features = X.select_dtypes(include=np.number).columns.tolist()
        categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

        transformers = []

        if numeric_features:
            numeric_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median'))
            ])
            transformers.append(('numeric', numeric_pipeline, numeric_features))

        if categorical_features:
            categorical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            transformers.append(('categorical', categorical_pipeline, categorical_features))

        return ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
    #target prep
    @staticmethod
    def prepare_target(y: pd.Series, task_type: str) -> Tuple[pd.Series, Optional[LabelEncoder]]:
        encoder = None
        if task_type == 'Classification':
            encoder = LabelEncoder()
            y = encoder.fit_transform(y.astype(str))
        return y, encoder
    #data cleaning
    @staticmethod
    def clean_data(df: pd.DataFrame) -> pd.DataFrame:
        df_clean = df.copy()

        df_clean = df_clean.dropna(axis=1, how='all')

        numeric_cols = df_clean.select_dtypes(include=np.number).columns
        categorical_cols = df_clean.select_dtypes(exclude=np.number).columns

        for col in numeric_cols:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

        for col in categorical_cols:
            df_clean[col] = df_clean[col].fillna('Unknown')

        return df_clean