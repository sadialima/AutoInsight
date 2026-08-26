import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor, XGBClassifier
from typing import Dict, Tuple, List, Optional
from ml.preprocessing import DataPreprocessor

class ModelTrainer:
    def __init__(self, df: pd.DataFrame, target: str, test_size: float = 0.2):
        self.df = df
        self.target = target
        self.test_size = test_size
        self.results = None
        self.best_model = None
        self.task_type = None
        self.encoder = None
        self.trained_models = {}
        self.y_test_encoded = None
        self.predictions = {}
    def _build_models(self) -> Dict:
        if self.task_type == 'Regression':
            return {
                'Linear Regression': LinearRegression(),
                'Random Forest': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                'XGBoost': XGBRegressor(
                    n_estimators=200, max_depth=5, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=42, objective='reg:squarederror'
                )
            }
        else:
            return {
                'Logistic Regression': LogisticRegression(max_iter=2000),
                'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                'XGBoost': XGBClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=42, eval_metric='logloss'
                )
            }
#evalution
    def _evaluate_model(self, model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        if self.task_type == 'Regression':
            return {
                'Model': model_name,
                'R² Score': r2_score(y_true, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
                'MAE': mean_absolute_error(y_true, y_pred)
            }
        else:
            return {
                'Model': model_name,
                'Accuracy': accuracy_score(y_true, y_pred),
                'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'F1 Score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            }
#train
    def train(self):
        # drop
        self.df = self.df.dropna(subset=[self.target]).copy()
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        self.task_type = DataPreprocessor.detect_task_type(y)

        # Split data
        stratify = y if self.task_type == 'Classification' else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=42, stratify=stratify
        )

        # Prepare target
        y_train, self.encoder = DataPreprocessor.prepare_target(y_train, self.task_type)
        y_test_encoded = self.encoder.transform(y_test.astype(str)) if self.encoder else y_test

        # Save encoded y_test
        self.y_test_encoded = y_test_encoded

        # Build and train models
        models = self._build_models()
        results = []

        for model_name, model in models.items():
            pipeline = Pipeline([
                ('preprocessor', DataPreprocessor.build_preprocessor(X)),
                ('model', model)
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            self.predictions[model_name] = predictions
            metrics = self._evaluate_model(model_name, y_test_encoded, predictions)
            results.append(metrics)

            self.trained_models[model_name] = pipeline

        self.results = pd.DataFrame(results)

        # best model
        if not self.results.empty:
            if self.task_type == 'Regression':
                self.best_model = self.results.loc[self.results['R² Score'].idxmax(), 'Model']
            else:
                self.best_model = self.results.loc[self.results['F1 Score'].idxmax(), 'Model']

        # IMPORTANT: Ensure best_model is never None if results exist
        if self.best_model is None and not self.results.empty:
            self.best_model = self.results.iloc[0]['Model']

        return self.trained_models, self.results, self.best_model, self.task_type, self.encoder

    def get_feature_importance(self, model_name: str) -> pd.DataFrame:
        if model_name not in self.trained_models:
            return pd.DataFrame()

        pipeline = self.trained_models[model_name]
        preprocessor = pipeline.named_steps['preprocessor']
        estimator = pipeline.named_steps['model']

        feature_names = preprocessor.get_feature_names_out()

        if hasattr(estimator, 'feature_importances_'):
            importance = estimator.feature_importances_
        elif hasattr(estimator, 'coef_'):
            coefficients = estimator.coef_
            importance = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
        else:
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        })
        return importance_df.sort_values('Importance', ascending=False).head(15)

    def get_residuals(self, model_name: str) -> np.ndarray:
        if self.task_type != 'Regression' or model_name not in self.predictions:
            return None
        return self.y_test_encoded - self.predictions[model_name]

    def get_confusion_matrix(self, model_name: str) -> np.ndarray:
        if self.task_type != 'Classification' or model_name not in self.predictions:
            return None
        return confusion_matrix(self.y_test_encoded, self.predictions[model_name])