import pandas as pd
from typing import Dict, Any

class Predictor:
    @staticmethod
    def make_prediction(model, input_data: Dict[str, Any], task_type: str, encoder=None):
        try:
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            if task_type == 'Classification' and encoder is not None:
                prediction = encoder.inverse_transform([int(prediction)])[0]
            return prediction, True
        except Exception as e:
            return str(e), False

    @staticmethod
    def get_input_widgets(df: pd.DataFrame, target: str) -> Dict[str, Any]:
        inputs = {}
        feature_columns = [col for col in df.columns if col != target]

        for col in feature_columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                inputs[col] = {
                    'type': 'numeric',
                    'default': float(df[col].median())
                }
            else:
                values = df[col].dropna().astype(str).unique().tolist()
                inputs[col] = {
                    'type': 'categorical',
                    'values': values
                }

        return inputs