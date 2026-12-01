"""Transformaciones que se comparten entre el entrenamiento y la producción."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PREDICTORES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
               "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
OBJETIVO = "Outcome"
# En estas variables un 0 es imposible (se interpreta como un valor faltante codificado como cero)
CEROS_INVALIDOS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class ReemplazarCerosInvalidosPorNulos(BaseEstimator, TransformerMixin):
    """Se reemplazan por NaN los ceros imposibles de CEROS_INVALIDOS."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):          # por ejemplo, paired_ttest_5x2cv entrega arrays
            X = pd.DataFrame(X, columns=PREDICTORES)
        X = X.copy()
        X[CEROS_INVALIDOS] = X[CEROS_INVALIDOS].replace(0, np.nan)
        return X


def construir_pipeline(modelo):
    """Se encadenan: ceros -> NaN, imputación con la mediana, estandarización y modelo."""
    return Pipeline([
        ("ceros", ReemplazarCerosInvalidosPorNulos()),
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
        ("modelo", modelo),
    ])
