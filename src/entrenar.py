
import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.metricas import elegir_umbral_por_costo, resumir_desempeno_en_evaluacion
from src.pipeline import OBJETIVO, PREDICTORES, construir_pipeline

SEMILLA = 1234
VERSION_DEL_MODELO = "1.0.0"
RUTA_MODELO = "models/modelo_v1.joblib"
RUTA_METADATOS = "models/modelo_v1_metadatos.json"
# Mejor configuración de la búsqueda aleatoria de hiperparámetros (sección 3.2 del informe)
HIPERPARAMETROS_RANDOM_FOREST = {"n_estimators": 300, "min_samples_leaf": 10, "max_features": "sqrt", "max_depth": None}


def entrenar_y_persistir_modelo():
    datos = pd.read_csv("data/desarrollo.csv")
    X, y = datos[PREDICTORES], datos[OBJETIVO]
    X_entrenamiento, X_evaluacion, y_entrenamiento, y_evaluacion = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEMILLA)

    pipeline = construir_pipeline(RandomForestClassifier(random_state=SEMILLA, n_jobs=-1, **HIPERPARAMETROS_RANDOM_FOREST))

    # El umbral se elige con probabilidades de validación cruzada, sin utilizar el conjunto de evaluación
    validacion_cruzada = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    probabilidades_validacion = cross_val_predict(clone(pipeline), X_entrenamiento, y_entrenamiento,
                                                  cv=validacion_cruzada, method="predict_proba")[:, 1]
    umbral = elegir_umbral_por_costo(y_entrenamiento, probabilidades_validacion)

    pipeline.fit(X_entrenamiento, y_entrenamiento)
    desempeno_offline = resumir_desempeno_en_evaluacion(y_evaluacion, pipeline.predict_proba(X_evaluacion)[:, 1], umbral)

    fecha_de_entrenamiento = datetime.now().isoformat(timespec="seconds")
    joblib.dump({"pipeline": pipeline, "version": VERSION_DEL_MODELO, "umbral": umbral,
                 "modelo": "Random Forest", "fecha_de_entrenamiento": fecha_de_entrenamiento}, RUTA_MODELO)
    metadatos = {"version": VERSION_DEL_MODELO, "umbral": umbral, "fecha_de_entrenamiento": fecha_de_entrenamiento,
                 "pacientes_de_entrenamiento": len(X_entrenamiento), "pacientes_de_evaluacion": len(X_evaluacion),
                 "positivos_en_evaluacion": int(y_evaluacion.sum()),
                 "desempeno_offline": {clave: float(valor) for clave, valor in desempeno_offline.items()}}
    with open(RUTA_METADATOS, "w", encoding="utf-8") as archivo:
        json.dump(metadatos, archivo, ensure_ascii=False, indent=2)

    print(f"Modelo versión {VERSION_DEL_MODELO} guardado en {RUTA_MODELO} | umbral {umbral}")
    print({clave: round(float(valor), 3) for clave, valor in desempeno_offline.items()})


if __name__ == "__main__":
    entrenar_y_persistir_modelo()
