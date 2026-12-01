"""Funciones de evaluación por costo, compartidas por el notebook y los scripts."""
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score

# Supuesto del área de negocio: un falso negativo cuesta tres veces un falso positivo
COSTO_FALSO_NEGATIVO = 3
COSTO_FALSO_POSITIVO = 1
UMBRALES_CANDIDATOS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def calcular_costo_total(y_real, probabilidades, umbral, costo_falso_negativo=COSTO_FALSO_NEGATIVO):
    """Se suma el costo de los falsos negativos y de los falsos positivos para un umbral dado."""
    prediccion_positiva = np.asarray(probabilidades) >= umbral
    y_real = np.asarray(y_real)
    falsos_negativos = ((~prediccion_positiva) & (y_real == 1)).sum()
    falsos_positivos = (prediccion_positiva & (y_real == 0)).sum()
    return costo_falso_negativo * falsos_negativos + COSTO_FALSO_POSITIVO * falsos_positivos


def elegir_umbral_por_costo(y_real, probabilidades, costo_falso_negativo=COSTO_FALSO_NEGATIVO):
    """Se elige el umbral de menor costo; si hay empate, se toma la mediana de los umbrales empatados."""
    costos = np.array([calcular_costo_total(y_real, probabilidades, umbral, costo_falso_negativo)
                       for umbral in UMBRALES_CANDIDATOS])
    return float(np.median(UMBRALES_CANDIDATOS[costos == costos.min()]))


def resumir_desempeno_en_evaluacion(y_real, probabilidades, umbral):
    """Se resumen las métricas de negocio de un modelo para un umbral dado."""
    y_real = np.asarray(y_real)
    prediccion = (np.asarray(probabilidades) >= umbral).astype(int)
    falsos_negativos = int(((prediccion == 0) & (y_real == 1)).sum())
    falsos_positivos = int(((prediccion == 1) & (y_real == 0)).sum())
    costo_cada_100 = calcular_costo_total(y_real, probabilidades, umbral) / len(y_real) * 100
    return {"umbral": umbral, "recall": recall_score(y_real, prediccion),
            "precision": precision_score(y_real, prediccion, zero_division=0),
            "falsos negativos": falsos_negativos, "falsos positivos": falsos_positivos,
            "costo cada 100 pacientes": costo_cada_100, "auc": roc_auc_score(y_real, probabilidades)}
