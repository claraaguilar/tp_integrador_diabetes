"""Funciones de monitoreo: intervalos de confianza del desempeño y detección de desvíos en los datos."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

from src.metricas import calcular_costo_total


def calcular_recall(y_real, probabilidades, umbral):
    y_real, positivo = np.asarray(y_real), np.asarray(probabilidades) >= umbral
    return float(np.sum(positivo & (y_real == 1)) / np.sum(y_real == 1))


def calcular_precision(y_real, probabilidades, umbral):
    y_real, positivo = np.asarray(y_real), np.asarray(probabilidades) >= umbral
    return float(np.sum(positivo & (y_real == 1)) / max(np.sum(positivo), 1))


def calcular_costo_cada_100(y_real, probabilidades, umbral):
    return float(calcular_costo_total(y_real, probabilidades, umbral) / len(y_real) * 100)


def calcular_tasa_de_marcados(y_real, probabilidades, umbral):
    """Porcentaje de pacientes marcados como de riesgo; no requiere conocer el diagnóstico."""
    return float(np.mean(np.asarray(probabilidades) >= umbral) * 100)


def calcular_auc(y_real, probabilidades, umbral):
    return float(roc_auc_score(y_real, probabilidades))


def contar_exitos_y_total_del_recall(y_real, probabilidades, umbral):
    y_real, positivo = np.asarray(y_real), np.asarray(probabilidades) >= umbral
    return int(np.sum(positivo & (y_real == 1))), int(np.sum(y_real == 1))


def contar_exitos_y_total_de_la_precision(y_real, probabilidades, umbral):
    y_real, positivo = np.asarray(y_real), np.asarray(probabilidades) >= umbral
    return int(np.sum(positivo & (y_real == 1))), int(np.sum(positivo))


def contar_exitos_y_total_de_marcados(y_real, probabilidades, umbral):
    return int(np.sum(np.asarray(probabilidades) >= umbral)), len(y_real)


def calcular_intervalo_binomial(exitos, total, nivel=0.95):
    """Intervalo de una proporción p con distribución binomial: p ± z · raíz(p · (1 − p) / n)."""
    inferior, superior = proportion_confint(exitos, total, alpha=1 - nivel, method="normal")
    return float(inferior), float(superior)


def calcular_intervalo_bootstrap(y_real, probabilidades, umbral, funcion_metrica, repeticiones=2000, semilla=1234, nivel=0.95):
    """Se remuestrea con reposición el conjunto de evaluación y se devuelve el intervalo percentil de la métrica."""
    generador = np.random.default_rng(semilla)
    y_real, probabilidades = np.asarray(y_real), np.asarray(probabilidades)
    valores = []
    for _ in range(repeticiones):
        indices = generador.integers(0, len(y_real), len(y_real))
        try:
            valores.append(funcion_metrica(y_real[indices], probabilidades[indices], umbral))
        except ValueError:      # remuestra sin positivos o sin negativos (AUC no definido)
            continue
    margen = (1 - nivel) / 2 * 100
    return float(np.percentile(valores, margen)), float(np.percentile(valores, 100 - margen))


def calcular_indice_de_estabilidad_poblacional(referencia, nuevos, cantidad_de_tramos=10):
    """PSI: se compara la proporción de pacientes por tramo (deciles de la referencia) entre dos conjuntos."""
    referencia, nuevos = pd.Series(referencia).dropna(), pd.Series(nuevos).dropna()
    bordes = np.unique(np.quantile(referencia, np.linspace(0, 1, cantidad_de_tramos + 1)))
    bordes[0], bordes[-1] = -np.inf, np.inf
    proporcion_referencia = np.clip(np.histogram(referencia, bordes)[0] / len(referencia), 1e-4, None)
    proporcion_nuevos = np.clip(np.histogram(nuevos, bordes)[0] / len(nuevos), 1e-4, None)
    return float(np.sum((proporcion_nuevos - proporcion_referencia) * np.log(proporcion_nuevos / proporcion_referencia)))


def clasificar_estabilidad(psi):
    """Criterio del PSI: menor a 0,1 estable; entre 0,1 y 0,2 vigilar; mayor a 0,2 desvío."""
    return "estable" if psi < 0.1 else "vigilar" if psi < 0.2 else "desvío"


def comparar_distribuciones(referencia, nuevos, variables):
    """Se compara cada variable entre los datos de referencia y los nuevos mediante el PSI."""
    filas = []
    for variable in variables:
        psi = calcular_indice_de_estabilidad_poblacional(referencia[variable], nuevos[variable])
        filas.append({"variable": variable, "PSI": psi, "estado": clasificar_estabilidad(psi)})
    return pd.DataFrame(filas).set_index("variable")
