"""Validación de los lotes de casos nuevos antes de predecir."""
import pandas as pd

from src.pipeline import CEROS_INVALIDOS, PREDICTORES

# Rangos plausibles para cada predictor, amplios respecto de lo observado en los datos de desarrollo
RANGOS_PLAUSIBLES = {"Pregnancies": (0, 20), "Glucose": (40, 300), "BloodPressure": (30, 150), "SkinThickness": (5, 100),
                     "Insulin": (10, 900), "BMI": (10, 70), "DiabetesPedigreeFunction": (0.05, 2.5), "Age": (18, 100)}


class ErrorDeEstructuraDelLote(Exception):
    """Se produce cuando el lote no tiene la estructura necesaria para predecir."""


def validar_estructura_del_lote(casos):
    """Se detiene el proceso si faltan columnas, si el lote está vacío o si hay columnas no numéricas."""
    if "id_paciente" not in casos.columns:
        raise ErrorDeEstructuraDelLote("Falta la columna id_paciente.")
    columnas_faltantes = [columna for columna in PREDICTORES if columna not in casos.columns]
    if columnas_faltantes:
        raise ErrorDeEstructuraDelLote(f"Faltan columnas: {columnas_faltantes}.")
    if casos.empty:
        raise ErrorDeEstructuraDelLote("El lote no contiene casos.")
    columnas_no_numericas = [columna for columna in PREDICTORES if not pd.api.types.is_numeric_dtype(casos[columna])]
    if columnas_no_numericas:
        raise ErrorDeEstructuraDelLote(f"Columnas no numéricas: {columnas_no_numericas}.")


def detectar_valores_fuera_de_rango(casos):
    """Se devuelve, para cada paciente, las variables con valores fuera de su rango plausible.

    Los ceros de las variables de CEROS_INVALIDOS no se marcan: el pipeline los trata como faltantes.
    """
    fuera_de_rango = pd.DataFrame(index=casos.index)
    for variable, (minimo, maximo) in RANGOS_PLAUSIBLES.items():
        valores = casos[variable]
        es_cero_tratado_como_faltante = (valores == 0) & (variable in CEROS_INVALIDOS)
        fuera_de_rango[variable] = ((valores < minimo) | (valores > maximo)) & ~es_cero_tratado_como_faltante & valores.notna()
    return fuera_de_rango.apply(lambda fila: ", ".join(fila.index[fila]), axis=1)


def calcular_porcentaje_de_ceros_invalidos(casos):
    """Se calcula, por variable, el porcentaje de pacientes con un cero imposible."""
    return ((casos[CEROS_INVALIDOS] == 0).mean() * 100).round(1)
