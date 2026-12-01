"""Despliegue por lotes: se lee un CSV de casos nuevos, se valida, se predice y se registra"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.pipeline import CEROS_INVALIDOS, PREDICTORES
from src.validacion import (ErrorDeEstructuraDelLote, calcular_porcentaje_de_ceros_invalidos,
                            detectar_valores_fuera_de_rango, validar_estructura_del_lote)


def agregar_filas_a_archivo(tabla, ruta):
    """Se agregan filas a un archivo CSV, con encabezado solo si el archivo no existe."""
    tabla.to_csv(ruta, mode="a", header=not Path(ruta).exists(), index=False)


def ejecutar_prediccion_por_lotes():
    lector_argumentos = argparse.ArgumentParser()
    lector_argumentos.add_argument("--entrada", default="data/lote_produccion.csv")
    lector_argumentos.add_argument("--salida", default="outputs/predicciones.csv")
    lector_argumentos.add_argument("--modelo", default="models/modelo_v1.joblib")
    lector_argumentos.add_argument("--bitacora", default="outputs/bitacora.csv")
    lector_argumentos.add_argument("--validacion", default="outputs/validacion.csv")
    argumentos = lector_argumentos.parse_args()

    paquete_del_modelo = joblib.load(argumentos.modelo)   # contiene pipeline, versión y umbral
    casos_nuevos = pd.read_csv(argumentos.entrada)
    try:
        validar_estructura_del_lote(casos_nuevos)
    except ErrorDeEstructuraDelLote as error:
        sys.exit(f"Lote rechazado: {error}")
    valores_fuera_de_rango = detectar_valores_fuera_de_rango(casos_nuevos)

    inicio = time.perf_counter()
    probabilidades = paquete_del_modelo["pipeline"].predict_proba(casos_nuevos[PREDICTORES])[:, 1]
    ms_por_caso = (time.perf_counter() - inicio) * 1000 / len(casos_nuevos)

    predicciones = pd.DataFrame({"id_paciente": casos_nuevos["id_paciente"], "probabilidad": probabilidades.round(4),
                                 "prediccion": (probabilidades >= paquete_del_modelo["umbral"]).astype(int)})
    Path(argumentos.salida).parent.mkdir(parents=True, exist_ok=True)
    predicciones.to_csv(argumentos.salida, index=False)

    fecha_hora = datetime.now().isoformat(timespec="seconds")
    bitacora = pd.DataFrame({
        "fecha_hora": fecha_hora,
        "version_modelo": paquete_del_modelo["version"],
        "id_paciente": casos_nuevos["id_paciente"],
        "resumen_entrada": casos_nuevos[["Glucose", "BMI", "Age"]].apply(
            lambda fila: f"Glucose={fila.Glucose}; BMI={fila.BMI}; Age={fila.Age}", axis=1),
        "valores_fuera_de_rango": valores_fuera_de_rango,
        "probabilidad": predicciones["probabilidad"],
        "prediccion": predicciones["prediccion"],
        "tiempo_ms": round(ms_por_caso, 3),
    })
    agregar_filas_a_archivo(bitacora, argumentos.bitacora)

    porcentaje_de_ceros = calcular_porcentaje_de_ceros_invalidos(casos_nuevos)
    resumen_de_validacion = pd.DataFrame([{
        "fecha_hora": fecha_hora, "archivo_de_entrada": argumentos.entrada, "casos": len(casos_nuevos),
        "casos_con_valores_fuera_de_rango": int((valores_fuera_de_rango != "").sum()),
        **{f"porcentaje_ceros_{variable}": porcentaje_de_ceros[variable] for variable in CEROS_INVALIDOS}}])
    agregar_filas_a_archivo(resumen_de_validacion, argumentos.validacion)

    print(f"{len(casos_nuevos)} casos | versión {paquete_del_modelo['version']} | umbral {paquete_del_modelo['umbral']} | "
          f"positivos: {int(predicciones['prediccion'].sum())} | con valores fuera de rango: "
          f"{int((valores_fuera_de_rango != '').sum())} | {ms_por_caso:.3f} ms por caso")


if __name__ == "__main__":
    ejecutar_prediccion_por_lotes()
