# TP integrador — Riesgo de diabetes para una obra social

Implementación de modelos de aprendizaje automático (Maestría en Análisis y gestión de datos en las organizaciones). Dataset: Pima Indians Diabetes (NIDDK, Kaggle).

## Estructura
- `data/diabetes.csv`: dataset original (768 pacientes).
- `data/desarrollo.csv`: 80% para entrenamiento y evaluación. `data/lote_produccion.csv`: 20% reservado para el monitoreo (llega sin diagnóstico). `data/lote_produccion_real.csv`: diagnóstico confirmado de ese lote.
- `src/pipeline.py`: transformaciones compartidas por el entrenamiento y la producción.
- `src/metricas.py`: costo de los errores, elección del umbral y resumen de desempeño.
- `src/separar_lote.py`: separa el lote de producción (se ejecutó una sola vez).
- `src/entrenar.py`: entrena el modelo seleccionado y lo guarda con su versión y umbral.
- `src/validacion.py`: validación de los lotes de casos nuevos.
- `src/predecir_lote.py`: despliegue por lotes con bitácora.
- `notebooks/informe.ipynb`: informe (entregable principal).
- `docs/arquitectura.jpg`: diagrama de arquitectura de datos y ciclo de operación, insertado en el informe.
- `models/`: modelo persistido y sus metadatos. `outputs/`: predicciones, bitácora y reporte de validación.

## Cómo ejecutar (desde la raíz del repositorio)
```bash
pip install -r requirements.txt
python -m src.separar_lote        # solo si se regeneran los datos
python -m src.entrenar            # entrena y guarda models/modelo_v1.joblib
python -m src.predecir_lote --entrada data/lote_produccion.csv --salida outputs/predicciones.csv
jupyter lab notebooks/informe.ipynb   # informe completo (Restart & Run All)
```
