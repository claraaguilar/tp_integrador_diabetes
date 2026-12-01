"""Se separa una sola vez el lote de producción (20%), que no se utiliza hasta el monitoreo.

Uso (desde la raíz del repositorio):  python -m src.separar_lote
"""
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 1234
datos = pd.read_csv("data/diabetes.csv")
datos.insert(0, "id_paciente", range(1, len(datos) + 1))

desarrollo, lote = train_test_split(datos, test_size=0.20, stratify=datos["Outcome"], random_state=SEED)

desarrollo.sort_values("id_paciente").to_csv("data/desarrollo.csv", index=False)
lote = lote.sort_values("id_paciente")
lote.drop(columns="Outcome").to_csv("data/lote_produccion.csv", index=False)              # el lote llega sin diagnóstico
lote[["id_paciente", "Outcome"]].to_csv("data/lote_produccion_real.csv", index=False)     # diagnóstico confirmado con posterioridad
print(f"desarrollo: {len(desarrollo)} | lote de producción: {len(lote)}")
