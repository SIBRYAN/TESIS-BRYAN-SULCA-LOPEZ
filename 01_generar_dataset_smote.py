"""
01_generar_dataset_smote.py
------------------------------------------------------------------
Genera el dataset de 500 filas: 69 REALES (exportación de Google Forms) + 431 SINTETICOS (SMOTE).

ENTRADA : Formulario_sin_título__Respuestas___1_.xlsx   (exportación del formulario, 69 filas)
SALIDA  : dataset_sipiera_500_generado.xlsx
            - Respuestas_Formulario : texto, lo lee 02_limpieza_y_encoding.py
            - Dataset_modelo        : mismas filas ya codificadas
REPRODUCIBILIDAD: con las versiones de abajo este script regenera EXACTAMENTE (fila por fila) el archivo
dataset_sipiera_500_real_y_sintetico.xlsx entregado. Con otras versiones de scikit-learn los números
aleatorios cambian y salen filas sintéticas distintas (equivalentes, pero no idénticas).
    pip install scikit-learn==1.8.0 imbalanced-learn==0.14.2 numpy pandas openpyxl
Uso:  python 01_generar_dataset_smote.py [archivo_formulario.xlsx]
"""
import sys
import numpy as np, pandas as pd, sklearn, imblearn
from imblearn.over_sampling import SMOTE

ENTRADA = sys.argv[1] if len(sys.argv) > 1 else "Formulario_sin_título__Respuestas___1_.xlsx"
print(f"scikit-learn {sklearn.__version__} | imbalanced-learn {imblearn.__version__} | numpy {np.__version__} | pandas {pd.__version__}")
if sklearn.__version__ != "1.8.0":
    print("AVISO: para reproducir exactamente el Excel entregado usa scikit-learn==1.8.0")
SALIDA = "dataset_sipiera_500_generado.xlsx"
SEED = 42
CUOTA = {"En_riesgo": 135, "Regular": 148, "Buen_rendimiento": 148}   # sintéticos por clase (69 + 431 = 500)

# ---------------- 1. Carga y unión de las ramas del formulario ----------------
d = pd.read_excel(ENTRADA)
d.columns = [c.strip() for c in d.columns]
def unir(col):  # Google Forms duplica las preguntas 8-14 en la rama "trabaja" y "no trabaja" (sufijo .1)
    return d[col].fillna(d[col + ".1"]) if col + ".1" in d.columns else d[col]
q8, q9, q10, q11, q12, q13, q14 = [unir(c) for c in [
    "8. Promedio ponderado acumulado aproximado", "9. ¿De qué ciclo(s) anteriores tienes cursos pendientes?",
    "10. ¿Cuántos cursos pendientes tienes en total?", "11. Rendimiento percibido en cursos críticos de primeros ciclos",
    "12. Porcentaje aproximado de cursos aprobados en total", "13. Puntaje o percentil en el examen de admisión",
    "14. ¿Cómo describirías tu situación académica actual?"]]

# ---------------- 2. Codificación (etiqueta -> código) ----------------
ETQ = {
    "ingreso": ["Menos de S/ 1,000", "S/ 1,000 – S/ 2,000", "S/ 2,001 – S/ 3,500", "S/ 3,501 – S/ 5,000", "Más de S/ 5,000"],
    "acceso": ["Muy difícil", "Difícil", "Regular", "Fácil", "Muy fácil"],
    "educ": ["Primaria", "Secundaria", "Técnico", "Universitario", "Posgrado"],
    "horas": [None, "Menos de 10 h", "10 – 20 h", "21 – 30 h", "31 – 40 h", "Más de 40 h"],
    "ppa": ["Menos de 11", "11 – 12.9", "13 – 14.9", "15 – 16.9", "17 – 20"],
    "rend": ["Muy bajo", "Bajo", "Regular", "Bueno", "Muy bueno"],
    "pct": ["Menos de 60%", "60% – 74%", "75% – 89%", "90% – 100%"],
    "adm": ["Menos de 50", "50 – 69", "70 – 84", "85 – 100"],
}
def codigo(serie, etiquetas, inicio):
    m = {e: i + inicio for i, e in enumerate(etiquetas)}
    out = serie.map(m)
    assert out.notna().all(), f"respuesta sin mapear: {serie[out.isna()].unique()}"
    return out.astype(int)

ROMANOS = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
ciclo = d["1. Ciclo académico actual"].map({"IX ciclo": 9, "X ciclo": 10})

def flags_pendientes(c, texto):   # ciclos romanos -> 1 atrás / 2 atrás / 3 o más atrás (relativo al ciclo actual)
    f = [0, 0, 0]
    if texto == "Ninguno":
        return f
    for r in [x.strip() for x in texto.split(",")]:
        dif = c - ROMANOS[r]
        f[0 if dif == 1 else 1 if dif == 2 else 2] = 1
    return f
fl = np.array([flags_pendientes(c, t) for c, t in zip(ciclo, q9)])

real = pd.DataFrame({
    "ciclo_actual": ciclo,
    "ingreso_familiar_ord": codigo(d["2. Ingreso familiar mensual aproximado"], ETQ["ingreso"], 1),
    "acceso_tecnologico_likert": codigo(d["3. Facilidad de acceso a computadora e internet estable"], ETQ["acceso"], 1),
    "nivel_educativo_padres_ord": codigo(d["4. Nivel educativo más alto de tus padres o tutores"], ETQ["educ"], 1),
    "colegio_tipo": d["5. Colegio de procedencia"].map({"Colegio público": "Publico", "Colegio parroquial": "Parroquial", "Colegio privado": "Privado"}),
    "distrito_residencia": d["6. Distrito de residencia actual"],
    "trabaja": d["7. ¿Trabajas actualmente mientras estudias?"].map({"Sí": 1, "No": 0}),
    "horas_trabajo_ord": d["7a. ¿Cuántas horas semanales trabajas aproximadamente?"].map({e: i for i, e in enumerate(ETQ["horas"]) if e}).fillna(0).astype(int),
    "promedio_ponderado_ord": codigo(q8, ETQ["ppa"], 1),
    "pend_ciclo_anterior": fl[:, 0], "pend_2_ciclos": fl[:, 1], "pend_3_o_mas_ciclos": fl[:, 2],
    "cursos_pendientes_total": q10.astype(int),
    "rendimiento_criticos_likert": codigo(q11, ETQ["rend"], 1),
    "pct_aprobados_ord": codigo(q12, ETQ["pct"], 1),
    "percentil_admision": codigo(q13, ETQ["adm"], 1),
    "situacion_academica": q14.map({"En riesgo académico": "En_riesgo", "Regular / estable": "Regular", "Buen rendimiento": "Buen_rendimiento"}),
})
assert real.notna().all().all()
real["_ts"] = d["Marca temporal"]
real = real.sort_values("_ts").reset_index(drop=True)
print("Reales:", len(real), real["situacion_academica"].value_counts().to_dict())

ORD = ["ingreso_familiar_ord", "acceso_tecnologico_likert", "nivel_educativo_padres_ord", "promedio_ponderado_ord",
       "rendimiento_criticos_likert", "pct_aprobados_ord", "percentil_admision"]
RANGO = {"ingreso_familiar_ord": (1, 5), "acceso_tecnologico_likert": (1, 5), "nivel_educativo_padres_ord": (1, 5),
         "promedio_ponderado_ord": (1, 5), "rendimiento_criticos_likert": (1, 5), "pct_aprobados_ord": (1, 4), "percentil_admision": (1, 4)}
NOM = ["ciclo_actual", "colegio_tipo", "distrito_residencia"]
BLQ_TRABAJO = ["trabaja", "horas_trabajo_ord"]
BLQ_PEND = ["pend_ciclo_anterior", "pend_2_ciclos", "pend_3_o_mas_ciclos", "cursos_pendientes_total"]
FEAT = ["ciclo_actual", "ingreso_familiar_ord", "acceso_tecnologico_likert", "nivel_educativo_padres_ord", "colegio_tipo",
        "distrito_residencia", "trabaja", "horas_trabajo_ord", "promedio_ponderado_ord"] + BLQ_PEND + \
       ["rendimiento_criticos_likert", "pct_aprobados_ord", "percentil_admision"]

# ---------------- 3. SMOTE sobre las variables ordinales ----------------
# Se generan candidatos de más (700 por clase) para poder descartar duplicados y luego completar la cuota.
objetivo = {k: int((real["situacion_academica"] == k).sum()) + 700 for k in CUOTA}
Xr, yr = SMOTE(sampling_strategy=objetivo, k_neighbors=5, random_state=SEED).fit_resample(
    real[ORD].astype(float), real["situacion_academica"])
syn = Xr.iloc[len(real):].copy().reset_index(drop=True)
syn["situacion_academica"] = yr.iloc[len(real):].values
for c, (lo, hi) in RANGO.items():
    syn[c] = np.clip(np.rint(syn[c]), lo, hi).astype(int)          # nivel válido más cercano

# ---------------- 4. Nominales y bloques lógicos desde vecinos reales ----------------
rs = np.random.RandomState(SEED)
bloques = []
for _, fila in syn.iterrows():
    R = real[real["situacion_academica"] == fila["situacion_academica"]]
    dist = sum(np.abs(R[c].values - fila[c]) / (RANGO[c][1] - RANGO[c][0]) for c in ORD)
    cercanos = np.argsort(dist + rs.uniform(0, 1e-6, len(R)))[:5]   # 5 reales más cercanos de la misma clase
    bloques.append(R.iloc[rs.choice(cercanos)][NOM + BLQ_TRABAJO + BLQ_PEND])
syn = pd.concat([syn, pd.DataFrame(bloques).reset_index(drop=True)], axis=1)
for c in ["ciclo_actual"] + BLQ_TRABAJO + BLQ_PEND:
    syn[c] = syn[c].astype(int)
syn = syn[FEAT + ["situacion_academica"]]

# ---------------- 5. Control de duplicados y cuotas ----------------
clave = FEAT + ["situacion_academica"]
reales_set = set(map(tuple, real[clave].astype(str).values))
syn = syn[~syn[clave].astype(str).apply(tuple, axis=1).isin(reales_set)].drop_duplicates(subset=clave)
syn = pd.concat([syn[syn["situacion_academica"] == k].sample(n, random_state=SEED) for k, n in CUOTA.items()]).reset_index(drop=True)

# verificaciones de coherencia
assert ((syn.trabaja == 0) == (syn.horas_trabajo_ord == 0)).all()
assert ((syn.cursos_pendientes_total == 0) == (syn[BLQ_PEND[:3]].sum(axis=1) == 0)).all()
for c, (lo, hi) in RANGO.items():
    assert syn[c].between(lo, hi).all()

real["origen_dato"] = "REAL"
syn["origen_dato"] = "SINTETICO"
full = pd.concat([real, syn], ignore_index=True)
full.insert(0, "id_estudiante", [f"EST-{i:04d}" for i in range(1, len(full) + 1)])
print(full.groupby(["origen_dato", "situacion_academica"]).size())

# ---------------- 6. Excel (Dataset_modelo + Respuestas_Formulario con etiquetas) ----------------
COLS = ["id_estudiante"] + FEAT + ["situacion_academica", "origen_dato"]
SIT = {"En_riesgo": "En riesgo académico", "Regular": "Regular / estable", "Buen_rendimiento": "Buen rendimiento"}
COL = {"Publico": "Colegio público", "Privado": "Colegio privado", "Parroquial": "Colegio parroquial"}
def txt_pend(r):
    p = [t for t, k in [("Del ciclo inmediato anterior", "pend_ciclo_anterior"), ("De 2 ciclos atrás", "pend_2_ciclos"),
                         ("De 3 ciclos a más", "pend_3_o_mas_ciclos")] if r[k] == 1]
    return ", ".join(p) if p else "No tengo cursos pendientes"
texto = pd.DataFrame({
    "Marca temporal": full["_ts"],
    "1. Ciclo académico actual": full["ciclo_actual"].map({9: "IX ciclo", 10: "X ciclo"}),
    "2. Ingreso familiar mensual aproximado": full["ingreso_familiar_ord"].map(lambda v: ETQ["ingreso"][v - 1]),
    "3. Facilidad de acceso a computadora e internet estable": full["acceso_tecnologico_likert"].map(lambda v: ETQ["acceso"][v - 1]),
    "4. Nivel educativo más alto de tus padres o tutores": full["nivel_educativo_padres_ord"].map(lambda v: ETQ["educ"][v - 1]),
    "5. Colegio de procedencia": full["colegio_tipo"].map(COL),
    "6. Distrito de residencia actual": full["distrito_residencia"],
    "7. ¿Trabajas actualmente mientras estudias?": full["trabaja"].map({1: "Sí", 0: "No"}),
    "7a. ¿Cuántas horas semanales trabajas aproximadamente?": full["horas_trabajo_ord"].map(lambda v: ETQ["horas"][v]),
    "8. Promedio ponderado acumulado aproximado": full["promedio_ponderado_ord"].map(lambda v: ETQ["ppa"][v - 1]),
    "9. ¿De qué ciclo(s) anteriores tienes cursos pendientes? (relativo al ciclo actual)": full.apply(txt_pend, axis=1),
    "10. ¿Cuántos cursos pendientes tienes en total?": full["cursos_pendientes_total"],
    "11. Rendimiento percibido en cursos críticos de primeros ciclos": full["rendimiento_criticos_likert"].map(lambda v: ETQ["rend"][v - 1]),
    "12. Porcentaje aproximado de cursos aprobados en total": full["pct_aprobados_ord"].map(lambda v: ETQ["pct"][v - 1]),
    "13. Puntaje o percentil en el examen de admisión": full["percentil_admision"].map(lambda v: ETQ["adm"][v - 1]),
    "14. ¿Cómo describirías tu situación académica actual?": full["situacion_academica"].map(SIT),
    "origen_dato": full["origen_dato"],
})
with pd.ExcelWriter(SALIDA, engine="openpyxl") as xw:
    texto.to_excel(xw, sheet_name="Respuestas_Formulario", index=False)
    full[COLS].to_excel(xw, sheet_name="Dataset_modelo", index=False)
print("Listo:", SALIDA, "-", len(full), "filas")
