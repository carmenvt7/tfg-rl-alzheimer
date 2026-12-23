from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "cohort_a.csv"
df = pd.read_csv(CSV)

col_dx = "DX3" if "DX3" in df.columns else "DX"
print(f"Usando columna de diagnóstico: {col_dx}")
print(f"Total visitas: {len(df)}\n")

agg = df.groupby(col_dx).agg(
    n=("AGE", "size"),
    edad_media=("AGE", "mean"),
    edad_sd=("AGE", "std"),
    pct_PTGENDER1=("PTGENDER", "mean"),
    educ_media=("PTEDUCAT", "mean"),
    educ_sd=("PTEDUCAT", "std"),
    mmse_media=("MMSE", "mean"),
    mmse_sd=("MMSE", "std"),
).round(2)
print(agg)
print()

# Para resolver de paso la duda del convenio PTGENDER:
print("Distribución de PTGENDER en la cohorte:")
print(df["PTGENDER"].value_counts())
