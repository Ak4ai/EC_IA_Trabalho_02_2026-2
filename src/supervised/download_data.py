"""
Baixa o dataset "Predict Students' Dropout and Academic Success" (UCI ID 697)
e salva em data/raw/dataset.csv.

Fonte   : https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
Licença : CC BY 4.0
Autores : Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. (2021)
"""

import sys
from pathlib import Path

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    print("ucimlrepo nao instalado. Rodando: pip install ucimlrepo")
    sys.exit(1)

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DEST = RAW_DIR / "dataset.csv"

def main():
    print("[download] Buscando dataset UCI ID=697...")
    ds = fetch_ucirepo(id=697)

    X = ds.data.features
    y = ds.data.targets

    df = X.copy()
    df["Target"] = y["Target"].values

    df.to_csv(DEST, index=False)
    print(f"[OK] Salvo em {DEST}")
    print(f"     Instâncias: {len(df)}, Atributos: {X.shape[1]}, Classes: {df['Target'].value_counts().to_dict()}")

if __name__ == "__main__":
    main()
