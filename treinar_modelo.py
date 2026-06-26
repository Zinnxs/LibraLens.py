"""
treinar_modelo.py
-------------------
Lê `dataset.csv`, treina um RandomForestClassifier e salva o modelo em
`modelo_libras.p` via pickle.

Por que RandomForest?
- Leve e rápido tanto para treinar quanto para inferência em tempo real
  (importante porque `app.py` vai chamar .predict() a cada frame).
- Lida bem com features tabulares de baixa dimensionalidade (42 floats),
  não exige normalização adicional nem GPU, e é robusto a overfitting
  graças ao ensemble de árvores.
- Alternativas como SVM ou KNN também funcionariam, mas RandomForest
  tende a generalizar melhor com poucos dados e poucas features como
  é o nosso caso aqui.
"""

from __future__ import annotations

import pickle
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

CSV_PATH = "dataset.csv"
MODEL_PATH = "modelo_libras.p"


def carregar_dataset(caminho: str) -> Tuple[np.ndarray, np.ndarray]:
    """Carrega o CSV e separa features (X) de rótulos (y)."""
    df = pd.read_csv(caminho)

    if df.empty:
        raise ValueError(
            f"O arquivo '{caminho}' está vazio. Rode coletar_dados.py primeiro."
        )

    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    return X, y


def main() -> None:
    try:
        X, y = carregar_dataset(CSV_PATH)
    except FileNotFoundError:
        print(f"Erro: '{CSV_PATH}' não encontrado. Execute coletar_dados.py antes.")
        return
    except ValueError as e:
        print(f"Erro: {e}")
        return

    classes_unicas = np.unique(y)
    print(f"Dataset carregado: {X.shape[0]} amostras | {len(classes_unicas)} classes -> {list(classes_unicas)}")

    if X.shape[0] < 10:
        print("Aviso: poucas amostras no dataset, o modelo pode ficar fraco.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )

    print("\nTreinando RandomForestClassifier...")
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)

    print(f"\nAcurácia no conjunto de teste: {acuracia * 100:.2f}%\n")
    print("Relatório de classificação:")
    print(classification_report(y_test, y_pred, zero_division=0))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"modelo": modelo, "classes": list(modelo.classes_)}, f)

    print(f"Modelo salvo em '{MODEL_PATH}'.")


if __name__ == "__main__":
    main()
