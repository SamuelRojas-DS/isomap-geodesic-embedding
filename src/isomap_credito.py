"""Experimento con datos de crédito."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Grafo, caminos mínimos y MDS
def isomap(X, k):
    dist, idx = cKDTree(X).query(X, k=k+1)
    filas = np.repeat(np.arange(len(X)), k)
    grafo = csr_matrix((dist[:, 1:].ravel(), (filas, idx[:, 1:].ravel())),
                       shape=(len(X), len(X)))
    grafo = grafo.maximum(grafo.T)
    componentes = connected_components(grafo, directed=False, return_labels=False)
    if componentes > 1:
        return componentes, None, None
    D = dijkstra(grafo, directed=False)
    D = (D+D.T)/2
    Q = D**2
    B = -0.5*(Q-Q.mean(axis=0)-Q.mean(axis=1)[:, None]+Q.mean())
    valores, vectores = eigh(B, subset_by_index=(len(X)-2, len(X)-1))
    assert valores.min() > 0
    return componentes, D, vectores[:, ::-1]*np.sqrt(valores[::-1])


def proyectar(prueba, perfiles, D, Y, k):
    """Proyección fuera de muestra."""
    distancias, indices = cKDTree(perfiles).query(prueba, k=k)
    media_columnas = np.mean(D**2, axis=0)
    base = Y / np.sum(Y**2, axis=0)
    salida = []
    for aristas, vecinos in zip(distancias, indices):
        if aristas[0] == 0:
            salida.append(Y[vecinos[0]])
            continue
        geodesicas = np.min(aristas[:, None] + D[vecinos], axis=0)
        cuadrados = geodesicas**2
        gram = -0.5 * (cuadrados - cuadrados.mean() - media_columnas + media_columnas.mean())
        salida.append(gram @ base)
    return np.asarray(salida)
def graficar_credito(pca_2d, isomap_2d, etiquetas, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")

    for eje, puntos, titulo in zip(
        ejes, (pca_2d, isomap_2d), ("PCA en 2D", "Isomap en 2D")
    ):
        for valor, etiqueta, color in (
            (0, "Sin incumplimiento", "#277da1"),
            (1, "Con incumplimiento", "#e76f51"),
        ):
            grupo = puntos[etiquetas == valor]
            eje.scatter(
                grupo[:, 0],
                grupo[:, 1],
                s=18,
                alpha=0.65,
                color=color,
                label=etiqueta,
            )

        eje.set(
            title=titulo,
            xlabel="Primera coordenada",
            ylabel="Segunda coordenada",
        )
        eje.set_aspect("equal", adjustable="datalim")

    ejes[0].legend(loc="best")
    fig.suptitle("Clientes de prueba · Incumplimiento de pago")
    fig.savefig(ruta, bbox_inches="tight")
    print(f"Figura guardada en {ruta}")
    plt.show()


def main():
    carpeta = Path(__file__).resolve().parent
    raiz = carpeta.parent
    excel = raiz / "data" / "default of credit card clients.xls"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archivo", nargs="?", type=Path, default=excel)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--salida", type=Path, default=raiz / "results" / "metricas_credito.csv"
    )
    args = parser.parse_args()

    tabla = pd.read_excel(args.archivo, header=1, engine="xlrd")
    columnas = [
        f"{prefijo}{mes}"
        for prefijo in ("BILL_AMT", "PAY_AMT")
        for mes in range(1, 7)
    ]
    X = tabla[columnas].to_numpy(dtype=float)
    y = tabla["default payment next month"].to_numpy()

    # Muestreo y partición
    muestra, _ = train_test_split(
        np.arange(len(y)), train_size=2000, stratify=y, random_state=42
    )
    train, test = train_test_split(
        muestra, test_size=0.30, stratify=y[muestra], random_state=42
    )

    escala = StandardScaler().fit(X[train])
    A = escala.transform(X[train])
    B = escala.transform(X[test])
    pca = PCA(n_components=2, svd_solver="full").fit(A)

    # Perfiles únicos para el grafo
    perfiles, inversa = np.unique(A, axis=0, return_inverse=True)
    if not 2 <= args.k < len(perfiles):
        parser.error("--k debe estar entre 2 y la cantidad de perfiles distintos menos uno")

    componentes, D, Y = isomap(perfiles, args.k)
    if componentes != 1:
        parser.error(f"Grafo con {componentes} componentes. Aumenta --k.")

    pca_prueba = pca.transform(B)
    isomap_prueba = proyectar(B, perfiles, D, Y, args.k)

    representaciones = [
        ("Original 12D", A, B),
        ("PCA 2D", pca.transform(A), pca_prueba),
        ("Isomap 2D", Y[inversa], isomap_prueba),
    ]

    # Modelos y métricas
    resultados = []
    for nombre, entrenamiento, prueba in representaciones:
        escala_modelo = StandardScaler().fit(entrenamiento)
        modelo = LogisticRegression(max_iter=2000).fit(
            escala_modelo.transform(entrenamiento), y[train]
        )
        puntajes = modelo.predict_proba(escala_modelo.transform(prueba))[:, 1]

        resultados.append({
            "metodo": nombre,
            "T10": (
                None if nombre == "Original 12D"
                else trustworthiness(B, prueba, n_neighbors=10)
            ),
            "ROC_AUC": roc_auc_score(y[test], puntajes),
            "AP": average_precision_score(y[test], puntajes),
        })

    with args.salida.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=resultados[0].keys())
        escritor.writeheader()
        escritor.writerows(resultados)

    print(
        f"Entrenamiento: {len(train)} clientes, {len(perfiles)} perfiles. "
        f"Prueba: {len(test)} clientes."
    )
    print(pd.DataFrame(resultados).to_string(index=False, na_rep="—"))
    print(f"CSV: {args.salida}")
    graficar_credito(
        pca_prueba, isomap_prueba, y[test], raiz / "figures" / "isomap-credito.pdf"
    )

if __name__ == "__main__":
    main()
