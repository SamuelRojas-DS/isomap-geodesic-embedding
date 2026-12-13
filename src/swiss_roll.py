"""Experimento con la Swiss Roll."""
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.linalg import eigh
import matplotlib
import matplotlib.pyplot as plt


def arco(u):
    return (u * np.hypot(1, u) + np.arcsinh(u)) / 2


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


def error(d, referencia):
    return 100*np.linalg.norm(d-referencia)/np.linalg.norm(referencia)


def main():

    # Muestreo
    rng = np.random.default_rng(42)
    a, b = 1.5*np.pi, 4.5*np.pi
    s = rng.uniform(arco(a), arco(b), 1000)
    v = rng.uniform(0, 21, 1000)
    u = np.array([brentq(lambda t: arco(t)-z, a, b, xtol=1e-14) for z in s])
    residuo = np.max(np.abs(arco(u)-s))
    assert residuo < 1e-12
    print("Residuo máximo:", residuo)
    X = np.column_stack((u*np.cos(u), v, u*np.sin(u)))
    plano = np.column_stack((s, v))

    # Evaluación de configuraciones
    ajustes = {}
    print('Orden de los errores: grafo y representación 2D, en porcentaje.')
    for n, k in [(1000, 10), (1000, 15), (500, 10)]:
        comp, D, Y = isomap(X[:n], k)
        ajustes[n,k] = (D,Y)
        print(f"n={n}, k={k}, componentes={comp}")
        if comp > 1:
            continue
        for m in sorted({500, n}, reverse=True):
            ref = pdist(plano[:m])
            dg = squareform(D[:m,:m], checks=False)
            dy = pdist(Y[:m])
            errores = np.array([error(dg,ref), error(dy,ref)])
            print(m, "puntos evaluados; errores (%)", errores)

    # Figura del experimento
    D, Y = ajustes[1000, 10]
    if D is None:
        return
    i,j = np.triu_indices(len(X),1)
    candidatos = np.flatnonzero(np.abs(np.abs(u[i]-u[j])-2*np.pi)<0.2)
    par = candidatos[np.argmin(pdist(X)[candidatos])]
    ids = [i[par],j[par]]
    print("Índices desde cero:", ids)
    print("3D, teórica, grafo, 2D:", pdist(X[ids])[0], pdist(plano[ids])[0], D[tuple(ids)], pdist(Y[ids])[0])
    fig = plt.figure(figsize=(10,6), layout="constrained")
    grilla = fig.add_gridspec(2,2, width_ratios=[1,1.5])
    ax = fig.add_subplot(grilla[:,0], projection="3d")
    ax2 = fig.add_subplot(grilla[0,1])
    ax3 = fig.add_subplot(grilla[1,1])
    for eje, puntos, titulo in [(ax,X,"Antes de la reducción · Swiss Roll en 3D"),
                                (ax2,plano,"Referencia · Despliegue teórico"),
                                (ax3,Y,"Después de la reducción · Isomap en 2D")]:
        p = eje.scatter(*puntos.T,c=u,cmap="viridis",s=5,alpha=0.85)
        for indice,marca,color in zip(ids,["*","X"],["#ff6734","#f74999"]):
            eje.scatter(*puntos[indice], marker=marca,c=color,s=95,edgecolors="black",
                        linewidths=0.8, label=f"Punto {indice}")
        eje.set_title(titulo)
    for eje, etiquetas in [(ax2,("s","v")),(ax3,("Primera coordenada","Segunda coordenada"))]:
        eje.set_aspect("equal", adjustable="box")
        eje.set(xlabel=etiquetas[0],ylabel=etiquetas[1])
    ax.set(xlabel="x",ylabel="y",zlabel="z")
    ax.set_box_aspect(np.ptp(X,axis=0))
    ax.legend(loc="lower center",bbox_to_anchor=(0.5,-0.17),ncol=2)
    fig.colorbar(p,ax=[ax2,ax3],label="Parámetro u",shrink=0.75)
    ruta = Path(__file__).resolve().parent.parent / "figures" / "swiss-roll.pdf"
    fig.savefig(ruta)
    print("Figura guardada en", ruta)
    plt.show()



if __name__ == "__main__":
    main()
