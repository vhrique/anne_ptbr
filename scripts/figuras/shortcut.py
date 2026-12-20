# Gera a ilustração de shortcut learning do capítulo de Regularização (dados sintéticos).
# Uso: python scripts/figuras/shortcut.py figures/regularizacao
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(0)
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#666666"

def nuvem(cx, cy, n=40, s=0.07):
    return rng.normal([cx, cy], s, size=(n, 2))

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, titulo in zip(axs, ["Treino e validação (mesma distribuição)", "Teste fora da distribuição"]):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Atalho (ex.: cor do fundo)", fontsize=11)
    ax.set_title(titulo, fontsize=12)
    ax.axvline(0.5, color="#191919", lw=2)
    ax.axhline(0.5, color=CINZA, lw=1.5, ls="--")
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
axs[0].set_ylabel("Característica desejada\n(ex.: forma do objeto)", fontsize=11)

a, b = nuvem(0.25, 0.25), nuvem(0.75, 0.75)
axs[0].scatter(*a.T, color=AZUL, s=28, label="Classe A", edgecolor="white", lw=0.5)
axs[0].scatter(*b.T, color=LARANJA, s=28, marker="s", label="Classe B", edgecolor="white", lw=0.5)
axs[0].text(0.52, 0.04, "regra aprendida\n(usa o atalho)", fontsize=10, color="#191919")
axs[0].text(0.03, 0.53, "regra desejada", fontsize=10, color=CINZA)
axs[0].legend(loc="upper left", frameon=False, fontsize=10)

a2, b2 = nuvem(0.75, 0.25, 25), nuvem(0.25, 0.75, 25)
axs[1].scatter(*a2.T, color=AZUL, s=28, edgecolor="white", lw=0.5)
axs[1].scatter(*b2.T, color=LARANJA, s=28, marker="s", edgecolor="white", lw=0.5)
axs[1].text(0.54, 0.04, "classe A,\nclassificada como B", fontsize=10, color="#191919")
axs[1].text(0.04, 0.36, "classe B,\nclassificada como A", fontsize=10, color="#191919")
fig.tight_layout()
fig.savefig(os.path.join(out, "shortcut_learning.png"), dpi=160, bbox_inches="tight", facecolor="white")
print("ok")
