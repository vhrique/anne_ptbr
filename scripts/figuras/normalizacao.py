# Gera as figuras de normalização do capítulo de Regularização.
# Uso: python scripts/figuras/normalizacao.py figures/regularizacao
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

N, C, L = 6, 6, 5          # amostras, canais, posições (H·W)
DX, DY = 0.55, 0.42        # deslocamento oblíquo por canal
AZUL = "#257de0"
CLARO = {"front": AZUL, "top": "#6aabf1", "side": "#1b64be"}
VAZIO = {"front": "#ffffff", "top": "#f2f2f2", "side": "#e3e3e3"}
LINHA = "#4d4d4d"

def proj(n, c, l):
    return (n + c * DX, l + c * DY)

def cubo(ax, mascara, titulo, subtitulo):
    # face superior (l = L), da mais funda para a mais próxima
    for c in range(C - 1, -1, -1):
        for n in range(N):
            on = mascara[n, c, L - 1]
            pts = [proj(n, c, L), proj(n + 1, c, L), proj(n + 1, c + 1, L), proj(n, c + 1, L)]
            ax.add_patch(Polygon(pts, closed=True, fc=(CLARO if on else VAZIO)["top"], ec=LINHA, lw=0.8))
    # face lateral direita (n = N)
    for c in range(C - 1, -1, -1):
        for l in range(L):
            on = mascara[N - 1, c, l]
            pts = [proj(N, c, l), proj(N, c + 1, l), proj(N, c + 1, l + 1), proj(N, c, l + 1)]
            ax.add_patch(Polygon(pts, closed=True, fc=(CLARO if on else VAZIO)["side"], ec=LINHA, lw=0.8))
    # face frontal (c = 0)
    for n in range(N):
        for l in range(L):
            on = mascara[n, 0, l]
            pts = [proj(n, 0, l), proj(n + 1, 0, l), proj(n + 1, 0, l + 1), proj(n, 0, l + 1)]
            ax.add_patch(Polygon(pts, closed=True, fc=(CLARO if on else VAZIO)["front"], ec=LINHA, lw=0.8))
    # contorno do cubo
    for a, b in [((0,0,0),(N,0,0)),((N,0,0),(N,0,L)),((N,0,L),(0,0,L)),((0,0,L),(0,0,0)),
                 ((0,0,L),(0,C,L)),((N,0,L),(N,C,L)),((0,C,L),(N,C,L)),((N,0,0),(N,C,0)),((N,C,0),(N,C,L))]:
        p, q = proj(*a), proj(*b)
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#191919", lw=1.6, solid_capstyle="round")
    # eixos
    kw = dict(fontsize=12, color="#191919", ha="center", va="center")
    ax.annotate("", xy=proj(N, 0, 0) + np.array([0, -0.55]), xytext=np.array(proj(0, 0, 0)) + np.array([0, -0.55]),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1.2))
    ax.text(N / 2, -1.05, "N (amostras do lote)", **kw)
    ax.annotate("", xy=np.array(proj(0, 0, L)) + np.array([-0.45, 0]), xytext=np.array(proj(0, 0, 0)) + np.array([-0.45, 0]),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1.2))
    ax.text(-1.15, L / 2, "H, W (posições)", rotation=90, **kw)
    s, e = np.array(proj(N, 0, 0)) + np.array([0.45, -0.1]), np.array(proj(N, C, 0)) + np.array([0.45, -0.1])
    ax.annotate("", xy=e, xytext=s, arrowprops=dict(arrowstyle="->", color="#666666", lw=1.2))
    ax.text(*(e + np.array([0.25, 0.0])), "C (canais)", fontsize=12, color="#191919", ha="left", va="center")
    ax.text(N / 2 + C * DX / 2, L + C * DY + 1.25, titulo, fontsize=15, fontweight="bold", ha="center", color="#191919")
    ax.text(N / 2 + C * DX / 2, L + C * DY + 0.6, subtitulo, fontsize=11, ha="center", color="#666666")
    ax.set_xlim(-1.8, N + C * DX + 3.4)
    ax.set_ylim(-1.6, L + C * DY + 1.9)
    ax.set_aspect("equal")
    ax.axis("off")

def m():
    return np.zeros((N, C, L), dtype=bool)

bn = m(); bn[:, 0, :] = True
ln = m(); ln[2, :, :] = True
inn = m(); inn[2, 0, :] = True
gn = m(); gn[2, 0:3, :] = True
lrn = m(); lrn[2, 0:3, L - 1] = True

casos = {
    "batchnorm": (bn, "Batch Normalization", "um canal, em todas as amostras e posições"),
    "layernorm": (ln, "Layer Normalization", "uma amostra, em todos os canais e posições"),
    "instancenorm": (inn, "Instance Normalization", "uma amostra e um canal, em todas as posições"),
    "groupnorm": (gn, "Group Normalization", "uma amostra e um grupo de canais"),
    "lrnorm": (lrn, "Local Response Normalization", "uma amostra e uma posição, canais vizinhos"),
}
import os, sys
out = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "")
for nome, (mk, t, st) in casos.items():
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    cubo(ax, mk, t, st)
    fig.savefig(out + f"norm_{nome}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# painel comparativo
fig, axs = plt.subplots(1, 4, figsize=(20, 4.8))
fig.subplots_adjust(wspace=0.05)
for ax, nome in zip(axs, ["batchnorm", "layernorm", "instancenorm", "groupnorm"]):
    mk, t, st = casos[nome]
    cubo(ax, mk, t, st)
fig.text(0.5, 0.06, "Em azul: os valores usados para calcular uma média e uma variância.", ha="center", fontsize=12, color="#666666")
fig.savefig(out + "norm_comparacao.png", dpi=160, bbox_inches="tight", facecolor="white")
print("ok")
