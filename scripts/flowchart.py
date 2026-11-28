"""Usage: python -m scripts.flowchart --out results/figs/flowchart  (writes flowchart.pdf and flowchart.png, FIG_LANG=en|pt)"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

BLUE = ("#EEF4FC", "#5B8DD6", "#1F3D7A")
PURPLE = ("#F6EEFB", "#A070C8", "#5B2A86")
GREEN = ("#EAF7F0", "#4BA772", "#1D5E3A")
INK = "#3A3A3A"
GA = "#B5462F"
ES = "#2F6DB5"
STEP = 0.21

LANG = os.environ.get("FIG_LANG", "en")
TEXT = {
    "en": {
        "init": ("Generate the initial population", [
            ("GA", "148 permutations $\\sigma$, 3 from the Hungarian method"),
            ("ES", "$\\mu=1$ weight vector $w\\in[0,1]^K$, with $w_k=\\Gamma/K$")]),
        "decode": ("Decode genotype $\\to$ phenotype, evaluate", [
            ("GA", "$\\sigma$ is the assignment. 2-swap local search (0.59)"),
            ("ES", "Hungarian with costs $c_{ij}+\\min(1,\\Sigma_{k\\ni(i,j)}w_k)\\,p_{ij}$"),
            ("", "fitness: exact worst case $W_\\Gamma$")]),
        "select": ("Select the parents", [
            ("GA", "two tournaments of size 4"),
            ("ES", "the $\\mu$ parents, combined by their centroid")]),
        "vary": ("Apply crossover and mutation", [
            ("GA", "PMX or cycle (0.96), swap of two agents (0.19)"),
            ("ES", "Gaussian mutation, success-based step size")]),
        "enough": ("N offspring yet?", [("GA", "$N=148$"), ("ES", "$\\lambda=9$")]),
        "replace": ("Replace the population", [
            ("GA", "generational, 4 elites"),
            ("ES", "$(\\mu+\\lambda)$, offspring win ties")]),
        "stop": ("Stop condition?", [("", "time limit of $n/10$ seconds")]),
        "best": ("Return the best assignment", [
            ("ES", "best one refined by 2-swap"),
            ("", "value certified by $W_\\Gamma$")]),
        "yes": "Yes", "no": "No",
        "legend": "GA: memetic genetic algorithm (direct representation).   "
                  "ES: evolution strategy with decoder (indirect representation).",
    },
    "pt": {
        "init": ("Gera a população inicial", [
            ("GA", "148 permutações $\\sigma$, 3 delas do método húngaro"),
            ("ES", "$\\mu=1$ vetor de pesos $w\\in[0,1]^K$, com $w_k=\\Gamma/K$")]),
        "decode": ("Decodifica (genótipo $\\to$ fenótipo) e avalia", [
            ("GA", "$\\sigma$ já é a alocação. Busca local 2-troca (0,59)"),
            ("ES", "húngaro com custos $c_{ij}+\\min(1,\\Sigma_{k\\ni(i,j)}w_k)\\,p_{ij}$"),
            ("", "fitness: pior caso exato $W_\\Gamma$")]),
        "select": ("Seleciona os pais", [
            ("GA", "dois torneios de tamanho 4"),
            ("ES", "os $\\mu$ pais, combinados pelo centroide")]),
        "vary": ("Aplica cruzamento e mutação", [
            ("GA", "PMX ou ciclo (0,96), troca de dois agentes (0,19)"),
            ("ES", "mutação gaussiana, passo adaptado por sucesso")]),
        "enough": ("N filhos criados?", [("GA", "$N=148$"), ("ES", "$\\lambda=9$")]),
        "replace": ("Substitui a população", [
            ("GA", "geracional, 4 de elite"),
            ("ES", "$(\\mu+\\lambda)$, filhos vencem empates")]),
        "stop": ("Condição de parada?", [("", "limite de tempo de $n/10$ segundos")]),
        "best": ("Retorna a melhor alocação", [
            ("ES", "melhor refinada por 2-troca"),
            ("", "valor certificado por $W_\\Gamma$")]),
        "yes": "Sim", "no": "Não",
        "legend": "GA: algoritmo genético memético (representação direta).   "
                  "ES: estratégia evolutiva com decodificador (representação indireta).",
    },
}[LANG]

# center x, center y, width, colors
LAYOUT = {
    "init": (2.6, 5.0, 4.9, BLUE),
    "decode": (2.6, 3.75, 4.9, BLUE),
    "select": (2.6, 2.45, 4.9, BLUE),
    "vary": (2.6, 1.25, 4.9, BLUE),
    "enough": (6.35, 1.25, 1.95, PURPLE),
    "replace": (9.45, 1.25, 3.3, BLUE),
    "stop": (9.45, 2.75, 3.3, PURPLE),
    "best": (9.45, 4.3, 3.3, GREEN),
}
BOXES = {key: (*LAYOUT[key], *TEXT[key]) for key in LAYOUT}


def height(key):
    return (len(BOXES[key][5]) + 1) * STEP + 0.2


def box(ax, key):
    x, y, w, (fill, edge, title_color), title, lines = BOXES[key]
    h = height(key)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor=fill, edgecolor=edge, linewidth=1.0))
    top = y + len(lines) * STEP / 2
    ax.text(x, top, title, ha="center", va="center", fontsize=7.1, fontweight="bold", color=title_color)
    for k, (tag, text) in enumerate(lines):
        label = f"{tag}: {text}" if tag else text
        ax.text(x, top - (k + 1) * STEP, label, ha="center", va="center", fontsize=6.2,
                color={"GA": GA, "ES": ES}.get(tag, INK))


def anchor(key, side):
    x, y, w = BOXES[key][:3]
    h = height(key)
    return {"top": (x, y + h / 2), "bottom": (x, y - h / 2), "left": (x - w / 2, y), "right": (x + w / 2, y)}[side]


def arrow(ax, points, label=None, at=None):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, linewidth=0.9)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=8, color=INK,
                                 linewidth=0.9, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, fontsize=6.6, fontweight="bold", ha="center", va="center",
                color="#2E8B57" if label == TEXT["yes"] else "#C0392B")


def draw(path):
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.set_xlim(0.05, 11.15)
    ax.set_ylim(0.55, 5.6)
    ax.axis("off")
    for key in BOXES:
        box(ax, key)
    arrow(ax, [anchor("init", "bottom"), anchor("decode", "top")])
    arrow(ax, [anchor("decode", "bottom"), anchor("select", "top")])
    arrow(ax, [anchor("select", "bottom"), anchor("vary", "top")])
    arrow(ax, [anchor("vary", "right"), anchor("enough", "left")])
    arrow(ax, [anchor("enough", "right"), anchor("replace", "left")], TEXT["yes"], (7.55, 1.4))
    arrow(ax, [anchor("enough", "top"), (6.35, 2.45), anchor("select", "right")], TEXT["no"], (6.6, 1.95))
    arrow(ax, [anchor("replace", "top"), anchor("stop", "bottom")])
    arrow(ax, [anchor("stop", "top"), anchor("best", "bottom")], TEXT["yes"], (9.7, 3.33))
    arrow(ax, [anchor("stop", "left"), (5.6, 2.75), (5.6, 3.75), anchor("decode", "right")], TEXT["no"], (6.9, 2.9))
    ax.text(0.1, 0.6, TEXT["legend"], fontsize=6.2, color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/figs/flowchart")
    draw(Path(parser.parse_args().out))


if __name__ == "__main__":
    main()
