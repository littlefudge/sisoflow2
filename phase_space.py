#!/usr/bin/env python3

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

plt.rcParams['text.usetex'] = False  # Используем встроенный mathtext
plt.rcParams['mathtext.fontset'] = 'dejavuserif'  # Шрифты Computer Modern
plt.rcParams['axes.unicode_minus'] = False  # Отключить Unicode
FS = 24

COLORS = {
    "red":     "#e41a1c",   # яркий красный
    "green":   "#4daf4a",   # зелёный
    "blue":    "#377eb8",   # синий
    "black":   "#222222",   # почти чёрный
    "orange": "#ff7f00",   # оранжевый (вместо серого!)
    "violet": "#984ea3",   # фиолетовый (вместо почти белого!)
    "smth":    "#999999",   # серый — для «мусора»
}


def load_points(result_dir):
    points = {name: {"init": [], "pend": [], "mend": []}
              for name in COLORS}
    for path in sorted(Path(result_dir).glob("q1q2r_*.pkl")):
        with path.open("rb") as stream:
            rank_points = pickle.load(stream)
        for color, values in rank_points.items():
            points.setdefault(color, {"init": [], "pend": [], "mend": []})
            for key in ("init", "pend", "mend"):
                points[color][key].extend(values.get(key, []))
    return points


def unique(values):
    return sorted(set(float(value) for value in values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plane", choices=("q1q2", "q1r"), default="q1q2")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as stream:
        params = yaml.load(stream, Loader=yaml.FullLoader)
    points = load_points(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    all_init = []
    for values in points.values():
        all_init.extend(values["init"])
    if not all_init:
        raise RuntimeError("No classified points found")

    '''
    arr = np.asarray(all_init, dtype=float)
    if arr.shape[1] < 3:
        raise RuntimeError("Unexpected result format")
    arr = arr[:, 1:3]
    x, y = arr[:, 0], arr[:, 1]
    '''

    x_label, y_label = "$U_1$", "$U_2$"

    fig = plt.figure(figsize=(14, 14), dpi=150, facecolor='w', edgecolor='k')
    ax = fig.add_axes([0.15, 0.15, 0.75, 0.75])
    for color, values in points.items():
        init = np.asarray(values["init"], dtype=float)
        if not init.size:
            continue
        init = init[:, 1:3]
        ax.scatter(init[:, 0], init[:, 1], marker='s',
                   s=100, c=COLORS.get(color, "#9467bd"), label=color,
                   alpha=0.7, edgecolors="none")
    ax.set_xlabel(x_label, fontsize = FS)
    ax.set_ylabel(y_label, fontsize = FS)
    ax.tick_params(direction='in', length=10, width=2, colors='k',
                   grid_color='k', grid_alpha=0.5, labelsize=FS)
    ax.set_xscale('linear')
    ax.set_yscale('linear')
    ax.grid(False)
    # ax.legend(markerscale=2)
    fig.tight_layout()
    zaglushka = 1
    fig.savefig(output / "{}_{:04d}.png".format(args.plane, zaglushka))
    plt.close(fig)
    
    '''
    fig = plt.figure(figsize=(14, 10), dpi=150, facecolor='w', edgecolor='k')
    ax = fig.add_axes([0.15, 0.15, 0.75, 0.75])
    ax.set_xlabel("Энергия мюона E, ГэВ", fontsize = FS)
    ax.set_ylabel(r'dN/dE/dΩ, cm$^{-2}$ s$^{-1}$ sr$^{-1}$ ГэВ$^{-1}$'
                  , fontsize = FS)
    ax.set_title("По формулам PDG с поправкой на распад и без", 
                 fontsize = FS+4)
    ax.grid(True, linestyle='--', color='grey')
    ax.tick_params(direction='in', length=10, width=2, colors='k',
                   grid_color='k', grid_alpha=0.5, labelsize=FS)
    # --- Левый график: сырая формула PDG ---
    i = 0
    for theta_deg, theta in zip(angles_deg, angles_rad):
        flux = muon_flux_pdg(E_grid, theta, corrected=False)
        ax.plot(E_grid, flux, '--', label=f'θ = {theta_deg}°', 
                color = colors[i])
        i = i + 1
    # --- Правый график: с поправкой на распад ---
    i = 0
    for theta_deg, theta in zip(angles_deg, angles_rad):
        flux = muon_flux_pdg(E_grid, theta, corrected=True)
        ax.plot(E_grid, flux, label=f'θ = {theta_deg}°', 
                color = colors[i])
        i = i + 1
    ax.legend(fontsize = FS-4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig('muon_spectrum_angles.png', dpi=150)
    plt.show()
    '''


if __name__ == "__main__":
    main()
