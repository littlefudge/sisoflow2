#!/usr/bin/env python3

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import solve_ivp

from equations import build_equations


class Model:
    def __init__(self, conf):
        self.eqs = build_equations(conf)
        self.prm = conf["const"]

    def f1(self, q1, q2):
        return self.eqs["one"](q1, q2, self.prm["a"], self.prm["b"],
                               self.prm["m"], self.prm["k"])

    def f2(self, q1, q2):
        return self.eqs["two"](q1, q2, self.prm["a"], self.prm["b"],
                               self.prm["m"], self.prm["k"])

    def rhs(self, t, y):
        q1, q2 = y
        return [self.f1(q1, q2), self.f2(q1, q2)]

### чтение конфигурационного файла
def get_config(fname):
    path = Path(fname)
    if not path.is_file():
        raise FileNotFoundError("Configuration file not found: {}".format(path))
    with path.open("r", encoding="utf-8") as stream:
        conf = yaml.load(stream, Loader=yaml.FullLoader)
    if not isinstance(conf, dict):
        raise ValueError("YAML configuration must be a mapping")
    return conf

### задание сетки начальных значений
def build_grid(params):
    ### число точек сетки
    nx = int(params["n_u"])
    ny = int(params["n_v"])
    if min(nx, ny) < 1:
        raise ValueError("n_u, n_v must be positive")
    ### левая и правая границы области раскраски
    lu0, lu1 = float(params["L_u0"]), float(params["L_u1"])
    lv0, lv1 = float(params["L_v0"]), float(params["L_v1"])
    ### признак масштаба (линейный или логарифмический)
    logu, logv = int(params["logu"]), int(params["logv"])

    def axis(lo, hi, n, logarithmic):
        if n == 1:
            values = [(lo + hi) / 2.0]
        else:
            values = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        if logarithmic:
            values = [10.0 ** value for value in values]
        return values
    ### нанесли сетку по скоростям 
    u_grid = axis(lu0, lu1, nx, logu == 1)
    v_grid = axis(lv0, lv1, ny, logv == 1)
    
    return u_grid, v_grid

### делим работу между исполнителями
def get_pos(nx, ny, index):
    """Convert a zero-based flat grid index to (u, v) indices."""
    if index < 0 or index >= nx * ny:
        raise IndexError("Grid index outside bounds")
    i = index // (ny)
    remainder = index % (ny)
    j = remainder
    return i, j

### делим работу между исполнителями
def get_share(size, rank, nx, ny):
    """Return a zero-based, end-exclusive interval for an MPI rank."""
    if size < 1 or rank < 0 or rank >= size:
        raise ValueError("Invalid MPI size/rank")
    total = nx * ny
    if total == 0:
        return 0, 0
    start, end = divmod(total, size)
    chunk = start + (1 if rank < end else 0)
    offset = rank * start + min(rank, end)
    return offset, offset + chunk

def make_events(u_min, u_max, v_min, v_max, epsilon):
    def odin(t, state, *args):
        return state[1] - v_max
    odin.terminal = True
    #odin.direction = 1

    def dva(t, state, *args):
        return state[1] - v_min
    dva.terminal = True
    #dva.direction = -1

    def tri(t, state, *args):
        return state[0] - u_max
    tri.terminal = True
    #tri.direction = 1

    def chet(t, state, *args):
        return state[0] - u_min
    chet.terminal = True
    #chet.direction = -1

    def tochka(t, state, *args):
        return np.sqrt((state[0] + 1)**2 + (state[1] + 1)**2) - epsilon
    tochka.terminal = True
    #tochka.direction = 1


    return (odin, dva, tri, chet, tochka)

def postprocess(solution, event_names):
    result = {}
    for name, times, states in zip(event_names, solution.t_events, solution.y_events):
        if len(times):
            result[name] = {"time": float(times[-1]), "vars": np.asarray(states[-1], dtype=float)}
    if solution.status == 1:
        last_time = solution.t[-1]
        last_vars = np.asarray(solution.y[:, -1], dtype=float)
    elif solution.status == 0:
        last_time = solution.t[-1]
        last_vars = np.asarray(solution.y[:, -1], dtype=float)
    else:
        last_time = solution.t[-1] if len(solution.t) else 0.0
        last_vars = np.asarray(solution.y[:, -1], dtype=float) if len(solution.t) else np.asarray([np.nan]*2)
    result["last"] = {"time": float(last_time), "vars": last_vars}
    return result

def solver(model, init_point, t_minus, t_plus, events):
    common = dict(method="RK45", dense_output=False,
                  atol=1e-10, rtol=1e-8, events=events)
    plus = solve_ivp(model.rhs, (0.0, t_plus), init_point, **common)
    minus = solve_ivp(model.rhs, (0.0, t_minus), init_point, **common)
    event_names = ("odin", "dva", "tri", "chet", "tochka")
    return {"plus": postprocess(plus, event_names),
            "minus": postprocess(minus, event_names)}

def classify(model, init_point, t_minus, t_plus, events, epsilon):
    
    result = solver(model, init_point, t_minus, t_plus, events)


    if "tochka" in result["plus"] and ("odin" in result["minus"] 
                                       or 
                                       "chet" in result["minus"]):
        color = "red"
    elif "tochka" in result["plus"] and ("dva" in result["minus"] 
                                       or 
                                       "tri" in result["minus"]):
        color = "green"
    elif "odin" in result["plus"] and ("odin" in result["minus"] 
                                       or 
                                       "chet" in result["minus"]):
        color = "blue"
    elif "odin" in result["plus"] and ("dva" in result["minus"] 
                                       or 
                                       "tri" in result["minus"]):
        color = "black"
    elif "dva" in result["plus"] and ("odin" in result["minus"] 
                                       or 
                                       "chet" in result["minus"]):
        color = "orange"
    elif "dva" in result["plus"] and ("dva" in result["minus"] 
                                       or 
                                       "tri" in result["minus"]):
        color = "violet"
    else:
        color = "smth"

    init = np.asarray([0.0] + list(init_point), dtype=float)
    pend = np.asarray([result["plus"]["last"]["time"]] + list(result["plus"]["last"]["vars"]), dtype=float)
    mend = np.asarray([result["minus"]["last"]["time"]] + list(result["minus"]["last"]["vars"]), dtype=float)
    return color, init, pend, mend


def empty_points():
    return {color: {"init": [], "pend": [], "mend": []}
            for color in ("red", "green", "blue", "black",
                          "orange", "violet", "smth")}


def write_points(points, folder, rank):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for color, values in points.items():
        init = np.asarray(values["init"], dtype=float)
        if init.size:
            init = init[np.argsort(init[:, 1])]
            np.savetxt(folder / ("q1q2r_{}_{:03d}.txt".format(color, rank)),
                       init, fmt="%+1.8e", delimiter=" ", newline="\n",
                       encoding="UTF-8")
    with (folder / "q1q2r_{:03d}.pkl".format(rank)).open("wb") as stream:
        pickle.dump(points, stream)


def main():
    parser = argparse.ArgumentParser(description="Classify a three-dimensional point grid")
    parser.add_argument("--config", default="./params.yaml")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--size", type=int)
    args = parser.parse_args()

    rank = args.rank if args.rank is not None else int(os.getenv("OMPI_COMM_WORLD_RANK", "0"))
    size = args.size if args.size is not None else int(os.getenv("OMPI_COMM_WORLD_SIZE", "1"))
    
    ### получаем уравнения из конфигурационного файла вместе с параметрами
    conf = get_config(args.config)
    model = Model(conf)
    
    u_grid, v_grid = build_grid(conf)
    nx, ny = len(u_grid), len(v_grid)

    u_min = float(conf["u_min"])
    u_max = float(conf["u_max"])
    v_min = float(conf["v_min"])
    v_max = float(conf["v_max"])
    epsilon = float(conf["epsilon"])
    events = make_events(u_min, u_max, v_min, v_max, epsilon)
    start, end = get_share(size, rank, nx, ny)

    points = empty_points()
    for flat_index in range(start, end):
        i, j = get_pos(nx, ny, flat_index)
        init_point = (u_grid[i], v_grid[j])
        color, init, pend, mend = classify(
            model,
            init_point, 
            float(conf["glob_left"]),
            float(conf["glob_right"]), 
            events, epsilon)
        points[color]["init"].append(init)
        points[color]["pend"].append(pend)
        points[color]["mend"].append(mend)
    
    write_points(points, conf["saveto"], rank)
    print("Rank {} processed {} points".format(rank, end - start))


if __name__ == "__main__":
    main()
