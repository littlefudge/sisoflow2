#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 12:54:19 2026

@author: ava
"""

from pathlib import Path
import yaml
import sympy as sp


# Фиксированный набор символов, которые разрешены в формулах.
# Порядок важен: он же порядок аргументов у lambdify-функции.
SYMBOLS = sp.symbols("q1 q2 a b k m")
SYMBOL_NAMES = [s.name for s in SYMBOLS]


def load_config(fname: str | Path) -> dict:
    path = Path(fname)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as stream:
        conf = yaml.safe_load(stream)
    if not isinstance(conf, dict):
        raise ValueError("params.yaml должен содержать словарь на верхнем уровне")
    return conf


def compile_equation(expr: str):
    """Строка -> sympy-выражение -> быстрая numpy-функция f(q1, q2, a, b, k, m)."""
    local = {name: sym for name, sym in zip(SYMBOL_NAMES, SYMBOLS)}
    try:
        expr_sym = sp.sympify(expr, locals=local)
    except (sp.SympifyError, SyntaxError) as e:
        raise ValueError(f"Не удалось разобрать формулу: {expr!r}\n  {e}") from e

    unknown = expr_sym.free_symbols - set(SYMBOLS)
    if unknown:
        raise ValueError(
            f"В формуле {expr!r} есть неизвестные символы: "
            f"{sorted(s.name for s in unknown)}. "
            f"Разрешены только: {SYMBOL_NAMES}"
        )

    # modules="numpy" -> функция принимает скаляры и numpy-массивы
    return sp.lambdify(SYMBOLS, expr_sym, modules="numpy")


def build_equations(conf: dict) -> dict[str, callable]:
    eqs = conf.get("equations")
    if not isinstance(eqs, dict):
        raise ValueError("В конфиге нет секции 'equations' (словарь имя -> формула)")
    return {name: compile_equation(expr) for name, expr in eqs.items()}