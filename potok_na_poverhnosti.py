#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:10:42 2026

@author: vovka
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
plt.rcParams['text.usetex'] = False  # Используем встроенный mathtext
plt.rcParams['mathtext.fontset'] = 'dejavuserif'  # Шрифты Computer Modern
plt.rcParams['axes.unicode_minus'] = False  # Отключить Unicode
FS = 24

def solve_muon_energy(E0_array, X, a, b_table_E, b_table_val):
    """
    Решает уравнение -dE/dX = a + b(E)*E с помощью scipy.integrate.solve_ivp (RK45).
    
    Параметры:
    -----------
    E0_array : array_like
        Массив начальных энергий E(X=0) в ГэВ.
    X_target : float
        Конечная глубина (массовая толщина) в г/см^2.
    a : float
        Параметр ионизационных потерь в ГэВ*см^2/г.
    b_table_E : array_like
        Узлы энергии для табличной функции b(E) в ГэВ.
    b_table_val : array_like
        Значения b(E) в узлах в см^2/г.
        
    Возвращает:
    -----------
    E_final : np.ndarray
        Массив конечных энергий E(X_target) для каждого начального значения.
    """
    E0_array = np.atleast_1d(np.asarray(E0_array, dtype=float))
    E_final = np.zeros_like(E0_array)
    
    # Функция правой части: dE/d(a*X) = - (1 + b(E)/a*E)
    def dE_dX(X, E):
        # Защита от выхода за пределы таблицы (берем крайние значения)
        E_safe = np.maximum(E, 0.0)
        b_val = np.interp(E_safe, b_table_E, b_table_val)/a
        return -(1 + b_val * E_safe)

    # Событие: остановка интегрирования, когда энергия падает до нуля
    def hit_zero(X, E):
        return E[0]
    hit_zero.terminal = True
    hit_zero.direction = -1  # Останавливаемся при убывании E

    # Интегрируем для каждого начального значения
    for i, E0 in enumerate(E0_array):
        # Если начальная энергия уже 0, мюон не двигается
        if E0 <= 0:
            E_final[i] = 0.0
            continue
            
        sol = solve_ivp(
            fun=dE_dX,
            t_span=(0, X * a),
            y0=[E0],
            method='RK45',          # Метод Рунге-Кутты 4(5) с адаптивным шагом
            events=hit_zero,        # Отслеживаем обнуление энергии
            rtol=1e-6,              # Относительная точность
            atol=1e-8,             # Абсолютная точность
            dense_output=False
        )
        
        # Берем последнее значение энергии (если событие не сработало, это E(X_target))
        #fig = plt.figure(figsize=(14, 10), dpi=150, facecolor='w', edgecolor='k')
        #ax = fig.add_axes([0.15, 0.15, 0.75, 0.75])
        #ax.plot(sol.t, sol.y[0])
        E_final[i] = sol.y[0, -1]
        
        # Если энергия стала отрицательной из-за численных ошибок, обнуляем
        if E_final[i] < 0:
            E_final[i] = 0.0

    return E_final

def muon_flux_pdg(E, theta, corrected=False):
    """
    Дифференциальный поток мюонов на уровне моря по формуле PDG (Gaisser).
    
    Параметры:
    E : array
        Энергия мюона в ГэВ.
    theta : float
        Зенитный угол в радианах.
    corrected : bool
        Если True, применяется поправка на распад мюонов в атмосфере
        через эффективную энергию E* (формула из PDG).
    Возвращает:
    dN/dE/dOmega в cm^-2 s^-1 sr^-1 GeV^-1.
    
    Примечание:
        Используется корректировка стандартной формулы Gaisser из статьи
        Muon simulation at the Daya Bay site
        https://www.osti.gov/servlets/purl/1006397-qxVtKD/
    P1 = 0.102573, P2 = −0.068287, P3 = 0.958633, P4 = 0.0407253, P5 = 0.817285
    """
    # Константы формулы корректировки
    P1 = 0.102573
    P2 = -0.068287
    P3 = 0.958633
    P4 = 0.0407253
    P5 = 0.817285
    
    E = np.asarray(E, dtype=float)
    mu = np.cos(theta)
    
    if mu.any() <= 0:
        return np.zeros_like(E)
    
    if corrected:
        # Эффективная энергия с поправкой на распад мюонов
        # (см. PDG, раздел Cosmic Rays, формула для E*)
        mu_ef = ( (mu**2 + P1**2 + P2*mu**P3 + P4*mu**P5) / 
                  (1 + P1**2 + P2 + P4) )**0.5
        f = 1
    else:
        mu_ef = mu
        f = 0
        
    term1 = 1.0 / (1.0 + 1.1 * E * mu_ef / 115.0)
    term2 = 0.054 / (1.0 + 1.1 * E * mu_ef / 850.0)
    
    flux = 0.14*( E*(1.0 + f*3.64/E/mu_ef**1.29) )**(-2.7) * (term1 + term2)
    
    # Поправка на кривизну Земли для больших углов
    # (эффективный зенитный угол, формула Чиркина-Волковой)
    theta = np.array(theta)
    if theta.any() > np.deg2rad(70):
        # упрощённая коррекция: обрезаем поток при theta > 85°
        if theta > np.deg2rad(85):
            flux *= 0.0
    
    return flux

def total_flux(E_min=1.0, E_max=1e5, n_phi=1, tof = True):
    """
    Вычисляет полный интегральный поток мюонов.
    
    Параметры:
    E_min, E_max - пределы по энергии (ГэВ)
    n_phi - количество точек интегрирования по phi (для 2pi можно просто умножить)
    
    Возвращает:
    Полный поток (частиц / см^2 / с)
    """
    
    # 1. Интеграл по phi (от 0 до 2*pi). 
    # Так как функция не зависит от phi, просто умножаем на 2*pi.
    # Если бы зависела, нужно было бы интегрировать.
    phi_integral = 2.0 * np.pi
    
    # 2. Интеграл по theta (от 0 до pi/2)
    # Используем замену mu = cos(theta). 
    # Тогда dOmega = dmu * dphi, пределы mu: от 1 (theta=0) до 0 (theta=pi/2)
    # Функция от mu: differential_flux(E_mu, arccos(mu))
    # Но проще передать theta в исходную функцию, а интеграл брать по theta с весом sin(theta).
    
    # Для численного интегрирования используем tplquad (тройной интеграл)
    # Но лучше разбить на два: интеграл по энергии и по углу.
    
    # Интеграл по углу (theta) для фиксированной энергии E
    # Внутренняя функция для интегрирования по theta: f(E, theta) * sin(theta)
    # Пределы theta: 0 до pi/2
    # Пределы phi: 0 до 2*pi (уже учтен как множитель 2pi)
    
    # Определим функцию для интеграла по theta
    def integrand_theta(theta, E_mu, tof = tof):
        return muon_flux_pdg(E_mu, theta, corrected=tof) * np.sin(theta)
    
    # Функция для интеграла по E: интегрируем по theta внутри
    def integrand_E(E_mu):
        # Интегрируем по theta от 0 до pi/2
        # Используем quad из scipy.integrate
        from scipy.integrate import quad
        res, _ = quad(integrand_theta, 0, np.pi/2, args=(E_mu,))
        return res
    
    def integrand_E_vert(E_mu, theta = 0, tof = tof):
        # Интегрируем по theta от 0 до pi/2
        # Используем quad из scipy.integrate
        res = muon_flux_pdg(E_mu, theta, corrected=tof)
        return res
    
    # Теперь интегрируем по E от E_min до E_max
    from scipy.integrate import quad
    total, _ = quad(integrand_E, E_min, E_max)
    total_vert, _ = quad(integrand_E_vert, E_min, E_max)
    
    # Умножаем на интеграл по phi
    total *= phi_integral
    
    return total, total_vert

# --- Данные (оцифровка) ---

data = {
    'L3+C; θ=0°': {
        'E': [8,10,15,20,30,40,50,60,70,80,100,120,150,200,250,300,400,500,700,1000],
        'Y': [0.042,0.052,0.062,0.068,0.072,0.073,0.072,0.070,0.067,0.063,0.058,0.053,0.047,0.040,0.034,0.030,0.023,0.019,0.014,0.010],
        'marker': '+', 'color': 'black', 'label': 'L3+C; θ=0°'
    },
    'Rastin84; θ=0°': {
        'E': [8,10,15,20,30,40,50,60,80,100],
        'Y': [0.050,0.058,0.066,0.070,0.073,0.074,0.073,0.071,0.066,0.061],
        'marker': 's', 'color': 'gray', 'label': 'Rastin84; θ=0°'
    },
    'CAPRICE97; θ=0°': {
        'E': [15,20,30,40,50,60,70,80,100],
        'Y': [0.065,0.069,0.072,0.073,0.072,0.070,0.068,0.065,0.060],
        'marker': '*', 'color': 'darkgray', 'label': 'CAPRICE97; θ=0°'
    },
    'Mars75; θ=0°': {
        'E': [20,30,40,50,70,100,150,200,300,400,500,700,1000],
        'Y': [0.070,0.073,0.074,0.073,0.068,0.062,0.052,0.044,0.033,0.026,0.021,0.015,0.010],
        'marker': 'd', 'color': 'dimgray', 'label': 'Mars75; θ=0°'
    },
    'L3+C; θ=56°': {
        'E': [60,80,100,150,200,300,400,500,700,1000,1500],
        'Y': [0.074,0.072,0.069,0.062,0.054,0.042,0.033,0.027,0.019,0.013,0.008],
        'marker': 'v', 'color': 'blue', 'label': 'L3+C; θ=56°'
    },
    'Kiel-Desy; θ=75°': {
        'E': [5,7,10,12,15,20,30,40,50,70,100,150,200,300,400,500,700,1000,1500],
        'Y': [0.006,0.012,0.020,0.026,0.032,0.040,0.050,0.056,0.060,0.066,0.072,0.076,0.078,0.079,0.078,0.076,0.072,0.066,0.058],
        'marker': 'o', 'color': 'red', 'label': 'Kiel-Desy; θ=75°'
    },
}

l3c_data = [
    {
        "cos_theta_bin": "0.975 < cos θ < 1.000",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["20.0-27.0", "27.0-34.5", "34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [23.18, 30.47, 38.02, 45.78, 54.04, 63.25, 74.63, 90.13, 114.5, 161.3, 243.0, 381.9, 687.2, 1599],
            "flux_p3": [0.217, 0.231, 0.244, 0.252, 0.257, 0.261, 0.266, 0.262, 0.264, 0.250, 0.233, 0.203, 0.151, 0.087],
            "stat_err_percent": [0.4, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.6, 0.5, 0.5, 0.8, 1.2, 2.3, 6.0]
        }
    },
    {
        "cos_theta_bin": "0.938 < cos θ < 0.975",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["27.0-34.5", "34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [30.47, 38.02, 45.78, 54.04, 63.25, 74.63, 90.13, 114.5, 161.3, 243.0, 382.1, 687.8, 1604],
            "flux_p3": [0.237, 0.254, 0.259, 0.264, 0.266, 0.270, 0.271, 0.270, 0.262, 0.241, 0.219, 0.165, 0.093],
            "stat_err_percent": [0.3, 0.4, 0.5, 0.5, 0.6, 0.6, 0.6, 0.5, 0.6, 0.9, 1.3, 2.4, 6.5]
        }
    },
    {
        "cos_theta_bin": "0.900 < cos θ < 0.938",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["27.0-34.5", "34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [30.47, 38.02, 45.78, 54.04, 63.25, 74.64, 90.14, 114.5, 161.3, 243.0, 382.0, 687.3, 1599],
            "flux_p3": [0.245, 0.257, 0.265, 0.273, 0.279, 0.282, 0.283, 0.284, 0.274, 0.255, 0.220, 0.172, 0.091],
            "stat_err_percent": [0.4, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 1.1, 1.9, 5.7]
        }
    },
    {
        "cos_theta_bin": "0.825 < cos θ < 0.900",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [38.02, 45.78, 54.04, 63.25, 74.64, 90.14, 114.5, 161.3, 243.1, 382.1, 686.8, 1587],
            "flux_p3": [0.263, 0.269, 0.274, 0.284, 0.280, 0.288, 0.290, 0.279, 0.264, 0.232, 0.167, 0.087],
            "stat_err_percent": [0.4, 0.5, 0.5, 0.6, 0.6, 0.6, 0.5, 0.6, 0.8, 1.3, 2.5, 7.9]
        }
    },
    {
        "cos_theta_bin": "0.750 < cos θ < 0.825",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [38.02, 45.78, 54.04, 63.25, 74.64, 90.14, 114.6, 161.3, 243.1, 382.2, 687.5, 1594],
            "flux_p3": [0.255, 0.265, 0.275, 0.283, 0.283, 0.290, 0.290, 0.292, 0.271, 0.244, 0.191, 0.087],
            "stat_err_percent": [0.5, 0.5, 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.8, 1.2, 2.2, 7.6]
        }
    },
    {
        "cos_theta_bin": "0.675 < cos θ < 0.750",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["34.5-42.0", "42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [38.02, 45.78, 54.04, 63.25, 74.64, 90.15, 114.6, 161.4, 243.2, 382.3, 688.2, 1601],
            "flux_p3": [0.253, 0.265, 0.275, 0.281, 0.291, 0.293, 0.298, 0.298, 0.285, 0.256, 0.203, 0.120],
            "stat_err_percent": [0.6, 0.6, 0.5, 0.6, 0.6, 0.6, 0.5, 0.5, 0.7, 1.1, 2.0, 5.3]
        }
    },
    {
        "cos_theta_bin": "0.600 < cos θ < 0.675",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [45.79, 54.05, 63.26, 74.65, 90.16, 114.6, 161.4, 243.2, 382.5, 688.5, 1602],
            "flux_p3": [0.256, 0.269, 0.282, 0.290, 0.299, 0.307, 0.312, 0.300, 0.277, 0.231, 0.117],
            "stat_err_percent": [0.6, 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.8, 1.2, 2.0, 6.3]
        }
    },
    {
        "cos_theta_bin": "0.525 < cos θ < 0.600",
        "source": "L3 Collaboration; Phys. Lett. B598, 15 (2004)",
        "data": {
            "p_range_GeV": ["42.0-50.0", "50.0-58.5", "58.5-68.5", "68.5-81.5", "81.5-100", "100-132", "132-200", "200-300", "300-500", "500-1000", "1000-3000"],
            "p_mean_GeV": [45.79, 54.05, 63.26, 74.65, 90.16, 114.6, 161.5, 243.4, 382.7, 689.3, 1604],
            "flux_p3": [0.256, 0.255, 0.273, 0.284, 0.294, 0.305, 0.316, 0.315, 0.297, 0.243, 0.153],
            "stat_err_percent": [1.4, 0.9, 0.8, 0.8, 0.7, 0.5, 0.6, 0.8, 1.3, 2.3, 5.9]
        }
    }
]

jokisch_data = [
    {
        "cos_theta_bin": "0.139 < cos θ < 0.375",
        "source": "H. Jokisch et al., Phys. Rev. D19, 1368 (1979)",
        "data": {
            "p_range_GeV": None, # В таблице приведены только средние значения, без интервалов
            "p_mean_GeV": [
                1.12, 1.41, 1.76, 2.29, 2.85, 3.57, 4.49, 5.66, 
                7.12, 8.95, 11.26, 14.17, 17.83, 22.44, 28.23, 
                35.52, 44.70, 56.25, 70.79, 89.09, 112.13, 141.12, 
                177.62, 223.56, 281.39, 354.18, 445.81, 625.46, 990.22
            ],
            "flux": [
                2.973e-5, 3.111e-5, 3.263e-5, 3.168e-5, 3.068e-5, 2.848e-5, 
                2.606e-5, 2.332e-5, 2.021e-5, 1.705e-5, 1.373e-5, 1.070e-5, 
                8.029e-6, 5.708e-6, 3.964e-6, 2.637e-6, 1.712e-6, 1.064e-6, 
                6.479e-7, 3.751e-7, 2.208e-7, 1.234e-7, 6.632e-8, 3.735e-8, 
                1.869e-8, 9.689e-9, 5.436e-9, 1.770e-9, 3.982e-10
            ],
            "flux_p3": [
                4.178e-5, 8.719e-5, 1.779e-4, 3.805e-4, 7.102e-4, 1.296e-3, 
                2.359e-3, 4.228e-3, 7.296e-3, 1.222e-2, 1.960e-2, 3.045e-2, 
                4.551e-2, 6.448e-2, 8.918e-2, 1.182e-1, 1.529e-1, 1.894e-1, 
                2.298e-1, 2.653e-1, 3.113e-1, 3.469e-1, 3.717e-1, 4.172e-1, 
                4.162e-1, 4.306e-1, 4.818e-1, 4.329e-1, 3.867e-1
            ],
            "stat_err_percent": [
                1.45, 1.07, 0.85, 0.71, 0.63, 0.57, 0.53, 0.49, 
                0.48, 0.46, 0.46, 0.47, 0.48, 0.51, 0.55, 
                0.60, 0.67, 0.76, 0.86, 1.01, 1.18, 1.41, 
                1.70, 2.06, 2.53, 3.15, 3.92, 3.87, 6.30
            ]
        }
    }
]
# ============================================================
# Построение графиков
# ============================================================
if __name__ == "__main__":
    # Параметры
    a = 2.0e-3       # ГэВ * см^2 / г
    FNAME = 'b_vs_E3.csv'
    b = np.loadtxt(FNAME, delimiter=',',skiprows=1)
    b[:,1] = b[:,1] * 1E-6
    rho = 2.2 # г/см^3
    L = 300 # метров
    H = rho * 100 * L
    
    E_grid = np.logspace(-1, 5, 500)  # 0.1 ... 100000 ГэВ
    M_grid = np.linspace(0, 1, 50)
    
    angles_deg = [0, 30, 45, 60, 75]
    colors = ['r', 'g', 'b', 'm', 'k']
    angles_rad = [np.deg2rad(a) for a in angles_deg]
    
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
    
    
    
    # --- Сравнение с экспериментальными данными ---
    fig = plt.figure(figsize=(14, 10), dpi=150, facecolor='w', edgecolor='k')
    ax = fig.add_axes([0.15, 0.15, 0.75, 0.75])
    
    for ndat, theta, color, ls in [(7, 0.973, 'red', '-'), 
                                   (3, 1.310, 'green', '-'), 
                                   (0, 0.158, 'blue', '-')]:
        #theta = np.deg2rad(theta)
        y_mod = muon_flux_pdg(E_grid, theta, corrected=True) * E_grid**2.7
        y_gai = muon_flux_pdg(E_grid, theta, corrected=False) * E_grid**2.7
        ax.plot(E_grid, y_gai, color=color, ls='--', lw=2.0, alpha=0.7)
        ax.plot(E_grid, y_mod, color=color, ls='-', lw=2.0)
        if ndat == 3:
            print(y_mod)
    #for name, d in data.items():
    #    ax.loglog(d['E'], d['Y'], marker=d['marker'], ls='none',
    #              color=d['color'], label=d['label'], markersize=6)
    
        entry = l3c_data[ndat]
        if ndat == 3:
            entry = jokisch_data[0]
        label = entry["cos_theta_bin"] + ' ' + entry["source"]
        
        p_mean = np.array(entry["data"]["p_mean_GeV"])
        flux = np.array(entry["data"]["flux_p3"])
        err_rel = np.array(entry["data"]["stat_err_percent"]) / 100.0
        
        # Абсолютная погрешность
        yerr = flux * err_rel
        
        ax.errorbar(p_mean, flux/p_mean**3 * p_mean**2.7, 
                    yerr=yerr/p_mean**3 * p_mean**2.7, 
                    fmt='o', label=label, capsize=3,
                    color = color)

    ax.set_xlabel("Энергия мюона E, ГэВ", fontsize = FS)
    ax.set_ylabel(
        r'$E_\mu^{2.7} I_\mu$ (ГэВ$^{1.7}$ см$^{-2}$ с$^{-1}$ ср$^{-1}$)', 
        fontsize = FS)
    ax.set_xlim(1, 1e4)
    ax.set_ylim(1e-5, 0.5)
    ax.set_title("По данным 'M. Guan et al., LBNL-4262E (2006)' \nс поправкой на распад (сплошные линии) \nи без поправки (пунктир)", 
                 fontsize = FS+4)
    ax.grid(True, linestyle='--', color='grey', alpha=0.3)
    ax.tick_params(direction='in', length=10, width=2, colors='k',
                   grid_color='k', grid_alpha=0.5, labelsize=FS)
    ax.legend(fontsize = FS-8)
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig('muon_spectrum_angles_vs_exp.png', dpi=150)
    plt.show()

    ### Параметр B как функция энергии
    fig = plt.figure(figsize=(14, 10), dpi=150, facecolor='w', edgecolor='k')
    ax = fig.add_axes([0.15, 0.15, 0.75, 0.75])
    ax.set_xlabel("Энергия мюона E, ГэВ", fontsize = FS)
    ax.set_ylabel("b$\\times~10^6$, см$^2/$c", fontsize = FS)
    ax.set_title("b(E)", fontsize = FS+4)
    ax.grid(True, linestyle='--', color='grey')
    ax.tick_params(direction='in', length=5, width=2, colors='k',
                   grid_color='k', grid_alpha=0.5, labelsize=FS)
    ax.plot(b[:,0], b[:,1] * 1E6, lw=2, color = 'k')
    ax.plot(b[:,0], b[:,1] * 1E6, 'o', color = 'r')
    ax.set_xscale('log')
    #ax.set_yscale('log')
    ax.set_xlim(1, 100000)
    #ax.legend(fontsize=16)
    plt.show()
    
    
    # Набор начальных энергий
    E0_list = [1, 10, 50.0, 100.0, 170.0, 300.0, 1000.0]
    
    # Решение
    X = H / 1
    E_end = solve_muon_energy(E0_list, X, 
                              a, b[:,0], b[:,1])
    
    # Вывод результатов
    print(f"{'E0 (ГэВ)':<10} | {'E(X) (ГэВ)':<12}")
    print("-" * 25)
    for e0, e_end in zip(E0_list, E_end):
        print(f"{e0:<10.1f} | {e_end:<12.3f}")
    # --- Дополнительно: угловое распределение при фиксированных энергиях ---
    '''
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    
    E_fixed = [1, 10, 100, 1000, 10000]  # ГэВ
    theta_grid = np.linspace(0, np.deg2rad(80), 200)
    
    for E_val in E_fixed:
        flux_theta = muon_flux_pdg(E_val, theta_grid, corrected=True)
        # нормируем на значение при theta = 0
        flux_theta_norm = flux_theta / muon_flux_pdg(E_val, 0.0, corrected=True)
        ax2.semilogy(np.rad2deg(theta_grid), flux_theta_norm, 
                     label=f'E = {E_val} ГэВ')
    
    ax2.set_xlabel('θ, градусы')
    ax2.set_ylabel('Относительный поток (норм. на θ = 0)')
    ax2.set_title('Угловое распределение мюонов при фиксированных энергиях')
    ax2.legend()
    ax2.grid(True, which='both', alpha=0.3)
    ax2.set_xlim(0, 80)
    
    plt.tight_layout()
    plt.savefig('muon_angular_distribution.png', dpi=150)
    plt.show()
    
    # Порог детектора 1 ГэВ, верхний предел 100 ТэВ
    flux, flux_vert = total_flux(E_min=1.0, E_max=1e5, tof = True)
    print(f"Полный поток мюонов: {flux:.3e} см^-2 с^-1")
    
    print(f"Вертикальный поток мюонов: {flux_vert:.3e} см^-2 с^-1 стер^-1")
    '''
    ### узлы и центры ячеек по энергии и углу
    NE = 500
    NM = 50
    E_grid0 = np.logspace(-1, 5, NE+1)
    E_cent1 = 10 ** (0.5*(np.log10(E_grid)[1:] + np.log10(E_grid)[:-1]))
    M_grid = np.linspace(1/NM, 1, NM)
    M_cent = 0.5 * (M_grid[1:] + M_grid[:-1])
    ### интенсивности частиц в ячейке
    dI0 = np.zeros([len(E_cent), len(M_cent)])
    dI1 = np.zeros([len(E_cent), len(M_cent)])
    for n, mu in enumerate(M_cent):
        dV0 = np.diff(E_grid) * 2*np.pi * (M_grid[n+1] - M_grid[n])
        theta = np.arccos(M_cent[n])
        dI0[:,n] = muon_flux_pdg(E_cent, theta, corrected=True) * dV0
        X = H / mu
        E_grid = solve_muon_energy(E_grid, X, 
                                  a, b[:,0], b[:,1])
        E_end[E_end <= 1E-10] = 0
    
    # Вывод результатов
    print(f"{'E0 (ГэВ)':<10} | {'E(X) (ГэВ)':<12}")
    print("-" * 25)
    for e0, e_end in zip(E_cent, E_end):
        print(f"{e0:<1.3e} | {e_end:<1.3e}")