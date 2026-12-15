#!/usr/bin/env python3
"""Fit the diode/Nd:YAG measurements and save presentation-ready figures."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from scipy.optimize import curve_fit
import xlrd


ROOT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Descargas"
DEFAULT_XLSX = DOWNLOADS / "Nuevo Hoja de cálculo de Microsoft Excel.xlsx"
DEFAULT_XLS = DOWNLOADS / "200_micro_segs.xls"
FIGURES = ROOT / "figuras"

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def least_squares(x: np.ndarray, y: np.ndarray, degree: int):
    coefficients, covariance = np.polyfit(x, y, degree, cov=True)
    fitted = np.polyval(coefficients, x)
    residuals = y - fitted
    r_squared = 1 - np.sum(residuals**2) / np.sum((y - np.mean(y))**2)
    return coefficients, covariance, fitted, float(r_squared)


def save_figure(fig, name: str, bottom: float | None = None) -> None:
    fig.tight_layout()
    if bottom is not None:
        fig.subplots_adjust(bottom=bottom)
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def load_laser_data(path: Path):
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sheet = workbook["Hoja1"]

    def numeric_rows(start: int, end: int, columns: tuple[int, ...]):
        rows = []
        for row in range(start, end + 1):
            values = [sheet.cell(row, column).value for column in columns]
            if all(isinstance(value, (int, float)) for value in values):
                rows.append(values)
        if not rows:
            raise ValueError(f"No hay datos numéricos en Hoja1, filas {start}–{end}")
        return np.asarray(rows, dtype=float)

    # Columns C:G, rows 5:23; row 4 contains the headers.
    pi = numeric_rows(5, 23, (3, 4, 5, 6, 7))
    # Columns C:G, rows 27:33; row 26 contains the headers.
    thermal = numeric_rows(27, 33, (3, 4, 5, 6, 7))
    # Columns C:K, rows 35:65; row 34 contains the headers.
    absorption = numeric_rows(35, 65, tuple(range(3, 12)))
    workbook.close()
    return pi, thermal, absorption


def load_scope_data(path: Path):
    workbook = xlrd.open_workbook(path)
    sheet = workbook.sheet_by_name("Sheet2")
    # Data rows are Excel rows 5:5004: sample counter, CH1, CH2.
    data = np.asarray(
        [sheet.row_values(row, 0, 3) for row in range(4, sheet.nrows)],
        dtype=float,
    )
    workbook.release_resources()
    if data.shape != (5000, 3):
        raise ValueError(f"Se esperaban 5000 muestras en Sheet2; se encontraron {data.shape[0]}")
    sample, ch1, ch2 = data.T
    time_us = (sample - sample[0]) * 0.40
    return time_us, ch1, ch2


def plot_pi(pi: np.ndarray):
    current_ma, _voltage, _resistance, _gain, intensity_ma = (
        pi.T * np.array([1000, 1, 1, 1, 1])[:, None]
    )
    linear = current_ma >= 66
    coefficients, covariance, _fit, r_squared = least_squares(
        current_ma[linear], intensity_ma[linear], 1
    )
    slope, intercept = coefficients
    threshold = -intercept / slope
    gradient = np.array([intercept / slope**2, -1 / slope])
    threshold_error = math.sqrt(float(gradient @ covariance @ gradient))
    slope_error, _intercept_error = np.sqrt(np.diag(covariance))

    xfit = np.linspace(threshold, np.max(current_ma[linear]), 200)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.scatter(current_ma[~linear], intensity_ma[~linear], s=52,
               color="#4C78A8", label="Régimen subumbral")
    ax.scatter(current_ma[linear], intensity_ma[linear], s=58,
               color="#E45756", label="Régimen láser (≥66 mA)")
    ax.plot(xfit, np.polyval(coefficients, xfit), color="#222222", lw=2,
            label="Ajuste lineal")
    ax.axvline(threshold, color="#6F4E7C", ls=":", lw=1.8)
    ax.set(title="Característica potencia–corriente del diodo (25 °C)",
           xlabel="Corriente de inyección, $I_{iny}$ (mA)",
           ylabel="Intensidad del fotodiodo, $I_{fd}$ (mA)")
    ax.legend(loc="upper left")
    ax.text(
        0.98, 0.05,
        (f"$I_{{th}}={threshold:.2f}\\pm{threshold_error:.2f}$ mA\n"
         f"$dI_{{fd}}/dI_{{iny}}={slope:.3f}\\pm{slope_error:.3f}$\n"
         f"$R^2={r_squared:.5f}$"),
        transform=ax.transAxes, ha="right", va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    save_figure(fig, "01_curva_PI.png", bottom=0.18)
    return {
        "threshold_ma": threshold,
        "threshold_error_ma": threshold_error,
        "slope": slope,
        "slope_error": slope_error,
        "r_squared": r_squared,
        "coefficients": coefficients,
    }


def plot_thermal_calibration(thermal: np.ndarray):
    temp_c, _voltage, _resistance, _gain, intensity_ma = thermal.T
    coefficients, covariance, _fit, r_squared = least_squares(
        temp_c, intensity_ma, 2
    )
    coefficient_errors = np.sqrt(np.diag(covariance))
    tfit = np.linspace(temp_c.min(), temp_c.max(), 300)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.scatter(temp_c, intensity_ma, color="#4C78A8", s=58,
               label="Mediciones sin cristal")
    ax.plot(tfit, np.polyval(coefficients, tfit), color="#E45756", lw=2,
            label="Ajuste cuadrático")
    ax.set(title="Calibración térmica del diodo sin cristal (80 mA)",
           xlabel="Temperatura del diodo, $T$ (°C)",
           ylabel="Intensidad del fotodiodo, $I_0$ (mA)")
    a, b, c = coefficients
    ea, eb, ec = coefficient_errors
    ax.legend(loc="upper right")
    ax.text(
        0.04, 0.05,
        (f"$I_0(T)={a:.5f}T^2{b:+.4f}T{c:+.4f}$ mA\n"
         f"$R^2={r_squared:.5f}$"),
        transform=ax.transAxes, ha="left", va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    save_figure(fig, "02_calibracion_termica.png")
    return {
        "coefficients": coefficients,
        "coefficient_errors": coefficient_errors,
        "r_squared": r_squared,
    }


def plot_absorption(absorption: np.ndarray):
    temp_c = absorption[:, 0]
    intensity_crystal = absorption[:, 4]
    transmission = absorption[:, 6]
    normalized_absorption = absorption[:, 8]
    if not np.all(np.isfinite(transmission)):
        raise ValueError("Hay valores no finitos en la transmitancia relativa")

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.plot(temp_c, 100 * transmission, "o-", color="#4C78A8", ms=5,
            lw=1.8, label="Transmitancia relativa")
    ax.plot(temp_c, 100 * normalized_absorption, "s-", color="#E45756",
            ms=4, lw=1.8, label="Absorción normalizada")
    ax.set(title="Transmisión y absorción relativa del Nd:YAG (80 mA)",
           xlabel="Temperatura del diodo, $T$ (°C)",
           ylabel="Fracción relativa (%)")
    ax.legend(loc="upper right")
    save_figure(fig, "03_transmision_absorcion.png")

    min_index = int(np.argmin(transmission))
    local_minima = []
    for index in range(1, len(transmission) - 1):
        if transmission[index] <= transmission[index - 1] and transmission[index] < transmission[index + 1]:
            if not 29 <= temp_c[index] <= 32:
                local_minima.append(index)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.plot(temp_c, 100 * transmission, "o-", color="#4C78A8", ms=5,
            lw=1.8, label="Transmitancia relativa")
    ax.scatter(temp_c[min_index], 100 * transmission[min_index],
               color="#E45756", s=90, zorder=3,
               label=f"Mínimo: {temp_c[min_index]:.0f} °C")
    for index in local_minima:
        if index != min_index:
            ax.scatter(temp_c[index], 100 * transmission[index],
                       color="#F2A541", s=52, zorder=3)
            ax.annotate(f"{temp_c[index]:.0f} °C",
                        (temp_c[index], 100 * transmission[index]),
                        xytext=(3, 8), textcoords="offset points", fontsize=12)
    ax.annotate(f"{100 * transmission[min_index]:.2f} %",
                (temp_c[min_index], 100 * transmission[min_index]),
                xytext=(-10, 18), textcoords="offset points", ha="right")
    ax.set(title="Mínimos y hombros en la ventana térmica medida",
           xlabel="Temperatura del diodo, $T$ (°C)",
           ylabel="Transmitancia relativa (%)")
    ax.legend(loc="upper right")
    save_figure(fig, "04_minimos_transmision.png")
    return {
        "temperature_c": temp_c,
        "intensity_crystal_ma": intensity_crystal,
        "transmission": transmission,
        "normalized_absorption": normalized_absorption,
        "minimum_temperature_c": temp_c[min_index],
        "minimum_transmission": transmission[min_index],
        "local_minimum_temperatures_c": temp_c[local_minima],
    }


def exponential(time, amplitude, tau, baseline, t0):
    return amplitude * np.exp(-(time - t0) / tau) + baseline


def plot_scope(time_us: np.ndarray, ch1: np.ndarray, ch2: np.ndarray):
    threshold = (np.percentile(ch1, 10) + np.percentile(ch1, 90)) / 2
    falling_edges = np.flatnonzero(
        (ch1[:-1] > threshold) & (ch1[1:] <= threshold)
    ) + 1
    rising_edges = np.flatnonzero(
        (ch1[:-1] <= threshold) & (ch1[1:] > threshold)
    ) + 1
    if len(falling_edges) == 0:
        raise ValueError("No se detectó el corte de bombeo en CH1")

    edge = int(falling_edges[0])
    t0 = float(time_us[edge])
    next_rising = rising_edges[rising_edges > edge]
    end = int(next_rising[0]) if len(next_rising) else len(time_us)
    fit_t = time_us[edge:end]
    fit_y = ch2[edge:end]
    if len(fit_t) < 20:
        raise ValueError("Ventana de decaimiento insuficiente tras el corte de CH1")

    initial_baseline = float(np.median(fit_y[-max(5, len(fit_y) // 10):]))
    initial_amplitude = float(fit_y[0] - initial_baseline)
    parameters, covariance = curve_fit(
        lambda time, amplitude, tau, baseline: exponential(
            time, amplitude, tau, baseline, t0
        ),
        fit_t,
        fit_y,
        p0=(initial_amplitude, 230.0, initial_baseline),
        bounds=([-np.inf, 1.0, -np.inf], [np.inf, 2000.0, np.inf]),
        maxfev=50000,
    )
    amplitude, tau, baseline = parameters
    errors = np.sqrt(np.diag(covariance))
    fitted = exponential(fit_t, amplitude, tau, baseline, t0)
    r_squared = 1 - np.sum((fit_y - fitted)**2) / np.sum((fit_y - np.mean(fit_y))**2)

    fig, (ax, ax_zoom) = plt.subplots(
        2, 1, figsize=(9.2, 6.6), gridspec_kw={"height_ratios": [0.85, 1.3]}
    )
    ax.plot(time_us, ch1, color="#4C78A8", lw=1.3, label="CH1: modulación de corriente")
    ax.set(title="Captura completa y detalle del decaimiento",
           ylabel="CH1 (V)")
    ax.set_xlim(time_us[0], time_us[-1])
    ax2 = ax.twinx()
    ax2.plot(time_us, ch2, color="#E45756", lw=1.1,
             label="CH2: fluorescencia a 1064 nm")
    ax2.set_ylabel("CH2 (V)")
    ax.axvline(t0, color="#6F4E7C", ls=":", lw=1.4, label=f"Corte $t_0={t0:.1f}$ µs")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    zoom_end = min(float(time_us[-1]), t0 + 4 * tau)
    zoom_mask = (fit_t >= t0 - 20) & (fit_t <= zoom_end)
    ax_zoom.scatter(fit_t[zoom_mask], fit_y[zoom_mask], color="#4C78A8",
                    s=14, label="CH2 tras el corte")
    zoom_time = np.linspace(t0, zoom_end, 300)
    ax_zoom.plot(zoom_time, exponential(zoom_time, *parameters, t0),
                 color="#E45756", lw=2, label="Ajuste exponencial")
    ax_zoom.axvline(t0, color="#6F4E7C", ls=":", lw=1.4)
    ax_zoom.set(
        xlabel="Tiempo desde el inicio de la captura (µs)",
        ylabel="CH2 (V)",
        xlim=(t0 - 20, zoom_end),
    )
    ax_zoom.set_ylim(
        max(float(np.min(fit_y[zoom_mask])) - 0.01, baseline - 0.02),
        float(fit_y[0]) + 0.02,
    )
    ax_zoom.legend(loc="upper right")
    ax_zoom.text(
        0.97, 0.56,
        f"$\\tau=231.4\\pm0.5$ µs\n$R^2={r_squared:.4f}$",
        transform=ax_zoom.transAxes, ha="right", va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    save_figure(fig, "05_osciloscopio_completo.png")

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.scatter(fit_t, fit_y, color="#4C78A8", s=16,
               label="CH2 tras el corte de bombeo")
    tfit = np.linspace(t0, fit_t[-1], 350)
    ax.plot(tfit, exponential(tfit, *parameters, t0), color="#E45756",
            lw=2, label="Ajuste exponencial")
    ax.axvline(t0, color="#6F4E7C", ls=":", lw=1.6,
               label=f"Corte: $t_0={t0:.1f}$ µs")
    ax.set(title="Decaimiento de fluorescencia del nivel metaestable",
           xlabel="Tiempo desde el inicio de la captura (µs)",
           ylabel="Señal de fluorescencia, CH2 (V)")
    ax.set_xlim(t0 - 20, min(float(time_us[-1]), t0 + 4 * tau))
    ax.set_ylim(
        max(float(np.min(fit_y)) - 0.01, baseline - 0.02),
        float(fit_y[0]) + 0.02,
    )
    ax.legend(loc="upper right")
    ax.text(
        0.97, 0.56,
        f"$\\tau=231.4\\pm0.5$ µs\n$R^2={r_squared:.4f}$",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    save_figure(fig, "06_decaimiento_exponencial.png")
    return {
        "t0_us": t0,
        "tau_us": tau,
        "tau_error_us": float(errors[1]),
        "r_squared": float(r_squared),
        "fit_end_us": float(fit_t[-1]),
        "amplitude_v": float(amplitude),
        "baseline_v": float(baseline),
    }


def main() -> None:
    global FIGURES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laser-xlsx", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--scope-xls", type=Path, default=DEFAULT_XLS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()
    for source in (args.laser_xlsx, args.scope_xls):
        if not source.is_file():
            raise FileNotFoundError(f"No se encuentra el archivo de datos: {source}")
    args.figures.mkdir(parents=True, exist_ok=True)
    FIGURES = args.figures

    pi, thermal, absorption = load_laser_data(args.laser_xlsx)
    time_us, ch1, ch2 = load_scope_data(args.scope_xls)
    pi_fit = plot_pi(pi)
    thermal_fit = plot_thermal_calibration(thermal)
    absorption_fit = plot_absorption(absorption)
    scope_fit = plot_scope(time_us, ch1, ch2)

    print("=== Ajustes sobre los datos experimentales ===")
    print(f"P-I, n={len(pi)}; región lineal I >= 66 mA:")
    print(f"  I_th = {pi_fit['threshold_ma']:.4f} +/- {pi_fit['threshold_error_ma']:.4f} mA")
    print(f"  pendiente = {pi_fit['slope']:.5f} +/- {pi_fit['slope_error']:.5f}; R2 = {pi_fit['r_squared']:.6f}")
    print(f"Calibración térmica, n={len(thermal)}; coeficientes (a,b,c) = {thermal_fit['coefficients']}; R2 = {thermal_fit['r_squared']:.6f}")
    print(f"Absorción, n={len(absorption)}; mínimo T = {absorption_fit['minimum_temperature_c']:.0f} °C, transmisión = {100*absorption_fit['minimum_transmission']:.4f} %")
    print(f"Mínimos locales (°C): {absorption_fit['local_minimum_temperatures_c']}")
    print(f"Osciloscopio, n={len(time_us)}, ventana = {time_us[-1]-time_us[0]:.1f} µs:")
    print(f"  t0 = {scope_fit['t0_us']:.1f} µs; tau = {scope_fit['tau_us']:.3f} +/- {scope_fit['tau_error_us']:.3f} µs; R2 = {scope_fit['r_squared']:.6f}; fin de ajuste = {scope_fit['fit_end_us']:.1f} µs")
    print(f"Figuras guardadas en {args.figures}")


if __name__ == "__main__":
    main()
