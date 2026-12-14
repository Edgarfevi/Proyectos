"""Fit the semi-empirical mass formula and generate a Spanish PDF report."""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data_be_prob25.csv"
STABILITY_PATH = ROOT / "nuclide_stability.csv"
PDF_PATH = ROOT / "informe_SEMF.pdf"

COLORS = {
    "stable": "#176B87",
    "unstable": "#D97732",
    "unknown": "#888888",
}
LABELS = {
    "stable": "Estables (referencia)",
    "unstable": "Inestables (referencia)",
    "unknown": "Sin etiqueta en referencia",
}
PARAMETER_NAMES = ("a_v", "a_s", "a_c", "a_a", "a_p")


def load_data():
    with DATA_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["z"] = int(row["z"])
        row["n"] = int(row["n"])
        row["a"] = int(row["a"])
        row["bea"] = float(row["bindingEnergy(keV)"]) / 1000
        row["binding_mev"] = row["bea"] * row["a"]
    return rows


def load_stability():
    status = {}
    with STABILITY_PATH.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            status[(int(row["z"]), int(row["n"]))] = row["is_stable"] == "TRUE"
    return status


def pairing_sign(z, n):
    if z % 2 == 0 and n % 2 == 0:
        return 1.0
    if z % 2 == 1 and n % 2 == 1:
        return -1.0
    return 0.0


def design_matrix(rows):
    matrix = []
    values = []
    for row in rows:
        a, z, n = row["a"], row["z"], row["n"]
        matrix.append(
            [
                1.0,
                -(a ** (-1 / 3)),
                -(z * (z - 1) * a ** (-4 / 3)),
                -(((a - 2 * z) / a) ** 2),
                pairing_sign(z, n) * a ** (-3 / 2),
            ]
        )
        values.append(row["bea"])
    return np.asarray(matrix), np.asarray(values)


def fit(rows):
    matrix, values = design_matrix(rows)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
    predictions = matrix @ coefficients
    residuals = values - predictions
    rss = float(residuals @ residuals)
    tss = float(((values - values.mean()) ** 2).sum())
    return {
        "coefficients": coefficients,
        "n": len(rows),
        "rank": int(rank),
        "r2": 1 - rss / tss if tss else float("nan"),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mae": float(np.mean(np.abs(residuals))),
        "condition": float(
            np.linalg.cond(matrix / np.linalg.norm(matrix, axis=0))
        ),
    }


def semf_bea(a, z, coefficients):
    a_v, a_s, a_c, a_a, a_p = coefficients
    n = a - z
    return (
        a_v
        - a_s * a ** (-1 / 3)
        - a_c * z * (z - 1) * a ** (-4 / 3)
        - a_a * ((a - 2 * z) / a) ** 2
        + a_p * pairing_sign(z, n) * a ** (-3 / 2)
    )


def beta_stability_ratio(a, coefficients):
    """Continuous maximum of B(A,Z), using the Z(Z-1) Coulomb term."""
    _, _, a_c, a_a, _ = coefficients
    numerator = 4 * a_a * a + a_c * a ** (2 / 3)
    denominator = a * (8 * a_a + 2 * a_c * a ** (2 / 3))
    return numerator / denominator


def optimal_model_curve(coefficients, max_a):
    masses = np.arange(1, max_a + 1)
    best_bea = np.empty(masses.size)
    for index, a in enumerate(masses):
        trial_z = np.arange(a + 1)
        trial = np.array([semf_bea(a, z, coefficients) for z in trial_z])
        best_bea[index] = trial.max()
    return masses, best_bea


def fit_sets(stable_rows, peak_a):
    ranked = sorted(stable_rows, key=lambda row: row["bea"], reverse=True)
    one_third = max(1, math.ceil(len(ranked) / 3))
    two_thirds = max(1, math.ceil(2 * len(ranked) / 3))
    return {
        "Todos los estables": stable_rows,
        f"A < {peak_a}": [row for row in stable_rows if row["a"] < peak_a],
        f"A > {peak_a}": [row for row in stable_rows if row["a"] > peak_a],
        f"1/3 superior de B/A (n={one_third})": ranked[:one_third],
        f"2/3 superiores de B/A (n={two_thirds})": ranked[:two_thirds],
    }


def calculate_separation_energies(rows):
    by_zn = {(row["z"], row["n"]): row for row in rows}
    separation = {}
    for (z, n), row in by_zn.items():
        predecessor = by_zn.get((z, n - 1))
        if predecessor is not None:
            separation[(z, n)] = row["binding_mev"] - predecessor["binding_mev"]
    return separation


def dripline_estimate(separation):
    boundary = []
    for z in sorted({z for z, _ in separation}):
        bound_n = [n for (row_z, n), sn in separation.items() if row_z == z and sn > 0]
        if bound_n:
            boundary.append((max(bound_n), z))
    return boundary


def add_scatter_by_status(ax, rows, x_name, y_name):
    for status in ("stable", "unstable", "unknown"):
        subset = [row for row in rows if row["status"] == status]
        if not subset:
            continue
        ax.scatter(
            [row[x_name] for row in subset],
            [row[y_name] for row in subset],
            s=19 if status == "stable" else 10,
            alpha=0.78 if status == "stable" else 0.48,
            c=COLORS[status],
            label=f"{LABELS[status]} (n={len(subset)})",
            linewidths=0,
            rasterized=True,
        )


def make_plots(rows, fits, peak_a, dripline, temp_dir):
    plot_paths = {}
    ratio_fit = fits[f"A > {peak_a}"]["coefficients"]
    max_a = max(row["a"] for row in rows)

    fig, ax = plt.subplots(figsize=(10, 5.3), constrained_layout=True)
    add_scatter_by_status(ax, rows, "a", "za")
    masses = np.linspace(1, max_a, 500)
    ax.plot(
        masses,
        beta_stability_ratio(masses, ratio_fit),
        color="#202020",
        lw=2.1,
        label=f"SEMF: máximo de B(A,Z) (ajuste A>{peak_a})",
    )
    ax.set(
        xlabel="Número másico A",
        ylabel="Z/A",
        title="Fracción de protones frente al número másico",
        xlim=(1, max_a),
    )
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="best")
    plot_paths["za"] = Path(temp_dir) / "za_vs_a.png"
    fig.savefig(plot_paths["za"], dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    add_scatter_by_status(ax, rows, "n", "z")
    if dripline:
        drip_n, drip_z = zip(*dripline)
        ax.plot(
            drip_n,
            drip_z,
            color="#202020",
            lw=1.5,
            marker="x",
            ms=4,
            label="Máximo N observado con Sₙ > 0 (borde discreto)",
        )
    ax.set(
        xlabel="Neutrones N",
        ylabel="Protones Z",
        title="Carta de núclidos y estimación de la línea de goteo de neutrones",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="best")
    plot_paths["chart"] = Path(temp_dir) / "carta_nuclidos.png"
    fig.savefig(plot_paths["chart"], dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    add_scatter_by_status(ax, rows, "a", "bea")
    for name, result in fits.items():
        masses, curve = optimal_model_curve(result["coefficients"], max_a)
        ax.plot(masses, curve, lw=1.55, label=f"SEMF: {name}")
    ax.axvline(peak_a, color="#555555", lw=1, ls=":", label=f"Máximo estable: A={peak_a}")
    ax.set(
        xlabel="Número másico A",
        ylabel="B/A (MeV)",
        title="B/A experimental y curvas SEMF (escala completa)",
        xlim=(1, max_a),
        ylim=(0, 9),
    )
    ax.grid(alpha=0.22)
    ax.legend(fontsize=7.1, ncol=2, loc="lower right")
    plot_paths["bea_full"] = Path(temp_dir) / "bea_0_9.png"
    fig.savefig(plot_paths["bea_full"], dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    add_scatter_by_status(ax, rows, "a", "bea")
    for name, result in fits.items():
        masses, curve = optimal_model_curve(result["coefficients"], max_a)
        ax.plot(masses, curve, lw=1.55, label=f"SEMF: {name}")
    ax.axvline(peak_a, color="#555555", lw=1, ls=":", label=f"Máximo estable: A={peak_a}")
    ax.set(
        xlabel="Número másico A",
        ylabel="B/A (MeV)",
        title="B/A experimental y curvas SEMF (detalle en el máximo)",
        xlim=(1, max_a),
        ylim=(7, 9),
    )
    ax.grid(alpha=0.22)
    ax.legend(fontsize=7.1, ncol=2, loc="lower right")
    plot_paths["bea_zoom"] = Path(temp_dir) / "bea_7_9.png"
    fig.savefig(plot_paths["bea_zoom"], dpi=180)
    plt.close(fig)
    return plot_paths


def number(value, digits=3):
    return f"{value:.{digits}f}"


def build_pdf(
    rows,
    stable_rows,
    fits,
    peak,
    stability_counts,
    separation,
    dripline,
    plot_paths,
):
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            "Small",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=11,
            spaceAfter=5,
        )
    )
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=1.45 * cm,
        leftMargin=1.45 * cm,
        topMargin=1.35 * cm,
        bottomMargin=1.35 * cm,
        title="Determinación de coeficientes SEMF",
        author="",
    )
    story = [
        Paragraph("Determinación de los coeficientes de B/A", styles["ReportTitle"]),
        Paragraph("Fórmula semiempírica de masas (SEMF)", styles["Heading2"]),
        Paragraph(
            f"Analizamos {len(rows):,} núcleos. La tabla auxiliar clasifica "
            f"{len(stable_rows):,} como estables. El mayor B/A corresponde a "
            f"{peak['name']} (A={peak['a']}, Z={peak['z']}, N={peak['n']}): "
            f"{peak['bea']:.4f} MeV por nucleón.",
            styles["BodyText"],
        ),
        Spacer(1, 5),
        Paragraph("Cómo hicimos el ajuste", styles["Heading2"]),
        Paragraph(
            "Tomamos `bindingEnergy(keV)` como B/A en keV: por ejemplo, "
            "4He tiene 7.074 MeV por nucleón. Convertimos los valores a MeV "
            "y ajustamos la fórmula por mínimos cuadrados, sin ponderar por "
            "las incertidumbres:",
            styles["BodyText"],
        ),
        Paragraph(
            "B/A = a_v - a_s A^(-1/3) - a_c Z(Z-1) A^(-4/3) "
            "- a_a (A-2Z)^2/A^2 + a_p s A^(-3/2),",
            styles["BodyText"],
        ),
        Paragraph(
            "El término s vale +1 para núcleos par-par, -1 para impar-impar "
            "y 0 cuando A es impar. En cada núcleo estable usamos su Z medido. "
            "También repetimos el ajuste con los núcleos de mayor B/A: primero "
            "con el tercio superior y luego con los dos tercios superiores. "
            "Para comparar masas bajas y altas, separamos los datos a ambos "
            "lados de A=62 y dejamos fuera el núcleo de máximo B/A.",
            styles["BodyText"],
        ),
        Spacer(1, 5),
        Paragraph("Coeficientes obtenidos", styles["Heading2"]),
    ]

    table_data = [
        [
            "Conjunto",
            "n",
            "a_v",
            "a_s",
            "a_c",
            "a_a",
            "a_p",
            "RMSE",
            "R²",
        ]
    ]
    for name, result in fits.items():
        table_data.append(
            [
                name,
                str(result["n"]),
                *(number(c) for c in result["coefficients"]),
                number(result["rmse"], 4),
                number(result["r2"], 4),
            ]
        )
    table = Table(
        table_data,
        colWidths=[5.7 * cm, 0.8 * cm, 1.0 * cm, 1.0 * cm, 1.0 * cm, 1.0 * cm, 1.0 * cm, 1.2 * cm, 1.0 * cm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183B4E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EFF4F6")]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B7C7CE")),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 5),
            Paragraph(
                "Unidades: todos los coeficientes están en MeV. RMSE está en "
                "MeV por nucleón. R² y RMSE se calculan sobre el mismo conjunto "
                "usado para cada ajuste; no son métricas de validación externa.",
                styles["Small"],
            ),
            Paragraph("Clasificación de estabilidad", styles["Heading2"]),
            Paragraph(
                f"El CSV original no indica si cada núcleo es estable. "
                f"Usamos `nuclide_stability.csv` para clasificar "
                f"{stability_counts['stable']} como estables y "
                f"{stability_counts['unstable']} como inestables. "
                f"{stability_counts['unknown']} no aparecen en esa tabla: "
                f"se muestran en gris y no se usan en los ajustes.",
                styles["Small"],
            ),
            PageBreak(),
            Paragraph("1. Cociente Z/A y valle de estabilidad", styles["Heading1"]),
            Image(str(plot_paths["za"]), width=17.7 * cm, height=9.4 * cm),
            Paragraph(
                "La curva muestra el valor de Z/A que maximiza la SEMF para "
                "cada A. Usamos el ajuste de núcleos con A&gt;62 porque el ajuste "
                "global da un coeficiente de asimetría negativo. En general, "
                "los núcleos pesados tienen una fracción de protones menor. "
                "Las diferencias con los puntos medidos muestran efectos que "
                "la fórmula no recoge.",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("2. Carta de núclidos y línea de goteo de neutrones", styles["Heading1"]),
            Image(str(plot_paths["chart"]), width=17.7 * cm, height=10.4 * cm),
            Paragraph(
                "Calculamos Sn restando la energía de ligadura de dos isótopos "
                "vecinos: Sn=B(Z,N)-B(Z,N-1). La línea marca, para cada Z, "
                "el mayor N medido con Sn&gt;0. Es una estimación: si faltan "
                "isótopos en los datos, el borde puede estar desplazado.",
                styles["BodyText"],
            ),
            Paragraph(
                f"Calculamos {len(separation)} valores de Sn y trazamos el "
                f"borde para {len(dripline)} valores de Z. Sn positivo indica "
                f"que el núcleo está ligado frente a la emisión de un neutrón; "
                f"no significa que sea estable frente a otros tipos de decaimiento.",
                styles["Small"],
            ),
            PageBreak(),
            Paragraph("3. B/A: escala completa (0–9 MeV)", styles["Heading1"]),
            Image(str(plot_paths["bea_full"]), width=17.7 * cm, height=9.7 * cm),
            Paragraph(
                "Los puntos mantienen los mismos colores que en las otras "
                "figuras. Cada curva usa uno de los conjuntos de coeficientes "
                "y, para cada A, el Z que maximiza B/A. Fuera del intervalo "
                "de masas usado en un ajuste parcial, su curva es una "
                "extrapolación. La línea vertical señala 62Ni.",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("4. B/A: detalle en la región de máxima ligadura", styles["Heading1"]),
            Image(str(plot_paths["bea_zoom"]), width=17.7 * cm, height=9.7 * cm),
            Paragraph(
                "Esta ampliación permite ver mejor las diferencias cerca del "
                "máximo y las pequeñas variaciones debidas al apareamiento.",
                styles["BodyText"],
            ),
            Paragraph("¿Qué tan bien funciona la SEMF?", styles["Heading2"]),
        ]
    )

    global_fit = fits["Todos los estables"]
    high_mass_fit = fits[f"A > {peak['a']}"]
    top_one_third_fit = next(result for name, result in fits.items() if name.startswith("1/3"))
    top_two_thirds_fit = next(result for name, result in fits.items() if name.startswith("2/3"))
    mass_fits = [result for name, result in fits.items() if name.startswith(("A <", "A >"))]
    top_fits = [result for name, result in fits.items() if name.startswith(("1/3", "2/3"))]
    largest_mass_delta = max(
        float(np.max(np.abs(result["coefficients"] - global_fit["coefficients"])))
        for result in mass_fits
    )
    largest_top_delta = max(
        float(np.max(np.abs(result["coefficients"] - global_fit["coefficients"])))
        for result in top_fits
    )
    discussion = (
        f"Con todos los núcleos estables, el ajuste sigue la tendencia general "
        f"(R²={global_fit['r2']:.4f}), pero da a_a="
        f"{global_fit['coefficients'][3]:.3f} MeV. Ese valor negativo no "
        "describe un valle de estabilidad razonable. En cambio, al usar "
        f"A&gt;62, a_a={high_mass_fit['coefficients'][3]:.3f} MeV, un valor "
        "positivo. Esto muestra que el resultado depende mucho de la región "
        "incluida en el ajuste. La mayor variación de un coeficiente entre "
        f"los ajustes por masa es {largest_mass_delta:.3f} MeV; entre los "
        f"ajustes del tercio y los dos tercios superiores es "
        f"{largest_top_delta:.3f} MeV. "
        f"Los RMSE de esos dos últimos ajustes son "
        f"{top_one_third_fit['rmse']:.4f} y {top_two_thirds_fit['rmse']:.4f} MeV, "
        f"menores que los {global_fit['rmse']:.4f} MeV del ajuste global. "
        f"Pero esos núcleos se eligieron por su propio B/A y cubren menos "
        f"masas; además, el R² del tercio superior es {top_one_third_fit['r2']:.3f}. "
        "Por eso, el RMSE menor no demuestra que el modelo prediga mejor en "
        "general. "
        "En resumen, la SEMF sirve para describir la tendencia amplia, pero "
        "no recoge detalles como las capas nucleares y falla especialmente "
        "para núcleos ligeros. Los ajustes no ponderan las incertidumbres y "
        "no dan una medida formal del error de cada coeficiente."
    )
    story.extend(
        [
            Paragraph(discussion, styles["BodyText"]),
        ]
    )
    doc.build(story)


def main():
    rows = load_data()
    reference = load_stability()
    counts = {"stable": 0, "unstable": 0, "unknown": 0}
    for row in rows:
        status = reference.get((row["z"], row["n"]))
        row["status"] = "unknown" if status is None else ("stable" if status else "unstable")
        row["za"] = row["z"] / row["a"]
        counts[row["status"]] += 1

    stable_rows = [row for row in rows if row["status"] == "stable"]
    if len(stable_rows) < 10:
        raise ValueError(f"Too few experimentally stable nuclei matched: {len(stable_rows)}")
    peak = max(stable_rows, key=lambda row: row["bea"])
    sets = fit_sets(stable_rows, peak["a"])
    fits = {name: fit(subset) for name, subset in sets.items()}
    if any(result["rank"] < len(PARAMETER_NAMES) for result in fits.values()):
        raise ValueError("At least one fit is rank-deficient; cannot report all five SEMF coefficients.")

    separation = calculate_separation_energies(rows)
    dripline = dripline_estimate(separation)
    with tempfile.TemporaryDirectory(prefix="semf_figures_") as temp_dir:
        plots = make_plots(rows, fits, peak["a"], dripline, temp_dir)
        build_pdf(rows, stable_rows, fits, peak, counts, separation, dripline, plots)

    print(f"Filas analizadas: {len(rows)}")
    print(f"Clasificación: {counts}")
    print(f"Máximo B/A estable: {peak['name']} (A={peak['a']}, B/A={peak['bea']:.6f} MeV)")
    print(f"Sn calculados: {len(separation)}; puntos de drip line: {len(dripline)}")
    print(f"PDF generado: {PDF_PATH}")
    print("Ajustes (MeV):")
    for name, result in fits.items():
        values = ", ".join(
            f"{param}={value:.5f}" for param, value in zip(PARAMETER_NAMES, result["coefficients"])
        )
        print(
            f"  {name}: n={result['n']}, {values}, "
            f"RMSE={result['rmse']:.5f}, R2={result['r2']:.6f}, "
            f"cond(X)={result['condition']:.2e}"
        )


if __name__ == "__main__":
    main()
