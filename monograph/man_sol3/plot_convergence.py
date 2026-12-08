import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load_method_errors(method_dir, method_name):
    pattern = os.path.join(method_dir, f"{method_name}_dt=*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {pattern}")

    records = []
    for f in files:
        match = re.search(r"dt=([0-9.eE+-]+)\.csv$", os.path.basename(f))
        if not match:
            continue
        dt = float(match.group(1))
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            print(f"Aviso: arquivo vazio ignorado: {f}")
            continue
        if df.empty:
            print(f"Aviso: arquivo sem dados ignorado: {f}")
            continue
        h1_err = float(df["H1Error"].iloc[-1])
        records.append((dt, h1_err))

    records.sort(key=lambda x: x[0])
    dts = np.array([r[0] for r in records])
    h1 = np.array([r[1] for r in records])
    return dts, h1


def plot_group(methods, title, output_path, show_order_ref=False):
    fig, ax = plt.subplots(figsize=(7, 5))
    all_dts = set()
    ref_anchor = None

    for folder, label, marker, color in methods:
        dts, h1 = load_method_errors(folder, folder)
        all_dts.update(dts)

        mask_h1 = np.isfinite(h1) & (h1 > 0)
        if np.any(mask_h1):
            ax.loglog(dts[mask_h1], h1[mask_h1], marker=marker, color=color,
                      linewidth=2, markersize=7, label=label)
            if ref_anchor is None:
                ref_anchor = (dts[mask_h1][-1], h1[mask_h1][-1])

    sorted_dts = sorted(all_dts)
    if show_order_ref and ref_anchor is not None:
        dt_ref, err_ref = ref_anchor
        dts_arr = np.array(sorted_dts)
        ref_line = err_ref * (dts_arr / dt_ref)
        ax.loglog(dts_arr, ref_line, linestyle="--", color="black",
                  linewidth=1.5, label=r"$\mathcal{O}(\Delta t)$")
    ax.set_xticks(sorted_dts)
    ax.set_xticklabels([f"{dt:g}" for dt in sorted_dts], rotation=30)
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ymin, ymax = ax.get_ylim()
    major_yticks = [t for t in ax.get_yticks() if ymin <= t <= ymax]
    if len(major_yticks) < 2:
        ax.yaxis.set_minor_formatter(ticker.FormatStrFormatter("%.4g"))

    ax.set_xlabel(r"$\Delta t$", fontsize=12)
    ax.set_ylabel(r"Erro $H^1$ (em $t = T$)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Gráfico salvo em: {output_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    implicit_methods = [
        ("IE", "Euler Implícito (IE)", "o", "tab:blue"),
        ("CN", "Crank-Nicolson (CN)", "s", "tab:orange"),
    ]

    plot_group(
        implicit_methods,
        "Convergência Temporal (Norma $H^1$) - Métodos Implícitos (man_sol3)",
        "convergencia_implicitos.png",
        show_order_ref=True,
    )

