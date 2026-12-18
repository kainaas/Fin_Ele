"""Figuras e tabela do resistor (seção de resultados) a partir de ../dados/.

Uso:  python scripts/fig_malhas.py      (a partir de monograph/doc/report)
Gera figuras/fig_umean.pdf, fig_ponta.pdf, fig_ponta_dif.pdf, fig_radial.pdf
e imprime os números da tabela de comparação entre malhas.
Série curta (s em [-1, 1], L = 0,201 m, U = 12,7 V, mesma densidade de potência
do pôster): S1 (h = 0,4 mm), S2 (0,25 mm), M2c (0,125 mm), S4 (0,08 mm).
M1 (pôster, L = 2,01 m, h = 0,4 mm) entra como referência no painel (b).
"""
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = pathlib.Path(__file__).resolve().parent.parent
D, FIG = BASE / "dados", BASE / "figuras"
FIG.mkdir(exist_ok=True)

MALHAS = ["S1", "S2", "M2c", "S4"]
COR = {"S1": "#257de0", "S2": "#f47230", "M2c": "#00b894", "S4": "#f2a600"}   # slots 1-4
H = {"S1": "0,40", "S2": "0,25", "M2c": "0,125", "S4": "0,08", "M1": "0,40", "F2": "0,25"}
NOME = {"S1": "S1", "S2": "S2", "M2c": "S3", "S4": "S4"}   # M2c = malha curta M2, chamada S3 no texto
TXT, GRID = "#333333", "#dddddd"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": TXT,
    "xtick.color": TXT, "ytick.color": TXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight",
    "axes.formatter.use_locale": False,
})

# solução radial exata no patamar (fio infinito, Robin na lateral)
k, r, hc, uinf = 12.0, 5e-4, 15000.0, 20.0
q3 = 127.0**2 / (1.08e-6 * (20 * 0.01 * np.sqrt(101))**2)
u_sup = uinf + q3 * r / (2 * hc)
u_rad = lambda rho: u_sup + q3 / (4 * k) * (r**2 - rho**2)
u_media = u_sup + q3 * r**2 / (8 * k)


def ler(nome):
    a = np.genfromtxt(D / nome, delimiter=",", names=True)
    return a


def rotulo(m):
    return f"{NOME[m]} ($h={H[m]}$ mm)"


def virg(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


# ------------------------------------------------------------ temperatura média
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
for m in MALHAS:
    for cen, ls in (("neumann", "-"), ("dirichlet", "--")):
        d = ler(f"{m}_{cen}_serie_0p2s.csv")
        ax[0].plot(d["time"], d["u_mean"], ls, color=COR[m],
                   lw=1.3, label=f"{NOME[m]}, {'N' if cen == 'neumann' else 'D'}")
ax[0].axhline(u_media, color="#777777", lw=1, ls=":")
ax[0].text(19.8, u_media + 1.2, f"média exata da seção ({virg(u_media, 1)} °C)",
           ha="right", fontsize=7.5, color=TXT)
ax[0].axvspan(0, 2, color="#999999", alpha=0.12, lw=0)
ax[0].text(1, 22, "água", ha="center", fontsize=7.5, color=TXT)
ax[0].text(11, 22, "ar", ha="center", fontsize=7.5, color=TXT)
ax[0].set(xlabel="$t$ [s]", ylabel=r"$\bar u(t)$ [°C]", xlim=(0, 20), ylim=(18, 98))
ax[0].legend(fontsize=6.5, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.93))
ax[0].set_title("(a) temperatura média no resistor", fontsize=9, loc="left")

hs = np.array([float(H[m].replace(",", ".")) for m in MALHAS])
for cen, mk, ls in (("neumann", "o", "-"), ("dirichlet", "s", "--")):
    pl = [ler(f"{m}_{cen}_serie_0p2s.csv") for m in MALHAS]
    pl = [d["u_mean"][np.argmin(abs(d["time"] - 2))] for d in pl]
    ax[1].plot(hs, pl, ls, marker=mk, ms=4, color="#555555",
               label="Neumann" if cen == "neumann" else "Dirichlet")
for m, hh in zip(MALHAS, hs):
    ax[1].plot(hh, ler(f"{m}_neumann_serie_0p2s.csv")["u_mean"][10], "o", ms=6, color=COR[m], zorder=3)
for m in ("M1", "F2"):     # hélice longa (2,01 m, 127 V), mesmo h
    ax[1].plot(float(H[m].replace(",", ".")), ler(f"{m}_neumann_serie_0p2s.csv")["u_mean"][10], "x",
               ms=7, color="#333333", zorder=4, label="hélice longa (Neumann)" if m == "M1" else None)
ax[1].axhline(u_media, color="#777777", lw=1, ls=":")
ax[1].set(xlabel="$h$ [mm]", ylabel=r"$\bar u(t=2\,\mathrm{s})$ [°C]", xlim=(0, 0.45), ylim=(84.5, 92))
ax[1].legend(fontsize=7, loc="lower left")
ax[1].set_title("(b) patamar contra $h$", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_umean.pdf"); plt.close(fig)

# ------------------------------------------------------------ zoom na ponta
fina = MALHAS[-1]
TEMPOS = ("t=2", "t=5", "t=20")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for a, tt in zip(ax, TEMPOS):
    for m in (MALHAS[0], MALHAS[-1]):          # malha mais grossa e mais fina
        for cen, ls in (("neumann", "-"), ("dirichlet", "--")):
            d = ler(f"{m}_{cen}_ponta_ini_eixo.csv")
            a.plot(d["l_m"] * 1e3, d[tt.replace("=", "")], ls, color=COR[m], lw=1.1,
                   label=f"{NOME[m]}, {'N' if cen == 'neumann' else 'D'}")
    a.set(xlabel="distância à ponta [mm]", xlim=(0, 10 if tt == "t=2" else 40))
    a.set_title(f"$t = {tt[2:]}$ s", fontsize=9, loc="left")
ax[0].set_ylabel("$u$ no eixo [°C]")
ax[0].set_ylim(15, 105)
ax[2].legend(fontsize=7, loc="lower right", ncol=1)
fig.tight_layout(); fig.savefig(FIG / "fig_ponta.pdf"); plt.close(fig)

# diferença Neumann - Dirichlet ao longo do eixo, malha mais fina
fig, ax = plt.subplots(figsize=(3.6, 2.7))
dn, dd = ler(f"{fina}_neumann_ponta_ini_eixo.csv"), ler(f"{fina}_dirichlet_ponta_ini_eixo.csv")
RAMP = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
for cor, tt in zip(RAMP, ("t1", "t2", "t3", "t5", "t10", "t20")):
    dif = np.where(dn[tt] - dd[tt] > 1e-2, dn[tt] - dd[tt], np.nan)
    ax.plot(dn["l_m"] * 1e3, dif, color=cor, label=f"$t={tt[1:]}$ s")
ax.set(xlabel="distância à ponta [mm]", ylabel=r"$u_N - u_D$ no eixo [°C]", xlim=(0, 40))
ax.set_yscale("log"); ax.set_ylim(1e-2, 40)
ax.legend(fontsize=7, loc="upper right")
ax.set_title(f"malha {NOME[fina]}", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_ponta_dif.pdf"); plt.close(fig)

# ------------------------------------------------------------ perfil radial
fig, ax = plt.subplots(figsize=(3.6, 2.7))
rho = np.linspace(-r, r, 200)
ax.plot(rho * 1e3, u_rad(rho), color="#555555", lw=1.2, ls=":", label="exata (fio infinito)")
for m in MALHAS:
    d = ler(f"{m}_neumann_perfil_radial_t2.csv")
    ok = np.isfinite(d["u"])
    ax.plot(d["rho_m"][ok] * 1e3, d["u"][ok], color=COR[m], label=rotulo(m))
ax.set(xlabel=r"$\varrho$ [mm]", ylabel="$u$ [°C]", xlim=(-0.5, 0.5))
ax.legend(fontsize=7, loc="lower center")
ax.set_title("seção em $s=0$, $t=2$ s (Neumann)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_radial.pdf"); plt.close(fig)

# ------------------------------------------------------------ tabela
print("malha & nós & tetra & elem/raio & erro vol & patamar & u_max & u(20) & tau & dif D-N(20)")
for m in MALHAS:
    js = json.load(open(D / f"helix_{m}.json"))
    n = ler(f"{m}_neumann_serie_0p2s.csv"); dch = ler(f"{m}_dirichlet_serie_0p2s.csv")
    i2 = np.argmin(abs(n["time"] - 2)); msk = n["time"] >= 3
    tau = -1 / np.polyfit(n["time"][msk], np.log(n["u_mean"][msk] - uinf), 1)[0]
    rad = ler(f"{m}_neumann_perfil_radial_t2.csv")
    rad = rad[np.isfinite(rad["u"])]
    print(m, js["n_nos"], js["n_tetraedros"], virg(js["elementos_no_raio_aprox"], 1),
          virg(100 * js["erro_rel_volume"], 2), virg(n["u_mean"][i2]), virg(n["u_max"][i2], 1),
          virg(n["u_mean"][-1]), virg(tau, 1), virg(n["u_mean"][-1] - dch["u_mean"][-1]),
          "radial max", virg(rad["u"].max(), 1), "sup", virg(rad["u"][0], 1))
