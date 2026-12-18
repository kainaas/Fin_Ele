"""
Perfil radial a partir do .pvd (mesmos pontos de resistor_relatorio.perfil_radial).

Para malhas grandes (F3) em que Function.at no Firedrake estoura a memória:
lê o campo salvo e sonda com vtkProbeFilter ao longo de um diâmetro da seção em
s = (t0+t1)/2, na direção da normal principal, com 41 pontos em +-0,98 R.

Uso:
    python perfil_radial_vtk.py F3_dirichlet F3_neumann --tempos 1 2 20
Saída: resultados/<caso>_perfil_t=<t>.csv  (rho_m,u), como resistor_relatorio.py
"""

import argparse
import json
import math
import pathlib

import numpy as np

from perfil_axial import A, W, campos, ler_pvd, malha_do_caso, sonda

R_TUBE = 0.0005


def main(a):
    res = pathlib.Path(a.resultados)
    for caso in a.casos:
        js = json.loads((pathlib.Path(a.meshes) / f"{malha_do_caso(caso)}.json").read_text())
        s = 0.5 * (js["t0"] + js["t1"])
        c = A * np.array([math.cos(W * s), s, math.sin(W * s)])
        N = np.array([-math.cos(W * s), 0.0, -math.sin(W * s)])
        rho = np.linspace(-0.98 * R_TUBE, 0.98 * R_TUBE, a.n_pts)
        xyz = c + rho[:, None] * N
        series = ler_pvd(res / f"{caso}.pvd")
        for t, vtu in zip(a.tempos, campos(series, a.tempos, caso)):
            u = sonda(vtu, xyz)
            arq = res / f"{caso}_perfil_t={t:g}.csv"
            with open(arq, "w") as fh:
                fh.write("rho_m,u\n")
                for r, val in zip(rho, u):
                    fh.write(f"{r:.6e},{'nan' if np.isnan(val) else f'{val:.6f}'}\n")
            print(arq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("casos", nargs="+")
    ap.add_argument("--tempos", type=float, nargs="*", default=[1, 2, 20])
    ap.add_argument("--n-pts", type=int, default=41)
    ap.add_argument("--resultados", default="resultados")
    ap.add_argument("--meshes", default="meshes")
    main(ap.parse_args())
