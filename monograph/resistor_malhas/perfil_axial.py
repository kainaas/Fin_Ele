"""
Perfil axial da temperatura a partir dos .pvd de resistor_relatorio.py.

Amostra u ao longo do eixo do fio, gamma(s) = A (cos W s, s, sin W s), e de uma
linha na superfície deslocada 0,45 mm do eixo na direção da normal principal
N = (-cos W s, 0, -sin W s). Coordenada de arco l = (s - t0) A sqrt(W^2 + 1) [m].

Pontos: 101 uniformes no fio inteiro + 41 uniformes nos primeiros 2 cm a partir
da ponta inicial (s = t0). Pontos fora da malha saem como nan.

Uso:
    python perfil_axial.py                       # casos e instantes padrão
    python perfil_axial.py --casos M2_neumann --tempos 1 2 20

Saída: resultados/axial/<caso>_{fio,ponta}_{eixo,sup}.csv
       colunas l_m, t=<t1>, t=<t2>, ...

Modo pontas (--modo pontas): só a linha central, nas DUAS pontas, nos primeiros
--comp-ponta metros a partir de cada extremidade (l = distância à ponta), e o
fio inteiro com --n-fio pontos nos instantes --tempos-fio:
       resultados/axial/<caso>_ponta_ini_eixo.csv, <caso>_ponta_fim_eixo.csv,
       <caso>_fio<n>_eixo.csv
    python perfil_axial.py --modo pontas --casos F2_dirichlet F2_neumann
"""

import argparse
import json
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

A, W = 0.01, 10.0
DESLOC = 0.45e-3          # deslocamento da linha de superfície [m]
DS_DL = 1.0 / (A * math.sqrt(W**2 + 1.0))   # ds/dl

CASOS = {   # caso -> malha
    "M1_dirichlet_pvd": "helix_M1",
    "M1_neumann_pvd": "helix_M1",
    "M2_dirichlet": "helix_M2",
    "M2_neumann": "helix_M2",
    "M2_isolada_pvd": "helix_M2",
    "M2_isolada_p003": "helix_M2",
}


def malha_do_caso(caso):
    """Malha do caso: tabela acima ou prefixo do nome (M1_x -> helix_M1)."""
    return CASOS.get(caso, "helix_" + caso.split("_")[0])


def pontos(s, desloc=0.0):
    c = A * np.stack([np.cos(W * s), s, np.sin(W * s)], axis=1)
    N = np.stack([-np.cos(W * s), np.zeros_like(s), -np.sin(W * s)], axis=1)
    return c + desloc * N


def ler_pvd(pvd):
    """Lista (t, caminho do .vtu) do .pvd."""
    raiz = ET.parse(pvd).getroot()
    return [(float(d.get("timestep")), pvd.parent / d.get("file"))
            for d in raiz.iter("DataSet")]


def sonda(vtu, xyz, campo="Temperature"):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(str(vtu))
    r.Update()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(xyz), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(vp)
    p = vtk.vtkProbeFilter()
    p.SetInputData(pd)
    p.SetSourceData(r.GetOutput())
    p.Update()
    out = p.GetOutput()
    u = vtk_to_numpy(out.GetPointData().GetArray(campo)).astype(float)
    ok = vtk_to_numpy(out.GetPointData().GetArray(p.GetValidPointMaskArrayName())).astype(bool)
    u[~ok] = np.nan
    return u


def grava(arq, l, colunas, tempos):
    cab = "l_m," + ",".join(f"t={t:g}" for t in tempos)
    np.savetxt(arq, np.column_stack([l] + colunas), delimiter=",", header=cab,
               comments="", fmt="%.6g")
    print(arq)


def campos(series, tempos, caso):
    out = []
    for t in tempos:
        tt, vtu = min(series, key=lambda x: abs(x[0] - t))
        if abs(tt - t) > 1e-6:
            raise SystemExit(f"{caso}: sem campo em t = {t} (mais próximo {tt})")
        out.append(vtu)
    return out


def main_pontas(a):
    res = pathlib.Path(a.resultados)
    dest = res / "axial"
    dest.mkdir(parents=True, exist_ok=True)
    for caso in a.casos:
        js = json.loads((pathlib.Path(a.meshes) / f"{malha_do_caso(caso)}.json").read_text())
        t0, t1, L = js["t0"], js["t1"], js["comprimento_m"]
        series = ler_pvd(res / f"{caso}.pvd")
        dl = np.linspace(0.0, min(a.comp_ponta, L), a.n_ponta)
        for nome, s in (("ponta_ini", t0 + dl * DS_DL), ("ponta_fim", t1 - dl * DS_DL)):
            xyz = pontos(s)
            grava(dest / f"{caso}_{nome}_eixo.csv", dl,
                  [sonda(v, xyz) for v in campos(series, a.tempos, caso)], a.tempos)
        s = np.linspace(t0, t1, a.n_fio)
        xyz = pontos(s)
        grava(dest / f"{caso}_fio{a.n_fio}_eixo.csv", (s - t0) / DS_DL,
              [sonda(v, xyz) for v in campos(series, a.tempos_fio, caso)], a.tempos_fio)


def main(a):
    if a.modo == "pontas":
        return main_pontas(a)
    res = pathlib.Path(a.resultados)
    dest = res / "axial"
    dest.mkdir(parents=True, exist_ok=True)
    for caso in a.casos:
        js = json.loads((pathlib.Path(a.meshes) / f"{malha_do_caso(caso)}.json").read_text())
        t0, t1, L = js["t0"], js["t1"], js["comprimento_m"]
        series = ler_pvd(res / f"{caso}.pvd")
        grades = {
            "fio": np.linspace(t0, t1, 101),
            "ponta": t0 + np.linspace(0.0, min(0.02, L), 41) * DS_DL,
        }
        for nome, s in grades.items():
            l = (s - t0) / DS_DL
            for linha, d in (("eixo", 0.0), ("sup", DESLOC)):
                xyz = pontos(s, d)
                cols = [l]
                for t in a.tempos:
                    tt, vtu = min(series, key=lambda x: abs(x[0] - t))
                    if abs(tt - t) > 1e-6:
                        raise SystemExit(f"{caso}: sem campo em t = {t} (mais próximo {tt})")
                    cols.append(sonda(vtu, xyz))
                arq = dest / f"{caso}_{nome}_{linha}.csv"
                cab = "l_m," + ",".join(f"t={t:g}" for t in a.tempos)
                np.savetxt(arq, np.column_stack(cols), delimiter=",", header=cab,
                           comments="", fmt="%.6g")
                print(arq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--casos", nargs="*", default=list(CASOS),
                    help="nomes dos .pvd em resultados/ (malha pelo prefixo, ex. F2_neumann)")
    ap.add_argument("--modo", choices=("padrao", "pontas"), default="padrao")
    ap.add_argument("--comp-ponta", type=float, default=0.04, help="modo pontas: comprimento [m]")
    ap.add_argument("--n-ponta", type=int, default=81, help="modo pontas: pontos por ponta")
    ap.add_argument("--n-fio", type=int, default=2001, help="modo pontas: pontos no fio inteiro")
    ap.add_argument("--tempos-fio", type=float, nargs="*", default=[2, 20])
    ap.add_argument("--tempos", type=float, nargs="*", default=[1, 2, 3, 5, 10, 20])
    ap.add_argument("--resultados", default="resultados")
    ap.add_argument("--meshes", default="meshes")
    main(ap.parse_args())
