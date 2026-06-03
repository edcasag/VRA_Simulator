"""Condensa os resultados do lote (HDL x IDW) numa tabela para a dissertacao.

Le o resultados_lote.csv (saida de rodar_lote_simulador.py) e agrega as
metricas sobre os mapas: media +/- desvio-padrao. Produz:
  (a) tela-resumo no terminal (Rich) — serve de figura;
  (b) tabela CSV (Excel pt-BR, separador ; e decimal ,);
  (c) tabela LaTeX (\\input na dissertacao, rotulo tab:voronoi-idw).

Por mapa, agrega-se: Delta-massa maximo por zona (|erro|), % dentro de +-5%
(ponderado por area), MAPE (ponderado por area) e massa fora de zona. Depois
calcula-se media +/- desvio sobre os mapas, geral e com quebra por numero de
zonas (K). O HDL sai ~0/100/0 (segue o plano por construcao); o residuo fisico
(GPS, escoamento, atraso de taxa) e ressalva do texto, nao destas metricas.

Especificacao: _python/Voronoi/spec_voronoi.txt (Programa 3).

Uso:
    python scripts/condensar_resultados.py
    python scripts/condensar_resultados.py --in-csv docs/simulator-reports/voronoi/resultados_lote.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from rich.console import Console
from rich.table import Table

# Rotulos das metricas (ordem fixa nas tabelas). Totais de dose por celula:
# quanto da area recebe a dose certa, e na area errada qual o prejuizo
# (medio e maximo). Vem ja totalizados por mapa (CoverageReport.
# dose_error_map_stats), repetidos em cada linha de zona do CSV.
METRICS = [
    ("no_alvo", "Área no alvo ±5% (%)"),
    ("prej_medio", "Prejuízo médio fora do alvo (%)"),
    ("prej_max", "Prejuízo máximo (%)"),
    ("off_zone", "Massa fora de zona (kg)"),
]


def per_map_metrics(rows: list[dict]) -> dict[str, float]:
    """Metricas de UM mapa x metodo. Os tres totais de dose por celula ja vem
    totalizados sobre o mapa inteiro (juntando as celulas de todas as zonas em
    dose_error_map_stats), repetidos em cada linha de zona; basta ler a 1a."""
    r0 = rows[0]  # valores de mapa sao constantes nas linhas de zona
    return {
        "no_alvo": float(r0["no_alvo_pct"]),
        "prej_medio": float(r0["prej_medio_pct"]),
        "prej_max": float(r0["prej_max_pct"]),
        "off_zone": float(r0["mass_off_zone_kg"]),
    }


def aggregate(maps: list[dict]) -> dict[str, tuple[float, float]]:
    """media +/- desvio (amostral) de cada metrica sobre os mapas."""
    out: dict[str, tuple[float, float]] = {}
    for key, _label in METRICS:
        vals = [m[key] for m in maps]
        mean = st.mean(vals) if vals else 0.0
        std = st.stdev(vals) if len(vals) > 1 else 0.0
        out[key] = (mean, std)
    return out


def load(in_csv: Path) -> dict[tuple[str, str], dict[str, float]]:
    """{(arquivo, metodo): metricas_do_mapa}, alem de guardar K por arquivo."""
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    k_by_file: dict[str, int] = {}
    for r in csv.DictReader(in_csv.open(encoding="utf-8")):
        by_key[(r["arquivo"], r["metodo"])].append(r)
        k_by_file[r["arquivo"]] = int(r["n_zonas"])
    per_map: dict[tuple[str, str], dict[str, float]] = {}
    for key, rows in by_key.items():
        m = per_map_metrics(rows)
        m["_k"] = k_by_file[key[0]]
        per_map[key] = m
    return per_map


def _br(v: float, dec: int = 1) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


def _cell(stat: tuple[float, float], dec: int = 1) -> str:
    mean, std = stat
    return f"{_br(mean, dec)} ± {_br(std, dec)}"


# --------------------------------------------------------------------------
# Saidas
# --------------------------------------------------------------------------

def render_console(agg: dict[str, dict[str, tuple[float, float]]],
                   by_n: dict[int, dict[str, tuple[float, float]]], n_maps: int) -> None:
    console = Console()
    t = Table(title=f"HDL × IDW sobre {n_maps} mapas Voronoi (média ± desvio)", title_style="bold")
    t.add_column("Métrica")
    t.add_column("HDL", justify="right")
    t.add_column("IDW", justify="right")
    for key, label in METRICS:
        t.add_row(label, _cell(agg["zones"][key]), _cell(agg["idw"][key]))
    console.print(t)

    tn = Table(title="IDW por número de zonas (K)", title_style="bold")
    tn.add_column("K", justify="right")
    for _key, label in METRICS:
        tn.add_column(label, justify="right")
    for k in sorted(by_n):
        tn.add_row(str(k), *(_cell(by_n[k][key]) for key, _ in METRICS))
    console.print(tn)
    console.print("[dim]HDL: 100% da área no alvo, prejuízo 0 (segue o plano por "
                  "construção). Resíduo físico (GPS, escoamento, atraso de taxa) "
                  "é tratado no texto.[/dim]")


def write_csv(path: Path, agg: dict[str, dict[str, tuple[float, float]]],
              by_n: dict[int, dict[str, tuple[float, float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Métrica", "HDL", "IDW"])
        for key, label in METRICS:
            w.writerow([label, _cell(agg["zones"][key]), _cell(agg["idw"][key])])
        w.writerow([])
        w.writerow(["IDW por número de zonas (K)"])
        w.writerow(["K", *[label for _, label in METRICS]])
        for k in sorted(by_n):
            w.writerow([k, *[_cell(by_n[k][key]) for key, _ in METRICS]])


def write_tex(path: Path, agg: dict[str, dict[str, tuple[float, float]]],
              by_n: dict[int, dict[str, tuple[float, float]]], n_maps: int,
              break_by_n: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Gerado por scripts/condensar_resultados.py",
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{Aplicação das doses por HDL e por IDW clássico sobre {n_maps} mapas de "
        "aplicação sintéticos gerados a partir do contorno do Sítio Palmar "
        "($K=4$ a $8$ zonas). Para cada mapa, totaliza-se por célula de 1~m$^2$: a fração da "
        "área dentro de $\\pm 5\\%$ da dose-alvo, e, nas células fora, o prejuízo médio e o "
        "máximo ($|Y-X|/X$). Valores em média $\\pm$ desvio-padrão sobre os mapas. O HDL segue "
        "o plano por construção; o resíduo físico (GPS, escoamento, atraso na mudança de taxa) "
        "é discutido no texto.}",
        "\\label{tab:voronoi-idw}",
        "\\begin{tabular}{lrr}",
        "\\hline",
        "Métrica & HDL & IDW \\\\",
        "\\hline",
    ]
    for key, label in METRICS:
        lab = label.replace("Δ", "$\\Delta$").replace("%", "\\%").replace("±", "$\\pm$")
        lines.append(f"{lab} & {_tex_cell(agg['zones'][key])} & {_tex_cell(agg['idw'][key])} \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

    if break_by_n:
        lines += [
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{Aplicação das doses por IDW clássico em função do número de zonas "
            "($K$), sobre os mesmos mapas sintéticos. Média $\\pm$ desvio-padrão; 10 mapas "
            "por $K$.}",
            "\\label{tab:voronoi-idw-porK}",
            "\\begin{tabular}{l" + "r" * len(METRICS) + "}",
            "\\hline",
            "$K$ & " + " & ".join(
                lbl.replace("Δ", "$\\Delta$").replace("%", "\\%").replace("±", "$\\pm$")
                for _, lbl in METRICS
            ) + " \\\\",
            "\\hline",
        ]
        for k in sorted(by_n):
            lines.append(f"{k} & " + " & ".join(_tex_cell(by_n[k][key]) for key, _ in METRICS) + " \\\\")
        lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _tex_cell(stat: tuple[float, float]) -> str:
    mean, std = stat
    return f"{_br(mean)} $\\pm$ {_br(std)}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    base = Path("docs/simulator-reports/voronoi")
    ap.add_argument("--in-csv", type=Path, default=base / "resultados_lote.csv")
    ap.add_argument("--out-csv", type=Path, default=base / "tabela_voronoi.csv")
    ap.add_argument("--out-tex", type=Path, default=base / "tabela_voronoi.tex")
    ap.add_argument("--break-by-n", action="store_true", default=True)
    ap.add_argument("--no-break-by-n", dest="break_by_n", action="store_false")
    args = ap.parse_args()

    per_map = load(args.in_csv)
    files = sorted({k[0] for k in per_map})
    n_maps = len(files)

    agg: dict[str, dict[str, tuple[float, float]]] = {}
    by_n: dict[int, dict[str, tuple[float, float]]] = {}
    for method in ("zones", "idw"):
        agg[method] = aggregate([per_map[(f, method)] for f in files])
    for k in sorted({per_map[(f, "idw")]["_k"] for f in files}):
        maps_k = [per_map[(f, "idw")] for f in files if per_map[(f, "idw")]["_k"] == k]
        by_n[int(k)] = aggregate(maps_k)

    render_console(agg, by_n, n_maps)
    write_csv(args.out_csv, agg, by_n)
    write_tex(args.out_tex, agg, by_n, n_maps, args.break_by_n)
    print(f"\nCSV : {args.out_csv}\nTeX : {args.out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
