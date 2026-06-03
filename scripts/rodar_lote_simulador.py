"""Roda o simulador VRA headless (sem pygame) sobre KMLs, nos metodos HDL e IDW.

Espelha o setup de src/main.py (terreno/declive do Sitio Palmar, trajetoria
boustrofedon, dose_fn por metodo) e o laco de pintura de src/visualization.py
(report.update no centro do swath), SEM importar pygame e SEM alterar o
simulador. Reusa apenas funcoes de src/.

Dois modos:
  - Individual (--kml): roda o(s) metodo(s) e imprime a tabela por zona
    (render_console). Usado no GATE de validacao (reproduzir o Sitio Palmar).
  - Lote (--dir): roda HDL e IDW em cada KML da pasta e grava um CSV com as
    metricas por mapa x metodo x zona (resultados_lote.csv), consumido pelo
    condensar_resultados.py.

Especificacao: _python/Voronoi/spec_voronoi.txt (Programa 2).

Uso:
    # gate: reproduzir o Sitio Palmar original
    python scripts/rodar_lote_simulador.py --kml "data/Sitio Palmar.kml" --methods idw
    # lote sobre o banco Voronoi
    python scripts/rodar_lote_simulador.py --dir data/voronoi_palmar
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Console Windows (cp1252) nao imprime os caracteres de tabela do Rich.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.coverage_report import CoverageReport
from src.kml_parser import KmlData, parse_kml
from src.terrain import GaussianBump, default_params
from src.tractor_sim import boustrophedon, should_use_headland
from src.vra_engine import (
    IdwParams,
    centroids_from_zones,
    dose_at,
    dose_at_idw_pure,
    point_in_polygon,
)


class SimConfig:
    """Parametros fisicos da simulacao (defaults = Sitio Palmar / main.py)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.width_m = args.width_m
        self.decline_x = args.decline_x
        self.decline_y = args.decline_y
        self.bump_h = args.bump_h
        self.speed_kmh = args.tractor_speed_kmh
        self.gnss_noise_m = args.gnss_noise_m
        self.paint_offset_back_m = args.paint_offset_back_m
        self.strip_overlap = args.strip_overlap
        self.idw_power = args.idw_power
        self.idw_radius_m = args.idw_radius_m
        self.headland_mode = args.headland
        self.seed = args.seed


def simulate(kml: KmlData, method: str, cfg: SimConfig) -> CoverageReport:
    """Roda uma simulacao headless e devolve o CoverageReport finalizado.

    Espelha src/main.py:281-463 (setup) e src/visualization.py:1179-1191
    (laco de pintura), sem pygame.
    """
    bbox = kml.bbox()

    # Terreno (main.py:284-300): declive global + bossa central; declive NAO
    # vem do KML, os mesmos valores valem para todos os mapas.
    terrain = default_params(bbox)
    terrain.a = cfg.decline_x
    terrain.b = cfg.decline_y
    terrain.v_nom = cfg.speed_kmh / 3.6
    terrain.v_min = (cfg.speed_kmh * 0.3) / 3.6
    terrain.v_max = (cfg.speed_kmh * 1.5) / 3.6
    terrain.alpha = 13.3
    if cfg.bump_h:
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        sigma = 0.20 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        terrain.bumps = [GaussianBump(h=cfg.bump_h, x0=cx, y0=cy, sigma=sigma)]
    else:
        terrain.bumps = []

    field_coords = kml.field_polygon.coords_xy if kml.field_polygon else None
    exclusion_polys = [z.coords_xy for z in kml.zones if z.rate == 0]
    exclusion_circs = [(c.x, c.y, c.radius_m) for c in kml.circles if c.rate == 0]
    headland = (
        should_use_headland(field_coords)
        if cfg.headland_mode == "auto"
        else cfg.headland_mode == "on"
    )

    samples = boustrophedon(
        bbox, terrain,
        width_m=cfg.width_m,
        gnss_noise_m=cfg.gnss_noise_m,
        paint_offset_back_m=cfg.paint_offset_back_m,
        field_polygon=field_coords,
        exclusion_polygons=exclusion_polys,
        exclusion_circles=exclusion_circs,
        headland=headland,
        strip_overlap=cfg.strip_overlap,
    )

    # Area demarcada (clip): talhao se houver Field; senao uniao das inclusoes.
    clip_polys = (
        [kml.field_polygon.coords_xy]
        if kml.field_polygon
        else [z.coords_xy for z in kml.zones if z.rate > 0]
    )

    def _inside_clip(x: float, y: float) -> bool:
        return any(point_in_polygon(x, y, p) for p in clip_polys)

    if method == "idw":
        idw_samples = centroids_from_zones(kml) + list(kml.samples)
        bbox_diag = math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
        idw_params = IdwParams(power=cfg.idw_power, radius_m=max(cfg.idw_radius_m, bbox_diag * 2.0))

        def dose_fn(x: float, y: float) -> float:
            return dose_at_idw_pure(x, y, idw_samples, idw_params) if _inside_clip(x, y) else 0.0
    else:
        def dose_fn(x: float, y: float) -> float:
            return dose_at(x, y, kml) if _inside_clip(x, y) else 0.0

    report = CoverageReport(
        kml, width_m=cfg.width_m, bbox=bbox,
        is_zones_mode=(method == "zones"), seed=cfg.seed,
    )

    # Laco de pintura (visualization.py:1179-1191): para cada amostra com
    # spreading, update no CENTRO do swath (deslocado paint_offset_back_m atras).
    for s in samples:
        if not s.spreading or s.v is None:
            continue
        if s.heading is not None:
            hx, hy = s.heading
            norm = math.hypot(hx, hy) or 1.0
            cx = s.x - (hx / norm) * cfg.paint_offset_back_m
            cy = s.y - (hy / norm) * cfg.paint_offset_back_m
        else:
            cx, cy = s.x, s.y
        report.update(cx, cy, s.t, s.v, dose_fn=dose_fn)

    report.apply_virtual_correction(dose_fn)
    report.precompute_zone_stats()
    return report


def _map_id(name: str) -> str:
    """Extrai o numero do mapa do nome do arquivo (Sitio_Palmar_007.kml -> 007)."""
    stem = Path(name).stem
    return stem.rsplit("_", 1)[-1] if "_" in stem else stem


def run_batch(kmls: list[Path], methods: list[str], cfg: SimConfig, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arquivo", "mapa", "n_zonas", "metodo", "zona", "alvo_kg_ha", "area_ha",
        "erro_pct", "within_5pct", "mape_pct", "cobertura_pct", "mass_off_zone_kg",
        # Totais de dose por celula (iguais em todas as linhas do mapa x metodo):
        "no_alvo_pct", "prej_medio_pct", "prej_max_pct",
        # Versao com sinal: media (modulo ja acima) e extremos a mais / a menos.
        "dose_max_over_pct", "dose_max_under_pct",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for path in kmls:
            kml = parse_kml(path)
            k = len([z for z in kml.zones if z.rate > 0])
            for method in methods:
                rep = simulate(kml, method, cfg)
                off = rep.mass_off_zone_kg
                ds = rep.dose_error_map_stats() or {}
                no_alvo = ds.get("no_alvo_pct", 0.0)
                prej_medio = ds.get("prej_medio_off_pct", 0.0)
                prej_max = ds.get("prej_max_pct", 0.0)
                over = ds.get("dose_max_over_pct", 0.0)
                under = ds.get("dose_max_under_pct", 0.0)
                for r in rep.rows():
                    w.writerow({
                        "arquivo": path.name, "mapa": _map_id(path.name), "n_zonas": k,
                        "metodo": method, "zona": r["zona"], "alvo_kg_ha": r["alvo_kg_ha"],
                        "area_ha": round(r["area_ha"], 4), "erro_pct": round(r["erro_pct"], 4),
                        "within_5pct": round(r["within_5pct"], 4), "mape_pct": round(r["mape_pct"], 4),
                        "cobertura_pct": round(r["cobertura_pct"], 4),
                        "mass_off_zone_kg": round(off, 4),
                        "no_alvo_pct": round(no_alvo, 4),
                        "prej_medio_pct": round(prej_medio, 4),
                        "prej_max_pct": round(prej_max, 4),
                        "dose_max_over_pct": round(over, 4),
                        "dose_max_under_pct": round(under, 4),
                    })
            print(f"  {path.name} (K={k}): {', '.join(methods)} ok")
    print(f"OK: {out_csv}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", type=Path, help="pasta com KMLs (modo lote)")
    src.add_argument("--kml", type=Path, help="um KML (modo individual / gate)")
    ap.add_argument("--methods", default="zones,idw", help="metodos: zones,idw")
    ap.add_argument("--out-csv", type=Path,
                    default=Path("docs/simulator-reports/voronoi/resultados_lote.csv"))
    # Parametros fisicos (defaults = Sitio Palmar)
    ap.add_argument("--width-m", type=float, default=20.0)
    ap.add_argument("--decline-x", type=float, default=0.04)
    ap.add_argument("--decline-y", type=float, default=0.0)
    ap.add_argument("--bump-h", type=float, default=2.0)
    ap.add_argument("--tractor-speed-kmh", type=float, default=6.0)
    ap.add_argument("--gnss-noise-m", type=float, default=0.0)
    ap.add_argument("--paint-offset-back-m", type=float, default=1.0)
    ap.add_argument("--strip-overlap", type=float, default=0.0)
    ap.add_argument("--idw-power", type=float, default=2.0)
    ap.add_argument("--idw-radius-m", type=float, default=100.0)
    ap.add_argument("--headland", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = SimConfig(args)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if args.kml is not None:
        kml = parse_kml(args.kml)
        for method in methods:
            rep = simulate(kml, method, cfg)
            print(f"\n=== {args.kml.name} | metodo={method} ===")
            print(rep.render_console())
            ds = rep.dose_error_map_stats()
            if ds is not None:
                print(
                    f"  [dose por m2] dose certa (+-5%): {ds['no_alvo_pct']:.1f}%\n"
                    f"    |modulo|  medio na area errada: {ds['prej_medio_off_pct']:.1f}%  | maximo: {ds['prej_max_pct']:.1f}%\n"
                    f"    com sinal  medio na area errada: {ds['dose_media_signed_pct']:+.1f}%  | "
                    f"pior a mais: {ds['dose_max_over_pct']:+.1f}%  | pior a menos: {ds['dose_max_under_pct']:+.1f}%"
                )
        return 0

    kmls = sorted(args.dir.glob("*.kml"))
    if not kmls:
        raise SystemExit(f"nenhum KML em {args.dir}")
    print(f"Lote: {len(kmls)} KMLs x {len(methods)} metodos.")
    run_batch(kmls, methods, cfg, args.out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
