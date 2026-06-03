"""Testes do gerador de mapas sinteticos por Voronoi (scripts/voronoi_generator.py).

Gera um banco pequeno num diretorio temporario e confere os criterios de
aceitacao e a compatibilidade com o parser do simulador (Componente 1 do
plano / spec_voronoi.txt).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.voronoi_generator import (
    DEFAULT_DOSES,
    build_colormap,
    color_for_dose,
    generate,
)
from src.kml_parser import parse_kml, polygon_area_m2
from src.vra_engine import centroids_from_zones, dose_at, point_in_polygon, polygon_centroid

DATA_DIR = Path(__file__).parent.parent / "data"
SRC_KML = DATA_DIR / "Sitio Palmar.kml"
PALETTE = {75.0, 80.0, 100.0, 120.0}


def _args(out_dir: Path, n_maps: int = 10) -> argparse.Namespace:
    return argparse.Namespace(
        kml=str(SRC_KML), out_dir=str(out_dir), n_maps=n_maps, n_min=4, n_max=8,
        doses="75,80,100,120", min_distinct_doses=3,
        area_frac_min_coef=0.40, area_frac_max_coef=2.20,
        min_seed_dist_coef=0.42, border_margin_coef=0.10, min_compactness=0.15,
        excl_poly_area_ha=0.12, excl_circle_radii="5,6,7,8", seed=7, max_attempts=400,
    )


@pytest.fixture(scope="module")
def banco(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    out = tmp_path_factory.mktemp("voronoi")
    generate(_args(out, n_maps=10))
    return sorted(out.glob("Sitio_Palmar_sintetico_*.kml"))


def test_gera_quantidade_pedida(banco: list[Path]) -> None:
    assert len(banco) == 10


def test_distribuicao_por_n(banco: list[Path]) -> None:
    # 10 mapas, K=4..8 (5 valores) -> 2 por K.
    counts: dict[int, int] = {}
    for p in banco:
        k = len([z for z in parse_kml(p).zones if z.rate > 0])
        counts[k] = counts.get(k, 0) + 1
    assert counts == {4: 2, 5: 2, 6: 2, 7: 2, 8: 2}


def test_cobertura_aprox_100(banco: list[Path]) -> None:
    for p in banco:
        kml = parse_kml(p)
        field_area = kml.field_polygon.area_m2
        inc_area = sum(z.area_m2 for z in kml.zones if z.rate > 0)
        assert 0.99 <= inc_area / field_area <= 1.01, p.name


def test_duas_exclusoes_por_mapa(banco: list[Path]) -> None:
    for p in banco:
        kml = parse_kml(p)
        excl_poly = [z for z in kml.zones if z.rate == 0]
        assert len(excl_poly) == 1, f"{p.name}: exclusao-poligono"
        assert len(kml.circles) == 1, f"{p.name}: exclusao-circulo"
        assert kml.circles[0].rate == 0


def test_doses_na_paleta_e_distintas(banco: list[Path]) -> None:
    for p in banco:
        inc = [z for z in parse_kml(p).zones if z.rate > 0]
        doses = {z.rate for z in inc}
        assert doses <= PALETTE, f"{p.name}: dose fora da paleta"
        assert len(doses) >= min(3, len(inc)), f"{p.name}: poucas doses distintas"
        # extremos da paleta presentes (garante range de cor [75,120])
        assert 75.0 in doses and 120.0 in doses, f"{p.name}: faltou extremo da paleta"


def test_marcas_internas_nao_viram_amostra_idw(banco: list[Path]) -> None:
    for p in banco:
        kml = parse_kml(p)
        assert len(kml.samples) == 0, f"{p.name}: marca virou amostra IDW"
        k = len([z for z in kml.zones if z.rate > 0])
        assert len(centroids_from_zones(kml)) == k


def test_hdl_devolve_dose_da_zona_e_zero_nas_exclusoes(banco: list[Path]) -> None:
    for p in banco:
        kml = parse_kml(p)
        for z in (zz for zz in kml.zones if zz.rate > 0):
            cx, cy = polygon_centroid(z.coords_xy)
            if not point_in_polygon(cx, cy, z.coords_xy):
                continue  # centroide fora de celula concava: coberto por outro teste
            d = dose_at(cx, cy, kml)
            assert d in (z.rate, 0.0), f"{p.name}: HDL inesperado em {z.label}"
        c = kml.circles[0]
        assert dose_at(c.x, c.y, kml) == 0.0, f"{p.name}: circulo nao zerou"


def test_cor_por_dose_igual_ao_simulador(banco: list[Path]) -> None:
    # A cor do gerador (paleta fixa) deve bater com a do simulador para cada KML
    # (cujas doses cobrem [75,120], pois os extremos sao garantidos).
    from src.visualization import colormap_from_kml

    gstops = build_colormap(DEFAULT_DOSES)
    for p in banco:
        sim = colormap_from_kml(parse_kml(p))
        for d in (75.0, 80.0, 100.0, 120.0):
            assert color_for_dose(d, gstops) == sim.color_for_dose(d), f"{p.name}: cor {d}"


def test_summary_csv_existe(banco: list[Path]) -> None:
    assert (banco[0].parent / "summary.csv").exists()
