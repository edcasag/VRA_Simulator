"""Gera mapas de aplicacao sinteticos por tesselacao de Voronoi.

Recebe um KML real (contorno do talhao), sorteia N sementes no interior,
constroi as celulas de Voronoi, recorta cada uma pelo contorno e escreve um
KML no formato que o simulador entende (Tab. 4, artigo SBIAGRO): contorno como
campo-base + N poligonos de inclusao "Rotulo=Dose" + exclusoes.

Cada mapa segue a receita do Sitio Palmar:
- doses sorteadas da paleta real {75, 80, 100, 120} kg/ha;
- 1 zona de exclusao como poligono (taxa 0, tipo "Sede=0");
- 1 exclusao circular como ponto/marca com raio (tipo "0:5m").

Sem dependencias externas: Voronoi por intersecao de semiplanos (bissetores) e
recorte por Sutherland-Hodgman, ambos sobre a primitiva de recorte convexo.

Uso:
    python _python/scripts/voronoi_generator.py \\
        --kml "_python/data/Sitio Palmar.kml" \\
        --out "_python/data/voronoi_palmar_01.kml" \\
        --n-zones 6 --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kml_parser import parse_kml, polygon_area_m2, project
from src.vra_engine import point_in_polygon, polygon_centroid

EARTH_RADIUS_M = 6_371_000.0
DOSE_PALETTE = [75.0, 80.0, 100.0, 120.0]  # paleta real do Sitio Palmar

Pt = tuple[float, float]


# --------------------------------------------------------------------------
# Geometria: recorte convexo (Sutherland-Hodgman)
# --------------------------------------------------------------------------

def _cross(a: Pt, b: Pt, p: Pt) -> float:
    """Produto vetorial (b-a) x (p-a): >0 se p esta a esquerda de a->b."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _line_intersection(a: Pt, b: Pt, p: Pt, q: Pt) -> Pt:
    """Intersecao da reta (a,b) com o segmento (p,q)."""
    x1, y1 = a
    x2, y2 = b
    x3, y3 = p
    x4, y4 = q
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return q
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _clip_halfplane(poly: list[Pt], nx: float, ny: float, d: float) -> list[Pt]:
    """Mantem a parte do poligono onde nx*x + ny*y <= d (um semiplano)."""
    out: list[Pt] = []
    n = len(poly)
    for i in range(n):
        cur = poly[i]
        prv = poly[i - 1]
        cur_in = nx * cur[0] + ny * cur[1] <= d
        prv_in = nx * prv[0] + ny * prv[1] <= d
        if cur_in:
            if not prv_in:
                a = (prv[0], prv[1])
                # reta do semiplano: dois pontos sobre nx*x+ny*y=d
                lp, lq = _halfplane_line(nx, ny, d)
                out.append(_line_intersection(lp, lq, prv, cur))
            out.append(cur)
        elif prv_in:
            lp, lq = _halfplane_line(nx, ny, d)
            out.append(_line_intersection(lp, lq, prv, cur))
    return out


def _halfplane_line(nx: float, ny: float, d: float) -> tuple[Pt, Pt]:
    """Dois pontos distintos sobre a reta nx*x + ny*y = d."""
    if abs(ny) >= abs(nx):
        return ((0.0, d / ny), (1.0, (d - nx) / ny))
    return ((d / nx, 0.0), ((d - ny) / nx, 1.0))


def _clip_by_convex(subject: list[Pt], clip_ccw: list[Pt]) -> list[Pt]:
    """Recorta o poligono subject (pode ser concavo) pelo poligono convexo
    clip_ccw (orientado CCW, interior a esquerda de cada aresta)."""
    out = subject
    n = len(clip_ccw)
    for i in range(n):
        if not out:
            break
        a = clip_ccw[i]
        b = clip_ccw[(i + 1) % n]
        inp = out
        out = []
        for j in range(len(inp)):
            cur = inp[j]
            prv = inp[j - 1]
            cur_in = _cross(a, b, cur) >= 0
            prv_in = _cross(a, b, prv) >= 0
            if cur_in:
                if not prv_in:
                    out.append(_line_intersection(a, b, prv, cur))
                out.append(cur)
            elif prv_in:
                out.append(_line_intersection(a, b, prv, cur))
    return out


def voronoi_cell(i: int, seeds: list[Pt], bbox: list[Pt]) -> list[Pt]:
    """Celula de Voronoi da semente i: intersecao dos semiplanos 'mais perto
    de seed[i] que de seed[j]' com a caixa delimitadora."""
    cell = bbox
    six, siy = seeds[i]
    for j, (sjx, sjy) in enumerate(seeds):
        if j == i:
            continue
        # |p-si|^2 <= |p-sj|^2  <=>  2p.(sj-si) <= |sj|^2 - |si|^2
        nx = 2.0 * (sjx - six)
        ny = 2.0 * (sjy - siy)
        d = (sjx * sjx + sjy * sjy) - (six * six + siy * siy)
        cell = _clip_halfplane(cell, nx, ny, d)
        if not cell:
            break
    return cell


# --------------------------------------------------------------------------
# Amostragem de sementes
# --------------------------------------------------------------------------

def _inside_with_margin(p: Pt, field: list[Pt], margin: float) -> bool:
    """True se p e um disco de raio margin ao redor estao dentro do contorno."""
    if not point_in_polygon(p[0], p[1], field):
        return False
    for ang in range(0, 360, 45):
        a = math.radians(ang)
        qx = p[0] + margin * math.cos(a)
        qy = p[1] + margin * math.sin(a)
        if not point_in_polygon(qx, qy, field):
            return False
    return True


def sample_seeds(
    field: list[Pt], n: int, rng: random.Random,
    min_dist: float, margin: float, max_tries: int = 20000,
) -> list[Pt]:
    """Sorteia n sementes internas, afastadas da borda (margin) e entre si
    (min_dist)."""
    xs = [p[0] for p in field]
    ys = [p[1] for p in field]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    seeds: list[Pt] = []
    tries = 0
    while len(seeds) < n and tries < max_tries:
        tries += 1
        cand = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
        if not _inside_with_margin(cand, field, margin):
            continue
        if any(math.dist(cand, s) < min_dist for s in seeds):
            continue
        seeds.append(cand)
    if len(seeds) < n:
        raise RuntimeError(
            f"so consegui {len(seeds)}/{n} sementes (min_dist={min_dist}, "
            f"margin={margin}); afrouxe os parametros"
        )
    return seeds


def random_interior_point(
    field: list[Pt], rng: random.Random, margin: float,
    avoid: list[Pt], avoid_dist: float, max_tries: int = 20000,
) -> Pt:
    xs = [p[0] for p in field]
    ys = [p[1] for p in field]
    for _ in range(max_tries):
        cand = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if not _inside_with_margin(cand, field, margin):
            continue
        if any(math.dist(cand, a) < avoid_dist for a in avoid):
            continue
        return cand
    raise RuntimeError("nao achei ponto interior livre para a exclusao")


# --------------------------------------------------------------------------
# Doses e exclusoes
# --------------------------------------------------------------------------

def assign_doses(n: int, rng: random.Random) -> list[float]:
    """Sorteia n doses da paleta, garantindo ao menos 3 valores distintos."""
    for _ in range(1000):
        doses = [rng.choice(DOSE_PALETTE) for _ in range(n)]
        if len(set(doses)) >= min(3, n):
            return doses
    return doses


def square_polygon(center: Pt, half: float) -> list[Pt]:
    cx, cy = center
    return [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
    ]


# --------------------------------------------------------------------------
# Escrita do KML
# --------------------------------------------------------------------------

def unproject(x: float, y: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Inverso de kml_parser.project: metros locais -> (lat, lon)."""
    lon = lon0 + math.degrees(x / (math.cos(math.radians(lat0)) * EARTH_RADIUS_M))
    lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
    return lat, lon


def _coords_str(ring: list[Pt], lat0: float, lon0: float) -> str:
    pts = list(ring)
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])  # fecha o anel
    toks = []
    for x, y in pts:
        lat, lon = unproject(x, y, lat0, lon0)
        toks.append(f"{lon:.10f},{lat:.10f},0")
    return " ".join(toks)


def _placemark_polygon(name: str, ring: list[Pt], lat0: float, lon0: float) -> str:
    return (
        f"\t<Placemark>\n\t\t<name>{name}</name>\n\t\t<Polygon>\n"
        f"\t\t\t<outerBoundaryIs>\n\t\t\t\t<LinearRing>\n"
        f"\t\t\t\t\t<coordinates>{_coords_str(ring, lat0, lon0)}</coordinates>\n"
        f"\t\t\t\t</LinearRing>\n\t\t\t</outerBoundaryIs>\n"
        f"\t\t</Polygon>\n\t</Placemark>\n"
    )


def _placemark_point(name: str, p: Pt, lat0: float, lon0: float) -> str:
    lat, lon = unproject(p[0], p[1], lat0, lon0)
    return (
        f"\t<Placemark>\n\t\t<name>{name}</name>\n\t\t<Point>\n"
        f"\t\t\t<coordinates>{lon:.10f},{lat:.10f},0</coordinates>\n"
        f"\t\t</Point>\n\t</Placemark>\n"
    )


def write_kml(
    path: Path, field: list[Pt], zones: list[tuple[str, list[Pt]]],
    excl_poly: tuple[str, list[Pt]], circle: tuple[str, Pt],
    lat0: float, lon0: float, doc_name: str,
) -> None:
    body = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n<Document>\n',
        f"\t<name>{doc_name}</name>\n",
        _placemark_polygon("Talhao", field, lat0, lon0),  # contorno (campo-base)
    ]
    for name, ring in zones:
        body.append(_placemark_polygon(name, ring, lat0, lon0))
    body.append(_placemark_polygon(excl_poly[0], excl_poly[1], lat0, lon0))
    body.append(_placemark_point(circle[0], circle[1], lat0, lon0))
    body.append("</Document>\n</kml>\n")
    path.write_text("".join(body), encoding="utf-8")


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def generate(
    src_kml: Path, out_kml: Path, n_zones: int, seed: int,
    min_dist: float, margin: float, excl_half: float, circle_radius: float,
) -> None:
    k = parse_kml(src_kml)
    if k.field_polygon is None:
        raise SystemExit("KML de origem nao tem contorno de talhao")
    field = k.field_polygon.coords_xy
    lat0, lon0 = k.origin_lat, k.origin_lon
    rng = random.Random(seed)

    xs = [p[0] for p in field]
    ys = [p[1] for p in field]
    bbox = [
        (min(xs), min(ys)), (max(xs), min(ys)),
        (max(xs), max(ys)), (min(xs), max(ys)),
    ]

    seeds = sample_seeds(field, n_zones, rng, min_dist, margin)
    doses = assign_doses(n_zones, rng)

    zones: list[tuple[str, list[Pt]]] = []
    for i, dose in enumerate(doses):
        cell = voronoi_cell(i, seeds, bbox)
        clipped = _clip_by_convex(field, cell)
        if len(clipped) < 3:
            raise RuntimeError(f"celula {i} recortada degenerada")
        zones.append((f"Z{i + 1}={dose:g}", clipped))

    # Exclusoes: 1 poligono pequeno + 1 ponto circular, internos e separados.
    seeds_and = list(seeds)
    cpoly = random_interior_point(field, rng, margin + excl_half, seeds_and, 0)
    excl_poly = ("Excl=0", square_polygon(cpoly, excl_half))
    cpt = random_interior_point(
        field, rng, margin, [cpoly], excl_half + circle_radius + 20
    )
    circle = (f"0:{circle_radius:g}m", cpt)

    write_kml(out_kml, field, zones, excl_poly, circle, lat0, lon0, out_kml.stem)

    # Relatorio de sanidade
    field_ha = polygon_area_m2(field) / 1e4
    print(f"Gerado: {out_kml}")
    print(f"  contorno: {field_ha:.3f} ha, {len(field)} vertices")
    print(f"  sementes: {n_zones} (seed={seed}, min_dist={min_dist} m, margin={margin} m)")
    total_z = 0.0
    for name, ring in zones:
        a = polygon_area_m2(ring) / 1e4
        total_z += a
        print(f"  {name:<10} {a:6.3f} ha")
    print(f"  soma das zonas: {total_z:.3f} ha (cobertura {100 * total_z / field_ha:.1f}% do contorno)")
    print(f"  exclusao poligono {excl_poly[0]}: {polygon_area_m2(excl_poly[1]) / 1e4:.3f} ha")
    print(f"  exclusao circular {circle[0]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kml", required=True, help="KML de origem (contorno do talhao)")
    ap.add_argument("--out", required=True, help="KML de saida")
    ap.add_argument("--n-zones", type=int, default=6, help="numero de zonas (4-8)")
    ap.add_argument("--seed", type=int, default=42, help="semente do RNG")
    ap.add_argument("--min-dist", type=float, default=70.0, help="dist minima entre sementes (m)")
    ap.add_argument("--margin", type=float, default=25.0, help="afastamento das sementes da borda (m)")
    ap.add_argument("--excl-half", type=float, default=17.0, help="meio-lado da exclusao quadrada (m)")
    ap.add_argument("--circle-radius", type=float, default=5.0, help="raio da exclusao circular (m)")
    args = ap.parse_args()
    generate(
        Path(args.kml), Path(args.out), args.n_zones, args.seed,
        args.min_dist, args.margin, args.excl_half, args.circle_radius,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
