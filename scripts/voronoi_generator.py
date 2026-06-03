"""Gera um banco de mapas de aplicacao sinteticos por tesselacao de Voronoi.

Dado o KML de um talhao (contorno), gera N mapas: sorteia K sementes internas,
constroi as celulas de Voronoi, recorta cada uma pelo contorno (cada celula vira
uma zona de manejo), atribui doses ficticias da paleta e acrescenta duas
exclusoes (1 poligono + 1 ponto circular). Cada mapa e salvo como KML no formato
que o simulador entende, colorido por dose com o mesmo criterio do simulador.

Especificacao completa: _python/Voronoi/spec_voronoi.txt.

Sem dependencias externas: Voronoi por intersecao de semiplanos (bissetores) e
recorte por Sutherland-Hodgman, ambos sobre a primitiva de recorte convexo.
Reusa parse_kml/project/polygon_area_m2 (kml_parser) e point_in_polygon/
polygon_centroid (vra_engine). Cores replicam Colormap/color_for_dose do
simulador (visualization.py) sem acoplar ao pygame.

Uso:
    python _python/scripts/voronoi_generator.py \\
        --kml "_python/data/Sitio Palmar.kml" \\
        --out-dir "_python/data/voronoi_palmar" \\
        --n-maps 50 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kml_parser import parse_kml, polygon_area_m2, project
from src.vra_engine import centroids_from_zones, dose_at, point_in_polygon, polygon_centroid

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_DOSES = [75.0, 80.0, 100.0, 120.0]  # paleta real do Sitio Palmar

# Espelha visualization.py:_COLORMAP_ANCHORS (verde escuro -> vermelho escuro).
_COLORMAP_ANCHORS: list[tuple[int, int, int]] = [
    (0, 130, 50),
    (140, 200, 60),
    (250, 230, 50),
    (250, 150, 40),
    (240, 90, 60),
    (210, 50, 50),
    (160, 30, 30),
]
GRAY_FIELD = (200, 200, 200)  # exclusao / dose <= 0.5, como no simulador
ZONE_FILL_ALPHA = 0x90        # transparencia do preenchimento das zonas no KML

Pt = tuple[float, float]


# --------------------------------------------------------------------------
# Geometria: recorte convexo (Sutherland-Hodgman) e Voronoi por semiplanos
# --------------------------------------------------------------------------

def _cross(a: Pt, b: Pt, p: Pt) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _line_intersection(a: Pt, b: Pt, p: Pt, q: Pt) -> Pt:
    x1, y1 = a
    x2, y2 = b
    x3, y3 = p
    x4, y4 = q
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return q
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _halfplane_line(nx: float, ny: float, d: float) -> tuple[Pt, Pt]:
    if abs(ny) >= abs(nx):
        return ((0.0, d / ny), (1.0, (d - nx) / ny))
    return ((d / nx, 0.0), ((d - ny) / nx, 1.0))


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
                lp, lq = _halfplane_line(nx, ny, d)
                out.append(_line_intersection(lp, lq, prv, cur))
            out.append(cur)
        elif prv_in:
            lp, lq = _halfplane_line(nx, ny, d)
            out.append(_line_intersection(lp, lq, prv, cur))
    return out


def _clip_by_convex(subject: list[Pt], clip_ccw: list[Pt]) -> list[Pt]:
    """Recorta subject (pode ser concavo) pelo poligono convexo clip_ccw."""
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
    """Celula de Voronoi da semente i: intersecao dos semiplanos 'mais perto de
    seed[i] que de seed[j]' com a caixa delimitadora."""
    cell = bbox
    six, siy = seeds[i]
    for j, (sjx, sjy) in enumerate(seeds):
        if j == i:
            continue
        nx = 2.0 * (sjx - six)
        ny = 2.0 * (sjy - siy)
        d = (sjx * sjx + sjy * sjy) - (six * six + siy * siy)
        cell = _clip_halfplane(cell, nx, ny, d)
        if not cell:
            break
    return cell


def representative_point(poly: list[Pt]) -> Pt:
    """Ponto garantidamente interior ao poligono (analogo ao representative_point
    do shapely). Usa o centroide se ele cair dentro; senao, o ponto medio do
    maior segmento interno na linha horizontal do centroide. Necessario porque o
    centroide de uma celula concava (recortada pelo contorno) pode cair fora."""
    cx, cy = polygon_centroid(poly)
    if point_in_polygon(cx, cy, poly):
        return cx, cy
    n = len(poly)
    hits: list[float] = []
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > cy) != (y2 > cy):
            hits.append(x1 + (cy - y1) * (x2 - x1) / (y2 - y1))
    hits.sort()
    best, best_w = None, -1.0
    for k in range(0, len(hits) - 1, 2):
        w = hits[k + 1] - hits[k]
        if w > best_w:
            best_w, best = w, (hits[k] + hits[k + 1]) / 2.0
    return (best, cy) if best is not None else (cx, cy)


def polsby_popper(poly: list[Pt]) -> float:
    """Compacidade 4*pi*area/perimetro^2 (1 = circulo; ~0 = sliver/corredor)."""
    n = len(poly)
    if n < 3:
        return 0.0
    perim = sum(math.dist(poly[k], poly[(k + 1) % n]) for k in range(n))
    if perim <= 0:
        return 0.0
    return 4.0 * math.pi * polygon_area_m2(poly) / (perim * perim)


# --------------------------------------------------------------------------
# Sementes e pontos internos
# --------------------------------------------------------------------------

def _inside_with_margin(p: Pt, field: list[Pt], margin: float) -> bool:
    if not point_in_polygon(p[0], p[1], field):
        return False
    for ang in range(0, 360, 45):
        a = math.radians(ang)
        if not point_in_polygon(p[0] + margin * math.cos(a), p[1] + margin * math.sin(a), field):
            return False
    return True


def sample_seeds(
    field: list[Pt], n: int, rng: random.Random, min_dist: float, margin: float,
    max_tries: int = 20000,
) -> list[Pt] | None:
    xs = [p[0] for p in field]
    ys = [p[1] for p in field]
    seeds: list[Pt] = []
    tries = 0
    while len(seeds) < n and tries < max_tries:
        tries += 1
        cand = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if not _inside_with_margin(cand, field, margin):
            continue
        if any(math.dist(cand, s) < min_dist for s in seeds):
            continue
        seeds.append(cand)
    return seeds if len(seeds) == n else None


def square_corners(center: Pt, half: float) -> list[Pt]:
    cx, cy = center
    return [
        (cx - half, cy - half), (cx + half, cy - half),
        (cx + half, cy + half), (cx - half, cy + half),
    ]


def _square_fits_in_zone(center: Pt, half: float, zone: list[Pt]) -> bool:
    """True se o quadrado (cantos + pontos medios das arestas) cabe inteiro na
    zona, sem cruzar fronteiras (guarda contra zonas concavas)."""
    cx, cy = center
    probes = square_corners(center, half) + [
        (cx, cy - half), (cx + half, cy), (cx, cy + half), (cx - half, cy),
    ]
    return all(point_in_polygon(px, py, zone) for px, py in probes)


def place_square_in_zone(zone: list[Pt], half: float, rng: random.Random, tries: int = 3000) -> Pt | None:
    """Centro de um quadrado de meio-lado `half` inteiramente dentro da zona."""
    xs = [p[0] for p in zone]
    ys = [p[1] for p in zone]
    for _ in range(tries):
        c = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if point_in_polygon(c[0], c[1], zone) and _square_fits_in_zone(c, half, zone):
            return c
    return None


def place_circle_in_zone(zone: list[Pt], radius: float, rng: random.Random, tries: int = 3000) -> Pt | None:
    """Centro de um circulo de raio `radius` inteiramente dentro da zona."""
    xs = [p[0] for p in zone]
    ys = [p[1] for p in zone]
    for _ in range(tries):
        c = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if _inside_with_margin(c, zone, radius):
            return c
    return None


# --------------------------------------------------------------------------
# Doses e cor por dose (criterio do simulador)
# --------------------------------------------------------------------------

def assign_doses(k: int, palette: list[float], min_distinct: int, rng: random.Random) -> list[float]:
    """k doses da paleta, incluindo SEMPRE o menor e o maior valor (para o range
    de cor de cada mapa ser [min,max] da paleta, consistente com o simulador) e
    garantindo >= min(min_distinct, k) valores distintos."""
    lo, hi = min(palette), max(palette)
    doses = [lo, hi]
    others = [d for d in palette if d not in (lo, hi)]
    rng.shuffle(others)
    oi = 0
    while len(set(doses)) < min(min_distinct, k) and oi < len(others):
        doses.append(others[oi])
        oi += 1
    while len(doses) < k:
        doses.append(rng.choice(palette))
    doses = doses[:k]
    rng.shuffle(doses)
    return doses


def _interpolate_anchors(frac: float) -> tuple[int, int, int]:
    n = len(_COLORMAP_ANCHORS)
    pos = max(0.0, min(1.0, frac)) * (n - 1)
    i = int(pos)
    if i >= n - 1:
        return _COLORMAP_ANCHORS[-1]
    s = pos - i
    a = _COLORMAP_ANCHORS[i]
    b = _COLORMAP_ANCHORS[i + 1]
    return (int(a[0] + s * (b[0] - a[0])), int(a[1] + s * (b[1] - a[1])), int(a[2] + s * (b[2] - a[2])))


def build_colormap(doses: list[float], n_stops: int = 8) -> list[tuple[float, tuple[int, int, int]]]:
    """Replica visualization.colormap_from_kml: n_stops entre min e max das
    doses > 0, interpolando as anchors."""
    rates = [d for d in doses if d > 0]
    if not rates:
        min_r, max_r = 50.0, 100.0
    else:
        min_r, max_r = min(rates), max(rates)
        if max_r - min_r < 1.0:
            pad = max(min_r * 0.1, 5.0)
            min_r -= pad
            max_r += pad
    n = max(2, n_stops)
    return [(min_r + (i / (n - 1)) * (max_r - min_r), _interpolate_anchors(i / (n - 1))) for i in range(n)]


def color_for_dose(rate: float, stops: list[tuple[float, tuple[int, int, int]]]) -> tuple[int, int, int]:
    """Replica Colormap.color_for_dose: snap ao stop mais proximo; <=0.5 -> cinza."""
    if rate <= 0.5:
        return GRAY_FIELD
    best_rate, best_col = stops[0]
    best_d = abs(rate - best_rate)
    for stop_rate, stop_col in stops[1:]:
        d = abs(rate - stop_rate)
        if d < best_d:
            best_rate, best_col, best_d = stop_rate, stop_col, d
    return best_col


def rgb_to_kml(rgb: tuple[int, int, int], alpha: int) -> str:
    """RGB -> cor KML ABGR (aabbggrr)."""
    r, g, b = rgb
    return f"{alpha:02x}{b:02x}{g:02x}{r:02x}"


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
        pts.append(pts[0])
    toks = []
    for x, y in pts:
        lat, lon = unproject(x, y, lat0, lon0)
        toks.append(f"{lon:.10f},{lat:.10f},0")
    return " ".join(toks)


def _style(style_id: str, fill_abgr: str, line_abgr: str = "ff333333", width: float = 2.0) -> str:
    return (
        f'\t<Style id="{style_id}">\n'
        f"\t\t<LineStyle><color>{line_abgr}</color><width>{width:g}</width></LineStyle>\n"
        f"\t\t<PolyStyle><color>{fill_abgr}</color></PolyStyle>\n"
        f"\t</Style>\n"
    )


def _placemark_polygon(name: str, ring: list[Pt], lat0: float, lon0: float, style_id: str) -> str:
    return (
        f"\t<Placemark>\n\t\t<name>{name}</name>\n\t\t<styleUrl>#{style_id}</styleUrl>\n"
        f"\t\t<Polygon>\n\t\t\t<outerBoundaryIs>\n\t\t\t\t<LinearRing>\n"
        f"\t\t\t\t\t<coordinates>{_coords_str(ring, lat0, lon0)}</coordinates>\n"
        f"\t\t\t\t</LinearRing>\n\t\t\t</outerBoundaryIs>\n\t\t</Polygon>\n\t</Placemark>\n"
    )


def _placemark_point(name: str, p: Pt, lat0: float, lon0: float) -> str:
    lat, lon = unproject(p[0], p[1], lat0, lon0)
    return (
        f"\t<Placemark>\n\t\t<name>{name}</name>\n\t\t<Point>\n"
        f"\t\t\t<coordinates>{lon:.10f},{lat:.10f},0</coordinates>\n"
        f"\t\t</Point>\n\t</Placemark>\n"
    )


def write_kml(
    path: Path, field: list[Pt], zones: list[tuple[str, float, list[Pt]]],
    excl_poly: tuple[str, list[Pt]], circle: tuple[str, Pt],
    stops: list[tuple[float, tuple[int, int, int]]], lat0: float, lon0: float, doc_name: str,
) -> None:
    styles = [
        _style("contorno", "00ffffff", "ff000000", 3.0),  # contorno: borda preta, sem preenchimento
        _style("exclusao", rgb_to_kml(GRAY_FIELD, 0xB0), "ff555555", 2.0),
    ]
    body = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n<Document>\n',
        f"\t<name>{doc_name}</name>\n",
    ]
    # Estilo por zona (cor da dose). Indexado por posicao para nao colidir.
    for idx, (_name, rate, _ring) in enumerate(zones):
        styles.append(_style(f"zona{idx}", rgb_to_kml(color_for_dose(rate, stops), ZONE_FILL_ALPHA)))
    body.extend(styles)
    body.append(_placemark_polygon("Talhao", field, lat0, lon0, "contorno"))
    for idx, (name, _rate, ring) in enumerate(zones):
        body.append(_placemark_polygon(name, ring, lat0, lon0, f"zona{idx}"))
        # Marca com a taxa no centro da zona (ajuda a ler a dose, que a cor
        # sozinha nao mostra). Ponto representativo garante que cai dentro da
        # zona, logo o parser o filtra (nao vira amostra IDW).
        body.append(_placemark_point(f"{_rate:g}", representative_point(ring), lat0, lon0))
    body.append(_placemark_polygon(excl_poly[0], excl_poly[1], lat0, lon0, "exclusao"))
    body.append(_placemark_point(circle[0], circle[1], lat0, lon0))
    body.append("</Document>\n</kml>\n")
    path.write_text("".join(body), encoding="utf-8")


# --------------------------------------------------------------------------
# Geracao de um mapa (com criterios de aceitacao)
# --------------------------------------------------------------------------

class GenParams:
    def __init__(self, args: argparse.Namespace) -> None:
        self.palette = [float(x) for x in str(args.doses).split(",")]
        self.min_distinct = args.min_distinct_doses
        self.area_min_coef = args.area_frac_min_coef
        self.area_max_coef = args.area_frac_max_coef
        self.seed_dist_coef = args.min_seed_dist_coef
        self.margin_coef = args.border_margin_coef
        self.min_compactness = args.min_compactness
        self.excl_poly_area_m2 = args.excl_poly_area_ha * 1e4
        self.excl_radii = [float(x) for x in str(args.excl_circle_radii).split(",")]


def try_generate_map(
    field: list[Pt], bbox: list[Pt], field_area: float, k: int,
    gp: GenParams, rng: random.Random,
) -> tuple[list[tuple[str, float, list[Pt]]], tuple[str, list[Pt]], tuple[str, Pt]] | None:
    """Tenta gerar UM mapa de k zonas; devolve (zonas, excl_poly, circle) se passa
    nos criterios de aceitacao, ou None para o chamador tentar de novo."""
    ref = math.sqrt(field_area / k)
    min_dist = gp.seed_dist_coef * ref
    margin = gp.margin_coef * ref
    seeds = sample_seeds(field, k, rng, min_dist, margin)
    if seeds is None:
        return None

    area_lo = max(0.035, gp.area_min_coef / k) * field_area
    area_hi = min(0.48, gp.area_max_coef / k) * field_area
    cells: list[list[Pt]] = []
    total = 0.0
    for i in range(k):
        cell = _clip_by_convex(field, voronoi_cell(i, seeds, bbox))
        if len(cell) < 3:
            return None
        a = polygon_area_m2(cell)
        if not (area_lo <= a <= area_hi):
            return None
        if polsby_popper(cell) < gp.min_compactness:  # C1: rejeita sliver/peca partida
            return None
        cells.append(cell)
        total += a
    if not (0.99 <= total / field_area <= 1.01):  # C1: cobertura ~100%
        return None

    doses = assign_doses(k, gp.palette, gp.min_distinct, rng)
    zones = [(f"Zone{i + 1:02d}={doses[i]:g}", doses[i], cells[i]) for i in range(k)]

    # Exclusoes DENTRO de zonas distintas (sem cruzar fronteiras): poligono na
    # maior zona, circulo na segunda maior. Assim parecem obstaculos reais
    # (como o "Sede" do Palmar), nao quadrados jogados sobre as divisoes.
    order = sorted(range(k), key=lambda i: polygon_area_m2(cells[i]), reverse=True)
    half = math.sqrt(gp.excl_poly_area_m2) / 2.0
    cpoly = place_square_in_zone(cells[order[0]], half, rng)
    if cpoly is None:
        return None
    excl_poly = ("Excl=0", square_corners(cpoly, half))
    radius = rng.choice(gp.excl_radii)
    cpt = place_circle_in_zone(cells[order[1]], radius, rng)
    if cpt is None:
        return None
    return zones, excl_poly, (f"0:{radius:g}m", cpt)


# --------------------------------------------------------------------------
# Validacao round-trip e distribuicao de K
# --------------------------------------------------------------------------

def _under_exclusion(p: Pt, kml) -> bool:
    for c in kml.circles:
        if (p[0] - c.x) ** 2 + (p[1] - c.y) ** 2 <= c.radius_m**2:
            return True
    return any(z.rate == 0 and point_in_polygon(p[0], p[1], z.coords_xy) for z in kml.zones)


def validate_kml(path: Path, k: int) -> None:
    kml = parse_kml(path)
    assert kml.field_polygon is not None, f"{path.name}: sem contorno"
    inc = [z for z in kml.zones if z.rate > 0]
    exc = [z for z in kml.zones if z.rate == 0]
    assert len(inc) == k, f"{path.name}: {len(inc)} zonas de inclusao (esperado {k})"
    assert len(exc) == 1, f"{path.name}: {len(exc)} exclusao-poligono (esperado 1)"
    assert len(kml.circles) == 1, f"{path.name}: {len(kml.circles)} circulos (esperado 1)"
    assert len(kml.samples) == 0, f"{path.name}: {len(kml.samples)} marcas viraram amostra IDW"
    assert len(centroids_from_zones(kml)) == k, f"{path.name}: amostras IDW != {k}"
    # HDL: num ponto interno da zona NAO coberto por exclusao, a dose e a da zona.
    for z in inc:
        p = representative_point(z.coords_xy)
        assert point_in_polygon(p[0], p[1], z.coords_xy), f"{path.name}: ponto rep. fora de {z.label}"
        if not _under_exclusion(p, kml):
            assert abs(dose_at(p[0], p[1], kml) - z.rate) < 1e-6, f"{path.name}: HDL != dose em {z.label}"
    ex = exc[0]
    p = representative_point(ex.coords_xy)
    assert dose_at(p[0], p[1], kml) == 0.0, f"{path.name}: exclusao-poligono nao zerou"
    c = kml.circles[0]
    assert dose_at(c.x, c.y, kml) == 0.0, f"{path.name}: exclusao-circulo nao zerou"


def distribute_k(n_maps: int, n_min: int, n_max: int) -> list[int]:
    ks = list(range(n_min, n_max + 1))
    base, rem = divmod(n_maps, len(ks))
    seq: list[int] = []
    for i, k in enumerate(ks):
        seq += [k] * (base + (1 if i < rem else 0))
    return seq


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def generate(args: argparse.Namespace) -> None:
    src = parse_kml(args.kml)
    if src.field_polygon is None:
        raise SystemExit("KML de origem nao tem contorno de talhao")
    field = src.field_polygon.coords_xy
    lat0, lon0 = src.origin_lat, src.origin_lon
    field_area = polygon_area_m2(field)
    xs = [p[0] for p in field]
    ys = [p[1] for p in field]
    bbox = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))]

    gp = GenParams(args)
    stops = build_colormap(gp.palette)  # range fixo da paleta -> cores consistentes
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("Sitio_Palmar_sintetico_*.kml"):
        old.unlink()

    ks = distribute_k(args.n_maps, args.n_min, args.n_max)
    rows: list[dict] = []
    print(f"Talhao: {field_area / 1e4:.3f} ha. Gerando {args.n_maps} mapas (K={args.n_min}..{args.n_max}).")
    for map_id, k in enumerate(ks, start=1):
        result = None
        for _ in range(args.max_attempts):
            result = try_generate_map(field, bbox, field_area, k, gp, rng)
            if result is not None:
                break
        if result is None:
            raise SystemExit(f"mapa {map_id:03d} (K={k}): criterios nao satisfeitos em {args.max_attempts} tentativas")
        zones, excl_poly, circle = result
        out_path = out_dir / f"Sitio_Palmar_sintetico_{map_id:03d}.kml"
        write_kml(out_path, field, zones, excl_poly, circle, stops, lat0, lon0, out_path.stem)
        validate_kml(out_path, k)
        # Uma linha por KML; colunas de taxa/area por zona (ate n_max).
        row = {
            "mapa": map_id, "arquivo": out_path.name, "n_zonas": k,
            "raio_exclusao_m": circle[0].split(":")[1].rstrip("m"),
        }
        total_ha = 0.0
        for zi, (_name, rate, ring) in enumerate(zones, start=1):
            a_ha = polygon_area_m2(ring) / 1e4
            total_ha += a_ha
            row[f"Z{zi}_taxa"] = f"{rate:g}"
            row[f"Z{zi}_area_ha"] = f"{a_ha:.4f}".replace(".", ",")
        row["area_total_ha"] = f"{total_ha:.4f}".replace(".", ",")
        rows.append(row)
        print(f"  {out_path.name}: K={k}, doses={[z[1] for z in zones]}")

    zone_cols: list[str] = []
    for zi in range(1, args.n_max + 1):
        zone_cols += [f"Z{zi}_taxa", f"Z{zi}_area_ha"]
    fieldnames = ["mapa", "arquivo", "n_zonas", "raio_exclusao_m", *zone_cols, "area_total_ha"]
    summary = out_dir / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";", restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"OK: {len(ks)} KMLs validados + {summary}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kml", default="data/Sitio Palmar.kml", help="KML do contorno do talhao")
    ap.add_argument("--out-dir", default="data/voronoi_palmar", help="pasta de saida")
    ap.add_argument("--n-maps", type=int, default=50, help="total de mapas a gerar")
    ap.add_argument("--n-min", type=int, default=4, help="minimo de zonas por mapa")
    ap.add_argument("--n-max", type=int, default=8, help="maximo de zonas por mapa")
    ap.add_argument("--doses", default="75,80,100,120", help="paleta de doses (kg/ha)")
    ap.add_argument("--min-distinct-doses", type=int, default=3, help="doses distintas minimas por mapa")
    ap.add_argument("--area-frac-min-coef", type=float, default=0.40, help="coef. limite inferior de area/zona")
    ap.add_argument("--area-frac-max-coef", type=float, default=2.20, help="coef. limite superior de area/zona")
    ap.add_argument("--min-seed-dist-coef", type=float, default=0.42, help="coef. dist. minima entre sementes")
    ap.add_argument("--border-margin-coef", type=float, default=0.10, help="coef. afastamento da borda")
    ap.add_argument("--min-compactness", type=float, default=0.15, help="compacidade minima por zona")
    ap.add_argument("--excl-poly-area-ha", type=float, default=0.12, help="area da exclusao-poligono (ha)")
    ap.add_argument("--excl-circle-radii", default="5,6,7,8", help="raios candidatos da exclusao circular (m)")
    ap.add_argument("--seed", type=int, default=42, help="semente do RNG")
    ap.add_argument("--max-attempts", type=int, default=400, help="tentativas por mapa antes de desistir")
    generate(ap.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
