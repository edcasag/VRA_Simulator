from __future__ import annotations

import csv
import math
import random
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from lxml import etree
from pyproj import Transformer
from shapely import voronoi_polygons
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import transform

INPUT_KML = Path('/mnt/data/Sitio Palmar.kml')
OUT_DIR = Path('/mnt/data/palmar_50_kml')
ZIP_PATH = Path('/mnt/data/palmar_50_kml.zip')
SUMMARY_CSV = OUT_DIR / 'palmar_50_summary.csv'

RANDOM_SEED = 20260603
KML_NS = {'k': 'http://www.opengis.net/kml/2.2'}

# 10 mapas para cada quantidade de zonas: 4, 5, 6, 7 e 8.
ZONE_COUNTS = [4]*10 + [5]*10 + [6]*10 + [7]*10 + [8]*10

# Taxas plausíveis para fertilizante granulado. Taxa zero fica reservada para exclusão.
RATE_POOL = [75, 80, 90, 100, 110, 120, 130, 140, 150, 160]
EXCLUSION_RADIUS_OPTIONS_M = [5.0, 6.0, 7.0, 8.0]


def parse_coords(coord_text: str):
    pts = []
    for item in coord_text.split():
        parts = item.split(',')
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def load_main_polygon(kml_path: Path) -> Polygon:
    root = etree.parse(str(kml_path))
    candidates = []
    for pm in root.findall('.//k:Placemark', KML_NS):
        name = pm.findtext('k:name', namespaces=KML_NS) or ''
        poly = pm.find('.//k:Polygon', KML_NS)
        if poly is None:
            continue
        coord_text = poly.findtext('.//k:outerBoundaryIs/k:LinearRing/k:coordinates', namespaces=KML_NS)
        if not coord_text:
            continue
        coords = parse_coords(coord_text)
        if coords and coords[0] != coords[-1]:
            coords.append(coords[0])
        p = Polygon(coords)
        if p.is_valid and not p.is_empty:
            candidates.append((abs(p.area), name, p))
    if not candidates:
        raise RuntimeError('Nenhum polígono encontrado no KML.')
    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates[0][2]


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32700 if lat < 0 else 32600) + zone


def random_point_in_polygon(poly: Polygon, rng: random.Random, margin: float = 0.0) -> Point:
    work = poly.buffer(-margin) if margin > 0 else poly
    if work.is_empty:
        work = poly
    minx, miny, maxx, maxy = work.bounds
    for _ in range(20000):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if work.contains(p):
            return p
    raise RuntimeError('Não foi possível sortear ponto dentro do polígono.')


def generate_seeds(poly_m: Polygon, n: int, rng: random.Random):
    target_min_dist = math.sqrt(poly_m.area / n) * 0.42
    margin = math.sqrt(poly_m.area / n) * 0.10
    for _attempt in range(500):
        seeds = []
        for _ in range(n):
            for _try in range(800):
                p = random_point_in_polygon(poly_m, rng, margin=margin)
                if all(p.distance(q) >= target_min_dist for q in seeds):
                    seeds.append(p)
                    break
            else:
                break
        if len(seeds) == n:
            return seeds
    return [random_point_in_polygon(poly_m, rng, margin=margin) for _ in range(n)]


def make_voronoi_cells(poly_m: Polygon, seeds: list[Point]):
    collection = voronoi_polygons(MultiPoint(seeds), extend_to=poly_m.envelope.buffer(1000))
    cells = []
    for seed in seeds:
        best = None
        for geom in collection.geoms:
            if geom.contains(seed) or geom.touches(seed):
                best = geom.intersection(poly_m)
                break
        if best is None or best.is_empty:
            raise RuntimeError('Falha ao associar célula de Voronoi à semente.')
        if best.geom_type == 'MultiPolygon':
            best = max(best.geoms, key=lambda g: g.area)
        cells.append(best)
    return cells


def lonlat_coord_string(poly_ll: Polygon) -> str:
    return ' '.join(f'{x:.8f},{y:.8f},0' for x, y in poly_ll.exterior.coords)


def point_coord_string(pt_ll: Point) -> str:
    return f'{pt_ll.x:.8f},{pt_ll.y:.8f},0'


def kml_polygon(name: str, coords: str, style: str) -> str:
    return f'''    <Placemark>\n      <name>{escape(name)}</name>\n      <styleUrl>#{style}</styleUrl>\n      <Polygon>\n        <outerBoundaryIs>\n          <LinearRing>\n            <coordinates>{coords}</coordinates>\n          </LinearRing>\n        </outerBoundaryIs>\n      </Polygon>\n    </Placemark>\n'''


def kml_point(name: str, coord: str, style: str = 'pointStyle') -> str:
    return f'''    <Placemark>\n      <name>{escape(name)}</name>\n      <styleUrl>#{style}</styleUrl>\n      <Point>\n        <coordinates>{coord}</coordinates>\n      </Point>\n    </Placemark>\n'''


def build_kml(map_id: int, main_poly_ll: Polygon, cells_ll: list[Polygon], rates: list[int], exclusion_ll: Point, exclusion_radius_m: float) -> str:
    colors = ['4014F0FF', '4014B4FF', '401478FF', '4014FF78', '40FFB414', '40FF7814', '40B414FF', '4078FF14']
    styles = []
    for i, c in enumerate(colors):
        styles.append(f'''    <Style id="zoneStyle{i+1}">\n      <LineStyle><color>ff444444</color><width>2.0</width></LineStyle>\n      <PolyStyle><color>{c}</color></PolyStyle>\n    </Style>\n''')
    styles.append('''    <Style id="borderStyle">\n      <LineStyle><color>ff000000</color><width>3.0</width></LineStyle>\n      <PolyStyle><color>10ffffff</color></PolyStyle>\n    </Style>\n''')
    styles.append('''    <Style id="pointStyle">\n      <IconStyle><scale>0.9</scale><Icon><href>http://maps.google.com/mapfiles/kml/paddle/wht-blank.png</href></Icon></IconStyle>\n    </Style>\n''')
    styles.append('''    <Style id="exclusionStyle">\n      <IconStyle><scale>1.1</scale><Icon><href>http://maps.google.com/mapfiles/kml/paddle/red-circle.png</href></Icon></IconStyle>\n    </Style>\n''')

    placemarks = []
    # Mantém a receita do original: contorno do talhão e taxa base no nome/descrição dos elementos internos.
    placemarks.append(kml_polygon('Palmar', lonlat_coord_string(main_poly_ll), 'borderStyle'))
    for i, (cell, rate) in enumerate(zip(cells_ll, rates), start=1):
        placemarks.append(kml_polygon(f'Zona{i:02d}={rate}', lonlat_coord_string(cell), f'zoneStyle{((i-1)%len(colors))+1}'))
        placemarks.append(kml_point(str(rate), point_coord_string(cell.representative_point()), 'pointStyle'))
    placemarks.append(kml_point(f'0:{exclusion_radius_m:g}m', point_coord_string(exclusion_ll), 'exclusionStyle'))

    return f'''<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">\n  <Document>\n    <name>Sitio Palmar - Mapa Sintetico {map_id:03d}</name>\n{''.join(styles)}\n{''.join(placemarks)}  </Document>\n</kml>\n'''


def choose_rates(n: int, rng: random.Random) -> list[int]:
    # Sorteio sem reposição quando possível, depois ordenação aleatória para gerar variação espacial.
    rates = rng.sample(RATE_POOL, n)
    rng.shuffle(rates)
    return rates


def generate_one(map_id: int, n_zones: int, rng: random.Random, main_ll, main_m, to_ll):
    min_area_frac = max(0.035, 0.40 / n_zones)  # evita zonas muito pequenas
    max_area_frac = min(0.48, 2.20 / n_zones)  # evita uma zona dominar o talhão
    for attempt in range(300):
        seeds_m = generate_seeds(main_m, n_zones, rng)
        cells_m = make_voronoi_cells(main_m, seeds_m)
        area_fracs = [c.area / main_m.area for c in cells_m]
        if min(area_fracs) >= min_area_frac and max(area_fracs) <= max_area_frac:
            radius = rng.choice(EXCLUSION_RADIUS_OPTIONS_M)
            exclusion_m = random_point_in_polygon(main_m, rng, margin=radius * 3.0)
            cells_ll = [transform(to_ll, c) for c in cells_m]
            exclusion_ll = transform(to_ll, exclusion_m)
            rates = choose_rates(n_zones, rng)
            kml = build_kml(map_id, main_ll, cells_ll, rates, exclusion_ll, radius)
            return kml, cells_m, rates, radius, attempt + 1
    raise RuntimeError(f'Não foi possível gerar mapa {map_id:03d} com {n_zones} zonas dentro dos critérios.')


def main():
    rng = random.Random(RANDOM_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob('*.kml'):
        old.unlink()
    if SUMMARY_CSV.exists():
        SUMMARY_CSV.unlink()
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    main_ll = load_main_polygon(INPUT_KML)
    centroid = main_ll.centroid
    epsg = utm_epsg_for(centroid.x, centroid.y)
    to_m = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True).transform
    to_ll = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True).transform
    main_m = transform(to_m, main_ll)

    rows = []
    for map_id, n_zones in enumerate(ZONE_COUNTS, start=1):
        kml, cells_m, rates, radius, attempts = generate_one(map_id, n_zones, rng, main_ll, main_m, to_ll)
        out_path = OUT_DIR / f'Sitio_Palmar_sintetico_{map_id:03d}.kml'
        out_path.write_text(kml, encoding='utf-8')
        for zone_id, (cell, rate) in enumerate(zip(cells_m, rates), start=1):
            rows.append({
                'mapa': map_id,
                'arquivo': out_path.name,
                'num_zonas': n_zones,
                'zona': f'Zona{zone_id:02d}',
                'taxa': rate,
                'area_ha': round(cell.area / 10000, 4),
                'area_percentual': round(100 * cell.area / main_m.area, 2),
                'raio_exclusao_m': radius,
                'tentativas': attempts,
            })

    with SUMMARY_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(OUT_DIR.glob('*.kml')):
            zf.write(path, path.name)
        zf.write(SUMMARY_CSV, SUMMARY_CSV.name)

    print(f'Gerados {len(list(OUT_DIR.glob("*.kml")))} KMLs em {OUT_DIR}')
    print(f'Resumo: {SUMMARY_CSV}')
    print(f'ZIP: {ZIP_PATH}')
    print(f'Área do talhão: {main_m.area/10000:.2f} ha')


if __name__ == '__main__':
    main()
