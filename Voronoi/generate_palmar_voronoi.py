from __future__ import annotations

import random
import re
import math
from pathlib import Path
from xml.sax.saxutils import escape
from lxml import etree
from shapely.geometry import Polygon, Point, MultiPoint
from shapely.ops import transform
from shapely import voronoi_polygons
from pyproj import Transformer

INPUT_KML = Path('/mnt/data/Sitio Palmar.kml')
OUTPUT_KML = Path('/mnt/data/Sitio_Palmar_sintetico_001.kml')
RANDOM_SEED = 20260603
NUM_ZONES = 6
RATES = [75, 80, 100, 100, 120, 120]
EXCLUSION_RADIUS_M = 5.0

KML_NS = {'k': 'http://www.opengis.net/kml/2.2'}

def parse_coords(coord_text: str):
    pts = []
    for item in coord_text.split():
        parts = item.split(',')
        if len(parts) >= 2:
            lon = float(parts[0]); lat = float(parts[1])
            pts.append((lon, lat))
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
        candidates.append((abs(p.area), name, p))
    if not candidates:
        raise RuntimeError('Nenhum polígono encontrado no KML.')
    # Usar o maior polígono como contorno do talhão.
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
    for _ in range(10000):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if work.contains(p):
            return p
    raise RuntimeError('Não foi possível sortear ponto dentro do polígono.')

def generate_seeds(poly_m: Polygon, n: int, rng: random.Random):
    # Distância mínima moderada para evitar zonas muito pequenas.
    target_min_dist = math.sqrt(poly_m.area / n) * 0.45
    margin = math.sqrt(poly_m.area / n) * 0.12
    for _attempt in range(300):
        seeds = []
        for _ in range(n):
            for _try in range(500):
                p = random_point_in_polygon(poly_m, rng, margin=margin)
                if all(p.distance(q) >= target_min_dist for q in seeds):
                    seeds.append(p)
                    break
            else:
                break
        if len(seeds) == n:
            return seeds
    # Fallback: sem distância mínima rígida.
    return [random_point_in_polygon(poly_m, rng, margin=margin) for _ in range(n)]

def make_voronoi_cells(poly_m: Polygon, seeds: list[Point]):
    mp = MultiPoint(seeds)
    collection = voronoi_polygons(mp, extend_to=poly_m.envelope.buffer(1000))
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
    coords = list(poly_ll.exterior.coords)
    return ' '.join(f'{x:.8f},{y:.8f},0' for x, y in coords)

def point_coord_string(pt_ll: Point) -> str:
    return f'{pt_ll.x:.8f},{pt_ll.y:.8f},0'

def kml_polygon(name: str, coords: str, style: str) -> str:
    return f'''    <Placemark>\n      <name>{escape(name)}</name>\n      <styleUrl>#{style}</styleUrl>\n      <Polygon>\n        <outerBoundaryIs>\n          <LinearRing>\n            <coordinates>{coords}</coordinates>\n          </LinearRing>\n        </outerBoundaryIs>\n      </Polygon>\n    </Placemark>\n'''

def kml_point(name: str, coord: str, style: str = 'pointStyle') -> str:
    return f'''    <Placemark>\n      <name>{escape(name)}</name>\n      <styleUrl>#{style}</styleUrl>\n      <Point>\n        <coordinates>{coord}</coordinates>\n      </Point>\n    </Placemark>\n'''

def build_kml(main_poly_ll: Polygon, cells_ll: list[Polygon], rates: list[int], seeds_ll: list[Point], exclusion_ll: Point) -> str:
    colors = ['4014F0FF', '4014B4FF', '401478FF', '4014FF78', '40FFB414', '40FF7814', '40B414FF', '4078FF14']
    styles = []
    for i, c in enumerate(colors):
        styles.append(f'''    <Style id="zoneStyle{i+1}">\n      <LineStyle><color>ff444444</color><width>2.0</width></LineStyle>\n      <PolyStyle><color>{c}</color></PolyStyle>\n    </Style>\n''')
    styles.append('''    <Style id="borderStyle">\n      <LineStyle><color>ff000000</color><width>3.0</width></LineStyle>\n      <PolyStyle><color>10ffffff</color></PolyStyle>\n    </Style>\n''')
    styles.append('''    <Style id="pointStyle">\n      <IconStyle><scale>0.9</scale><Icon><href>http://maps.google.com/mapfiles/kml/paddle/wht-blank.png</href></Icon></IconStyle>\n    </Style>\n''')
    styles.append('''    <Style id="exclusionStyle">\n      <IconStyle><scale>1.1</scale><Icon><href>http://maps.google.com/mapfiles/kml/paddle/red-circle.png</href></Icon></IconStyle>\n    </Style>\n''')

    placemarks = []
    placemarks.append(kml_polygon('Palmar', lonlat_coord_string(main_poly_ll), 'borderStyle'))
    for i, (cell, rate, seed) in enumerate(zip(cells_ll, rates, seeds_ll), start=1):
        label = f'Zona{i:02d}={rate}'
        placemarks.append(kml_polygon(label, lonlat_coord_string(cell), f'zoneStyle{((i-1)%len(colors))+1}'))
        # Ponto interno seguindo a receita do KML original: nome do ponto = taxa.
        rep = cell.representative_point()
        placemarks.append(kml_point(str(rate), point_coord_string(rep), 'pointStyle'))
    # Zona de exclusão por marca/ponto: taxa 0 e raio 5 m, como no arquivo original: 0:5m.
    placemarks.append(kml_point(f'0:{EXCLUSION_RADIUS_M:g}m', point_coord_string(exclusion_ll), 'exclusionStyle'))

    return f'''<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">\n  <Document>\n    <name>Sitio Palmar - Mapa Sintetico 001</name>\n{''.join(styles)}\n{''.join(placemarks)}  </Document>\n</kml>\n'''

def main():
    rng = random.Random(RANDOM_SEED)
    main_ll = load_main_polygon(INPUT_KML)
    centroid = main_ll.centroid
    epsg = utm_epsg_for(centroid.x, centroid.y)
    to_m = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True).transform
    to_ll = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True).transform
    main_m = transform(to_m, main_ll)

    # Gera e filtra até obter células razoáveis.
    min_area_frac = 0.06
    max_area_frac = 0.42
    for attempt in range(100):
        seeds_m = generate_seeds(main_m, NUM_ZONES, rng)
        cells_m = make_voronoi_cells(main_m, seeds_m)
        area_fracs = [c.area / main_m.area for c in cells_m]
        if min(area_fracs) >= min_area_frac and max(area_fracs) <= max_area_frac:
            break
    else:
        raise RuntimeError('Não foi possível gerar células dentro dos critérios.')

    # Exclusion point: dentro do talhão, fora de uma faixa pequena da borda.
    exclusion_m = random_point_in_polygon(main_m, rng, margin=EXCLUSION_RADIUS_M * 2.5)

    cells_ll = [transform(to_ll, c) for c in cells_m]
    seeds_ll = [transform(to_ll, s) for s in seeds_m]
    exclusion_ll = transform(to_ll, exclusion_m)

    OUTPUT_KML.write_text(build_kml(main_ll, cells_ll, RATES, seeds_ll, exclusion_ll), encoding='utf-8')
    print(f'Arquivo gerado: {OUTPUT_KML}')
    print(f'Área talhão: {main_m.area/10000:.2f} ha')
    for i, (c, r) in enumerate(zip(cells_m, RATES), 1):
        print(f'Zona {i:02d}: {c.area/10000:.2f} ha, taxa={r}')
    print(f'Exclusão: 0:{EXCLUSION_RADIUS_M:g}m')

if __name__ == '__main__':
    main()
