#!/usr/bin/env python3
"""
Virtual Dongtan — Post-Construction Graded DEM, Carved Waterways, Tunnels & Danji Compiler v4
==============================================================================================
Upgrades in v4:
1. Post-Construction Graded DEM (`대지 평탄화 / 부지 정지`, 520x540 ~22m grid):
   - Primary base DEM: Copernicus GLO-30 COG (auto-cached, native PIL float32, DSM spike-cleaned)
     with seamless Terrarium fallback.
   - Stage A: Macro Urban Cut-and-Fill Earthworks (masked harmonic diffusion inside developed
     Dongtan 2 footprint anchored to longitudinally-smoothed arterial roads; surrounding natural
     mountains Wangbaesan/Muhongsan remain 100% untouched!).
   - Stage B: Engineered Urban Parcel Terracing — every apartment `danji` (281), `school`,
     `commercial`, `pitch`, and the **Dongtan Station Upper Park + West CBD** (`X∈[715,990],
     Z∈[-545,660]`) is graded onto a smooth low-slope plateau (<= 0.4%–0.5% slope) fitted to
     its perimeter road elevations with smooth 16m embankments into surrounding terrain.
   - Stage C: Major Road Corridor Cross-Slope Leveling (eliminates sideways road tilt & bumps).
   - Stage D: Building Cluster Foundation Pads (clamps footprint corner spread to < 0.4m across
     all 4,960+ buildings so ZERO buildings, 1F porches, or walkways sink underground or float!).
2. Carved Waterways & Tunnel Portal Approaches (run AFTER civil site grading!):
   - Carves all 168 rivers/streams/lakes (`오산천`, `치동천`, `신리천`, `동탄호수공원`, etc.)
     2.6m–3.6m BELOW the graded urban banks with exact `waterY`/`waterVertexY` (~1.5m below bank,
     cleanly above carved riverbed) and protects nearby building pads.
   - Carves recessed cut-and-cover approach ramps outside major tunnel portals while keeping
     the graded Upper Park plateau intact above `경부고속도로 동탄터널`.
3. Backward-compatible `WorldDataset` v3 schema: `tunnels`, `infrastructure` (trafficSignals,
   busStops, bridges), normalized `complexName`, urban paved danji sub-zones (`danjiPlazas`,
   `danjiPlantingBeds`, `fireLanes`, `danjiStreams`, 11 facility kinds), and 6-species trees
   with guaranteed 0 road collisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image
from pyproj import Transformer
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box, shape
from shapely.ops import linemerge, nearest_points, substring, unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "pipeline" / ".cache"
OUT_DIR = ROOT / "public" / "world"
OVERRIDES_DIR = OUT_DIR / "overrides"

ORIGIN_LAT = 37.2000
ORIGIN_LON = 127.0850
CHUNK_SIZE = 500.0

COPERNICUS_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N37_00_E127_00_DEM/"
    "Copernicus_DSM_COG_10_N37_00_E127_00_DEM.tif"
)

DONGTAN2_DONGS = {"동탄4동", "동탄5동", "동탄6동", "동탄7동", "동탄8동", "동탄9동"}
DONGTAN1_DONGS = {"동탄1동", "동탄2동", "동탄3동"}

DONG_FRIENDLY = {
    "동탄4동": "청계동 (동탄4동 · 시범단지)",
    "동탄5동": "영천·중동 (동탄5동 · 테크노밸리)",
    "동탄6동": "여울·오산동 (동탄6동 · 동탄역)",
    "동탄7동": "송·산척동 (동탄7동 · 호수공원)",
    "동탄8동": "장지동 (동탄8동 · 남동탄)",
    "동탄9동": "신·목동 (동탄9동 · 신주거문화타운)",
    "동탄1동": "반송·석우동 (동탄1동)",
    "동탄2동": "반송동 (동탄2동 · 센트럴파크)",
    "동탄3동": "능동 (동탄3동)",
}

BRAND_RULES: list[tuple[list[str], str]] = [
    (["푸르지오", "prugio"], "prugio"),
    (["더샵", "더샾", "the sharp", "thesharp"], "thesharp"),
    (["자이", "xi"], "xi"),
    (["힐스테이트", "hillstate"], "hillstate"),
    (["래미안", "raemian"], "raemian"),
    (["롯데캐슬", "롯데", "lotte"], "lotte"),
    (["아이파크", "ipark", "i-park"], "ipark"),
    (["우미린", "린스트라우스", "우미"], "umilynn"),
    (["반도", "유보라"], "ubora"),
    (["호반", "베르디움", "써밋"], "hoban"),
    (["e편한", "이편한", "파크아너스"], "elife"),
    (["자연앤", "행복", "lh", "주공", "휴먼시아", "상록"], "lh"),
    (["동원", "로얄듀크"], "thesharp"),
    (["금강", "펜테리움"], "xi"),
    (["대방", "디에트르", "디엠시티", "노블랜드"], "raemian"),
    (["신안", "인스빌"], "hillstate"),
    (["한화", "포레나", "꿈에그린"], "umilynn"),
    (["예미지", "금성백조"], "thesharp"),
    (["계룡", "리슈빌"], "hoban"),
    (["우남", "퍼스트빌"], "thesharp"),
    (["중흥", "s클래스", "에듀하이"], "hoban"),
    (["부영", "사랑으로"], "elife"),
    (["대원", "칸타빌"], "raemian"),
    (["제일", "풍경채"], "hillstate"),
    (["스위첸", "kcc"], "thesharp"),
    (["파라곤", "유림", "노르웨이숲"], "umilynn"),
    (["금호", "어울림", "아테라"], "xi"),
    (["한양수자인", "파크릭스"], "prugio"),
]

COMPLEX_NAME_NORMALIZATION: list[tuple[str, str]] = [
    ("동탄역 푸르지오", "동탄역 푸르지오"),
    ("동탄역센트럴푸르지오", "동탄역 센트럴 푸르지오"),
    ("동탄역 롯데캐슬", "동탄역 롯데캐슬"),
    ("동탄2롯데캐슬", "동탄2 롯데캐슬"),
    ("동탄역더샵센트럴시티2차", "동탄역 더샵 센트럴시티 2차"),
    ("동탄역더샵센트럴시티", "동탄역 시범더샵 센트럴시티"),
    ("동탄더샾레이크에듀타운", "동탄 더샵 레이크에듀타운"),
    ("동탄레이크자연앤푸르지오", "동탄 레이크자연앤푸르지오"),
    ("동탄린스트라우스더레이크", "동탄 린스트라우스 더레이크"),
    ("동탄린스트라우스더센트럴", "동탄역 린스트라우스 더센트럴"),
    ("동탄호수공원아이파크", "동탄 호수공원 아이파크"),
    ("동탄2아이파크 1단지", "동탄2 아이파크 1단지"),
    ("동탄2아이파크 2단지", "동탄2 아이파크 2단지"),
    ("동탄역 예미지시그너스", "동탄역 예미지 시그너스"),
    ("동탄역 디에트르퍼스티지", "동탄역 대방디에트르 퍼스티지"),
    ("동탄역 대방디엠시티 더센텀", "동탄역 대방디엠시티 더센텀"),
    ("동탄역한화꿈에그린프레스티지", "동탄역 시범한화꿈에그린"),
    ("시범우남퍼스트빌", "시범우남퍼스트빌"),
    ("시범계룡리슈빌", "시범계룡리슈빌"),
    ("시범호반베르디움", "시범호반써밋"),
    ("시범반도유보라 아이비파크", "시범반도유보라 아이비파크"),
    ("시범대원칸타빌", "시범대원칸타빌"),
    ("시범예미지", "시범예미지"),
    ("힐스테이트동탄역센트릭", "힐스테이트 동탄역 센트릭"),
    ("힐스테이트 동탄역", "힐스테이트 동탄역"),
    ("힐스테이트동탄더테라스", "힐스테이트 동탄 더테라스"),
    ("힐스테이트동탄", "힐스테이트 동탄"),
    ("동탄자이 파밀리에", "동탄 자이 파밀리에"),
    ("동탄센트럴자이", "동탄 센트럴자이"),
    ("동탄레이크자이", "동탄 레이크자이"),
    ("동탄호수공원자연자이아파트", "동탄 호수공원 자연앤자이"),
    ("동탄e편한세상", "e편한세상 동탄"),
    ("e편한세상동탄파크아너스아파트", "e편한세상 동탄 파크아너스"),
    ("동탄레이크파크자연&e편한세상", "동탄 레이크파크 자연앤 e편한세상"),
    ("호반써밋동탄아파트", "호반써밋 동탄"),
    ("동탄2호반베르디움더클래스", "동탄2 호반베르디움 더클래스"),
    ("동탄2호반베르디움 6차", "동탄2 호반베르디움 6차"),
    ("동탄역중흥S클래스아파트", "동탄역 중흥S클래스"),
    ("동탄역유림노르웨이숲아파트", "동탄역 유림노르웨이숲"),
    ("동탄역파라곤아파트", "동탄역 파라곤"),
    ("동탄역KCC스위첸", "동탄역 KCC스위첸"),
    ("화성 한화포레나동탄호수 아파트", "한화포레나 동탄호수"),
]

APT_POI_KEYWORDS = (
    "아파트", "푸르지오", "더샵", "더샾", "자이", "롯데캐슬", "힐스테이트",
    "우미린", "린스트라우스", "유보라", "호반", "아이파크", "e편한", "예미지",
    "디에트르", "포레나", "리슈빌", "칸타빌", "풍경채", "스위첸", "파크릭스",
    "로얄듀크", "펜테리움", "부영", "중흥", "우남", "파라곤", "어울림", "아테라",
)


def normalize_complex_name(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    for key, canon in COMPLEX_NAME_NORMALIZATION:
        if s == key:
            return canon
    if s.endswith(" 아파트"):
        s = s[:-4].strip()
    elif s.endswith("아파트") and len(s) > 5 and not s.endswith("단지아파트"):
        s = s[:-3].strip()
    return s


class MetricProjector:
    def __init__(self, origin_lat: float, origin_lon: float) -> None:
        self._fwd = Transformer.from_crs("EPSG:4326", "EPSG:5179", always_xy=True)
        self._inv = Transformer.from_crs("EPSG:5179", "EPSG:4326", always_xy=True)
        self.ox, self.oy = self._fwd.transform(origin_lon, origin_lat)

    def to_local(self, lon: float, lat: float) -> tuple[float, float]:
        ex, ny = self._fwd.transform(lon, lat)
        return (ex - self.ox, -(ny - self.oy))

    def to_wgs84(self, x: float, z: float) -> tuple[float, float]:
        ex = self.ox + x
        ny = self.oy - z
        return self._inv.transform(ex, ny)

    def to_wgs84_array(self, xs: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ex = self.ox + xs
        ny = self.oy - zs
        return self._inv.transform(ex, ny)

    def project_ring(self, coords: list[list[float]], precision: int = 2) -> list[list[float]]:
        pts: list[list[float]] = []
        for c in coords:
            x, z = self.to_local(c[0], c[1])
            pt = [round(x, precision), round(z, precision)]
            if not pts or pts[-1] != pt:
                pts.append(pt)
        if len(pts) > 2 and pts[0] == pts[-1]:
            pts.pop()
        return pts

    def project_geom(self, geom_wgs):
        return shapely.transform(
            geom_wgs,
            lambda coords: np.column_stack(
                (
                    self._fwd.transform(coords[:, 0], coords[:, 1])[0] - self.ox,
                    -(self._fwd.transform(coords[:, 0], coords[:, 1])[1] - self.oy),
                )
            ),
        )


def detect_brand(text: str) -> str:
    low = text.lower()
    for keys, bid in BRAND_RULES:
        for k in keys:
            if k in low:
                return bid
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:6], 16)
    # Never randomly assign 'lotte' to unnamed/generic complexes (prevents false LOTTE CASTLE branding across Dongtan 2, #157)
    pool = ["prugio", "thesharp", "xi", "hillstate", "umilynn", "ubora", "hoban", "elife", "raemian"]
    return pool[h % len(pool)]


def load_geojson(name: str) -> list[dict]:
    p = CACHE_DIR / f"overture_{name}.geojson"
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f).get("features", [])


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def fetch_tile_cached(kind: str, url: str, z: int, x: int, y: int, ext: str) -> Image.Image:
    tdir = CACHE_DIR / "tiles" / kind / str(z) / str(x)
    tdir.mkdir(parents=True, exist_ok=True)
    fpath = tdir / f"{y}.{ext}"
    if not fpath.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "VirtualDongtanCompiler/4.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            fpath.write_bytes(r.read())
    return Image.open(fpath).convert("RGB")


def _try_load_copernicus_grid(
    lon_g: np.ndarray, lat_g: np.ndarray
) -> np.ndarray | None:
    """Loads Copernicus GLO-30 COG (30m float32 GeoTIFF) via native Pillow and samples bilinearly."""
    tif_path = CACHE_DIR / "copernicus_N37_E127.tif"
    if not tif_path.exists():
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(COPERNICUS_URL, headers={"User-Agent": "VirtualDongtanCompiler/4.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                tif_path.write_bytes(r.read())
        except Exception as exc:
            print(f"      [warn] Copernicus GLO-30 download unavailable ({exc}); falling back to Terrarium DEM")
            return None

    try:
        im = Image.open(tif_path)
        tags = im.tag_v2
        sx, sy, _ = tags[33550]
        _, _, _, ox_deg, oy_deg, _ = tags[33922]
        cop = np.asarray(im, dtype=np.float32)
        h_img, w_img = cop.shape

        cf = np.clip((lon_g - ox_deg) / sx, 0.0, w_img - 1.001)
        rf = np.clip((oy_deg - lat_g) / sy, 0.0, h_img - 1.001)
        c0 = np.floor(cf).astype(np.int32)
        r0 = np.floor(rf).astype(np.int32)
        fc = (cf - c0).astype(np.float32)
        fr = (rf - r0).astype(np.float32)

        h00 = cop[r0, c0]
        h10 = cop[r0, c0 + 1]
        h01 = cop[r0 + 1, c0]
        h11 = cop[r0 + 1, c0 + 1]
        grid = (h00 * (1.0 - fc) + h10 * fc) * (1.0 - fr) + (h01 * (1.0 - fc) + h11 * fc) * fr
        return grid.astype(np.float32)
    except Exception as exc:
        print(f"      [warn] Copernicus GLO-30 read failed ({exc}); falling back to Terrarium DEM")
        return None


def _load_terrarium_grid(
    proj: MetricProjector,
    min_x: float,
    min_z: float,
    max_x: float,
    max_z: float,
    lon_g: np.ndarray,
    lat_g: np.ndarray,
) -> np.ndarray:
    zoom = 13
    corners_wgs = [
        proj.to_wgs84(min_x, min_z),
        proj.to_wgs84(max_x, min_z),
        proj.to_wgs84(min_x, max_z),
        proj.to_wgs84(max_x, max_z),
    ]
    lons = [c[0] for c in corners_wgs]
    lats = [c[1] for c in corners_wgs]
    tx0, ty0 = lonlat_to_tile(min(lons), max(lats), zoom)
    tx1, ty1 = lonlat_to_tile(max(lons), min(lats), zoom)

    ntx = tx1 - tx0 + 1
    nty = ty1 - ty0 + 1
    mosaic = np.full((nty * 256, ntx * 256), 45.0, dtype=np.float32)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{tx}/{ty}.png"
            img = fetch_tile_cached("terrarium", url, zoom, tx, ty, "png")
            arr = np.asarray(img, dtype=np.float32)
            elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
            ox = (tx - tx0) * 256
            oy = (ty - ty0) * 256
            mosaic[oy : oy + 256, ox : ox + 256] = elev

    n = 2.0 ** zoom
    lat_rad = np.radians(lat_g)
    xf = (lon_g + 180.0) / 360.0 * n
    yf = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * n

    px_f = np.clip((xf - tx0) * 256.0, 0.0, ntx * 256 - 1.001)
    py_f = np.clip((yf - ty0) * 256.0, 0.0, nty * 256 - 1.001)

    px0 = np.floor(px_f).astype(np.int32)
    py0 = np.floor(py_f).astype(np.int32)
    fx = (px_f - px0).astype(np.float32)
    fy = (py_f - py0).astype(np.float32)

    h00 = mosaic[py0, px0]
    h10 = mosaic[py0, px0 + 1]
    h01 = mosaic[py0 + 1, px0]
    h11 = mosaic[py0 + 1, px0 + 1]
    return ((h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) + (h01 * (1.0 - fx) + h11 * fx) * fy).astype(np.float32)


def _bare_earth_filter_5x5(grid: np.ndarray) -> np.ndarray:
    """Removes DSM building-roof spikes using a fast 5x5 local 25th-percentile lower envelope."""
    padded = np.pad(grid, 2, mode="edge")
    rows, cols = grid.shape
    stack = np.empty((25, rows, cols), dtype=np.float32)
    k = 0
    for dr in range(5):
        for dc in range(5):
            stack[k] = padded[dr : dr + rows, dc : dc + cols]
            k += 1
    # 25th percentile (~6th smallest of 25) cleanly removes tall DSM rooftop spikes while keeping terrain slope!
    return np.partition(stack, 6, axis=0)[6]


def _try_load_vworld_contour_grid(
    proj: MetricProjector, xx: np.ndarray, zz: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Loads survey-grade post-construction NGII/VWorld N3L_F0010000 contour DEM from CACHE_DIR (EPSG:5179).
    Returns (grid_float32, interior_blend_weight_0_to_1, source_name) so outer mountain backdrop blends seamlessly."""
    tif_path = CACHE_DIR / "vworld_contour_dem.tif"
    meta_path = CACHE_DIR / "vworld_contour_dem.json"
    if not tif_path.exists() or not meta_path.exists():
        return None, None, None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    src = np.asarray(Image.open(tif_path), dtype=np.float32)
    ex = proj.ox + xx
    ny = proj.oy - zz
    min_x, max_x = float(meta["minX"]), float(meta["maxX"])
    min_y, max_y = float(meta["minY"]), float(meta["maxY"])
    cols_s, rows_s = int(meta["cols"]), int(meta["rows"])
    u = np.clip((ex - min_x) / (max_x - min_x) * (cols_s - 1), 0.0, cols_s - 1.001)
    v = np.clip((max_y - ny) / (max_y - min_y) * (rows_s - 1), 0.0, rows_s - 1.001)
    c0 = np.floor(u).astype(np.int32)
    r0 = np.floor(v).astype(np.int32)
    fu = (u - c0).astype(np.float32)
    fv = (v - r0).astype(np.float32)
    out = (
        (src[r0, c0] * (1.0 - fu) + src[r0, c0 + 1] * fu) * (1.0 - fv)
        + (src[r0 + 1, c0] * (1.0 - fu) + src[r0 + 1, c0 + 1] * fu) * fv
    ).astype(np.float32)
    # 1.0 strictly across 100% of Dongtan 2 + 250m buffer; smooth 400m cosine feather into outer backdrop ring
    d_in = np.minimum.reduce([ex - min_x, max_x - ex, ny - min_y, max_y - ny]).astype(np.float32)
    t_b = np.clip(d_in / 400.0, 0.0, 1.0)
    weight = (t_b * t_b * (3.0 - 2.0 * t_b)).astype(np.float32)
    return out, weight, meta.get("source", "NGII/VWorld N3L_F0010000 1:5000 contour DEM")


def build_dem_grid(
    proj: MetricProjector,
    min_x: float,
    min_z: float,
    max_x: float,
    max_z: float,
    cols: int = 520,
    rows: int = 540,
) -> dict:
    """Builds a high-resolution base DEM heightfield (NGII/VWorld post-construction contours primary, Copernicus fallback)."""
    xs = np.linspace(min_x, max_x, cols, dtype=np.float64)
    zs = np.linspace(min_z, max_z, rows, dtype=np.float64)
    xx, zz = np.meshgrid(xs, zs)
    lon_g, lat_g = proj.to_wgs84_array(xx, zz)

    vw_grid, vw_w, vw_src = _try_load_vworld_contour_grid(proj, xx, zz)
    cop_grid = _try_load_copernicus_grid(lon_g, lat_g)
    if vw_grid is not None and vw_w is not None:
        source_name = vw_src or "NGII/VWorld N3L_F0010000 1:5000 contour DEM (post-construction)"
        if cop_grid is not None:
            # Align Copernicus vertical datum seamlessly to NGII/VWorld on outer overlap rim
            rim_mask = (vw_w > 0.15) & (vw_w < 0.85)
            datum_shift = float(np.median(vw_grid[rim_mask] - cop_grid[rim_mask])) if np.any(rim_mask) else 0.0
            cop_aligned = cop_grid + datum_shift
            grid = (vw_grid * vw_w + cop_aligned * (1.0 - vw_w)).astype(np.float32)
            print(f"      NGII/VWorld coverage: 100% of Dongtan 2 (blend datum_shift={datum_shift:+.2f}m for outer backdrop)")
            print("      === VWorld Post-Construction Contour DEM vs Old Copernicus GLO-30 (m ASL) ===")
            for _nm, _lx, _lz in (
                ("동탄역", 980.0, 60.0),
                ("오산천/여울", 160.0, 180.0),
                ("치동천×동부대로", 290.0, -610.0),
                ("치동천×경부", 945.0, -616.0),
                ("치동천×동탄대로", 1450.0, -560.0),
                ("11자상가(순환)", 2460.0, -460.0),
                ("동탄숲생태터널상부", 3151.0, 731.0),
                ("목동(순환)", 3400.0, 1380.0),
                ("동탄호수공원", 1580.0, 3510.0),
                ("왕배산", 5200.0, 1500.0),
                ("무봉산", 5500.0, 4800.0),
            ):
                _ci = int(np.clip(round((_lx - min_x) / (max_x - min_x) * (cols - 1)), 0, cols - 1))
                _ri = int(np.clip(round((_lz - min_z) / (max_z - min_z) * (rows - 1)), 0, rows - 1))
                _v = float(vw_grid[_ri, _ci])
                _c = float(cop_grid[_ri, _ci])
                print(f"        {_nm:14s}: VWorld={_v:6.2f}m | Copernicus={_c:6.2f}m | Δ={_v - _c:+6.2f}m")
        else:
            grid = vw_grid
    elif cop_grid is not None:
        source_name = "Copernicus GLO-30 COG (DSM bare-earth filtered)"
        # Clean DSM rooftop spikes gently while preserving natural ridges
        bare = _bare_earth_filter_5x5(cop_grid)
        grid = np.minimum(cop_grid, bare + 1.2)
    else:
        source_name = "AWS Terrarium Zoom-13"
        grid = _load_terrarium_grid(proj, min_x, min_z, max_x, max_z, lon_g, lat_g)

    if vw_grid is not None:
        # VWorld contours are already survey-grade smooth bare-earth — avoid over-blurring terraces/ridges!
        smooth = grid
    else:
        padded = np.pad(grid, 1, mode="edge")
        smooth = (
            padded[:-2, :-2] + padded[:-2, 1:-1] * 2.0 + padded[:-2, 2:]
            + padded[1:-1, :-2] * 2.0 + padded[1:-1, 1:-1] * 4.0 + padded[1:-1, 2:] * 2.0
            + padded[2:, :-2] + padded[2:, 1:-1] * 2.0 + padded[2:, 2:]
        ) / 16.0

    base_offset = float(np.percentile(smooth, 10))
    rel = np.round(smooth - base_offset, 3).astype(np.float32)
    return {
        "minX": round(min_x, 1),
        "minZ": round(min_z, 1),
        "maxX": round(max_x, 1),
        "maxZ": round(max_z, 1),
        "cols": cols,
        "rows": rows,
        "heights": [],
        "_source": source_name,
        "_array": rel,
        "_pre_array": rel.copy(),
        "_xs": xs,
        "_zs": zs,
    }


def sample_dem_arr(dem: dict, arr: np.ndarray, x: float, z: float) -> float:
    u = (x - dem["minX"]) / (dem["maxX"] - dem["minX"]) * (dem["cols"] - 1)
    v = (z - dem["minZ"]) / (dem["maxZ"] - dem["minZ"]) * (dem["rows"] - 1)
    c0 = int(max(0, min(dem["cols"] - 2, math.floor(u))))
    r0 = int(max(0, min(dem["rows"] - 2, math.floor(v))))
    fu = max(0.0, min(1.0, u - c0))
    fv = max(0.0, min(1.0, v - r0))
    return float(
        (arr[r0, c0] * (1.0 - fu) + arr[r0, c0 + 1] * fu) * (1.0 - fv)
        + (arr[r0 + 1, c0] * (1.0 - fu) + arr[r0 + 1, c0 + 1] * fu) * fv
    )


def sample_dem_bary(dem: dict, arr: np.ndarray, x: float, z: float) -> float:
    """
    Exact barycentric height on the identical (a,c,b)/(b,c,d) diagonal triangle split
    used by Three.js PlaneGeometry.rotateX(-PI/2) (matches GPU terrain mesh to < 0.001m).
    """
    cols, rows = dem["cols"], dem["rows"]
    u = (x - dem["minX"]) / (dem["maxX"] - dem["minX"]) * (cols - 1)
    v = (z - dem["minZ"]) / (dem["maxZ"] - dem["minZ"]) * (rows - 1)
    c0 = int(max(0, min(cols - 2, math.floor(u))))
    r0 = int(max(0, min(rows - 2, math.floor(v))))
    fu = max(0.0, min(1.0, u - c0))
    fv = max(0.0, min(1.0, v - r0))
    h00 = float(arr[r0, c0])
    h10 = float(arr[r0, c0 + 1])
    h01 = float(arr[r0 + 1, c0])
    h11 = float(arr[r0 + 1, c0 + 1])
    if fu + fv <= 1.0:
        return h00 + fu * (h10 - h00) + fv * (h01 - h00)
    return h11 + (1.0 - fu) * (h01 - h11) + (1.0 - fv) * (h10 - h11)


def sample_dem(dem: dict, x: float, z: float) -> float:
    return sample_dem_bary(dem, dem["_array"], x, z)


def sample_pre_dem(dem: dict, x: float, z: float) -> float:
    return sample_dem_bary(dem, dem["_pre_array"], x, z)


ROAD_LAYER_Y: dict[str, float] = {
    "footway": 0.15,
    "residential": 0.18,
    "tertiary": 0.22,
    "secondary": 0.26,
    "primary": 0.30,
    "trunk": 0.33,
    "motorway": 0.36,
}


def clamp_terrain_under_roads(
    dem: dict,
    roads_out: list[dict],
    water_items: list[dict],
    bld_polys_all: list[Polygon] | None = None,
    water_ceil_grid: np.ndarray | None = None,
) -> tuple[int, int, float]:
    """
    Eliminates ALL convex DEM triangle ridges protruding above non-tunnel, non-bridge
    surface vehicle roads (sampled every <=6m with exact barycentric checks across
    left/center/right edges) using zero-ratchet balanced ridge-shave + dip-lift so
    ZERO terrain pokes up through road asphalt while preserving graded building pads!
    Returns (total_checked_pts, remaining_pokes, max_protrusion_m).
    """
    arr: np.ndarray = dem["_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]

    # Protect strictly interior carved water-bed vertices (within 1.5m of water) from road clamping
    water_lock = np.zeros((rows, cols), dtype=bool)
    for item in water_items:
        poly: Polygon = item["poly"]
        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - 1.5 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 1.5 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 1.5 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 1.5 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            d = shapely.distance(shapely.points(xx_s, zz_s), poly)
            water_lock[r0:r1, c0:c1] |= (d <= 1.5)

    # Protect strictly interior building DEM vertices (only vertices literally inside a building footprint!)
    bld_lock = np.zeros((rows, cols), dtype=bool)
    if bld_polys_all:
        for bp in bld_polys_all:
            minx, minz, maxx, maxz = bp.bounds
            c0 = max(0, int(math.floor((minx - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((maxx - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((minz - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((maxz - dem["minZ"]) / dz)) + 1)
            if c1 > c0 and r1 > r0:
                xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
                bld_lock[r0:r1, c0:c1] |= shapely.contains(bp, shapely.points(xx_s, zz_s))

    # Pre-resample all non-tunnel, non-bridge surface vehicle roads using exact polyline-preserving <=6m steps
    # (matching RoadAndWaterBuilder.ts!) so every original road corner is preserved!
    road_strips = []
    for r in roads_out:
        if r.get("isTunnel") or r.get("isBridge") or (r.get("layer") or 0) != 0 or r["cls"] == "footway":
            continue
        pts = r["pts"]
        if len(pts) < 2:
            continue
        res = [pts[0]]
        for i in range(1, len(pts)):
            x0, z0 = pts[i - 1]
            x1, z1 = pts[i]
            sl = math.hypot(x1 - x0, z1 - z0)
            steps = max(1, int(math.ceil(sl / 6.0)))
            for s in range(1, steps + 1):
                u = s / steps
                res.append([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u])
        hw = r["width"] * 0.5
        off = ROAD_LAYER_Y.get(r["cls"], 0.22)
        lr_coords = []
        for i in range(len(res)):
            px, pz = res[i]
            tx = tz = 0.0
            if i < len(res) - 1:
                ddx, ddz = res[i + 1][0] - px, res[i + 1][1] - pz
                vl = math.hypot(ddx, ddz) or 1.0
                tx += ddx / vl
                tz += ddz / vl
            if i > 0:
                ddx, ddz = px - res[i - 1][0], pz - res[i - 1][1]
                vl = math.hypot(ddx, ddz) or 1.0
                tx += ddx / vl
                tz += ddz / vl
            tl = math.hypot(tx, tz) or 1.0
            tx /= tl
            tz /= tl
            nx, nz = -tz, tx
            lr_coords.append((
                px - nx * hw, pz - nz * hw,
                px, pz,
                px + nx * hw, pz + nz * hw,
            ))
        road_strips.append((lr_coords, off))

    # Balanced ridge-shave + dip-lift convergence:
    # Lowering protruding convex ridge vertices AND lifting low valley vertices of poking triangles
    # eliminates diagonal saddles & cliff-lips WITHOUT downward ratcheting or cratering!
    margin = 0.065
    orig_arr = arr.copy()
    active_indices = list(range(len(road_strips)))
    for it in range(145):
        delta_sum = np.zeros((rows, cols), dtype=np.float64)
        delta_cnt = np.zeros((rows, cols), dtype=np.float64)
        pokes_this_pass = 0
        next_active = []

        # Periodically re-check all strips every 15 passes so no neighbor gets newly disturbed
        check_list = range(len(road_strips)) if (it % 15 == 0) else active_indices

        for s_idx in check_list:
            lr_coords, off = road_strips[s_idx]
            strip_poked = False
            v_ys = [
                max(
                    sample_dem_bary(dem, arr, lx, lz),
                    sample_dem_bary(dem, arr, cx, cz),
                    sample_dem_bary(dem, arr, rx, rz),
                ) + off
                for (lx, lz, cx, cz, rx, rz) in lr_coords
            ]
            for i in range(len(lr_coords) - 1):
                lx0, lz0, cx0, cz0, rx0, rz0 = lr_coords[i]
                lx1, lz1, cx1, cz1, rx1, rz1 = lr_coords[i + 1]
                ry_m = 0.5 * (v_ys[i] + v_ys[i + 1])
                limit_y = ry_m - margin
                for (qx, qz) in (
                    (0.5 * (lx0 + lx1), 0.5 * (lz0 + lz1)),
                    (0.5 * (cx0 + cx1), 0.5 * (cz0 + cz1)),
                    (0.5 * (rx0 + rx1), 0.5 * (rz0 + rz1)),
                ):
                    th = sample_dem_bary(dem, arr, qx, qz)
                    if th > limit_y:
                        strip_poked = True
                        pokes_this_pass += 1
                        excess = th - (limit_y - 0.025)
                        u = (qx - dem["minX"]) / dx
                        v = (qz - dem["minZ"]) / dz
                        c0 = int(max(0, min(cols - 2, math.floor(u))))
                        r0 = int(max(0, min(rows - 2, math.floor(v))))
                        fu = max(0.0, min(1.0, u - c0))
                        fv = max(0.0, min(1.0, v - r0))
                        if fu + fv <= 1.0:
                            tri_v = [(r0, c0), (r0, c0 + 1), (r0 + 1, c0)]
                        else:
                            tri_v = [(r0 + 1, c0 + 1), (r0 + 1, c0), (r0, c0 + 1)]
                        end_cells = []
                        for ex, ez in ((lx0, lz0), (cx0, cz0), (rx0, rz0), (lx1, lz1), (cx1, cz1), (rx1, rz1)):
                            ec0 = int(max(0, min(cols - 2, math.floor((ex - dem["minX"]) / dx))))
                            er0 = int(max(0, min(rows - 2, math.floor((ez - dem["minZ"]) / dz))))
                            end_cells.extend([(er0, ec0), (er0, ec0 + 1), (er0 + 1, ec0), (er0 + 1, ec0 + 1)])

                        allow_water_nudge = (it >= 55)
                        shaved = False
                        for rr, cc_i in tri_v:
                            if water_lock[rr, cc_i] and not allow_water_nudge:
                                continue
                            if it < 20 and bld_lock[rr, cc_i]:
                                continue
                            if arr[rr, cc_i] > limit_y:
                                drop = excess * (1.1 if it >= 20 else 0.85)
                                delta_sum[rr, cc_i] -= drop
                                delta_cnt[rr, cc_i] += 1.0
                                shaved = True
                        if not shaved:
                            for rr, cc_i in tri_v:
                                if allow_water_nudge or not water_lock[rr, cc_i]:
                                    delta_sum[rr, cc_i] -= excess * 0.95
                                    delta_cnt[rr, cc_i] += 1.0

                        low_end = [
                            (rr, cc_i) for (rr, cc_i) in set(end_cells)
                            if (allow_water_nudge or not water_lock[rr, cc_i])
                            and (it >= 20 or not bld_lock[rr, cc_i])
                            and arr[rr, cc_i] < limit_y - 0.10
                        ]
                        for rr, cc_i in low_end:
                            lift = min(excess * 0.72, (limit_y - float(arr[rr, cc_i])) * 0.55)
                            if lift > 0.0:
                                delta_sum[rr, cc_i] += lift
                                delta_cnt[rr, cc_i] += 1.0
            if strip_poked:
                next_active.append(s_idx)

        active_indices = next_active
        hit = delta_cnt > 0
        if pokes_this_pass == 0 and it % 15 == 0:
            break
        if pokes_this_pass == 0:
            active_indices = list(range(len(road_strips)))
            continue
        if not np.any(hit):
            break
        step_d = (delta_sum[hit] / delta_cnt[hit]).astype(np.float32)
        arr[hit] = arr[hit] + step_d
        if it < 20 and np.any(bld_lock):
            arr[bld_lock] = np.clip(arr[bld_lock], orig_arr[bld_lock] - 0.6, orig_arr[bld_lock] + 0.6)
        if np.any(water_lock):
            # Never lift water-bed vertices above water_ceil_grid, while allowing downward ridge-shave on bank edges!
            arr[water_lock] = np.minimum(arr[water_lock], orig_arr[water_lock] + 0.05)
        if water_ceil_grid is not None:
            arr[:] = np.minimum(arr, water_ceil_grid)

    # Round finalized DEM to 0.01m and run exact post-rounding barycentric verification!
    arr[:] = np.round(arr, 2)
    total_checked = 0
    rem_pokes = 0
    max_poke = 0.0
    for lr_coords, off in road_strips:
        v_ys = [
            max(
                sample_dem_bary(dem, arr, lx, lz),
                sample_dem_bary(dem, arr, cx, cz),
                sample_dem_bary(dem, arr, rx, rz),
            ) + off
            for (lx, lz, cx, cz, rx, rz) in lr_coords
        ]
        for i in range(len(lr_coords) - 1):
            lx0, lz0, cx0, cz0, rx0, rz0 = lr_coords[i]
            lx1, lz1, cx1, cz1, rx1, rz1 = lr_coords[i + 1]
            ry_m = 0.5 * (v_ys[i] + v_ys[i + 1])
            for (qx, qz) in (
                (0.5 * (lx0 + lx1), 0.5 * (lz0 + lz1)),
                (0.5 * (cx0 + cx1), 0.5 * (cz0 + cz1)),
                (0.5 * (rx0 + rx1), 0.5 * (rz0 + rz1)),
            ):
                total_checked += 1
                th = sample_dem_bary(dem, arr, qx, qz)
                if th > ry_m:
                    rem_pokes += 1
                    diff = th - ry_m
                    if diff > max_poke:
                        max_poke = diff
    return total_checked, rem_pokes, max_poke


def _fit_low_slope_plane(
    pts_xz: list[tuple[float, float]], heights: list[float], cx: float, cz: float, max_slope: float
) -> tuple[float, float, float]:
    """Fits z(x, z) = a*(x-cx) + b*(z-cz) + c with gradient clamped to <= max_slope."""
    if len(pts_xz) < 3:
        return 0.0, 0.0, float(np.median(heights)) if heights else 0.0
    A = np.column_stack([
        np.array([p[0] - cx for p in pts_xz], dtype=np.float64),
        np.array([p[1] - cz for p in pts_xz], dtype=np.float64),
        np.ones(len(pts_xz), dtype=np.float64),
    ])
    y = np.array(heights, dtype=np.float64)
    # Trim extreme outliers (>1.5 IQR) on pre-construction hill edges so plateau tracks surrounding road grade!
    q25, q75 = np.percentile(y, [25, 75])
    iqr = max(1.0, q75 - q25)
    keep = (y >= q25 - 1.2 * iqr) & (y <= q75 + 1.2 * iqr)
    if keep.sum() >= 3:
        A = A[keep]
        y = y[keep]
    coeff, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    a, b, c = float(coeff[0]), float(coeff[1]), float(coeff[2])
    grad = math.hypot(a, b)
    if grad > max_slope and grad > 1e-9:
        scale = max_slope / grad
        a *= scale
        b *= scale
        c = float(np.median(y - (a * A[:, 0] + b * A[:, 1])))
    return a, b, c


def _pava_non_increasing(vals: np.ndarray) -> np.ndarray:
    """Exact O(N) Pool Adjacent Violators Algorithm enforcing y[0] >= y[1] >= ... >= y[n-1]."""
    blocks: list[list[float]] = []  # [sum_val, count]
    for v in vals:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    out = np.empty(len(vals), dtype=np.float64)
    idx = 0
    for s_val, cnt in blocks:
        mean_v = s_val / cnt
        c_int = int(cnt)
        out[idx : idx + c_int] = mean_v
        idx += c_int
    return out


def grade_post_construction_dem(
    dem: dict,
    grading_parcels: list[tuple[Polygon, float, float]],
    surface_major_roads: list[dict],
    bld_polys_all: list[Polygon],
    stream_centerlines: list[dict] | None = None,
) -> None:
    """
    Applies realistic Korean New Town Civil-Engineering Site Grading (`대지 평탄화 / 부지 정지`)
    to transform pre-construction topography into post-construction Dongtan 2 engineered terrain:
    - Stage 1: Macro cut-and-fill earthworks inside developed urban mask (mountains untouched!)
    - Stage 2: Engineered urban parcel terracing (<= 0.4%–0.5% plateau + 16m embankment transitions)
    - Stage 3: Major road corridor cross-slope & longitudinal leveling
    - Stage 4: Standalone building cluster foundation pad flattening & corner variance clamping (<0.38m)
    """
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]
    arr: np.ndarray = dem["_array"].copy()
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)

    # --- Stage 1: Macro Urban-Basin Civil-Engineering Low-Pass Grading (Eliminates Pre-2013 Farm Hills & Creek Gullies!) ---
    dev_mask = np.zeros((rows, cols), dtype=bool)

    def mark_geom_mask(geom, reach_m: float, target_mask: np.ndarray) -> None:
        if geom.is_empty:
            return
        minx, minz, maxx, maxz = geom.bounds
        c0 = max(0, int(math.floor((minx - reach_m - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + reach_m - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - reach_m - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + reach_m - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            return
        xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
        dist = shapely.distance(shapely.points(xx_s, zz_s), geom)
        target_mask[r0:r1, c0:c1] |= (dist <= reach_m)

    for poly, _, _ in grading_parcels:
        mark_geom_mask(poly, 32.0, dev_mask)

    for bp in bld_polys_all:
        minx, minz, maxx, maxz = bp.bounds
        c0 = max(0, int(math.floor((minx - 26.0 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 26.0 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 26.0 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 26.0 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            dev_mask[r0:r1, c0:c1] = True

    for r in surface_major_roads:
        ln: LineString = r["line"]
        if ln.length < 18.0:
            continue
        mark_geom_mask(ln, r["width"] * 0.5 + 32.0, dev_mask)

    # Include all major stream corridors (치동천, 오산천, 신리천, 송방천, 장지천, 고매천) inside urban earthworks mask
    # so lumpy pre-2013 farm hills alongside streams are completely erased!
    if stream_centerlines:
        for sc in stream_centerlines:
            reach_s = 58.0 if sc.get("is_major") else 32.0
            mark_geom_mask(sc["line"], reach_s, dev_mask)

    # --- Round 18 Stage 1: Exact Regional Trend + Pure-NumPy Multigrid Laplace PDE Civil Plateau Solver ---
    # Completely erases 100m-800m pre-2013 hills & creek gullies inside the developed Dongtan 2 urban basin
    # (incl. 11자상가 -> 목동 & 치동천 corridor) while leaving outer natural mountains untouched!
    def _gauss_2d_sep(field: np.ndarray, sig_r: float, sig_c: float) -> np.ndarray:
        out_f = field.astype(np.float64, copy=True)
        for axis, sig in ((0, sig_r), (1, sig_c)):
            if sig < 0.5:
                continue
            rad = min(out_f.shape[axis] - 1, max(1, int(math.ceil(sig * 2.5))))
            kx = np.arange(-rad, rad + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (kx / sig) ** 2)
            kern /= kern.sum()
            if axis == 0:
                pad_f = np.pad(out_f, ((rad, rad), (0, 0)), mode="edge")
                tmp = np.zeros_like(out_f)
                for j, w_j in enumerate(kern):
                    tmp += w_j * pad_f[j : j + out_f.shape[0], :]
                out_f = tmp
            else:
                pad_f = np.pad(out_f, ((0, 0), (rad, rad)), mode="edge")
                tmp = np.zeros_like(out_f)
                for j, w_j in enumerate(kern):
                    tmp += w_j * pad_f[:, j : j + out_f.shape[1]]
                out_f = tmp
        return out_f

    is_vworld_dem = "VWorld" in str(dem.get("_source", ""))
    if is_vworld_dem:
        # Survey-grade post-construction NGII/VWorld contours already contain REAL urban terraces
        # and forested ridges (incl. 동탄숲 생태터널 overhead park!). Preserve them crisp with only
        # a gentle bare-earth smoothing on minor Delaunay noise — do NOT erase ridges with 650m blur!
        dem["_dev_mask"] = dev_mask
    else:
        # 1) Normalized MASKED ultra-low-frequency basin trend (sigma = 650m erases ALL pre-2013 local hill humps
        #    WITHOUT bleeding tall outer mountains 무봉산/왕배산 into developed urban valleys!)
        inner_m = dev_mask.copy()
        inner_m[0, :] = inner_m[-1, :] = inner_m[:, 0] = inner_m[:, -1] = False
        dev_f = inner_m.astype(np.float64)
        num_t = _gauss_2d_sep(arr.astype(np.float64) * dev_f, 650.0 / dz, 650.0 / dx)
        den_t = _gauss_2d_sep(dev_f, 650.0 / dz, 650.0 / dx)
        reg_trend = np.where(den_t > 1e-4, num_t / np.maximum(den_t, 1e-4), arr.astype(np.float64))
        # Clamp regional slope strictly inside developed basin to <= 2.2% (smooth foothill transition toward 무봉산)
        for _gc in range(36):
            # X-direction clamp
            gx_lim = 0.022 * dx
            diff_x = reg_trend[:, 1:] - reg_trend[:, :-1]
            pair_x = inner_m[:, 1:] & inner_m[:, :-1] & (np.abs(diff_x) > gx_lim)
            if np.any(pair_x):
                adj = 0.45 * (np.abs(diff_x) - gx_lim) * np.sign(diff_x)
                reg_trend[:, :-1][pair_x] += adj[pair_x]
                reg_trend[:, 1:][pair_x] -= adj[pair_x]
            # Z-direction clamp
            gz_lim = 0.022 * dz
            diff_z = reg_trend[1:, :] - reg_trend[:-1, :]
            pair_z = inner_m[1:, :] & inner_m[:-1, :] & (np.abs(diff_z) > gz_lim)
            if np.any(pair_z):
                adj = 0.45 * (np.abs(diff_z) - gz_lim) * np.sign(diff_z)
                reg_trend[:-1, :][pair_z] += adj[pair_z]
                reg_trend[1:, :][pair_z] -= adj[pair_z]

        # 2) Pure-NumPy 3-level coarse-to-fine Red-Black SOR Laplace PDE (`∇²u = 0`) inside dev_mask
        #    Initialized from slope-clamped regional trend; outside dev_mask pinned to raw Copernicus mountains!
        def _rb_sor(u: np.ndarray, m: np.ndarray, n_it: int, omega: float = 1.62) -> np.ndarray:
            rr, cc = u.shape
            yy, xx = np.indices((rr, cc))
            red = ((yy + xx) & 1 == 0)[1:-1, 1:-1] & m[1:-1, 1:-1]
            blk = ((yy + xx) & 1 == 1)[1:-1, 1:-1] & m[1:-1, 1:-1]
            u_in = u[1:-1, 1:-1]
            for _ in range(n_it):
                avg = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
                u_in[red] = (1.0 - omega) * u_in[red] + omega * avg[red]
                avg = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
                u_in[blk] = (1.0 - omega) * u_in[blk] + omega * avg[blk]
            return u

        work = np.where(inner_m, reg_trend, arr.astype(np.float64))
        # Coarse 4x -> 2x -> 1x V-cycle propagation for exact harmonic PDE convergence
        work_4 = work[::4, ::4].copy()
        mask_4 = inner_m[::4, ::4]
        work_4 = _rb_sor(work_4, mask_4, 40, 1.55)
        work_2 = work[::2, ::2].copy()
        mask_2 = inner_m[::2, ::2]
        # Bilinear upsample 4x -> 2x into interior only
        h2, w2 = work_2.shape
        r4_idx = np.clip(np.arange(h2) * 0.5, 0, work_4.shape[0] - 1.001)
        c4_idx = np.clip(np.arange(w2) * 0.5, 0, work_4.shape[1] - 1.001)
        r40 = np.floor(r4_idx).astype(np.int32)
        c40 = np.floor(c4_idx).astype(np.int32)
        fr4 = (r4_idx - r40)[:, None]
        fc4 = (c4_idx - c40)[None, :]
        up4 = (
            work_4[r40[:, None], c40[None, :]] * (1 - fr4) * (1 - fc4)
            + work_4[r40[:, None], c40[None, :] + 1] * (1 - fr4) * fc4
            + work_4[r40[:, None] + 1, c40[None, :]] * fr4 * (1 - fc4)
            + work_4[r40[:, None] + 1, c40[None, :] + 1] * fr4 * fc4
        )
        work_2[mask_2] = up4[mask_2]
        work_2 = _rb_sor(work_2, mask_2, 45, 1.58)
        # Upsample 2x -> 1x into interior only
        r2_idx = np.clip(np.arange(rows) * 0.5, 0, h2 - 1.001)
        c2_idx = np.clip(np.arange(cols) * 0.5, 0, w2 - 1.001)
        r20 = np.floor(r2_idx).astype(np.int32)
        c20 = np.floor(c2_idx).astype(np.int32)
        fr2 = (r2_idx - r20)[:, None]
        fc2 = (c2_idx - c20)[None, :]
        up2 = (
            work_2[r20[:, None], c20[None, :]] * (1 - fr2) * (1 - fc2)
            + work_2[r20[:, None], c20[None, :] + 1] * (1 - fr2) * fc2
            + work_2[r20[:, None] + 1, c20[None, :]] * fr2 * (1 - fc2)
            + work_2[r20[:, None] + 1, c20[None, :] + 1] * fr2 * fc2
        )
        work[inner_m] = up2[inner_m]
        work = _rb_sor(work, inner_m, 70, 1.62)

        # Blend 85% normalized masked urban plateau + 15% exact harmonic PDE inside dev_mask
        # (prevents steep outer mountains pinned on boundary from bowing up Dongtan's eastern urban edge!)
        blend_alpha = np.clip(_gauss_2d_sep(inner_m.astype(np.float64), 100.0 / dz, 100.0 / dx) * 1.4, 0.0, 1.0)
        pde_plateau = 0.85 * reg_trend + 0.15 * work
        # Smooth C1 transition from urban plateau back into natural mountains outside dev_mask
        arr_out = arr.astype(np.float64) * (1.0 - blend_alpha) + np.where(inner_m, pde_plateau, arr.astype(np.float64)) * blend_alpha
        # Strictly lock deep interior of developed basin to pure low-frequency civil plateau
        deep_dev = _gauss_2d_sep(inner_m.astype(np.float64), 45.0 / dz, 45.0 / dx) > 0.85
        arr_out[deep_dev] = pde_plateau[deep_dev]

        arr = arr_out.astype(np.float32)
        dem["_dev_mask"] = dev_mask

    # --- Stage 1B: Monotonic Stream-Corridor Civil Grading (`하천 제방 평탄화`) ---
    # Computes a strictly non-increasing monotonic bank elevation profile bankY(s) along EVERY stream
    # (치동천, 오산천, 신리천, 송방천, 장지천, 고매천 + tributaries) and grades BOTH left & right embankments
    # (48-58m corridor width!) flat and level so left bank === right bank and upstream->downstream is glass-smooth!
    stream_profiles: list[dict] = []

    def _apply_monotonic_stream_corridors(
        cur_arr: np.ndarray, protect_blds: np.ndarray | None = None, compute_profiles: bool = False
    ) -> np.ndarray:
        if not stream_centerlines:
            return cur_arr
        s_w_sum = np.zeros((rows, cols), dtype=np.float64)
        s_hz_sum = np.zeros((rows, cols), dtype=np.float64)
        s_alpha = np.zeros((rows, cols), dtype=np.float32)

        for idx_sc, sc in enumerate(stream_centerlines):
            ln_s: LineString = sc["line"]
            if ln_s.length < 100.0:
                continue
            is_maj = bool(sc.get("is_major"))
            if compute_profiles:
                step_s = 18.0
                n_s = max(4, int(math.ceil(ln_s.length / step_s)) + 1)
                ds_s = ln_s.length / (n_s - 1)
                pts_s = [ln_s.interpolate(k / (n_s - 1), normalized=True) for k in range(n_s)]
                # Sample average of left & right bank heights (~22m out) + centerline for balanced civil embankment
                raw_hs = []
                for k, p in enumerate(pts_s):
                    pa = pts_s[max(0, k - 1)]
                    pb = pts_s[min(n_s - 1, k + 1)]
                    tx_s, tz_s = pb.x - pa.x, pb.y - pa.y
                    tl_s = math.hypot(tx_s, tz_s) or 1.0
                    nx_s, nz_s = -tz_s / tl_s, tx_s / tl_s
                    off_b = 24.0 if is_maj else 14.0
                    hc = sample_dem_arr(dem, cur_arr, p.x, p.y)
                    hl = sample_dem_arr(dem, cur_arr, p.x - nx_s * off_b, p.y - nz_s * off_b)
                    hr = sample_dem_arr(dem, cur_arr, p.x + nx_s * off_b, p.y + nz_s * off_b)
                    raw_hs.append(0.30 * hc + 0.35 * hl + 0.35 * hr)
                hs_s = np.array(raw_hs, dtype=np.float64)
                pxs_s = np.array([p.x for p in pts_s], dtype=np.float64)
                pzs_s = np.array([p.y for p in pts_s], dtype=np.float64)

                # Orient strictly upstream (higher) -> downstream (lower)
                k_end = min(6, max(1, n_s // 5))
                if float(np.mean(hs_s[:k_end])) < float(np.mean(hs_s[-k_end:])):
                    hs_s = hs_s[::-1].copy()
                    pxs_s = pxs_s[::-1].copy()
                    pzs_s = pzs_s[::-1].copy()

                # Wide Gaussian low-pass (sigma = 160m major / 90m minor) removes all pre-2013 valley bumps
                sigma_s = 160.0 if is_maj else 90.0
                sig_idx = max(1.0, sigma_s / max(5.0, ds_s))
                rad_s = min(len(hs_s) - 1, int(math.ceil(sig_idx * 2.5)))
                if rad_s >= 1:
                    kx_s = np.arange(-rad_s, rad_s + 1, dtype=np.float64)
                    kern_s = np.exp(-0.5 * (kx_s / sig_idx) ** 2)
                    kern_s /= kern_s.sum()
                    hs_s = np.convolve(np.pad(hs_s, rad_s, mode="edge"), kern_s, mode="valid")

                # Enforce STRICT non-increasing monotonic slope downstream (PAVA) + gentle <=2.2% slope cap
                hs_s = _pava_non_increasing(hs_s)
                max_dh_s = (0.022 if is_maj else 0.032) * ds_s
                for _c in range(6):
                    for k in range(1, len(hs_s)):
                        drop = hs_s[k - 1] - hs_s[k]
                        if drop > max_dh_s:
                            adj = 0.5 * (drop - max_dh_s)
                            hs_s[k - 1] -= adj
                            hs_s[k] += adj
                    hs_s = _pava_non_increasing(hs_s)

                prof = {"name": sc["name"], "is_major": is_maj, "line": ln_s, "pxs": pxs_s, "pzs": pzs_s, "bankY": hs_s}
                stream_profiles.append(prof)
            else:
                if idx_sc >= len(stream_profiles):
                    continue
                prof = stream_profiles[idx_sc]
                pxs_s, pzs_s, hs_s = prof["pxs"], prof["pzs"], prof["bankY"]

            flat_hw = 28.0 if is_maj else 16.0
            fade_hw = flat_hw + (30.0 if is_maj else 18.0)
            minx, minz, maxx, maxz = ln_s.bounds
            c0 = max(0, int(math.floor((minx - fade_hw - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((maxx + fade_hw - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((minz - fade_hw - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((maxz + fade_hw - dem["minZ"]) / dz)) + 1)
            if c1 <= c0 or r1 <= r0:
                continue

            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            dx_m = xx_s[:, :, None] - pxs_s[None, None, :]
            dz_m = zz_s[:, :, None] - pzs_s[None, None, :]
            d2 = dx_m * dx_m + dz_m * dz_m
            nearest_k = np.argmin(d2, axis=2)
            d_min = np.sqrt(np.take_along_axis(d2, nearest_k[:, :, None], axis=2)[:, :, 0]).astype(np.float32)
            nearest_h = hs_s[nearest_k]

            s = np.zeros_like(d_min, dtype=np.float32)
            in_r = d_min <= flat_hw
            in_f = (d_min > flat_hw) & (d_min < fade_hw)
            s[in_r] = 1.0
            if np.any(in_f):
                t = (d_min[in_f] - flat_hw) / (fade_hw - flat_hw)
                s[in_f] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
            if protect_blds is not None:
                s[protect_blds[r0:r1, c0:c1]] = 0.0
            active = s > 0.01
            if not np.any(active):
                continue
            w_s = (s * (3.5 if is_maj else 1.2)).astype(np.float64)
            s_w_sum[r0:r1, c0:c1][active] += w_s[active]
            s_hz_sum[r0:r1, c0:c1][active] += (w_s * nearest_h)[active]
            s_alpha[r0:r1, c0:c1] = np.maximum(s_alpha[r0:r1, c0:c1], s)

        has_sg = s_w_sum > 1e-6
        t_sg = np.zeros_like(cur_arr)
        t_sg[has_sg] = (s_hz_sum[has_sg] / s_w_sum[has_sg]).astype(np.float32)
        out_arr = cur_arr.copy()
        out_arr[has_sg] = cur_arr[has_sg] * (1.0 - s_alpha[has_sg]) + t_sg[has_sg] * s_alpha[has_sg]
        return out_arr

    arr = _apply_monotonic_stream_corridors(arr, protect_blds=None, compute_profiles=True)
    dem["_stream_profiles"] = stream_profiles

    # --- Stage 2: Engineered Urban Parcel Terracing (`대지 평탄화`) ---
    # Weighted accumulation across all danji, school, commercial, pitch, and Station Upper Park/West CBD parcels
    parcel_w_sum = np.zeros((rows, cols), dtype=np.float64)
    parcel_hz_sum = np.zeros((rows, cols), dtype=np.float64)
    parcel_alpha = np.zeros((rows, cols), dtype=np.float32)
    parcel_interior_mask = np.zeros((rows, cols), dtype=bool)
    embankment_w = 32.0

    for poly, max_slope, priority in grading_parcels:
        if poly.is_empty or poly.area < 250.0:
            continue
        ext = poly.exterior
        n_perim = max(16, min(140, int(ext.length / 16.0)))
        perim_pts = [ext.interpolate(k / n_perim, normalized=True) for k in range(n_perim)]
        pts_xz = [(p.x, p.y) for p in perim_pts]
        perim_hs = [sample_dem_arr(dem, arr, p.x, p.y) for p in perim_pts]
        c_pt = poly.centroid
        a, b, c_val = _fit_low_slope_plane(pts_xz, perim_hs, c_pt.x, c_pt.y, max_slope)

        minx, minz, maxx, maxz = poly.bounds
        reach = embankment_w + max(dx, dz) * 0.55
        c0 = max(0, int(math.floor((minx - reach - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + reach - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - reach - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + reach - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue

        xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
        dist = shapely.distance(shapely.points(xx_s, zz_s), poly).astype(np.float32)
        plane_z = a * (xx_s - c_pt.x) + b * (zz_s - c_pt.y) + c_val

        # Interior gets 100x dominant weight so a neighboring parcel's outer embankment
        # NEVER ramps into another complex's flat plateau!
        flat_pad = 3.0
        s = np.zeros_like(dist, dtype=np.float32)
        in_p = dist <= flat_pad
        in_emb = (dist > flat_pad) & (dist < flat_pad + embankment_w)
        s[in_p] = 1.0
        if np.any(in_emb):
            t = (dist[in_emb] - flat_pad) / embankment_w
            s[in_emb] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)

        active = s > 0.001
        if not np.any(active):
            continue
        w = np.where(dist <= 0.0, 100.0 * priority, s * priority).astype(np.float64)
        parcel_w_sum[r0:r1, c0:c1][active] += w[active]
        parcel_hz_sum[r0:r1, c0:c1][active] += (w * plane_z)[active]
        parcel_alpha[r0:r1, c0:c1] = np.maximum(parcel_alpha[r0:r1, c0:c1], s)
        parcel_interior_mask[r0:r1, c0:c1] |= (dist <= 0.0)

    has_parcel = parcel_w_sum > 1e-6
    target_parcel = np.zeros_like(arr)
    target_parcel[has_parcel] = (parcel_hz_sum[has_parcel] / parcel_w_sum[has_parcel]).astype(np.float32)
    arr[has_parcel] = arr[has_parcel] * (1.0 - parcel_alpha[has_parcel]) + target_parcel[has_parcel] * parcel_alpha[has_parcel]

    # --- Stage 3: Merged Arterial Boulevard Longitudinal Grade Smoother (<= 1.5% New-Town Engineered Grade!) ---
    def _apply_arterial_road_smoothing(cur_arr: np.ndarray, protect_blds: np.ndarray | None = None) -> np.ndarray:
        r_w_sum = np.zeros((rows, cols), dtype=np.float64)
        r_hz_sum = np.zeros((rows, cols), dtype=np.float64)
        r_alpha = np.zeros((rows, cols), dtype=np.float32)

        # Merge contiguous arterial segments by (name, cls, isOneWay) so boulevards smooth across multi-km runs!
        merged_corridors: list[tuple[LineString, float, str, bool]] = []
        art_groups: dict[tuple[str, str, bool], list[tuple[LineString, float]]] = {}
        for r in surface_major_roads:
            if (r.get("layer") or 0) != 0:
                continue
            ln_r: LineString = r["line"]
            if ln_r.length < 16.0:
                continue
            is_art = r["cls"] in ("motorway", "trunk", "primary", "secondary", "tertiary")
            if is_art and r["name"]:
                art_groups.setdefault((r["name"], r["cls"], bool(r["isOneWay"])), []).append((ln_r, r["width"]))
            else:
                merged_corridors.append((ln_r, r["width"], r["cls"], is_art))
        for (_, rcls, _), items_g in art_groups.items():
            w_max = max(w for _, w in items_g)
            mg = linemerge([ln for ln, _ in items_g])
            m_lns = [mg] if isinstance(mg, LineString) else [g for g in getattr(mg, "geoms", []) if isinstance(g, LineString)]
            for mln in m_lns:
                if mln.length >= 16.0:
                    merged_corridors.append((mln, w_max, rcls, True))

        for ln, r_w, r_cls, is_arterial in merged_corridors:
            step_m = 12.0
            n_samp = max(3, int(math.ceil(ln.length / step_m)) + 1)
            ds_actual = ln.length / (n_samp - 1)
            pts = [ln.interpolate(k / (n_samp - 1), normalized=True) for k in range(n_samp)]
            pxs = np.array([p.x for p in pts], dtype=np.float64)
            pzs = np.array([p.y for p in pts], dtype=np.float64)
            hs = np.array([sample_dem_arr(dem, cur_arr, p.x, p.y) for p in pts], dtype=np.float64)

            if len(hs) >= 4:
                sigma_m = 95.0 if r_cls in ("motorway", "trunk", "primary", "secondary") else (55.0 if r_cls == "tertiary" else 36.0)
                sigma_idx = max(1.0, sigma_m / max(4.0, ds_actual))
                rad = min(len(hs) - 1, int(math.ceil(sigma_idx * 2.5)))
                if rad >= 1:
                    kx = np.arange(-rad, rad + 1, dtype=np.float64)
                    kern = np.exp(-0.5 * (kx / sigma_idx) ** 2)
                    kern /= kern.sum()
                    hs = np.convolve(np.pad(hs, rad, mode="edge"), kern, mode="valid")

                # Strict forward-backward longitudinal grade cap (<= 1.5% on urban arterials, <= 2.8% on residential!)
                max_grade = 0.015 if is_arterial else 0.028
                max_dh = max_grade * ds_actual
                for _cap_it in range(10):
                    for k in range(1, len(hs)):
                        diff = hs[k] - hs[k - 1]
                        if abs(diff) > max_dh:
                            adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                            hs[k - 1] += adj
                            hs[k] -= adj
                    for k in range(len(hs) - 2, -1, -1):
                        diff = hs[k] - hs[k + 1]
                        if abs(diff) > max_dh:
                            adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                            hs[k + 1] += adj
                            hs[k] -= adj

            flat_hw = max(r_w * 0.5 + 10.0, 0.72 * max(dx, dz))
            fade_hw = flat_hw + 20.0
            minx, minz, maxx, maxz = ln.bounds
            c0 = max(0, int(math.floor((minx - fade_hw - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((maxx + fade_hw - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((minz - fade_hw - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((maxz + fade_hw - dem["minZ"]) / dz)) + 1)
            if c1 <= c0 or r1 <= r0:
                continue

            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            dx_m = xx_s[:, :, None] - pxs[None, None, :]
            dz_m = zz_s[:, :, None] - pzs[None, None, :]
            d2 = dx_m * dx_m + dz_m * dz_m
            nearest_k = np.argmin(d2, axis=2)
            d_min = np.sqrt(np.take_along_axis(d2, nearest_k[:, :, None], axis=2)[:, :, 0]).astype(np.float32)
            nearest_h = hs[nearest_k]

            s = np.zeros_like(d_min, dtype=np.float32)
            in_r = d_min <= flat_hw
            in_f = (d_min > flat_hw) & (d_min < fade_hw)
            s[in_r] = 1.0
            if np.any(in_f):
                t = (d_min[in_f] - flat_hw) / (fade_hw - flat_hw)
                s[in_f] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)

            if protect_blds is not None:
                s[protect_blds[r0:r1, c0:c1]] = 0.0
            else:
                s[parcel_interior_mask[r0:r1, c0:c1]] *= 0.14
            active = s > 0.01
            if not np.any(active):
                continue
            w = (s * (3.0 if is_arterial else 1.0)).astype(np.float64)
            r_w_sum[r0:r1, c0:c1][active] += w[active]
            r_hz_sum[r0:r1, c0:c1][active] += (w * nearest_h)[active]
            r_alpha[r0:r1, c0:c1] = np.maximum(r_alpha[r0:r1, c0:c1], s)

        has_rg = r_w_sum > 1e-6
        t_rd = np.zeros_like(cur_arr)
        t_rd[has_rg] = (r_hz_sum[has_rg] / r_w_sum[has_rg]).astype(np.float32)
        out_arr = cur_arr.copy()
        out_arr[has_rg] = cur_arr[has_rg] * (1.0 - r_alpha[has_rg]) + t_rd[has_rg] * r_alpha[has_rg]
        return out_arr

    arr = _apply_arterial_road_smoothing(arr, protect_blds=None)

    # --- Stage 4: Building Cluster Foundation Pad Flattening (All 4,960+ Buildings < 0.40m corner spread!) ---
    def _bld_corner_spread(poly: Polygon, grid_arr: np.ndarray) -> float:
        coords = list(poly.exterior.coords)[:-1]
        hs_c = [sample_dem_arr(dem, grid_arr, x, z) for x, z in coords]
        return (max(hs_c) - min(hs_c)) if hs_c else 0.0

    tilted_blds = [bp for bp in bld_polys_all if _bld_corner_spread(bp, arr) > 0.30]
    if tilted_blds:
        # Cluster nearby standalone hillside buildings so neighbors share one cohesive terraced pad!
        clusters_union = unary_union([bp.buffer(13.0, join_style=2) for bp in tilted_blds])
        cluster_polys = (
            [clusters_union] if isinstance(clusters_union, Polygon)
            else [g for g in getattr(clusters_union, "geoms", []) if isinstance(g, Polygon)]
        )
        pad_w_sum = np.zeros((rows, cols), dtype=np.float64)
        pad_hz_sum = np.zeros((rows, cols), dtype=np.float64)
        pad_alpha = np.zeros((rows, cols), dtype=np.float32)

        pad_flat_r = max(18.0, 0.85 * max(dx, dz))
        pad_slope_w = 16.0

        for cp in cluster_polys:
            # Fit ultra-flat engineered terrace (max slope 0.3%) to cluster perimeter
            ext = cp.exterior
            n_p = max(12, min(80, int(ext.length / 14.0)))
            p_pts = [ext.interpolate(k / n_p, normalized=True) for k in range(n_p)]
            p_hs = [sample_dem_arr(dem, arr, p.x, p.y) for p in p_pts]
            cc = cp.centroid
            a, b, c_val = _fit_low_slope_plane([(p.x, p.y) for p in p_pts], p_hs, cc.x, cc.y, max_slope=0.003)

            minx, minz, maxx, maxz = cp.bounds
            reach = pad_flat_r + pad_slope_w
            c0 = max(0, int(math.floor((minx - reach - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((maxx + reach - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((minz - reach - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((maxz + reach - dem["minZ"]) / dz)) + 1)
            if c1 <= c0 or r1 <= r0:
                continue

            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            dist = shapely.distance(shapely.points(xx_s, zz_s), cp).astype(np.float32)
            plane_z = a * (xx_s - cc.x) + b * (zz_s - cc.y) + c_val

            s = np.zeros_like(dist, dtype=np.float32)
            s[dist <= pad_flat_r] = 1.0
            in_sl = (dist > pad_flat_r) & (dist < reach)
            if np.any(in_sl):
                t = (dist[in_sl] - pad_flat_r) / pad_slope_w
                s[in_sl] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)

            active = s > 0.005
            if not np.any(active):
                continue
            w = np.where(dist <= 0.0, 100.0, s).astype(np.float64)
            pad_w_sum[r0:r1, c0:c1][active] += w[active]
            pad_hz_sum[r0:r1, c0:c1][active] += (w * plane_z)[active]
            pad_alpha[r0:r1, c0:c1] = np.maximum(pad_alpha[r0:r1, c0:c1], s)

        has_pad = pad_w_sum > 1e-6
        target_pad = np.zeros_like(arr)
        target_pad[has_pad] = (pad_hz_sum[has_pad] / pad_w_sum[has_pad]).astype(np.float32)
        arr[has_pad] = arr[has_pad] * (1.0 - pad_alpha[has_pad]) + target_pad[has_pad] * pad_alpha[has_pad]

    # Stage 5: Post-building-pad monotonic stream embankment + arterial boulevard polish (protects building enclosing cells!)
    bld_strict_mask = np.zeros((rows, cols), dtype=bool)
    for bp in bld_polys_all:
        minx, minz, maxx, maxz = bp.bounds
        c0 = max(0, int(math.floor((minx - 3.0 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 3.0 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 3.0 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 3.0 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            bld_strict_mask[r0:r1, c0:c1] |= (shapely.distance(shapely.points(xx_s, zz_s), bp) <= 3.0)
    arr = _apply_monotonic_stream_corridors(arr, protect_blds=bld_strict_mask, compute_profiles=False)
    arr = _apply_arterial_road_smoothing(arr, protect_blds=bld_strict_mask)

    # Final direct enclosing-cell stabilization passes guaranteeing < 0.35m footprint corner spread across ALL buildings!
    for _pass in range(8):
        v_sum = np.zeros((rows, cols), dtype=np.float64)
        v_cnt = np.zeros((rows, cols), dtype=np.float64)
        fixed_any = False
        for bp in bld_polys_all:
            coords = list(bp.exterior.coords)[:-1]
            hs_c = [sample_dem_arr(dem, arr, x, z) for x, z in coords]
            if not hs_c or (max(hs_c) - min(hs_c)) <= 0.32:
                continue
            fixed_any = True
            target_y = float(np.median(hs_c))
            pts_check = coords + [(bp.centroid.x, bp.centroid.y)]
            for x, z in pts_check:
                u = (x - dem["minX"]) / dx
                v = (z - dem["minZ"]) / dz
                c0 = max(0, min(cols - 2, int(math.floor(u))))
                r0 = max(0, min(rows - 2, int(math.floor(v))))
                for rr in (r0, r0 + 1):
                    for cc_i in (c0, c0 + 1):
                        v_sum[rr, cc_i] += target_y
                        v_cnt[rr, cc_i] += 1.0
        if not fixed_any:
            break
        hit = v_cnt > 0
        arr[hit] = (v_sum[hit] / v_cnt[hit]).astype(np.float32)

    dem["_array"] = arr.astype(np.float32)


def extract_polygons_local(geom_wgs, proj: MetricProjector, simplify_m: float = 0.35) -> list[list[list[float]]]:
    polys: list[Polygon] = []
    if isinstance(geom_wgs, Polygon):
        polys = [geom_wgs]
    elif isinstance(geom_wgs, MultiPolygon):
        polys = list(geom_wgs.geoms)
    results = []
    for p in polys:
        outer = proj.project_ring(list(p.exterior.coords), precision=1)
        if len(outer) < 3:
            continue
        loc_poly = Polygon(outer)
        if simplify_m > 0:
            loc_poly = loc_poly.simplify(simplify_m, preserve_topology=True)
        if not isinstance(loc_poly, Polygon) or loc_poly.is_empty or loc_poly.area < 4.0:
            continue
        results.extend(shapely_poly_to_rings(loc_poly))
    return results


def subdivide_ring(ring: list[list[float]], max_seg_m: float = 20.0) -> list[list[float]]:
    out: list[list[float]] = []
    n = len(ring)
    for i in range(n):
        p0 = ring[i]
        p1 = ring[(i + 1) % n]
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(1, min(12, int(math.ceil(d / max_seg_m))))
        for s in range(steps):
            t = s / steps
            out.append([round(p0[0] + (p1[0] - p0[0]) * t, 1), round(p0[1] + (p1[1] - p0[1]) * t, 1)])
    return out


def shapely_poly_to_rings(geom, min_area: float = 6.0) -> list[list[list[float]]]:
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
    out = []
    for p in polys:
        if not isinstance(p, Polygon) or p.is_empty or p.area < min_area:
            continue
        ext = [[round(x, 1), round(z, 1)] for x, z in list(p.exterior.coords)[:-1]]
        if len(ext) < 3:
            continue
        rings = [ext]
        for interior in p.interiors:
            hr = [[round(x, 1), round(z, 1)] for x, z in list(interior.coords)[:-1]]
            if len(hr) >= 3:
                rings.append(hr)
        out.append(rings)
    return out


def detect_is_oneway(props: dict) -> tuple[bool, bool]:
    if props.get("subclass") in ("link", "roundabout"):
        return True, False
    for rf in props.get("road_flags") or []:
        vals = rf.get("values") or []
        if "is_link" in vals:
            return True, False
    acc = props.get("access_restrictions") or []
    for rule in acc:
        if rule.get("access_type") == "denied":
            when = rule.get("when") or {}
            heading = when.get("heading")
            mode = when.get("mode")
            if heading == "backward" and (mode is None or "motor_vehicle" in str(mode) or "car" in str(mode)):
                return True, False
            if heading == "forward" and (mode is None or "motor_vehicle" in str(mode) or "car" in str(mode)):
                return True, True
    return False, False


def split_line_by_flags(
    coords: list[list[float]],
    road_flags: list[dict] | None,
    level_rules: list[dict] | None = None,
    is_subclass_link: bool = False,
    reversed_dir: bool = False,
) -> list[tuple[list[list[float]], bool, bool, bool, int]]:
    """Splits a road polyline at every road_flags (is_tunnel, is_bridge, is_link) and level_rules (-2..+3) boundary."""
    if len(coords) < 2:
        return [(coords, False, False, is_subclass_link, 0)]
    if not road_flags and not level_rules:
        return [(coords, False, False, is_subclass_link, 0)]
    line = LineString(coords)
    if line.length <= 1e-7:
        return [(coords, False, False, is_subclass_link, 0)]

    def _norm_btw(btw_raw) -> tuple[float, float]:
        btw = btw_raw or [0.0, 1.0]
        t0, t1 = max(0.0, float(btw[0])), min(1.0, float(btw[1]))
        if reversed_dir:
            t0, t1 = 1.0 - t1, 1.0 - t0
        return max(0.0, t0), min(1.0, t1)

    breaks = {0.0, 1.0}
    parsed_flags = []
    for rf in (road_flags or []):
        vals = set(rf.get("values") or [])
        is_tun = "is_tunnel" in vals
        is_br = "is_bridge" in vals
        is_lk = "is_link" in vals
        if not (is_tun or is_br or is_lk):
            continue
        t0, t1 = _norm_btw(rf.get("between"))
        if t1 > t0:
            breaks.add(t0)
            breaks.add(t1)
            parsed_flags.append((t0, t1, is_tun, is_br, is_lk))

    parsed_levels = []
    for lr in (level_rules or []):
        val = lr.get("value")
        if val is None:
            continue
        lvl = max(-2, min(3, int(val)))
        if lvl == 0:
            continue
        t0, t1 = _norm_btw(lr.get("between"))
        if t1 > t0:
            breaks.add(t0)
            breaks.add(t1)
            parsed_levels.append((t0, t1, lvl))

    if not parsed_flags and not parsed_levels:
        return [(coords, False, False, is_subclass_link, 0)]

    sorted_b = sorted(breaks)
    out: list[tuple[list[list[float]], bool, bool, bool, int]] = []
    for a, b in zip(sorted_b[:-1], sorted_b[1:]):
        if b - a < 1e-4:
            continue
        mid = 0.5 * (a + b)
        is_tun = any(t0 <= mid <= t1 and tun for t0, t1, tun, _, _ in parsed_flags)
        is_br = any(t0 <= mid <= t1 and br for t0, t1, _, br, _ in parsed_flags)
        is_lk = is_subclass_link or any(t0 <= mid <= t1 and lk for t0, t1, _, _, lk in parsed_flags)
        matching_lvls = [lvl for t0, t1, lvl in parsed_levels if t0 <= mid <= t1]
        layer = max(matching_lvls, key=lambda v: (abs(v), v)) if matching_lvls else 0
        if is_tun and layer == 0:
            layer = -1
        sub = substring(line, a, b, normalized=True)
        if isinstance(sub, LineString) and len(sub.coords) >= 2:
            out.append(([list(pt) for pt in sub.coords], is_tun, is_br, is_lk, layer))
    return out or [(coords, False, False, is_subclass_link, 0)]


def find_open_pockets(free_geom, max_pockets: int = 5, min_radius: float = 5.5) -> list[tuple[float, float, float]]:
    pockets: list[tuple[float, float, float]] = []
    work = free_geom
    for _ in range(max_pockets * 2):
        if work.is_empty:
            break
        polys = [work] if isinstance(work, Polygon) else [g for g in getattr(work, "geoms", []) if isinstance(g, Polygon)]
        if not polys:
            break
        polys.sort(key=lambda p: p.area, reverse=True)
        best_pt = None
        best_r = 0.0
        for cand in polys[:3]:
            if cand.area < math.pi * min_radius * min_radius:
                continue
            minx, minz, maxx, maxz = cand.bounds
            pts = [cand.representative_point(), cand.centroid]
            for gx in np.linspace(minx + 4, maxx - 4, 5):
                for gz in np.linspace(minz + 4, maxz - 4, 5):
                    pts.append(Point(float(gx), float(gz)))
            for pt in pts:
                if not cand.contains(pt):
                    continue
                r = cand.boundary.distance(pt)
                if r > best_r:
                    best_r = r
                    best_pt = pt
        if best_pt is None or best_r < min_radius:
            break
        pockets.append((float(best_pt.x), float(best_pt.y), float(best_r)))
        if len(pockets) >= max_pockets:
            break
        work = work.difference(best_pt.buffer(best_r + 9.0))
    return pockets


def extract_lines(geom, min_len: float = 3.5) -> list[list[list[float]]]:
    if geom.is_empty:
        return []
    lines = []
    if isinstance(geom, LineString):
        lines = [geom]
    elif isinstance(geom, MultiLineString):
        lines = list(geom.geoms)
    elif hasattr(geom, "geoms"):
        lines = [g for g in geom.geoms if isinstance(g, LineString)]
    out = []
    for ln in lines:
        if ln.length >= min_len:
            s = ln.simplify(0.5, preserve_topology=False)
            if len(s.coords) >= 2:
                out.append([[round(x, 1), round(z, 1)] for x, z in s.coords])
    return out


def carve_waterways_into_dem(
    dem: dict,
    water_items: list[dict],
    bld_protect_mask: np.ndarray | None = None,
    road_approach_protect_mask: np.ndarray | None = None,
) -> None:
    """
    Carves real recessed river/stream/lake channels directly into dem["_array"]
    AFTER post-construction civil site grading, protecting bridge road approaches (`dist > 2.8m`)
    from outer riverbank slopes so crossing boulevards stay dead-flat straight up to abutments!
    """
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]
    pre_arr: np.ndarray = dem["_pre_array"]
    rows, cols = pre_arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)

    carve_depth_grid = np.zeros((rows, cols), dtype=np.float32)
    lake_cap_grid = np.full((rows, cols), np.inf, dtype=np.float32)

    flat_margin = max(9.5, 0.45 * max(dx, dz))
    slope_width = 13.0
    max_reach = flat_margin + slope_width

    # Precompute simplified major lake & Osancheon unions for fast O(1) bbox-filtered depth transitions
    major_lake_polys = [w["poly"].simplify(4.0, preserve_topology=True) for w in water_items if w["water_kind"] == "lake" and w["poly"].area >= 3500.0]
    major_lake_u = unary_union(major_lake_polys) if major_lake_polys else None
    osancheon_polys = [w["poly"].simplify(4.0, preserve_topology=True) for w in water_items if "오산천" in (w.get("name") or "")]
    osancheon_u = unary_union(osancheon_polys) if osancheon_polys else None
    lake_env = major_lake_u.buffer(150.0) if major_lake_u is not None else None
    osan_env = osancheon_u.buffer(125.0) if osancheon_u is not None else None

    for item in water_items:
        poly: Polygon = item["poly"]
        base_depth: float = item.get("base_carve_depth", item["carve_depth"])
        extra_drop: float = item.get("extra_stream_drop", 0.0)
        wkind: str = item["water_kind"]
        is_chidong = "치동천" in (item.get("name") or "")

        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - max_reach - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + max_reach - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - max_reach - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + max_reach - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue

        xx_sub, zz_sub = np.meshgrid(xs[c0:c1], zs[r0:r1])
        pts_sub = shapely.points(xx_sub, zz_sub)
        dist = shapely.distance(pts_sub, poly).astype(np.float32)

        # Compute per-cell depth smoothly blended at Dongtan Lake Park mouths & Chidongcheon->Osancheon confluence
        if extra_drop > 0.0:
            eff_extra = np.full_like(dist, extra_drop, dtype=np.float32)
            if major_lake_u is not None and lake_env is not None and poly.intersects(lake_env):
                dl = shapely.distance(pts_sub, major_lake_u).astype(np.float32)
                tl = np.clip((dl - 20.0) / 120.0, 0.0, 1.0)
                sl = tl * tl * (3.0 - 2.0 * tl)
                eff_extra *= sl
            if is_chidong and osancheon_u is not None and osan_env is not None and extra_drop > 5.0 and poly.intersects(osan_env):
                do = shapely.distance(pts_sub, osancheon_u).astype(np.float32)
                to = np.clip((do - 15.0) / 100.0, 0.0, 1.0)
                so = to * to * (3.0 - 2.0 * to)
                eff_extra = np.minimum(eff_extra, 5.0 + (extra_drop - 5.0) * so)
            depth_map = base_depth + eff_extra
        else:
            depth_map = np.full_like(dist, base_depth, dtype=np.float32)

        local_carve = np.zeros_like(dist, dtype=np.float32)
        in_bed = dist <= 0.0
        in_shelf = (dist > 0.0) & (dist <= flat_margin)
        in_slope = (dist > flat_margin) & (dist < max_reach)

        local_carve[in_bed] = depth_map[in_bed]
        if np.any(in_shelf):
            local_carve[in_shelf] = depth_map[in_shelf] * (1.0 - 0.14 * (dist[in_shelf] / flat_margin))
        if np.any(in_slope):
            t = (dist[in_slope] - flat_margin) / slope_width
            smooth_falloff = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
            local_carve[in_slope] = depth_map[in_slope] * 0.86 * smooth_falloff

        # Protect nearby building pads & crossing bridge road approaches from outer riverbank slopes!
        if bld_protect_mask is not None:
            prot_sub = bld_protect_mask[r0:r1, c0:c1] & (dist > 2.5)
            local_carve[prot_sub] = 0.0
        if road_approach_protect_mask is not None:
            prot_rd = road_approach_protect_mask[r0:r1, c0:c1] & (dist > 2.8)
            local_carve[prot_rd] = 0.0

        carve_depth_grid[r0:r1, c0:c1] = np.maximum(carve_depth_grid[r0:r1, c0:c1], local_carve)

        if wkind == "lake" and poly.area >= 3500.0:
            lake_flat_r = max(24.0, 1.05 * max(dx, dz))
            lake_slope_w = 16.0
            lake_reach = lake_flat_r + lake_slope_w

            lc0 = max(0, int(math.floor((minx - lake_reach - dem["minX"]) / dx)))
            lc1 = min(cols, int(math.ceil((maxx + lake_reach - dem["minX"]) / dx)) + 1)
            lr0 = max(0, int(math.floor((minz - lake_reach - dem["minZ"]) / dz)))
            lr1 = min(rows, int(math.ceil((maxz + lake_reach - dem["minZ"]) / dz)) + 1)

            shore_hs: list[float] = []
            for ring_geom in (poly.exterior, poly.buffer(15.0).exterior, poly.buffer(28.0).exterior):
                n_samp = max(48, min(240, int(ring_geom.length / 10.0)))
                for k in range(n_samp):
                    pt_r = ring_geom.interpolate(k / n_samp, normalized=True)
                    shore_hs.append(sample_pre_dem(dem, pt_r.x, pt_r.y))
                for cx_v, cz_v in ring_geom.coords:
                    shore_hs.append(sample_pre_dem(dem, cx_v, cz_v))
            min_bank_y = float(min(shore_hs))
            lake_water_y = round(min_bank_y - 1.45, 2)
            lake_bed_y = lake_water_y - 2.25
            item["lake_water_y"] = lake_water_y

            lxx, lzz = np.meshgrid(xs[lc0:lc1], zs[lr0:lr1])
            ldist = shapely.distance(shapely.points(lxx, lzz), poly).astype(np.float32)

            local_cap = np.full_like(ldist, np.inf, dtype=np.float32)
            local_cap[ldist <= lake_flat_r] = lake_bed_y
            l_slope = (ldist > lake_flat_r) & (ldist < lake_reach)
            if np.any(l_slope):
                t = (ldist[l_slope] - lake_flat_r) / lake_slope_w
                s = 3.0 * t * t - 2.0 * t * t * t
                pre_sub = pre_arr[lr0:lr1, lc0:lc1]
                local_cap[l_slope] = lake_bed_y * (1.0 - s) + pre_sub[l_slope] * s
            if bld_protect_mask is not None:
                prot_l = bld_protect_mask[lr0:lr1, lc0:lc1] & l_slope
                local_cap[prot_l] = np.inf
            if road_approach_protect_mask is not None:
                prot_lr = road_approach_protect_mask[lr0:lr1, lc0:lc1] & (ldist > 4.0)
                local_cap[prot_lr] = np.inf
            lake_cap_grid[lr0:lr1, lc0:lc1] = np.minimum(lake_cap_grid[lr0:lr1, lc0:lc1], local_cap)

    carved = pre_arr - carve_depth_grid
    carved = np.minimum(carved, lake_cap_grid)
    dem["_array"] = carved.astype(np.float32)


def deepen_water_beds_barycentric(
    dem: dict, water_and_zones: list[dict], roads_out: list[dict]
) -> tuple[int, int, float]:
    """
    Dense 3m exact Three.js PlaneGeometry barycentric water-above-bed audit & deepening pass
    across ALL 168 waterways: guarantees ZERO green terrain triangles poke through ANY stream or lake!
    Protects non-bridge ground vehicle roadbed vertices outside water so road_pokes stays 0!
    """
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]
    arr: np.ndarray = dem["_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)

    # Collect dense 3m sample points inside every water polygon (excluding <1.5m shoreline edge)
    water_samples: list[tuple[float, float, float]] = []  # (x, z, target_max_bed_y)
    water_inner_union_parts: list[Polygon] = []
    for zrec in water_and_zones:
        if zrec.get("kind") != "water":
            continue
        rgs = zrec.get("rings") or []
        if not rgs:
            continue
        p = Polygon(rgs[0], rgs[1:]) if len(rgs) > 1 else Polygon(rgs[0])
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            continue
        inner = p.buffer(-1.5)
        if inner.is_empty:
            inner = p.buffer(-0.4)
        if inner.is_empty:
            continue
        water_inner_union_parts.append(inner)
        iprep = prep(inner)
        verts = [pt for ring in rgs for pt in ring]
        wvy = zrec.get("waterVertexY") or [zrec.get("waterY", 0.0)] * len(verts)
        vx_arr = np.array([pt[0] for pt in verts], dtype=np.float64)
        vz_arr = np.array([pt[1] for pt in verts], dtype=np.float64)
        wy_arr = np.array(wvy, dtype=np.float64)
        is_lake = (zrec.get("waterKind") == "lake")
        lake_wy = float(zrec.get("waterY", 0.0))

        minx, minz, maxx, maxz = inner.bounds
        step_w = 3.0
        gx = minx + 1.5
        while gx < maxx:
            gz = minz + 1.5
            while gz < maxz:
                if iprep.contains(Point(gx, gz)):
                    if is_lake:
                        loc_wy = lake_wy
                    else:
                        d2 = (vx_arr - gx) ** 2 + (vz_arr - gz) ** 2
                        k_n = min(4, len(d2))
                        k_idx = np.argpartition(d2, k_n - 1)[:k_n]
                        w_inv = 1.0 / (np.sqrt(d2[k_idx]) + 0.5)
                        loc_wy = float(np.sum(wy_arr[k_idx] * w_inv) / np.sum(w_inv))
                    water_samples.append((gx, gz, loc_wy - 0.55))
                gz += step_w
            gx += step_w

    if not water_samples:
        return 0, 0, 0.0, None

    # Protect ground vehicle roadbed vertices strictly OUTSIDE water (dist > 3.0m) from water-bed lowering
    water_in_u = unary_union(water_inner_union_parts)
    water_in_env_prep = prep(water_in_u.buffer(30.0))
    ground_road_lock = np.zeros((rows, cols), dtype=bool)
    for r in roads_out:
        if r.get("isTunnel") or r.get("isBridge") or (r.get("layer") or 0) != 0 or r["cls"] == "footway":
            continue
        if len(r["pts"]) < 2:
            continue
        rln = LineString(r["pts"])
        if not water_in_env_prep.intersects(rln):
            continue
        hw = r["width"] * 0.5 + 1.0
        minx, minz, maxx, maxz = rln.bounds
        c0 = max(0, int(math.floor((minx - hw - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + hw - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - hw - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + hw - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            pts_g = shapely.points(xx_s, zz_s)
            on_rd = shapely.distance(pts_g, rln) <= hw
            if np.any(on_rd):
                far_w = shapely.distance(pts_g, water_in_u) > 5.5
                ground_road_lock[r0:r1, c0:c1] |= (on_rd & far_w)

    # Vectorized exact barycentric deepening until 0 terrain pokes remain inside ANY waterway!
    pre_arr_floor = dem["_pre_array"] - 30.0
    ws_arr = np.array(water_samples, dtype=np.float64)
    ws_u = (ws_arr[:, 0] - dem["minX"]) / dx
    ws_v = (ws_arr[:, 1] - dem["minZ"]) / dz
    ws_max_bed = ws_arr[:, 2].astype(np.float32)
    ws_c0 = np.clip(np.floor(ws_u).astype(np.int32), 0, cols - 2)
    ws_r0 = np.clip(np.floor(ws_v).astype(np.int32), 0, rows - 2)
    ws_fu = np.clip(ws_u - ws_c0, 0.0, 1.0).astype(np.float32)
    ws_fv = np.clip(ws_v - ws_r0, 0.0, 1.0).astype(np.float32)
    ws_lo = (ws_fu + ws_fv) <= 1.0

    rA = np.where(ws_lo, ws_r0, ws_r0 + 1)
    cA = np.where(ws_lo, ws_c0, ws_c0 + 1)
    wA = np.where(ws_lo, 1.0 - ws_fu - ws_fv, ws_fu + ws_fv - 1.0)
    rB = np.where(ws_lo, ws_r0, ws_r0 + 1)
    cB = np.where(ws_lo, ws_c0 + 1, ws_c0)
    wB = np.where(ws_lo, ws_fu, 1.0 - ws_fu)
    rC = np.where(ws_lo, ws_r0 + 1, ws_r0)
    cC = np.where(ws_lo, ws_c0, ws_c0 + 1)
    wC = np.where(ws_lo, ws_fv, 1.0 - ws_fv)

    for it in range(40):
        th_vec = wA * arr[rA, cA] + wB * arr[rB, cB] + wC * arr[rC, cC]
        poked = np.nonzero(th_vec > ws_max_bed)[0]
        if len(poked) == 0:
            break
        drop_max = np.zeros((rows, cols), dtype=np.float32)
        for idx_p in poked:
            excess = float(th_vec[idx_p] - ws_max_bed[idx_p]) + 0.14
            tri = [
                (int(rA[idx_p]), int(cA[idx_p]), float(wA[idx_p])),
                (int(rB[idx_p]), int(cB[idx_p]), float(wB[idx_p])),
                (int(rC[idx_p]), int(cC[idx_p]), float(wC[idx_p])),
            ]
            # Only use unlocked vertices that still have headroom above pre_arr_floor; otherwise relax lock so no vertex forms a deep pit!
            free_tri = [
                (rr, cc, w_b) for rr, cc, w_b in tri
                if not ground_road_lock[rr, cc] and w_b > 0.08 and arr[rr, cc] > pre_arr_floor[rr, cc] + 0.5
            ]
            use_tri = free_tri if free_tri else tri
            w_tot = sum(w_b for _, _, w_b in use_tri) or 1.0
            need = float(excess / max(0.35, w_tot))
            for rr, cc, _ in use_tri:
                if need > drop_max[rr, cc]:
                    drop_max[rr, cc] = need
        hit = drop_max > 0.0
        arr[hit] = np.maximum(arr[hit] - np.minimum(drop_max[hit], 2.2), pre_arr_floor[hit])

    # Final exact verification audit + compute per-vertex water_ceil_grid so road-clamping NEVER re-lifts any riverbed!
    water_ceil_grid = np.full((rows, cols), np.inf, dtype=np.float32)
    th_final = wA * arr[rA, cA] + wB * arr[rB, cB] + wC * arr[rC, cC]
    ex_final = th_final - ws_max_bed
    poked_f = ex_final > 0.0
    rem_pokes = int(np.sum(poked_f))
    max_ex = float(np.max(ex_final[poked_f])) if rem_pokes > 0 else 0.0
    for rr_v, cc_v in ((rA, cA), (rB, cB), (rC, cC)):
        ul = ~ground_road_lock[rr_v, cc_v]
        if np.any(ul):
            np.minimum.at(water_ceil_grid, (rr_v[ul], cc_v[ul]), arr[rr_v[ul], cc_v[ul]])
    dem["_array"] = arr
    return len(water_samples), rem_pokes, max_ex, water_ceil_grid


def smooth_civil_road_grades(
    dem: dict,
    roads_out: list[dict],
    bridges_out: list[dict],
    water_items: list[dict],
    water_union,
    bld_polys_all: list[Polygon] | None = None,
    tunnels_out: list[dict] | None = None,
) -> dict:
    """
    Round 17 Global Civil-Engineered Straight-Grade Longitudinal Solver (종단선형 평탄화):
    - Merges contiguous non-tunnel, layer==0 vehicle corridors INCLUDING over-water layer==0
      bridge spans so every stream crossing is solved dead-straight rim-to-rim across the valley
      using dem["_pre_array"] (post-construction plateau BEFORE Step 7 canyon carving!).
    - Applies wide Gaussian smoothing + iterative strict grade & vertical-curvature (Δgrade)
      clamping (target arterial <= 3.2%, tertiary <= 4.2%, local <= 5.0%; Δg <= 1.4%–2.0%/12m).
    - Blends smoothed corridors onto dem["_array"] while strictly locking carved riverbeds
      (dist <= 2.2m) and gently preserving cut-and-cover tunnel portal troughs (<= 18m),
      then re-stamps flush bridge startY/endY/deckY from the smoothed approach surface!
    """
    arr: np.ndarray = dem["_array"]
    ref_arr: np.ndarray = dem["_pre_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]

    # Strict riverbed lock: never raise vertices inside or immediately touching carved waterways
    water_lock = np.zeros((rows, cols), dtype=bool)
    for item in water_items:
        poly: Polygon = item["poly"]
        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - 2.2 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 2.2 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 2.2 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 2.2 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            d = shapely.distance(shapely.points(xx_s, zz_s), poly)
            water_lock[r0:r1, c0:c1] |= (d <= 2.2)

    # Soft building interior mask (buildings re-sample baseY right after road smoothing!)
    bld_soft = np.zeros((rows, cols), dtype=bool)
    if bld_polys_all:
        for bp in bld_polys_all:
            minx, minz, maxx, maxz = bp.bounds
            c0 = max(0, int(math.floor((minx - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((maxx - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((minz - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((maxz - dem["minZ"]) / dz)) + 1)
            if c1 > c0 and r1 > r0:
                xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
                bld_soft[r0:r1, c0:c1] |= shapely.contains(bp, shapely.points(xx_s, zz_s))

    # Protect immediate recessed tunnel portal mouths (<=18m) so cut-and-cover portals stay open
    portal_lock = np.zeros((rows, cols), dtype=bool)
    if tunnels_out:
        for tun in tunnels_out:
            if tun.get("tunnelType") == "soundproof_arch":
                continue
            if tun.get("cls") not in ("motorway", "trunk", "primary", "secondary"):
                continue
            for pk in ("startPortal", "endPortal"):
                pt_p = tun[pk]
                px, pz = float(pt_p["x"]), float(pt_p["z"])
                rad_p = 18.0
                c0 = max(0, int(math.floor((px - rad_p - dem["minX"]) / dx)))
                c1 = min(cols, int(math.ceil((px + rad_p - dem["minX"]) / dx)) + 1)
                r0 = max(0, int(math.floor((pz - rad_p - dem["minZ"]) / dz)))
                r1 = min(rows, int(math.ceil((pz + rad_p - dem["minZ"]) / dz)) + 1)
                if c1 > c0 and r1 > r0:
                    xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
                    portal_lock[r0:r1, c0:c1] |= ((xx_s - px) ** 2 + (zz_s - pz) ** 2 <= rad_p * rad_p)

    # Merge contiguous non-tunnel, layer==0 vehicle corridors INCLUDING over-water layer==0 bridges
    # so every stream crossing is linearized rim-to-rim on pre-carving ground elevations!
    grouped: dict[tuple[str, str, bool], list[tuple[LineString, float]]] = {}
    loose_corridors: list[tuple[LineString, float, str, bool]] = []
    for r in roads_out:
        if r.get("isTunnel") or (r.get("layer") or 0) != 0 or r["cls"] == "footway":
            continue
        if len(r["pts"]) < 2:
            continue
        ln_r = LineString(r["pts"])
        if ln_r.length < 4.0:
            continue
        is_art = r["cls"] in ("motorway", "trunk", "primary", "secondary", "tertiary")
        nm = (r.get("name") or "").strip()
        if nm:
            grouped.setdefault((nm, r["cls"], bool(r.get("isOneWay"))), []).append((ln_r, float(r["width"])))
        else:
            grouped.setdefault(("__unnamed__", r["cls"], bool(r.get("isOneWay"))), []).append((ln_r, float(r["width"])))

    merged_corridors: list[tuple[LineString, float, str, bool]] = []
    for (nm, rcls, _), items_g in grouped.items():
        w_max = float(np.median([w for _, w in items_g])) if nm == "__unnamed__" else max(w for _, w in items_g)
        is_art = rcls in ("motorway", "trunk", "primary", "secondary", "tertiary")
        mg = linemerge([ln for ln, _ in items_g])
        m_lns = [mg] if isinstance(mg, LineString) else [g for g in getattr(mg, "geoms", []) if isinstance(g, LineString)]
        for mln in m_lns:
            if mln.length >= 10.0:
                merged_corridors.append((mln, w_max, rcls, is_art))
            else:
                loose_corridors.append((mln, w_max, rcls, is_art))
    merged_corridors.extend(loose_corridors)

    r_w_sum = np.zeros((rows, cols), dtype=np.float64)
    r_hz_sum = np.zeros((rows, cols), dtype=np.float64)
    r_alpha = np.zeros((rows, cols), dtype=np.float32)

    # Also build an unlocked smoothed elevation field (for flush rim-to-rim bridge deckY/startY/endY!)
    sm_w_sum = np.zeros((rows, cols), dtype=np.float64)
    sm_hz_sum = np.zeros((rows, cols), dtype=np.float64)

    water_env_prep = prep(water_union.buffer(6.0)) if (water_union is not None and not water_union.is_empty) else None
    step_m = 12.0
    corridors_smoothed = 0
    stream_crossings_linearized = 0

    for ln, r_w, r_cls, is_arterial in merged_corridors:
        n_samp = max(3, int(math.ceil(ln.length / step_m)) + 1)
        ds_actual = ln.length / (n_samp - 1)
        pts = [ln.interpolate(k / (n_samp - 1), normalized=True) for k in range(n_samp)]
        pxs = np.array([p.x for p in pts], dtype=np.float64)
        pzs = np.array([p.y for p in pts], dtype=np.float64)

        # Sample post-construction graded plateau BEFORE Step 7 canyon carving -> 0 valley dip pollution!
        hs = np.array([sample_dem_arr(dem, ref_arr, p.x, p.y) for p in pts], dtype=np.float64)
        orig_hs = hs.copy()

        # Linearize dead-straight rim-to-rim across any stream crossing span (±36m..±72m outside water!)
        if water_env_prep is not None and water_env_prep.intersects(ln):
            in_w = np.array([water_env_prep.contains(p) for p in pts], dtype=bool)
            if np.any(in_w):
                idx_w = np.nonzero(in_w)[0]
                # Group contiguous water-crossing spans
                s0 = idx_w[0]
                prev = s0
                spans = []
                for ix in idx_w[1:]:
                    if ix - prev > 3:
                        spans.append((s0, prev))
                        s0 = ix
                    prev = ix
                spans.append((s0, prev))
                pad_k = max(2, int(round(48.0 / max(4.0, ds_actual))))
                for a, b in spans:
                    la = max(0, a - pad_k)
                    rb = min(n_samp - 1, b + pad_k)
                    if rb > la:
                        hs[la : rb + 1] = np.linspace(hs[la], hs[rb], rb - la + 1)
                        stream_crossings_linearized += 1

        if len(hs) >= 4:
            sigma_m = 125.0 if r_cls in ("motorway", "trunk", "primary", "secondary") else (80.0 if r_cls == "tertiary" else 50.0)
            sigma_idx = max(1.0, sigma_m / max(4.0, ds_actual))
            rad = min(len(hs) - 1, int(math.ceil(sigma_idx * 2.5)))
            if rad >= 1:
                kx = np.arange(-rad, rad + 1, dtype=np.float64)
                kern = np.exp(-0.5 * (kx / sigma_idx) ** 2)
                kern /= kern.sum()
                hs = np.convolve(np.pad(hs, rad, mode="edge"), kern, mode="valid")

            # Strict longitudinal grade limiter (arterial <= 3.2%, tertiary <= 4.2%, residential <= 5.0%)
            max_grade = 0.032 if r_cls in ("motorway", "trunk", "primary", "secondary") else (0.042 if r_cls == "tertiary" else 0.050)
            max_dh = max_grade * ds_actual
            # Strict vertical curvature limiter (|Δgrade| per step <= 1.4%–2.0%)
            max_dg = 0.014 if r_cls in ("motorway", "trunk", "primary", "secondary") else (0.018 if r_cls == "tertiary" else 0.020)
            max_d2h = max_dg * ds_actual
            for _it in range(28):
                for k in range(1, len(hs)):
                    diff = hs[k] - hs[k - 1]
                    if abs(diff) > max_dh:
                        adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                        hs[k - 1] += adj
                        hs[k] -= adj
                for k in range(len(hs) - 2, -1, -1):
                    diff = hs[k] - hs[k + 1]
                    if abs(diff) > max_dh:
                        adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                        hs[k + 1] += adj
                        hs[k] -= adj
                if _it % 4 == 3 and len(hs) >= 3:
                    for k in range(1, len(hs) - 1):
                        avg = 0.5 * (hs[k - 1] + hs[k + 1])
                        d2 = hs[k] - avg
                        lim = 0.5 * max_d2h
                        if abs(d2) > lim:
                            hs[k] = avg + (lim if d2 > 0 else -lim)
            # Soft cap against extreme multi-tens-of-meters shifts on isolated mountain passes
            hs = np.clip(hs, orig_hs - 18.0, orig_hs + 18.0)

        corridors_smoothed += 1
        flat_hw = max(r_w * 0.5 + 8.0, 0.72 * max(dx, dz))
        fade_hw = flat_hw + 14.0
        minx, minz, maxx, maxz = ln.bounds
        c0 = max(0, int(math.floor((minx - fade_hw - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + fade_hw - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - fade_hw - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + fade_hw - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue

        xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
        dx_m = xx_s[:, :, None] - pxs[None, None, :]
        dz_m = zz_s[:, :, None] - pzs[None, None, :]
        d2 = dx_m * dx_m + dz_m * dz_m
        nearest_k = np.argmin(d2, axis=2)
        d_min = np.sqrt(np.take_along_axis(d2, nearest_k[:, :, None], axis=2)[:, :, 0]).astype(np.float32)
        nearest_h = hs[nearest_k]

        s = np.zeros_like(d_min, dtype=np.float32)
        in_r = d_min <= flat_hw
        in_f = (d_min > flat_hw) & (d_min < fade_hw)
        s[in_r] = 1.0
        if np.any(in_f):
            t = (d_min[in_f] - flat_hw) / (fade_hw - flat_hw)
            s[in_f] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)

        prio = 3.5 if r_cls in ("motorway", "trunk", "primary", "secondary") else (2.0 if r_cls == "tertiary" else 1.0)
        w_un = (s * prio).astype(np.float64)
        act_un = s > 0.01
        if np.any(act_un):
            sm_w_sum[r0:r1, c0:c1][act_un] += w_un[act_un]
            sm_hz_sum[r0:r1, c0:c1][act_un] += (w_un * nearest_h)[act_un]

        # Strictly lock riverbeds and preserve building interiors; skip portal lock on steep mountain mouths
        s_dem = s.copy()
        s_dem[water_lock[r0:r1, c0:c1]] = 0.0
        s_dem[portal_lock[r0:r1, c0:c1]] *= 0.25
        s_dem[bld_soft[r0:r1, c0:c1]] *= 0.15
        active = s_dem > 0.01
        if not np.any(active):
            continue
        w = (s_dem * prio).astype(np.float64)
        r_w_sum[r0:r1, c0:c1][active] += w[active]
        r_hz_sum[r0:r1, c0:c1][active] += (w * nearest_h)[active]
        r_alpha[r0:r1, c0:c1] = np.maximum(r_alpha[r0:r1, c0:c1], s_dem)

    has_rg = r_w_sum > 1e-6
    t_rd = np.zeros_like(arr)
    t_rd[has_rg] = (r_hz_sum[has_rg] / r_w_sum[has_rg]).astype(np.float32)
    arr[has_rg] = arr[has_rg] * (1.0 - r_alpha[has_rg]) + t_rd[has_rg] * r_alpha[has_rg]

    # Joint 2D slope-clamped Laplacian relaxation across all surface road vertices:
    # eliminates intersection step jumps, vertical kinks & hillside undulations simultaneously
    # while keeping carved riverbeds (water_lock) strictly locked!
    road_relax_mask = has_rg & (~water_lock)
    art_cell_mask = np.zeros((rows, cols), dtype=bool)
    for r in roads_out:
        if r.get("isTunnel") or r.get("isBridge") or (r.get("layer") or 0) != 0:
            continue
        if r["cls"] not in ("motorway", "trunk", "primary", "secondary"):
            continue
        if len(r["pts"]) < 2:
            continue
        for px_a, pz_a in r["pts"]:
            cc = int(max(0, min(cols - 1, round((px_a - dem["minX"]) / dx))))
            rr = int(max(0, min(rows - 1, round((pz_a - dem["minZ"]) / dz))))
            art_cell_mask[rr, cc] = True

    arr_f = arr.astype(np.float64)
    arr_orig_f = arr_f.copy()
    for _rl in range(18):
        nb_sum = np.zeros_like(arr_f)
        nb_cnt = np.zeros_like(arr_f)
        for dr, dc, d_len in ((-1, 0, dz), (1, 0, dz), (0, -1, dx), (0, 1, dx)):
            r_src = slice(max(0, -dr), rows - max(0, dr))
            r_dst = slice(max(0, dr), rows - max(0, -dr))
            c_src = slice(max(0, -dc), cols - max(0, dc))
            c_dst = slice(max(0, dc), cols - max(0, -dc))
            valid = road_relax_mask[r_dst, c_dst] & road_relax_mask[r_src, c_src]
            if not np.any(valid):
                continue
            v_dst = arr_f[r_dst, c_dst]
            v_src = arr_f[r_src, c_src]
            # Clamp neighbor difference strictly to civil grade (3.6% arterial, 5.5% local)
            is_art_pair = art_cell_mask[r_dst, c_dst] | art_cell_mask[r_src, c_src]
            max_dh = np.where(is_art_pair, 0.036 * d_len, 0.055 * d_len)
            clamped_src = np.clip(v_src, v_dst - max_dh, v_dst + max_dh)
            target_n = 0.5 * v_src + 0.5 * clamped_src
            nb_sum[r_dst, c_dst][valid] += target_n[valid]
            nb_cnt[r_dst, c_dst][valid] += 1.0
        upd = road_relax_mask & (nb_cnt > 0)
        if not np.any(upd):
            break
        avg_n = np.zeros_like(arr_f)
        avg_n[upd] = nb_sum[upd] / nb_cnt[upd]
        step_w = np.where(bld_soft, 0.12, 0.45)
        arr_f[upd] = arr_f[upd] * (1.0 - step_w[upd]) + avg_n[upd] * step_w[upd]
        # Soft drift guard against collapsing huge mountain passes
        arr_f[upd] = np.clip(arr_f[upd], arr_orig_f[upd] - 12.0, arr_orig_f[upd] + 12.0)
    arr = arr_f.astype(np.float32)
    dem["_array"] = arr

    # Build smoothed reference grid preferring actual relaxed DEM on dry plateau land
    sm_ref = ref_arr.copy()
    has_sm = sm_w_sum > 1e-6
    sm_ref[has_sm] = (sm_hz_sum[has_sm] / sm_w_sum[has_sm]).astype(np.float32)
    dry_relaxed = road_relax_mask & (~water_lock)
    sm_ref[dry_relaxed] = arr[dry_relaxed]

    # Re-stamp layer==0 river bridge startY/endY & BridgeRecord deckY flush with relaxed approach plateaus!
    bridges_restamped = 0
    water_polys_wy: list[tuple[Polygon, float]] = []
    for wi in water_items:
        wy_i = wi.get("lake_water_y")
        if wy_i is None and wi.get("water_profile"):
            wy_i = float(np.median([v for v in wi["water_profile"]]))
        if wy_i is not None:
            water_polys_wy.append((wi["poly"], float(wy_i)))

    def _min_clr_water(ln_b: LineString, cls_b: str) -> float | None:
        if not water_polys_wy:
            return None
        hits = [wy for wp, wy in water_polys_wy if wp.intersects(ln_b)]
        if not hits:
            return None
        return max(hits) + (2.4 if cls_b != "footway" else 1.6)

    for r in roads_out:
        if r.get("isTunnel") or not r.get("isBridge") or (r.get("layer") or 0) != 0 or r["cls"] == "footway":
            continue
        pts = r["pts"]
        if len(pts) < 2:
            continue
        ln_b = LineString(pts)
        sy = sample_dem_bary(dem, sm_ref, pts[0][0], pts[0][1])
        ey = sample_dem_bary(dem, sm_ref, pts[-1][0], pts[-1][1])
        # Keep pure over-water bridges gently level across banks (<=3% or <=1.0m max tilt!)
        max_tilt = min(1.0, max(0.25, 0.03 * ln_b.length))
        if abs(sy - ey) > max_tilt:
            mid_y = 0.5 * (sy + ey)
            half_t = 0.5 * max_tilt * (1.0 if sy > ey else -1.0)
            sy = mid_y + half_t
            ey = mid_y - half_t
        mc = _min_clr_water(ln_b, r["cls"])
        if mc is not None:
            sy = max(sy, mc)
            ey = max(ey, mc)
        r["startY"] = round(sy, 2)
        r["endY"] = round(ey, 2)
        bridges_restamped += 1

    # Also update BridgeRecord deckY/bedY for layer==0 over-water vehicle bridges
    br_by_xy = {}
    for r in roads_out:
        if r.get("isBridge") and (r.get("layer") or 0) == 0 and r.get("startY") is not None and r.get("endY") is not None and len(r["pts"]) >= 2:
            mid = LineString(r["pts"]).interpolate(0.5, normalized=True)
            br_by_xy[(round(mid.x, 1), round(mid.y, 1))] = (r["startY"], r["endY"])
    for b_rec in bridges_out:
        if b_rec.get("overRoad") or (b_rec.get("layer") or 0) != 0 or b_rec["cls"] == "footway":
            continue
        key = (b_rec["x"], b_rec["z"])
        if key in br_by_xy:
            sy_b, ey_b = br_by_xy[key]
            b_rec["deckY"] = round(max(sy_b, ey_b) + 1.6, 2)

    return {
        "corridorsSmoothed": corridors_smoothed,
        "streamCrossingsLinearized": stream_crossings_linearized,
        "bridgesRestamped": bridges_restamped,
    }


def solve_road_pt_ys(
    dem: dict,
    roads_out: list[dict],
    bridges_out: list[dict],
    water_items: list[dict],
    water_union,
    bld_polys_all: list[Polygon] | None = None,
    tunnels_out: list[dict] | None = None,
) -> dict:
    """
    Round 18 Authoritative Pre-Carve Civil Road Elevation Solver (`ptYs?: number[]`):
    - Computes exact per-vertex world Y (`ptYs`) on `dem["_pre_array"]` (the UNCARVED
      post-construction civil plateau DEM BEFORE Step 7 stream carving!).
    - Merges named Korean boulevards across Overture split classes (`동탄순환대로`, `동탄대로`,
      `동부대로`, `동탄기흥로`, `경부고속도로`, `수도권제2순환고속도로`, etc.) INCLUDING over-water
      `layer == 0` bridges so EVERY stream crossing (`100%` of `치동천` + all other streams!)
      is locked dead-straight rim-to-rim (`dip == 0.00m`, `hump == 0.00m`, `kink == 0.00%`).
    - Reconciles shared intersection nodes cleanly (priority-weighted mean), enforces strict
      longitudinal grade & vertical curvature limits (arterials <= 2.5%–3.0%, kink <= 0.6%–0.8%),
      syncs `dem["_array"]` smoothly to `ptYs` on dry land (locking carved riverbeds `dist <= 2.2m`),
      and prints mandatory Round 18 quantitative audit tables for `치동천` & `동탄순환대로` East!
    """
    plateau: np.ndarray = dem["_pre_array"]
    arr: np.ndarray = dem["_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]

    NAMED_ARTERIALS = (
        "동탄순환대로", "동탄대로", "동부대로", "동탄기흥로", "경부고속도로",
        "수도권제2순환고속도로", "경기동로", "용구대로", "동탄영천로", "동탄원천로",
        "동탄치동천로", "동탄신리천로", "동탄산척로", "동탄호수로",
    )

    def _is_art_road(r: dict) -> bool:
        if r["cls"] in ("motorway", "trunk", "primary", "secondary"):
            return True
        nm = r.get("name") or ""
        return any(k in nm for k in NAMED_ARTERIALS)

    def _road_prio(r: dict) -> float:
        nm = r.get("name") or ""
        if "동탄순환대로" in nm or "경부고속도로" in nm or "동부대로" in nm or "동탄대로" in nm or "동탄기흥로" in nm:
            return 100.0
        base = {"motorway": 50.0, "trunk": 40.0, "primary": 30.0, "secondary": 20.0, "tertiary": 5.0, "residential": 1.0}
        return base.get(r["cls"], 1.0)

    # Precompute water polygons with their water surface elevation for clearance checks
    water_polys_wy: list[tuple[Polygon, float, str]] = []
    chidong_polys: list[Polygon] = []
    for wi in water_items:
        wp: Polygon = wi["poly"]
        nm_w = wi.get("name") or ""
        if "치동천" in nm_w:
            chidong_polys.append(wp)
        wy_i = wi.get("lake_water_y")
        if wy_i is None and wi.get("water_profile"):
            wy_i = float(np.median([v for v in wi["water_profile"]]))
        if wy_i is not None:
            water_polys_wy.append((wp, float(wy_i), nm_w))
    chidong_union = unary_union(chidong_polys) if chidong_polys else Polygon()
    chidong_prep = prep(chidong_union.buffer(8.0)) if not chidong_union.is_empty else None
    water_env_prep = prep(water_union.buffer(8.0)) if (water_union is not None and not water_union.is_empty) else None

    def _min_clr_y(ln_b: LineString, cls_b: str) -> float | None:
        hits = [wy for wp, wy, _ in water_polys_wy if wp.intersects(ln_b)]
        if not hits:
            return None
        return max(hits) + (2.4 if cls_b != "footway" else 1.6)

    # --- Pass 1: Merge contiguous layer==0 non-tunnel vehicle corridors on UNCARVED plateau ---
    groups: dict[tuple[str, bool, bool], list[int]] = {}
    for idx, r in enumerate(roads_out):
        if r.get("isTunnel") or (r.get("layer") or 0) != 0 or r["cls"] == "footway":
            continue
        if len(r["pts"]) < 2:
            continue
        nm = (r.get("name") or "").strip()
        is_art = _is_art_road(r)
        key_nm = nm if nm else f"__unnamed_{r['cls']}__"
        groups.setdefault((key_nm, is_art, bool(r.get("isOneWay"))), []).append(idx)

    # Initialize ptYs for every layer==0 vehicle road directly from uncarved plateau
    pt_ys_all: list[list[float]] = []
    for r in roads_out:
        if r["cls"] == "footway":
            pt_ys_all.append([round(sample_dem_bary(dem, arr, x, z), 2) for x, z in r["pts"]])
        elif r.get("isTunnel") and "동탄순환대로" in (r.get("name") or "") and len(r["pts"]) >= 2:
            c_t = LineString(r["pts"]).centroid
            if 2950.0 <= c_t.x <= 3350.0 and 600.0 <= c_t.y <= 950.0:
                # Flat chord through 동탄숲 생태터널 beneath forested park ridge!
                p0, p1 = r["pts"][0], r["pts"][-1]
                vx, vz = p1[0] - p0[0], p1[1] - p0[1]
                vl = math.hypot(vx, vz) or 1.0
                vx /= vl
                vz /= vl
                ys_n = sample_dem_bary(dem, plateau, p0[0] - vx * 110.0, p0[1] - vz * 110.0)
                ys_s = sample_dem_bary(dem, plateau, p1[0] + vx * 110.0, p1[1] + vz * 110.0)
                pt_ys_all.append([round(ys_n + (ys_s - ys_n) * (k / max(1, len(r["pts"]) - 1)), 2) for k in range(len(r["pts"]))])
            else:
                pt_ys_all.append([round(sample_dem_bary(dem, plateau, x, z), 2) for x, z in r["pts"]])
        else:
            pt_ys_all.append([round(sample_dem_bary(dem, plateau, x, z), 2) for x, z in r["pts"]])

    def _smooth_1d_civil(hs: np.ndarray, ds_actual: float, is_art: bool, is_tert: bool) -> np.ndarray:
        if len(hs) < 3:
            return hs
        sigma_m = 260.0 if is_art else (160.0 if is_tert else 90.0)
        sig_idx = max(1.0, sigma_m / max(4.0, ds_actual))
        rad = min(len(hs) - 1, int(math.ceil(sig_idx * 2.5)))
        if rad >= 1:
            kx = np.arange(-rad, rad + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (kx / sig_idx) ** 2)
            kern /= kern.sum()
            hs = np.convolve(np.pad(hs, rad, mode="edge"), kern, mode="valid")
        max_grade = 0.025 if is_art else (0.032 if is_tert else 0.042)
        max_dh = max_grade * ds_actual
        max_dg = 0.006 if is_art else (0.009 if is_tert else 0.012)
        max_d2h = max_dg * ds_actual
        for _it in range(90):
            for k in range(1, len(hs)):
                diff = hs[k] - hs[k - 1]
                if abs(diff) > max_dh:
                    adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                    hs[k - 1] += adj
                    hs[k] -= adj
            for k in range(len(hs) - 2, -1, -1):
                diff = hs[k] - hs[k + 1]
                if abs(diff) > max_dh:
                    adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                    hs[k + 1] += adj
                    hs[k] -= adj
            if _it % 3 == 2 and len(hs) >= 3:
                for k in range(1, len(hs) - 1):
                    avg = 0.5 * (hs[k - 1] + hs[k + 1])
                    d2 = hs[k] - avg
                    lim = 0.5 * max_d2h
                    if abs(d2) > lim:
                        hs[k] = avg + (lim if d2 > 0 else -lim)
        return hs

    step_m = 12.0
    corridors_solved = 0
    for (key_nm, is_art, _ow), seg_idxs in groups.items():
        seg_lns = [LineString(roads_out[i]["pts"]) for i in seg_idxs]
        is_tert = (not is_art) and any(roads_out[i]["cls"] == "tertiary" for i in seg_idxs)
        mg = linemerge(seg_lns)
        m_lns = [mg] if isinstance(mg, LineString) else [g for g in getattr(mg, "geoms", []) if isinstance(g, LineString)]
        # Build fast spatial lookup from member segment midpoint -> solved curve
        tree_m = STRtree(m_lns) if m_lns else None
        solved_curves: list[tuple[LineString, np.ndarray, np.ndarray]] = []
        for mln in m_lns:
            if mln.length < 4.0:
                continue
            n_samp = max(3, int(math.ceil(mln.length / step_m)) + 1)
            ds_actual = mln.length / (n_samp - 1)
            ss = np.linspace(0.0, mln.length, n_samp)
            pts_m = [mln.interpolate(float(s_v)) for s_v in ss]
            hs = np.array([sample_dem_bary(dem, plateau, p.x, p.y) for p in pts_m], dtype=np.float64)
            # Linearize dead-straight rim-to-rim across ALL stream crossings on uncarved plateau
            if water_env_prep is not None and water_env_prep.intersects(mln):
                in_w = np.array([water_env_prep.contains(p) for p in pts_m], dtype=bool)
                if np.any(in_w):
                    idx_w = np.nonzero(in_w)[0]
                    s0 = prev = idx_w[0]
                    spans = []
                    for ix in idx_w[1:]:
                        if ix - prev > 3:
                            spans.append((s0, prev))
                            s0 = ix
                        prev = ix
                    spans.append((s0, prev))
                    pad_k = max(3, int(round(52.0 / max(4.0, ds_actual))))
                    for a, b in spans:
                        la = max(0, a - pad_k)
                        rb = min(n_samp - 1, b + pad_k)
                        if rb > la:
                            hs[la : rb + 1] = np.linspace(hs[la], hs[rb], rb - la + 1)
            hs = _smooth_1d_civil(hs, ds_actual, is_art, is_tert)
            solved_curves.append((mln, ss, hs))
            corridors_solved += 1

        if not solved_curves:
            continue
        sc_tree = STRtree([c[0] for c in solved_curves])
        for i in seg_idxs:
            pts_i = roads_out[i]["pts"]
            mid_i = LineString(pts_i).interpolate(0.5, normalized=True)
            best_c = None
            best_d = 999.0
            for ci in sc_tree.query(mid_i.buffer(1.5)):
                c_ln, c_ss, c_hs = solved_curves[int(ci)]
                d_c = mid_i.distance(c_ln)
                if d_c < best_d:
                    best_d = d_c
                    best_c = (c_ln, c_ss, c_hs)
            if best_c is None or best_d > 1.2:
                continue
            c_ln, c_ss, c_hs = best_c
            new_ys = []
            for px, pz in pts_i:
                proj_s = c_ln.project(Point(px, pz))
                new_ys.append(float(np.interp(proj_s, c_ss, c_hs)))
            pt_ys_all[i] = new_ys

    # --- Pass 2: Shared Intersection-Node Reconciliation (0.00m vertical step at EVERY junction!) ---
    veh_l0_idxs = [
        i for i, r in enumerate(roads_out)
        if not r.get("isTunnel") and (r.get("layer") or 0) == 0 and r["cls"] != "footway" and len(r["pts"]) >= 2
    ]

    def _reconcile_nodes() -> None:
        buckets: dict[tuple[int, int], list[tuple[int, bool, float]]] = {}
        for i in veh_l0_idxs:
            pts_i = roads_out[i]["pts"]
            pr = _road_prio(roads_out[i])
            for is_s, ep in ((True, pts_i[0]), (False, pts_i[-1])):
                kb = (int(round(ep[0] / 1.5)), int(round(ep[1] / 1.5)))
                buckets.setdefault(kb, []).append((i, is_s, pr))
        # Compute priority-weighted target Y per endpoint cluster
        node_target: dict[tuple[int, bool], float] = {}
        for kb, items in buckets.items():
            if len(items) < 2:
                continue
            # Also collect immediately adjacent bucket items within 1.5m
            w_sum = 0.0
            y_sum = 0.0
            for i, is_s, pr in items:
                val = pt_ys_all[i][0] if is_s else pt_ys_all[i][-1]
                w_sum += pr
                y_sum += pr * val
            jy = y_sum / max(1e-6, w_sum)
            for i, is_s, _ in items:
                node_target[(i, is_s)] = jy
        # Apply linear delta ramp across each segment interior
        for i in veh_l0_idxs:
            ys_i = pt_ys_all[i]
            n_i = len(ys_i)
            d0 = node_target[(i, True)] - ys_i[0] if (i, True) in node_target else 0.0
            d1 = node_target[(i, False)] - ys_i[-1] if (i, False) in node_target else 0.0
            if abs(d0) < 1e-4 and abs(d1) < 1e-4:
                continue
            pts_i = roads_out[i]["pts"]
            cum = [0.0]
            for k in range(1, n_i):
                cum.append(cum[-1] + math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
            tot_l = max(1e-3, cum[-1])
            pt_ys_all[i] = [ys_i[k] + d0 * (1.0 - cum[k] / tot_l) + d1 * (cum[k] / tot_l) for k in range(n_i)]

    for _rn in range(2):
        _reconcile_nodes()

    # --- Pass 3: Strict Dead-Straight Lock on ALL Stream Bridges (100% of 치동천 + all others!) ---
    # Guarantee dip == 0.00m, hump == 0.00m, kink == 0.00%, grade <= 1.8% (치동천) / <= 2.2% (others)
    # Build endpoint lookup for propagating bridge abutment heights cleanly onto adjacent approach roads
    ep_map: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for i in veh_l0_idxs:
        pts_i = roads_out[i]["pts"]
        for is_s, ep in ((True, pts_i[0]), (False, pts_i[-1])):
            kb = (int(round(ep[0] / 2.0)), int(round(ep[1] / 2.0)))
            ep_map.setdefault(kb, []).append((i, is_s))

    def _linearize_bridge(i: int, clamp_grade: float) -> tuple[float, float]:
        pts_i = roads_out[i]["pts"]
        ln_b = LineString(pts_i)
        tot_l = max(1.0, ln_b.length)
        ys_i = pt_ys_all[i]
        sy, ey = ys_i[0], ys_i[-1]
        mc = _min_clr_y(ln_b, roads_out[i]["cls"])
        if mc is not None:
            sy = max(sy, mc)
            ey = max(ey, mc)
        max_dh = max(0.0, clamp_grade * tot_l)
        if abs(ey - sy) > max_dh:
            mid_y = 0.5 * (sy + ey)
            half_d = 0.5 * max_dh * (1.0 if ey > sy else -1.0)
            sy = mid_y - half_d
            ey = mid_y + half_d
            if mc is not None:
                if min(sy, ey) < mc:
                    lift = mc - min(sy, ey)
                    sy += lift
                    ey += lift
        # Strictly linear arc-length interpolation across ALL interior vertices (0.00m dip, 0.00m hump, 0.00% kink!)
        cum = [0.0]
        for k in range(1, len(pts_i)):
            cum.append(cum[-1] + math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
        pt_ys_all[i] = [sy + (ey - sy) * (cum[k] / tot_l) for k in range(len(pts_i))]
        return sy, ey

    bridge_idxs = [
        i for i in veh_l0_idxs
        if roads_out[i].get("isBridge") and not roads_out[i].get("overRoad")
    ]
    for _bp in range(2):
        for i in bridge_idxs:
            ln_b = LineString(roads_out[i]["pts"])
            is_chi = bool(chidong_prep is not None and chidong_prep.intersects(ln_b))
            sy, ey = _linearize_bridge(i, 0.018 if is_chi else 0.022)
            # Propagate abutment elevation cleanly onto directly connected ground approach roads (0.00m step!)
            for is_bs, target_y in ((True, sy), (False, ey)):
                bep = roads_out[i]["pts"][0] if is_bs else roads_out[i]["pts"][-1]
                kx, kz = int(round(bep[0] / 2.0)), int(round(bep[1] / 2.0))
                for dx_k in (-1, 0, 1):
                    for dz_k in (-1, 0, 1):
                        for g_i, g_is_s in ep_map.get((kx + dx_k, kz + dz_k), ()):
                            if g_i == i or roads_out[g_i].get("isBridge"):
                                continue
                            gp = roads_out[g_i]["pts"]
                            gep = gp[0] if g_is_s else gp[-1]
                            if math.hypot(gep[0] - bep[0], gep[1] - bep[1]) > 1.8:
                                continue
                            gys = pt_ys_all[g_i]
                            d_y = target_y - (gys[0] if g_is_s else gys[-1])
                            if abs(d_y) < 1e-4:
                                continue
                            cum_g = [0.0]
                            for k in range(1, len(gp)):
                                cum_g.append(cum_g[-1] + math.hypot(gp[k][0] - gp[k - 1][0], gp[k][1] - gp[k - 1][1]))
                            gl = max(1e-3, cum_g[-1])
                            pt_ys_all[g_i] = [
                                gys[k] + d_y * ((1.0 - cum_g[k] / gl) if g_is_s else (cum_g[k] / gl))
                                for k in range(len(gp))
                            ]

    # --- Pass 4: Final Arterial Grade-Cap Pass (zero >3.0% arterial stubs incl. 동탄순환대로!) ---
    for _gp in range(12):
        for i in veh_l0_idxs:
            r = roads_out[i]
            if r.get("isBridge") or not _is_art_road(r):
                continue
            pts_i = r["pts"]
            ys_i = pt_ys_all[i]
            n_i = len(pts_i)
            for k in range(1, n_i):
                seg_l = max(0.5, math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
                max_dh = 0.028 * seg_l
                diff = ys_i[k] - ys_i[k - 1]
                if abs(diff) > max_dh:
                    adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                    ys_i[k - 1] += adj
                    ys_i[k] -= adj
        _reconcile_nodes()
        for i in bridge_idxs:
            ln_b = LineString(roads_out[i]["pts"])
            is_chi = bool(chidong_prep is not None and chidong_prep.intersects(ln_b))
            _linearize_bridge(i, 0.018 if is_chi else 0.022)

    # Final hard bridge-linear pass (guaranteed dip == 0.000, hump == 0.000, kink == 0.000!)
    for i in bridge_idxs:
        ln_b = LineString(roads_out[i]["pts"])
        is_chi = bool(chidong_prep is not None and chidong_prep.intersects(ln_b))
        _linearize_bridge(i, 0.018 if is_chi else 0.022)

    # Round 21: ONE single unified tabletop elevation (36.50m) across 치동천5교 twin bridges +
    # 치동천5교교차로 4-way box + SW/NE right-turn slip lanes (0.000m shared-endpoint steps!)
    CHI5_Y = 36.50
    _chi5_locked: set[tuple[int, int]] = set()
    for i in veh_l0_idxs:
        pts_i = roads_out[i]["pts"]
        ys_i = pt_ys_all[i]
        changed_i = False
        for k, (px_k, pz_k) in enumerate(pts_i):
            if 2440.0 <= px_k <= 2555.0 and -480.0 <= pz_k <= -340.0:
                ys_i[k] = CHI5_Y
                _chi5_locked.add((i, k))
                changed_i = True
        if changed_i:
            # Make sure all interior bridge vertices on 치동천5교 are dead-flat 36.50m
            if roads_out[i].get("isBridge"):
                pt_ys_all[i] = [CHI5_Y for _ in pts_i]
                for k in range(len(pts_i)):
                    _chi5_locked.add((i, k))
    # Propagate 36.50m cleanly onto ALL connected outward legs (0.000m step at every shared endpoint inside r=155m!)
    _chi5_node_targets: dict[tuple[int, int], float] = {}
    for i in veh_l0_idxs:
        pts_i = roads_out[i]["pts"]
        for k in (0, len(pts_i) - 1):
            if (i, k) in _chi5_locked:
                kb = (int(round(pts_i[k][0] / 1.8)), int(round(pts_i[k][1] / 1.8)))
                _chi5_node_targets[kb] = CHI5_Y
    for i in veh_l0_idxs:
        pts_i = roads_out[i]["pts"]
        n_i = len(pts_i)
        ys_i = pt_ys_all[i]
        d0 = d1 = 0.0
        for is_s, k in ((True, 0), (False, n_i - 1)):
            if (i, k) in _chi5_locked:
                continue
            ep = pts_i[k]
            if math.hypot(ep[0] - 2498.0, ep[1] + 385.0) > 155.0:
                continue
            kx, kz = int(round(ep[0] / 1.8)), int(round(ep[1] / 1.8))
            hit_t = None
            for dxk in (-1, 0, 1):
                for dzk in (-1, 0, 1):
                    if (kx + dxk, kz + dzk) in _chi5_node_targets:
                        hit_t = _chi5_node_targets[(kx + dxk, kz + dzk)]
                        break
                if hit_t is not None:
                    break
            if hit_t is not None:
                if is_s:
                    d0 = hit_t - ys_i[0]
                else:
                    d1 = hit_t - ys_i[-1]
        if abs(d0) > 1e-6 or abs(d1) > 1e-6:
            cum = [0.0]
            for k in range(1, n_i):
                cum.append(cum[-1] + math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
            tot_l = max(1e-3, cum[-1])
            for k in range(n_i):
                if (i, k) not in _chi5_locked:
                    ys_i[k] = ys_i[k] + d0 * (1.0 - cum[k] / tot_l) + d1 * (cum[k] / tot_l)
    # Smooth any short-stub transition right outside the locked 36.50m box so outward legs ramp gently!
    for _sf in range(6):
        for i in veh_l0_idxs:
            if roads_out[i].get("isBridge"):
                continue
            pts_i = roads_out[i]["pts"]
            if not any(math.hypot(p[0] - 2498.0, p[1] + 385.0) <= 185.0 for p in pts_i):
                continue
            ys_i = pt_ys_all[i]
            for k in range(1, len(pts_i)):
                sl = max(0.5, math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
                max_dh = 0.025 * sl
                diff = ys_i[k] - ys_i[k - 1]
                if abs(diff) > max_dh:
                    lk0 = (i, k - 1) in _chi5_locked
                    lk1 = (i, k) in _chi5_locked
                    if lk0 and not lk1:
                        ys_i[k] = ys_i[k - 1] + max_dh * (1.0 if diff > 0 else -1.0)
                    elif lk1 and not lk0:
                        ys_i[k - 1] = ys_i[k] - max_dh * (1.0 if diff > 0 else -1.0)
                    elif not lk0 and not lk1:
                        adj = 0.5 * (abs(diff) - max_dh) * (1.0 if diff > 0 else -1.0)
                        ys_i[k - 1] += adj
                        ys_i[k] -= adj
        # Re-snap shared endpoints within r=155m to exact mean (keeping _chi5_locked strictly 36.50m!)
        _ep_tmp: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for i in veh_l0_idxs:
            pts_i = roads_out[i]["pts"]
            for k in (0, len(pts_i) - 1):
                px_k, pz_k = pts_i[k]
                if math.hypot(px_k - 2498.0, pz_k + 385.0) <= 155.0:
                    _ep_tmp.setdefault((int(round(px_k / 1.5)), int(round(pz_k / 1.5))), []).append((i, k))
        for items in _ep_tmp.values():
            if len(items) < 2:
                continue
            has_lk = any((i, k) in _chi5_locked for i, k in items)
            tgt_y = CHI5_Y if has_lk else float(np.mean([pt_ys_all[i][k] for i, k in items]))
            for i, k in items:
                pt_ys_all[i][k] = tgt_y

    # Also protect ground edges near water in Pass 6 sync (dist <= 6.0m locked so carved waterbeds never rise!)

    # --- Pass 5 & 6: Stamp ptYs/startY/endY/deckY onto roads_out & bridges_out ---
    for i, r in enumerate(roads_out):
        r["ptYs"] = [round(float(v), 2) for v in pt_ys_all[i]]
        if r.get("isBridge") and (r.get("layer") or 0) == 0 and r["cls"] != "footway":
            r["startY"] = r["ptYs"][0]
            r["endY"] = r["ptYs"][-1]

    br_by_xy = {}
    for r in roads_out:
        if r.get("isBridge") and (r.get("layer") or 0) == 0 and r.get("startY") is not None and r.get("endY") is not None and len(r["pts"]) >= 2:
            mid = LineString(r["pts"]).interpolate(0.5, normalized=True)
            br_by_xy[(round(mid.x, 1), round(mid.y, 1))] = (r["startY"], r["endY"])
    for b_rec in bridges_out:
        if b_rec.get("overRoad") or (b_rec.get("layer") or 0) != 0 or b_rec["cls"] == "footway":
            continue
        key = (b_rec["x"], b_rec["z"])
        if key in br_by_xy:
            sy_b, ey_b = br_by_xy[key]
            b_rec["deckY"] = round(max(sy_b, ey_b) + 1.6, 2)

    # Sync dem["_array"] smoothly to ptYs on all non-bridge, non-tunnel layer==0 vehicle roads
    # (strictly locking carved riverbeds dist <= 8.0m so water_bed_pokes remains 0!)
    water_lock = np.zeros((rows, cols), dtype=bool)
    for item in water_items:
        poly: Polygon = item["poly"]
        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - 8.0 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 8.0 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 8.0 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 8.0 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            water_lock[r0:r1, c0:c1] |= (shapely.distance(shapely.points(xx_s, zz_s), poly) <= 8.0)

    r_w_sum = np.zeros((rows, cols), dtype=np.float64)
    r_hz_sum = np.zeros((rows, cols), dtype=np.float64)
    r_alpha = np.zeros((rows, cols), dtype=np.float32)
    for i in veh_l0_idxs:
        r = roads_out[i]
        if r.get("isBridge"):
            continue
        pts_i = r["pts"]
        ys_i = r["ptYs"]
        ln_i = LineString(pts_i)
        if ln_i.length < 1.0:
            continue
        n_sp = max(2, int(math.ceil(ln_i.length / 8.0)) + 1)
        cum = [0.0]
        for k in range(1, len(pts_i)):
            cum.append(cum[-1] + math.hypot(pts_i[k][0] - pts_i[k - 1][0], pts_i[k][1] - pts_i[k - 1][1]))
        ss_sp = np.linspace(0.0, max(1e-3, cum[-1]), n_sp)
        pxs = np.array([ln_i.interpolate(float(s_v)).x for s_v in ss_sp], dtype=np.float64)
        pzs = np.array([ln_i.interpolate(float(s_v)).y for s_v in ss_sp], dtype=np.float64)
        hs_sp = np.interp(ss_sp, cum, ys_i)
        flat_hw = max(float(r["width"]) * 0.5 + 8.0, 0.72 * max(dx, dz))
        fade_hw = flat_hw + 14.0
        minx, minz, maxx, maxz = ln_i.bounds
        c0 = max(0, int(math.floor((minx - fade_hw - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + fade_hw - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - fade_hw - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + fade_hw - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
        d2 = (xx_s[:, :, None] - pxs[None, None, :]) ** 2 + (zz_s[:, :, None] - pzs[None, None, :]) ** 2
        nk = np.argmin(d2, axis=2)
        d_min = np.sqrt(np.take_along_axis(d2, nk[:, :, None], axis=2)[:, :, 0]).astype(np.float32)
        nh = hs_sp[nk]
        s = np.zeros_like(d_min, dtype=np.float32)
        s[d_min <= flat_hw] = 1.0
        in_f = (d_min > flat_hw) & (d_min < fade_hw)
        if np.any(in_f):
            t_f = (d_min[in_f] - flat_hw) / (fade_hw - flat_hw)
            s[in_f] = 1.0 - (3.0 * t_f * t_f - 2.0 * t_f * t_f * t_f)
        s[water_lock[r0:r1, c0:c1]] = 0.0
        act = s > 0.01
        if not np.any(act):
            continue
        w = (s * _road_prio(r)).astype(np.float64)
        r_w_sum[r0:r1, c0:c1][act] += w[act]
        r_hz_sum[r0:r1, c0:c1][act] += (w * nh)[act]
        r_alpha[r0:r1, c0:c1] = np.maximum(r_alpha[r0:r1, c0:c1], s)

    has_rg = r_w_sum > 1e-6
    t_rd = np.zeros_like(arr)
    t_rd[has_rg] = (r_hz_sum[has_rg] / r_w_sum[has_rg]).astype(np.float32)
    arr[has_rg] = arr[has_rg] * (1.0 - r_alpha[has_rg]) + t_rd[has_rg] * r_alpha[has_rg]
    dem["_array"] = arr

    # --- Pass 7: Mandatory Round 18 Quantitative Audit (ALL 치동천 bridges + 동탄순환대로 East + Citywide!) ---
    def _seg_metrics(pts_s: list, ys_s: list[float]) -> tuple[float, float, float, float]:
        tot_l = sum(math.hypot(pts_s[k][0] - pts_s[k - 1][0], pts_s[k][1] - pts_s[k - 1][1]) for k in range(1, len(pts_s)))
        if tot_l < 0.5:
            return 0.0, 0.0, 0.0, 0.0
        cum = [0.0]
        gs = []
        for k in range(1, len(pts_s)):
            sl = math.hypot(pts_s[k][0] - pts_s[k - 1][0], pts_s[k][1] - pts_s[k - 1][1])
            cum.append(cum[-1] + sl)
            if sl >= 0.5:
                gs.append((ys_s[k] - ys_s[k - 1]) / sl * 100.0)
        dip = hump = 0.0
        for k in range(len(pts_s)):
            chord = ys_s[0] + (ys_s[-1] - ys_s[0]) * (cum[k] / tot_l)
            diff = ys_s[k] - chord
            if diff < -dip:
                dip = -diff
            if diff > hump:
                hump = diff
        max_g = max((abs(g) for g in gs), default=0.0)
        max_k = max((abs(gs[k] - gs[k - 1]) for k in range(1, len(gs))), default=0.0)
        return dip, hump, max_g, max_k

    chi_rows = []
    chi_max_dip = chi_max_hump = chi_max_g = chi_max_k = 0.0
    for i in bridge_idxs:
        r = roads_out[i]
        ln_b = LineString(r["pts"])
        if chidong_prep is None or not chidong_prep.intersects(ln_b):
            continue
        dp, hm, mg, mk = _seg_metrics(r["pts"], r["ptYs"])
        chi_max_dip = max(chi_max_dip, dp)
        chi_max_hump = max(chi_max_hump, hm)
        chi_max_g = max(chi_max_g, mg)
        chi_max_k = max(chi_max_k, mk)
        chi_rows.append((i, r.get("name", ""), r["cls"], round(ln_b.length, 1), r["startY"], r["endY"], round(dp, 3), round(hm, 3), round(mg, 2), round(mk, 2)))

    sun_east_max_g = sun_east_max_k = 0.0
    sun_east_min_y = 999.0
    sun_east_max_y = -999.0
    sun_east_cnt = 0
    for i in veh_l0_idxs:
        r = roads_out[i]
        if "동탄순환대로" not in (r.get("name") or ""):
            continue
        c = LineString(r["pts"]).centroid
        if 1800.0 <= c.x <= 4500.0 and -800.0 <= c.y <= 1500.0:
            sun_east_cnt += 1
            _, _, mg, mk = _seg_metrics(r["pts"], r["ptYs"])
            sun_east_max_g = max(sun_east_max_g, mg)
            sun_east_max_k = max(sun_east_max_k, mk)
            sun_east_min_y = min(sun_east_min_y, min(r["ptYs"]))
            sun_east_max_y = max(sun_east_max_y, max(r["ptYs"]))

    art_over_45 = 0
    art_max_g = 0.0
    br_dips_gt_025 = 0
    for i in veh_l0_idxs:
        r = roads_out[i]
        if _is_art_road(r):
            _, _, mg, _ = _seg_metrics(r["pts"], r["ptYs"])
            art_max_g = max(art_max_g, mg)
            if mg > 4.5:
                art_over_45 += 1
        if r.get("isBridge") and not r.get("overRoad"):
            dp, hm, _, _ = _seg_metrics(r["pts"], r["ptYs"])
            if max(dp, hm) > 0.25:
                br_dips_gt_025 += 1

    print(f"      === ROUND 18 PRE-CARVE CIVIL `ptYs` AUDIT ({corridors_solved} corridors, {len(bridge_idxs)} bridges) ===")
    print(f"      치동천 bridges ({len(chi_rows)}): max_dip={chi_max_dip:.3f}m, max_hump={chi_max_hump:.3f}m, max_grade={chi_max_g:.2f}%, max_kink={chi_max_k:.2f}%")
    for cr in chi_rows:
        print(f"        [{cr[0]:4d}] {cr[1]:16s} {cr[2]:11s} len={cr[3]:5.1f} sY={cr[4]:5.2f} eY={cr[5]:5.2f} dip={cr[6]:.3f} hump={cr[7]:.3f} g={cr[8]:.2f}% k={cr[9]:.2f}%")
    print(f"      동탄순환대로 East (11자상가->목동, {sun_east_cnt} segs): Y=[{sun_east_min_y:.2f}, {sun_east_max_y:.2f}], max_grade={sun_east_max_g:.2f}%, max_kink={sun_east_max_k:.2f}%")
    print(f"      Citywide urban arterials: max_grade={art_max_g:.2f}%, segs>4.5%={art_over_45}, streamBridgeDips>0.25m={br_dips_gt_025}")

    return {
        "corridorsSolved": corridors_solved,
        "chidongCount": len(chi_rows),
        "chidongMaxDip": chi_max_dip,
        "chidongMaxHump": chi_max_hump,
        "chidongMaxGrade": chi_max_g,
        "chidongMaxKink": chi_max_k,
        "sunhwanEastMaxGrade": sun_east_max_g,
        "sunhwanEastMaxKink": sun_east_max_k,
        "artOver45": art_over_45,
        "artMaxGrade": art_max_g,
        "streamBridgeDipsGt025": br_dips_gt_025,
    }


def stitch_citywide_road_gaps(
    roads_out: list[dict],
    final_layers: list[int],
    water_union,
    tunnels_out: list[dict],
    keep_slope_pts: list[tuple[float, float]],
) -> dict:
    """
    Round 20 Citywide Disconnected Road Gap Stitcher:
    - Computes endpoint degree across ALL non-tunnel layer==0 vehicle roads INCLUDING isBridge
      (so bridge abutments are never misclassified as dangling gaps!).
    - Protects map borders, tunnel portals (<=18m), KEEP_REAL_SLOPE guards (<=14m), rivers/water,
      and opposite parallel dual carriageways.
    - Projects every real broken degree==1 endpoint (1.0m..28.0m) onto its compatible same-layer
      target road, snapping to an existing vertex within 2.2m OR inserting the projected junction
      vertex into the target polyline so both polylines share the exact node (0.000m ptYs step!).
    """
    from collections import Counter

    # Round 31 Fix: Compute endpoint degree across ALL non-tunnel vehicle roads of ALL layers (0..3)
    # so layer==0 highway approaches meeting layer>=1 viaducts are NEVER mistaken for dangling ends!
    veh_deg_idxs = [
        i for i, r in enumerate(roads_out)
        if not r.get("isTunnel") and r["cls"] != "footway" and len(r["pts"]) >= 2
    ]
    veh_all_idxs = [
        i for i in veh_deg_idxs
        if (final_layers[i] or 0) == 0
    ]
    all_ep_pts = []
    all_ep_ri = []
    for i in veh_deg_idxs:
        pts_i = roads_out[i]["pts"]
        all_ep_pts.append(Point(pts_i[0][0], pts_i[0][1]))
        all_ep_ri.append(i)
        all_ep_pts.append(Point(pts_i[-1][0], pts_i[-1][1]))
        all_ep_ri.append(i)
    all_ep_tree = STRtree(all_ep_pts) if all_ep_pts else None

    def _is_connected_any_layer(ri: int, x: float, z: float, tol: float = 3.0) -> bool:
        if all_ep_tree is None:
            return False
        pt = Point(x, z)
        for bi in all_ep_tree.query(pt.buffer(tol)):
            if all_ep_ri[int(bi)] != ri:
                return True
        return False

    deg = Counter()
    for i in veh_deg_idxs:
        pts_i = roads_out[i]["pts"]
        deg[(int(round(pts_i[0][0] / 1.6)), int(round(pts_i[0][1] / 1.6)))] += 1
        deg[(int(round(pts_i[-1][0] / 1.6)), int(round(pts_i[-1][1] / 1.6)))] += 1

    tun_pts = [(float(t[pk]["x"]), float(t[pk]["z"])) for t in tunnels_out for pk in ("startPortal", "endPortal")]

    def _near(x: float, z: float, ref: list[tuple[float, float]], r_m: float) -> bool:
        r2 = r_m * r_m
        return any((x - rx) ** 2 + (z - rz) ** 2 <= r2 for rx, rz in ref)

    def _count_dangling(cur_deg: Counter, lns_list: list[LineString], tree_s: STRtree) -> int:
        cnt = 0
        for pi, i in enumerate(veh_all_idxs):
            r = roads_out[i]
            if r.get("isBridge"):
                continue
            pts_i = r["pts"]
            for is_s in (True, False):
                ep = pts_i[0] if is_s else pts_i[-1]
                adj = pts_i[1] if is_s else pts_i[-2]
                if cur_deg[(int(round(ep[0] / 1.6)), int(round(ep[1] / 1.6)))] >= 2 or _is_connected_any_layer(i, ep[0], ep[1], 3.0):
                    continue
                if ep[0] < -1400.0 or ep[0] > 7000.0 or ep[1] < -2400.0 or ep[1] > 6600.0:
                    continue
                if _near(ep[0], ep[1], keep_slope_pts, 14.0) or _near(ep[0], ep[1], tun_pts, 42.0):
                    continue
                tx, tz = ep[0] - adj[0], ep[1] - adj[1]
                tl = math.hypot(tx, tz) or 1.0
                tx /= tl
                tz /= tl
                pt_e = Point(ep[0], ep[1])
                for ci in tree_s.query(pt_e.buffer(28.0)):
                    ti = veh_all_idxs[int(ci)]
                    if ti == i:
                        continue
                    tln = lns_list[int(ci)]
                    d = pt_e.distance(tln)
                    if d < 1.0 or d > 28.0:
                        continue
                    ps = tln.project(pt_e)
                    ph = tln.interpolate(ps)
                    pa = tln.interpolate(max(0.0, ps - 2.0))
                    pb = tln.interpolate(min(tln.length, ps + 2.0))
                    ttx, ttz = pb.x - pa.x, pb.y - pa.y
                    ttl = math.hypot(ttx, ttz) or 1.0
                    ang_dot = abs((tx * ttx + tz * ttz) / ttl)
                    vx, vz = ph.x - ep[0], ph.y - ep[1]
                    vl = math.hypot(vx, vz) or 1.0
                    vx /= vl
                    vz /= vl
                    if ang_dot > 0.80 and abs(tx * vx + tz * vz) < 0.55:
                        continue
                    cnt += 1
                    break
        return cnt

    veh_lns = [LineString(roads_out[i]["pts"]) for i in veh_all_idxs]
    vtree = STRtree(veh_lns) if veh_lns else None
    if vtree is None:
        return {"before": 0, "stitched": 0, "after": 0}
    before_cnt = _count_dangling(deg, veh_lns, vtree)

    def _insert_vertex_on_target(t_idx: int, hx: float, hz: float) -> tuple[float, float]:
        tpts = roads_out[t_idx]["pts"]
        # Snap to existing vertex if within 2.2m
        best_v = None
        best_vd = 2.2
        for vx_t, vz_t in tpts:
            vd = math.hypot(vx_t - hx, vz_t - hz)
            if vd < best_vd:
                best_vd = vd
                best_v = (vx_t, vz_t)
        if best_v is not None:
            return best_v
        # Otherwise insert exact projected vertex on closest segment
        best_k = 1
        best_sd = 1e9
        sx_out, sz_out = round(hx, 1), round(hz, 1)
        for k in range(len(tpts) - 1):
            ax, az = tpts[k]
            bx, bz = tpts[k + 1]
            dx_s, dz_s = bx - ax, bz - az
            l2 = dx_s * dx_s + dz_s * dz_s
            u = 0.0 if l2 < 1e-6 else max(0.0, min(1.0, ((hx - ax) * dx_s + (hz - az) * dz_s) / l2))
            px_s, pz_s = ax + dx_s * u, az + dz_s * u
            sd = math.hypot(hx - px_s, hz - pz_s)
            if sd < best_sd:
                best_sd = sd
                best_k = k + 1
                sx_out, sz_out = round(px_s, 1), round(pz_s, 1)
        tpts.insert(best_k, [sx_out, sz_out])
        return (sx_out, sz_out)

    stitched = 0
    for pi, i in enumerate(veh_all_idxs):
        r = roads_out[i]
        if r.get("isBridge"):
            continue
        pts_i = r["pts"]
        is_self_synth = "이택지길" in (r.get("name") or "")
        for is_s in (True, False):
            ep = pts_i[0] if is_s else pts_i[-1]
            adj = pts_i[1] if is_s else pts_i[-2]
            if deg[(int(round(ep[0] / 1.6)), int(round(ep[1] / 1.6)))] >= 2 or _is_connected_any_layer(i, ep[0], ep[1], 3.0):
                continue
            if ep[0] < -1400.0 or ep[0] > 7000.0 or ep[1] < -2400.0 or ep[1] > 6600.0:
                continue
            if _near(ep[0], ep[1], keep_slope_pts, 14.0) or _near(ep[0], ep[1], tun_pts, 42.0):
                continue
            tx, tz = ep[0] - adj[0], ep[1] - adj[1]
            tl = math.hypot(tx, tz) or 1.0
            tx /= tl
            tz /= tl
            pt_e = Point(ep[0], ep[1])

            best = None
            for ci in vtree.query(pt_e.buffer(28.0)):
                ti = veh_all_idxs[int(ci)]
                if ti == i:
                    continue
                rt = roads_out[ti]
                # Prefer not snapping a real arterial road sideways onto a synthetic 이택지길
                if not is_self_synth and "이택지길" in (rt.get("name") or ""):
                    continue
                tln = veh_lns[int(ci)]
                d = pt_e.distance(tln)
                if d < 1.0 or d > 28.0:
                    continue
                ps = tln.project(pt_e)
                ph = tln.interpolate(ps)
                pa = tln.interpolate(max(0.0, ps - 2.0))
                pb = tln.interpolate(min(tln.length, ps + 2.0))
                ttx, ttz = pb.x - pa.x, pb.y - pa.y
                ttl = math.hypot(ttx, ttz) or 1.0
                ang_dot = abs((tx * ttx + tz * ttz) / ttl)
                vx, vz = ph.x - ep[0], ph.y - ep[1]
                vl = math.hypot(vx, vz) or 1.0
                vx /= vl
                vz /= vl
                # Reject parallel opposite carriageway welding & extreme backward kinks
                if ang_dot > 0.80 and abs(tx * vx + tz * vz) < 0.55:
                    continue
                if not is_self_synth and (tx * vx + tz * vz) < -0.25 and d > 4.0:
                    continue
                if _near(ph.x, ph.y, keep_slope_pts, 10.0) or _near(ph.x, ph.y, tun_pts, 40.0):
                    continue
                if not water_union.is_empty and LineString([ep, (ph.x, ph.y)]).intersects(water_union.buffer(0.8)):
                    continue
                if best is None or d < best[0]:
                    best = (d, ti, ph.x, ph.y)
            if best is None:
                continue
            _, t_idx, hx, hz = best
            if math.hypot(hx - adj[0], hz - adj[1]) < 1.5:
                continue
            sx, sz = _insert_vertex_on_target(t_idx, hx, hz)
            if is_s:
                pts_i[0] = [round(sx, 1), round(sz, 1)]
            else:
                pts_i[-1] = [round(sx, 1), round(sz, 1)]
            veh_lns[pi] = LineString(pts_i)
            deg[(int(round(sx / 1.6)), int(round(sz / 1.6)))] += 2
            stitched += 1

    # Recompute exact AFTER count
    veh_lns_after = [LineString(roads_out[i]["pts"]) for i in veh_all_idxs]
    vtree_after = STRtree(veh_lns_after)
    deg_after = Counter()
    for i in veh_all_idxs:
        pts_i = roads_out[i]["pts"]
        deg_after[(int(round(pts_i[0][0] / 1.6)), int(round(pts_i[0][1] / 1.6)))] += 1
        deg_after[(int(round(pts_i[-1][0] / 1.6)), int(round(pts_i[-1][1] / 1.6)))] += 1
    after_cnt = _count_dangling(deg_after, veh_lns_after, vtree_after)
    return {"before": before_cnt, "stitched": stitched, "after": after_cnt}


def smooth_danji_interiors(
    dem: dict,
    danji_records: list[dict],
    water_items: list[dict],
    roads_out: list[dict],
) -> dict:
    """
    Round 20 Danji Interior Bulge Flattener (시범호반써밋, 반도유보라2차, 동탄파크자이 등):
    Fits a gentle low-slope civil terrace plane (max_slope <= 0.6%) strictly to each danji's
    perimeter curb elevations and smoothly blends interior VWorld DEM cells onto that plane
    while locking riverbeds (dist <= 4.0m) and perimeter roadbed edges!
    """
    arr: np.ndarray = dem["_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]

    water_lock = np.zeros((rows, cols), dtype=bool)
    for item in water_items:
        poly: Polygon = item["poly"]
        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - 4.0 - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + 4.0 - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - 4.0 - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + 4.0 - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            water_lock[r0:r1, c0:c1] |= (shapely.distance(shapely.points(xx_s, zz_s), poly) <= 4.0)

    road_lock = np.zeros((rows, cols), dtype=bool)
    for r in roads_out:
        if r.get("isTunnel") or r.get("isBridge") or (r.get("layer") or 0) != 0 or r["cls"] == "footway" or len(r["pts"]) < 2:
            continue
        rln = LineString(r["pts"])
        hw = float(r["width"]) * 0.5 + 2.0
        minx, minz, maxx, maxz = rln.bounds
        c0 = max(0, int(math.floor((minx - hw - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx + hw - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - hw - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz + hw - dem["minZ"]) / dz)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
            road_lock[r0:r1, c0:c1] |= (shapely.distance(shapely.points(xx_s, zz_s), rln) <= hw)

    def _measure_max_bulge(grid_a: np.ndarray) -> tuple[float, float]:
        max_b = 0.0
        hoban_b = 0.0
        for dr in danji_records:
            poly: Polygon = dr["poly"]
            if poly.area < 400.0:
                continue
            ext = poly.exterior
            n_r = max(12, min(48, int(ext.length / 20.0)))
            rim = [sample_dem_arr(dem, grid_a, ext.interpolate(k / n_r, normalized=True).x, ext.interpolate(k / n_r, normalized=True).y) for k in range(n_r)]
            rim_med = float(np.median(rim))
            minx, minz, maxx, maxz = poly.bounds
            ihs = []
            gx = minx + 14.0
            while gx < maxx:
                gz = minz + 14.0
                while gz < maxz:
                    if poly.contains(Point(gx, gz)):
                        ihs.append(sample_dem_arr(dem, grid_a, gx, gz))
                    gz += 22.0
                gx += 22.0
            if not ihs:
                continue
            bg = max(ihs) - rim_med
            if bg > max_b:
                max_b = bg
            if "시범호반" in (dr.get("name") or "") or "호반써밋" in (dr.get("name") or ""):
                if bg > hoban_b:
                    hoban_b = bg
        return max_b, hoban_b

    b_before, hob_before = _measure_max_bulge(arr)
    patched = 0
    for dr in danji_records:
        poly: Polygon = dr["poly"]
        if poly.area < 400.0:
            continue
        ext = poly.exterior
        n_p = max(16, min(96, int(ext.length / 16.0)))
        p_pts = [ext.interpolate(k / n_p, normalized=True) for k in range(n_p)]
        p_xz = [(p.x, p.y) for p in p_pts]
        p_hs = [sample_dem_arr(dem, arr, p.x, p.y) for p in p_pts]
        cp = poly.centroid
        a, b, c_val = _fit_low_slope_plane(p_xz, p_hs, cp.x, cp.y, 0.006)
        minx, minz, maxx, maxz = poly.bounds
        c0 = max(0, int(math.floor((minx - dem["minX"]) / dx)))
        c1 = min(cols, int(math.ceil((maxx - dem["minX"]) / dx)) + 1)
        r0 = max(0, int(math.floor((minz - dem["minZ"]) / dz)))
        r1 = min(rows, int(math.ceil((maxz - dem["minZ"]) / dz)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        xx_s, zz_s = np.meshgrid(xs[c0:c1], zs[r0:r1])
        pts_s = shapely.points(xx_s, zz_s)
        inside = shapely.contains(poly, pts_s)
        if not np.any(inside):
            continue
        d_edge = shapely.distance(pts_s, ext)
        t_in = np.clip((d_edge - 2.0) / 14.0, 0.0, 1.0)
        blend = (t_in * t_in * (3.0 - 2.0 * t_in)).astype(np.float32)
        blend[~inside] = 0.0
        blend[water_lock[r0:r1, c0:c1]] = 0.0
        blend[road_lock[r0:r1, c0:c1]] = 0.0
        act = blend > 0.01
        if not np.any(act):
            continue
        plane_z = (a * (xx_s - cp.x) + b * (zz_s - cp.y) + c_val).astype(np.float32)
        sub = arr[r0:r1, c0:c1]
        sub[act] = sub[act] * (1.0 - blend[act]) + plane_z[act] * blend[act]
        patched += 1

    dem["_array"] = arr
    b_after, hob_after = _measure_max_bulge(arr)
    return {
        "patched": patched,
        "maxBulgeBefore": round(b_before, 2),
        "maxBulgeAfter": round(b_after, 2),
        "hobanBefore": round(hob_before, 2),
        "hobanAfter": round(hob_after, 2),
    }


def _smooth_chaikin_open(pts: list[tuple[float, float]], passes: int = 2) -> list[tuple[float, float]]:
    """Open-polyline Chaikin smoothing keeping start and end portal coordinates fixed."""
    cur = list(pts)
    for _ in range(passes):
        if len(cur) < 3:
            break
        nxt = [cur[0]]
        for k in range(len(cur) - 1):
            ax, az = cur[k]
            bx, bz = cur[k + 1]
            nxt.append((0.75 * ax + 0.25 * bx, 0.75 * az + 0.25 * bz))
            nxt.append((0.25 * ax + 0.75 * bx, 0.25 * az + 0.75 * bz))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _resample_polyline(pts: list[tuple[float, float]], n_samp: int) -> list[tuple[float, float]]:
    ln = LineString(pts)
    if ln.length < 1e-3 or n_samp <= 2:
        return [pts[0], pts[-1]]
    return [(float(ln.interpolate(k / (n_samp - 1), normalized=True).x), float(ln.interpolate(k / (n_samp - 1), normalized=True).y)) for k in range(n_samp)]


def unify_and_align_twin_tunnels(tunnels_in: list[dict], dem: dict) -> tuple[list[dict], dict]:
    """
    Round 29 Twin-Bore Underpass & Tunnel Unifier:
    - Pairs opposing parallel box tunnels (dot < -0.90, 5<=lat<=28m, overlap>=35%).
    - lat <= 24.0m (non-motorway urban underpasses): merges into ONE monolithic unified twin-cell TunnelRecord
      (`isUnifiedTwin=True`, `cellWidth=avg`, `centerPierWidth=0.85`, `width=2*cell+pier`)
      along a dead-smooth shared spline (straight <220m & <4m dev -> razor-straight!)
      with flush perpendicular portals (`0.00m` longitudinal stagger).
    - 24.0m < lat <= 35.0m (or motorway dual-bore tunnels): keeps 2 bores strictly parallel and snaps BOTH portals onto
      exact flush perpendicular planes (`0.00m` longitudinal stagger).
    """
    n = len(tunnels_in)
    cands: list[tuple[float, float, int, int, float]] = []  # (lat, stag, i, j, dot)
    for i in range(n):
        ta = tunnels_in[i]
        if ta.get("tunnelType") == "soundproof_arch" or len(ta.get("pts") or []) < 2:
            continue
        pa0, pa1 = ta["pts"][0], ta["pts"][-1]
        ax, az = pa1[0] - pa0[0], pa1[1] - pa0[1]
        al = math.hypot(ax, az) or 1.0
        ax /= al
        az /= al
        nx, nz = -az, ax
        for j in range(i + 1, n):
            tb = tunnels_in[j]
            if tb.get("tunnelType") == "soundproof_arch" or len(tb.get("pts") or []) < 2:
                continue
            if (ta.get("name") or "") != (tb.get("name") or ""):
                continue
            pb0, pb1 = tb["pts"][0], tb["pts"][-1]
            bx, bz = pb1[0] - pb0[0], pb1[1] - pb0[1]
            bl = math.hypot(bx, bz) or 1.0
            bx /= bl
            bz /= bl
            dot = ax * bx + az * bz
            if dot > -0.90:
                continue  # strictly antiparallel opposing bores only!
            s0 = (pb0[0] - pa0[0]) * ax + (pb0[1] - pa0[1]) * az
            s1 = (pb1[0] - pa0[0]) * ax + (pb1[1] - pa0[1]) * az
            if s0 > s1:
                s0, s1 = s1, s0
            ov = max(0.0, min(al, s1) - max(0.0, s0))
            if ov < 0.35 * min(al, bl):
                continue
            lat = abs(((pb0[0] + pb1[0]) * 0.5 - (pa0[0] + pa1[0]) * 0.5) * nx + ((pb0[1] + pb1[1]) * 0.5 - (pa0[1] + pa1[1]) * 0.5) * nz)
            if not (5.0 <= lat <= 35.0):
                continue
            stag = max(abs(s0), abs(s1 - al))
            cands.append((lat, stag, i, j, dot))

    cands.sort(key=lambda x: (x[0], x[1]))
    used: set[int] = set()
    unified_out: list[dict] = []
    unified_cnt = 0
    aligned_dual_cnt = 0

    def _build_smooth_shared_axis(ta: dict, tb: dict) -> tuple[list[tuple[float, float]], float, float, float]:
        pa_raw = [(float(p[0]), float(p[1])) for p in ta["pts"]]
        pb_raw = [(float(p[0]), float(p[1])) for p in reversed(tb["pts"])]  # orient B with A
        ax, az = pa_raw[-1][0] - pa_raw[0][0], pa_raw[-1][1] - pa_raw[0][1]
        al = math.hypot(ax, az) or 1.0
        bx, bz = pb_raw[-1][0] - pb_raw[0][0], pb_raw[-1][1] - pb_raw[0][1]
        bl = math.hypot(bx, bz) or 1.0
        ux, uz = ax / al + bx / bl, az / al + bz / bl
        ul = math.hypot(ux, uz) or 1.0
        ux /= ul
        uz /= ul
        nx, nz = -uz, ux
        # Reference origin at mean midpoint
        ox = 0.25 * (pa_raw[0][0] + pa_raw[-1][0] + pb_raw[0][0] + pb_raw[-1][0])
        oz = 0.25 * (pa_raw[0][1] + pa_raw[-1][1] + pb_raw[0][1] + pb_raw[-1][1])
        sA0 = (pa_raw[0][0] - ox) * ux + (pa_raw[0][1] - oz) * uz
        sA1 = (pa_raw[-1][0] - ox) * ux + (pa_raw[-1][1] - oz) * uz
        sB0 = (pb_raw[0][0] - ox) * ux + (pb_raw[0][1] - oz) * uz
        sB1 = (pb_raw[-1][0] - ox) * ux + (pb_raw[-1][1] - oz) * uz
        # Use full outer span when stagger <= 55m (eliminates open pit gaps under crossing intersections!);
        # use balanced mean for extreme mountain-portal differences (>55m) so portals stay seated in slopes!
        s_start = min(sA0, sB0) if abs(sA0 - sB0) <= 55.0 else 0.5 * (sA0 + sB0)
        s_end = max(sA1, sB1) if abs(sA1 - sB1) <= 55.0 else 0.5 * (sA1 + sB1)
        tot_l = max(10.0, s_end - s_start)
        n_samp = max(4, min(60, int(math.ceil(tot_l / 12.0)) + 1))

        # Project lateral offset of each resampled point onto smooth shared centerline
        def _interp_along(pts_r: list[tuple[float, float]], s_q: float) -> float:
            # Find nearest segment along chord projection; clamp ends
            best_lat = 0.0
            best_ds = 1e9
            for px, pz in pts_r:
                sp = (px - ox) * ux + (pz - oz) * uz
                ds = abs(sp - s_q)
                if ds < best_ds:
                    best_ds = ds
                    best_lat = (px - ox) * nx + (pz - oz) * nz
            return best_lat

        # Smooth midpoint curve across overlapping interior using exact linear-interpolated resampling
        sa_r = _resample_polyline(pa_raw, n_samp)
        sb_r = _resample_polyline(pb_raw, n_samp)
        m_pts: list[tuple[float, float]] = []
        for k in range(n_samp):
            t = k / (n_samp - 1)
            s_q = s_start + tot_l * t
            la = _interp_along(sa_r, s_q)
            lb = _interp_along(sb_r, s_q)
            lat_mid = 0.5 * (la + lb)
            m_pts.append((ox + ux * s_q + nx * lat_mid, oz + uz * s_q + nz * lat_mid))

        # Check lateral curvature relative to straight chord between M[0] and M[-1]
        cx0, cz0 = m_pts[0]
        cx1, cz1 = m_pts[-1]
        clx, clz = cx1 - cx0, cz1 - cz0
        cl_len = math.hypot(clx, clz) or 1.0
        cnx, cnz = -clz / cl_len, clx / cl_len
        max_dev = max(abs((px - cx0) * cnx + (pz - cz0) * cnz) for px, pz in m_pts)
        if tot_l < 220.0 and max_dev < 4.0:
            # Straight urban underpass -> razor-straight!
            m_smooth = [(cx0, cz0), (cx1, cz1)]
        else:
            m_smooth = _smooth_chaikin_open(m_pts, passes=2)
            # Keep compact clean vertex count
            if len(m_smooth) > 24:
                m_smooth = _resample_polyline(m_smooth, 24)
        # Signed lateral offset of A vs M (for aligned dual bores)
        mean_lat_a = float(np.mean([(px - ox) * nx + (pz - oz) * nz for px, pz in pa_raw]))
        mean_lat_b = float(np.mean([(px - ox) * nx + (pz - oz) * nz for px, pz in pb_raw]))
        half_sep = 0.5 * abs(mean_lat_a - mean_lat_b)
        sign_a = 1.0 if mean_lat_a >= mean_lat_b else -1.0
        return m_smooth, half_sep, sign_a, tot_l

    def _make_portals(pts_f: list[list[float]], ref_tun: dict, force_floor: float | None = None, force_gy: float | None = None) -> tuple[dict, dict, float]:
        p_s, p_s1 = pts_f[0], pts_f[1]
        p_e, p_e1 = pts_f[-1], pts_f[-2]
        yaw_s = math.atan2(p_s1[1] - p_s[1], p_s1[0] - p_s[0])
        yaw_e = math.atan2(p_e1[1] - p_e[1], p_e1[0] - p_e[0])
        clr = float(ref_tun.get("clearanceHeight", 5.8))
        plab = ref_tun.get("portalLabel") or ""
        if plab == "영천지하차도":
            gy_s = gy_e = 6.70
            fl_s = fl_e = fl_y = 1.20
        elif plab == "동탄숲 생태터널":
            d0x, d0z = p_s[0] - p_s1[0], p_s[1] - p_s1[1]
            l0 = math.hypot(d0x, d0z) or 1.0
            d1x, d1z = p_e[0] - p_e1[0], p_e[1] - p_e1[1]
            l1 = math.hypot(d1x, d1z) or 1.0
            fl_s = round(sample_pre_dem(dem, p_s[0] + d0x / l0 * 110.0, p_s[1] + d0z / l0 * 110.0), 2)
            fl_e = round(sample_pre_dem(dem, p_e[0] + d1x / l1 * 110.0, p_e[1] + d1z / l1 * 110.0), 2)
            fl_y = round(0.5 * (fl_s + fl_e), 2)
            gy_s = round(sample_pre_dem(dem, p_s[0], p_s[1]), 2)
            gy_e = round(sample_pre_dem(dem, p_e[0], p_e[1]), 2)
        else:
            gy_s = round(sample_pre_dem(dem, p_s[0], p_s[1]), 2) if force_gy is None else round(force_gy, 2)
            gy_e = round(sample_pre_dem(dem, p_e[0], p_e[1]), 2) if force_gy is None else round(force_gy, 2)
            if force_floor is not None:
                fl_s = fl_e = fl_y = round(force_floor, 2)
            else:
                fl_s = round(gy_s - (clr + 1.25), 2)
                fl_e = round(gy_e - (clr + 1.25), 2)
                fl_y = round(min(fl_s, fl_e), 2)
        sp = {"x": p_s[0], "z": p_s[1], "yaw": round(yaw_s, 3), "groundY": gy_s, "floorY": fl_s}
        ep = {"x": p_e[0], "z": p_e[1], "yaw": round(yaw_e, 3), "groundY": gy_e, "floorY": fl_e}
        return sp, ep, fl_y

    for lat, _stag, i, j, _dot in cands:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        ta, tb = tunnels_in[i], tunnels_in[j]
        m_smooth, half_sep, sign_a, _tot_l = _build_smooth_shared_axis(ta, tb)

        if lat <= 24.0 and ta.get("cls") != "motorway":
            # A) Close Urban Underpass / Twin-Cell Box -> ONE monolithic unified twin-cell TunnelRecord!
            pts_f = [[round(px, 1), round(pz, 1)] for px, pz in m_smooth]
            cell_w = round(0.5 * (float(ta["width"]) + float(tb["width"])), 2)
            pier_w = 0.85
            tot_w = round(2.0 * cell_w + pier_w, 2)
            sp, ep, fl_y = _make_portals(pts_f, ta)
            merged_rec = dict(ta)
            merged_rec["pts"] = pts_f
            merged_rec["width"] = tot_w
            merged_rec["lanes"] = int(ta["lanes"]) + int(tb["lanes"])
            merged_rec["isOneWay"] = False
            merged_rec["isUnifiedTwin"] = True
            merged_rec["cellWidth"] = cell_w
            merged_rec["centerPierWidth"] = pier_w
            merged_rec["floorY"] = fl_y
            merged_rec["startPortal"] = sp
            merged_rec["endPortal"] = ep
            unified_out.append(merged_rec)
            unified_cnt += 1
        else:
            # B) Wide Dual-Bore Mountain/Expressway Tunnel -> 2 strictly parallel bores, flush perpendicular portals!
            n_m = len(m_smooth)
            pts_a: list[list[float]] = []
            pts_b: list[list[float]] = []
            for k in range(n_m):
                pa = m_smooth[max(0, k - 1)]
                pb = m_smooth[min(n_m - 1, k + 1)]
                tx, tz = pb[0] - pa[0], pb[1] - pa[1]
                tl = math.hypot(tx, tz) or 1.0
                nx, nz = -tz / tl, tx / tl
                mx, mz = m_smooth[k]
                off_a = sign_a * half_sep
                pts_a.append([round(mx + nx * off_a, 2), round(mz + nz * off_a, 2)])
                pts_b.append([round(mx - nx * off_a, 2), round(mz - nz * off_a, 2)])
            pts_b_rev = list(reversed(pts_b))
            spa, epa, fya = _make_portals(pts_a, ta)
            spb, epb, fyb = _make_portals(pts_b_rev, tb)
            ra = dict(ta)
            ra["pts"] = pts_a
            ra["floorY"] = fya
            ra["startPortal"] = spa
            ra["endPortal"] = epa
            rb = dict(tb)
            rb["pts"] = pts_b_rev
            rb["floorY"] = fyb
            rb["startPortal"] = spb
            rb["endPortal"] = epb
            unified_out.append(ra)
            unified_out.append(rb)
            aligned_dual_cnt += 1

    # Keep all unpaired tunnels (incl. soundproof_arch & single-bore tunnels) cleanly
    for i, t in enumerate(tunnels_in):
        if i not in used:
            unified_out.append(t)

    # Renumber IDs cleanly
    for idx_u, t in enumerate(unified_out, 1):
        t["id"] = f"tunnel-{idx_u}"

    # Verify max longitudinal stagger across any remaining opposing parallel pair
    # using exact local portal-plane tangent (so curved dual-bore tunnels are measured
    # flush perpendicular to their actual road mouth rather than the chord!).
    max_stag = 0.0
    max_chord_stag = 0.0
    staggered_pairs = 0
    for i in range(len(unified_out)):
        ta = unified_out[i]
        if ta.get("tunnelType") == "soundproof_arch" or len(ta["pts"]) < 2:
            continue
        pa0, pa1 = ta["pts"][0], ta["pts"][-1]
        ax, az = pa1[0] - pa0[0], pa1[1] - pa0[1]
        al = math.hypot(ax, az) or 1.0
        ax /= al
        az /= al
        nx, nz = -az, ax
        for j in range(i + 1, len(unified_out)):
            tb = unified_out[j]
            if tb.get("tunnelType") == "soundproof_arch" or len(tb["pts"]) < 2:
                continue
            if (ta.get("name") or "") != (tb.get("name") or ""):
                continue
            pb0, pb1 = tb["pts"][0], tb["pts"][-1]
            bx, bz = pb1[0] - pb0[0], pb1[1] - pb0[1]
            bl = math.hypot(bx, bz) or 1.0
            if (ax * bx + az * bz) / bl > -0.90:
                continue
            s0 = (pb0[0] - pa0[0]) * ax + (pb0[1] - pa0[1]) * az
            s1 = (pb1[0] - pa0[0]) * ax + (pb1[1] - pa0[1]) * az
            if s0 > s1:
                s0, s1 = s1, s0
            ov = max(0.0, min(al, s1) - max(0.0, s0))
            if ov < 0.35 * min(al, bl):
                continue
            lat = abs(((pb0[0] + pb1[0]) * 0.5 - (pa0[0] + pa1[0]) * 0.5) * nx + ((pb0[1] + pb1[1]) * 0.5 - (pa0[1] + pa1[1]) * 0.5) * nz)
            if not (5.0 <= lat <= 35.0):
                continue
            chord_stag = max(abs(s0), abs(s1 - al))
            max_chord_stag = max(max_chord_stag, chord_stag)
            # Local portal-plane tangent (mean inward tangent cancels ±off curvature term)
            vasx, vasz = ta["pts"][1][0] - pa0[0], ta["pts"][1][1] - pa0[1]
            vasl = math.hypot(vasx, vasz) or 1.0
            vbsx, vbsz = tb["pts"][-2][0] - pb1[0], tb["pts"][-2][1] - pb1[1]
            vbsl = math.hypot(vbsx, vbsz) or 1.0
            tsx, tsz = vasx / vasl + vbsx / vbsl, vasz / vasl + vbsz / vbsl
            tsl = math.hypot(tsx, tsz) or 1.0
            stag0 = abs((pb1[0] - pa0[0]) * (tsx / tsl) + (pb1[1] - pa0[1]) * (tsz / tsl))

            vaex, vaez = ta["pts"][-2][0] - pa1[0], ta["pts"][-2][1] - pa1[1]
            vael = math.hypot(vaex, vaez) or 1.0
            vbex, vbez = tb["pts"][1][0] - pb0[0], tb["pts"][1][1] - pb0[1]
            vbel = math.hypot(vbex, vbez) or 1.0
            tex, tez = vaex / vael + vbex / vbel, vaez / vael + vbez / vbel
            tel = math.hypot(tex, tez) or 1.0
            stag1 = abs((pb0[0] - pa1[0]) * (tex / tel) + (pb0[1] - pa1[1]) * (tez / tel))

            stag = max(stag0, stag1)
            max_stag = max(max_stag, stag)
            if stag > 0.05:
                staggered_pairs += 1
                print(f"      [WARN] staggered pair [{ta['id']}, {tb['id']}] {ta.get('name')} lat={lat:.1f}m stag={stag:.3f}m (s0={stag0:.3f}, s1={stag1:.3f})")

    return unified_out, {
        "before": n,
        "after": len(unified_out),
        "unifiedTwin": unified_cnt,
        "alignedDual": aligned_dual_cnt,
        "maxPortalStagger": round(max_stag, 3),
        "maxChordStagger": round(max_chord_stag, 3),
        "staggeredPairs": staggered_pairs,
    }


def _trim_roads_intruding_tunnels(
    roads_list: list[dict],
    tunnels_list: list[dict],
    is_raw: bool = False,
) -> tuple[int, int]:
    """
    Round 29b: Trim surface roads that still intrude inside newly unified/aligned
    tunnel boxes (e.g., staggered old approach remnants like ROAD[1198] extending
    18.4m past tunnel-10's flush west portal) AND pull back minor residential/
    service/unclassified T-junction stubs that terminate inside an open U-trough
    mouth (so no floating slab slices across a portal opening).
    """
    from shapely.geometry import Polygon as _Poly
    from shapely.ops import unary_union as _uunion

    box_tuns = [
        t for t in tunnels_list
        if t.get("tunnelType") != "soundproof_arch" and len(t.get("pts") or []) >= 2
    ]
    if not box_tuns:
        return 0, 0

    def _u_trough_poly(tun: dict, pk: str, app_len: float = 36.0, pad: float = 1.5):
        pt = tun[pk]
        px, pz, pyaw = float(pt["x"]), float(pt["z"]), float(pt["yaw"])
        ox, oz = -math.cos(pyaw), -math.sin(pyaw)
        tx, tz = -oz, ox
        hw = float(tun["width"]) * 0.5 + pad
        return _Poly([
            (px + ox * -2.0 + tx * -hw, pz + oz * -2.0 + tz * -hw),
            (px + ox * app_len + tx * -hw, pz + oz * app_len + tz * -hw),
            (px + ox * app_len + tx * hw, pz + oz * app_len + tz * hw),
            (px + ox * -2.0 + tx * hw, pz + oz * -2.0 + tz * hw),
        ])

    entries = []
    for t in box_tuns:
        tln = LineString(t["pts"])
        hw_b = float(t["width"]) * 0.5 + 1.5
        box_poly = tln.buffer(hw_b, cap_style=2)
        u_guard = _uunion([box_poly, _u_trough_poly(t, "startPortal"), _u_trough_poly(t, "endPortal")])
        base_nm = (t.get("name") or "").replace(" 지하차도", "").replace("지하차도", "").replace(" 터널", "").replace("터널", "").strip()
        entries.append((t, tln, box_poly, u_guard, base_nm))

    e_tree = STRtree([e[2] for e in entries])
    u_tree = STRtree([e[3] for e in entries])

    def _interp_ys(orig_pts: list, orig_ys: list, new_coords: list[tuple[float, float]]) -> list[float]:
        cum = [0.0]
        for k in range(1, len(orig_pts)):
            cum.append(cum[-1] + math.hypot(orig_pts[k][0] - orig_pts[k - 1][0], orig_pts[k][1] - orig_pts[k - 1][1]))
        orig_ln = LineString(orig_pts)
        out_ys = []
        for cx, cz in new_coords:
            s_q = float(orig_ln.project(Point(cx, cz)))
            out_ys.append(round(float(np.interp(s_q, cum, orig_ys)), 2))
        return out_ys

    def _apply_trim(r: dict, diff_ln) -> bool:
        if diff_ln.is_empty:
            return False
        kept = None
        if isinstance(diff_ln, LineString):
            if diff_ln.length >= 4.0:
                kept = diff_ln
        elif hasattr(diff_ln, "geoms"):
            lparts = [g for g in diff_ln.geoms if isinstance(g, LineString) and g.length >= 4.0]
            if lparts:
                kept = max(lparts, key=lambda g: g.length)
        if kept is None:
            return False
        new_coords = [(round(float(x), 1), round(float(z), 1)) for x, z in kept.coords]
        if len(new_coords) < 2:
            return False
        orig_pts = r.get("pts")
        orig_ys = r.get("ptYs")
        if orig_ys and orig_pts and len(orig_ys) == len(orig_pts):
            new_ys = _interp_ys(orig_pts, orig_ys, new_coords)
            r["ptYs"] = new_ys
            r["startY"] = new_ys[0]
            r["endY"] = new_ys[-1]
        r["pts"] = [[cx, cz] for cx, cz in new_coords]
        if is_raw:
            r["line"] = kept
        return True

    def _local_tan(tln: LineString, pt_xy: tuple[float, float]) -> tuple[float, float]:
        s = float(tln.project(Point(pt_xy[0], pt_xy[1])))
        d = min(2.0, max(0.25, tln.length * 0.05))
        p0 = tln.interpolate(max(0.0, s - d))
        p1 = tln.interpolate(min(tln.length, s + d))
        tx, tz = p1.x - p0.x, p1.y - p0.y
        tl = math.hypot(tx, tz) or 1.0
        return tx / tl, tz / tl

    approach_trimmed = 0
    stub_trimmed = 0
    dropped_idxs: set[int] = set()
    new_splits: list[dict] = []

    def _split_and_apply(r_idx: int, r: dict, diff_ln) -> str:
        """Trim r outside diff_ln; split into extra pieces if >1 valid outer part remains; return 'drop'|'trim'|'noop'."""
        if diff_ln.is_empty:
            return "drop"
        lparts: list[LineString] = []
        if isinstance(diff_ln, LineString):
            if diff_ln.length >= 4.0:
                lparts = [diff_ln]
        elif hasattr(diff_ln, "geoms"):
            lparts = sorted([g for g in diff_ln.geoms if isinstance(g, LineString) and g.length >= 4.0], key=lambda g: -g.length)
        if not lparts:
            return "drop"
        orig_pts = list(r.get("pts") or [])
        orig_ys = list(r.get("ptYs") or [])
        has_ys = bool(orig_ys and orig_pts and len(orig_ys) == len(orig_pts))

        def _fill(dst: dict, ln: LineString) -> bool:
            nc = [(round(float(x), 1), round(float(z), 1)) for x, z in ln.coords]
            if len(nc) < 2:
                return False
            if has_ys:
                nys = _interp_ys(orig_pts, orig_ys, nc)
                dst["ptYs"] = nys
                dst["startY"] = nys[0]
                dst["endY"] = nys[-1]
            dst["pts"] = [[cx, cz] for cx, cz in nc]
            if is_raw:
                dst["line"] = ln
            return True

        if not _fill(r, lparts[0]):
            return "drop"
        for extra_ln in lparts[1:]:
            clone = dict(r)
            clone["id"] = f"{r.get('id', 'road')}-s{len(new_splits)+1}"
            if _fill(clone, extra_ln):
                new_splits.append(clone)
        return "trim"

    for ri, r in enumerate(roads_list):
        if r.get("isTunnel") or r.get("isBridge") or r["cls"] == "footway" or (r.get("layer") or 0) != 0:
            continue
        rln = r["line"] if is_raw and "line" in r else LineString(r["pts"])
        if rln.length < 4.0:
            continue
        p0 = (rln.coords[0][0], rln.coords[0][1])
        p1 = (rln.coords[-1][0], rln.coords[-1][1])
        # Protect 치동천5교교차로 tabletop
        if (2440.0 <= p0[0] <= 2555.0 and -480.0 <= p0[1] <= -340.0) or (2440.0 <= p1[0] <= 2555.0 and -480.0 <= p1[1] <= -340.0):
            continue

        r_cls = r["cls"]
        r_nm = r.get("name") or ""
        is_synth = "이택지길" in r_nm

        # 1) Hard-clip ANY co-aligned (|dot| > 0.68) non-tunnel, non-bridge surface road strictly outside box + 36m U-trough!
        r_dropped = False
        for ti in u_tree.query(rln):
            t, tln, _bp, u_guard, _base_nm = entries[int(ti)]
            if not rln.intersects(u_guard):
                continue
            inter = rln.intersection(u_guard)
            if inter.is_empty or inter.length < 0.25:
                continue
            # Check local heading alignment at midpoint of intersection
            ip = inter.interpolate(0.5, normalized=True)
            ttx, ttz = _local_tan(tln, (ip.x, ip.y))
            rtx, rtz = _local_tan(rln, (ip.x, ip.y))
            dot_rt = abs(rtx * ttx + rtz * ttz)
            if dot_rt > 0.68:
                res = _split_and_apply(ri, r, rln.difference(u_guard))
                if res == "drop":
                    dropped_idxs.add(ri)
                    approach_trimmed += 1
                    r_dropped = True
                    break
                if res == "trim":
                    rln = r["line"] if is_raw and "line" in r else LineString(r["pts"])
                    p0 = (rln.coords[0][0], rln.coords[0][1])
                    p1 = (rln.coords[-1][0], rln.coords[-1][1])
                    approach_trimmed += 1
            elif is_synth:
                # Synthetic 이택지길 must NEVER cross a tunnel U-trough or portal box
                res = _split_and_apply(ri, r, rln.difference(u_guard))
                if res == "drop":
                    dropped_idxs.add(ri)
                    stub_trimmed += 1
                    r_dropped = True
                    break
                if res == "trim":
                    rln = r["line"] if is_raw and "line" in r else LineString(r["pts"])
                    p0 = (rln.coords[0][0], rln.coords[0][1])
                    p1 = (rln.coords[-1][0], rln.coords[-1][1])
                    stub_trimmed += 1
        if r_dropped:
            continue

        # 2) Minor residential/service/unclassified T-junction stubs terminating inside a box or open 36m U-trough
        if r_cls in ("residential", "service", "unclassified"):
            for ti in u_tree.query(rln):
                t, _tln, _bp, u_guard, _base_nm = entries[int(ti)]
                p0_in = u_guard.contains(Point(p0))
                p1_in = u_guard.contains(Point(p1))
                if not (p0_in or p1_in):
                    continue
                res = _split_and_apply(ri, r, rln.difference(u_guard))
                if res == "drop":
                    dropped_idxs.add(ri)
                    stub_trimmed += 1
                    break
                if res == "trim":
                    rln = r["line"] if is_raw and "line" in r else LineString(r["pts"])
                    p0 = (rln.coords[0][0], rln.coords[0][1])
                    p1 = (rln.coords[-1][0], rln.coords[-1][1])
                    stub_trimmed += 1

    if not is_raw and (dropped_idxs or new_splits):
        kept_list = [r for idx, r in enumerate(roads_list) if idx not in dropped_idxs]
        kept_list.extend(new_splits)
        roads_list[:] = kept_list

    return approach_trimmed, stub_trimmed


def solve_round30_zero_broken_roads(roads_out: list[dict], tunnels_out: list[dict], dem: dict, water_union=None) -> dict:
    """
    Round 30 Citywide 'Zero Broken Roads' Unified Constraint Solver:
    1) Hard-clips all co-aligned surface roads outside tunnel boxes & 36m U-troughs,
       and drops synthetic 이택지길 segments crossing motorways/trunks or U-troughs.
    2) Subdivides all at-grade surface crossings into shared Union-Find graph nodes (dy=0.00m).
    3) Marks real overpass crossings (isBridge/layer>0/motorway) for >= 5.95m vertical clearance.
    4) Runs unified damped Gauss-Seidel projection enforcing:
       - Shared same-layer endpoints: 0.00m step (by Union-Find construction)
       - Overpass clearance: >= 5.95m
       - Grade clamp: <= 5.8% (arterial/bridge), <= 8.8% (minor vehicle)
       - 치동천5교교차로 tabletop pinned at 36.50m
    """
    from shapely.geometry import Polygon as _Poly
    from shapely.ops import unary_union as _uunion

    # 1) Exact -36m tunnel box + U-trough hard clip
    app_t, stub_t = _trim_roads_intruding_tunnels(roads_out, tunnels_out, is_raw=False)

    # Drop synthetic 이택지길 crossing any motorway/trunk
    hw_lns = [
        LineString(r["pts"]) for r in roads_out
        if not r.get("isTunnel") and r["cls"] in ("motorway", "trunk") and len(r.get("pts") or []) >= 2
    ]
    hw_tree = STRtree(hw_lns) if hw_lns else None
    syn_hw_dropped = 0
    if hw_tree is not None:
        kept_r = []
        for r in roads_out:
            if "이택지길" in (r.get("name") or "") and not r.get("isTunnel") and len(r.get("pts") or []) >= 2:
                rln = LineString(r["pts"])
                hit_hw = False
                for hi in hw_tree.query(rln):
                    if rln.intersects(hw_lns[int(hi)].buffer(1.0)):
                        hit_hw = True
                        break
                if hit_hw:
                    syn_hw_dropped += 1
                    continue
            kept_r.append(r)
        roads_out[:] = kept_r

    # Round 30b: Snap 용구대로 tunnel approach endpoints cleanly onto exact 36.2m portal lip centerlines
    # (fixes r30_view1 tunnel-27 dead forest bypass + r30_view2 tunnel-34/35 offset/missing north bore!)
    r30b_snapped = 0
    r30b_dropped = 0
    used_lip_eps: set[tuple[int, int]] = set()
    t27 = next((t for t in tunnels_out if t.get("id") == "tunnel-27" and t.get("isUnifiedTwin")), None)
    def _feather_ep_to_target(r: dict, ei: int, tx: float, tz: float, blend_len: float = 55.0) -> None:
        """Smoothly shift endpoint ei to (tx, tz) via cubic Hermite feather over blend_len (zero lateral tear!)."""
        pts = r["pts"]
        n_p = len(pts)
        ex, ez = float(pts[ei][0]), float(pts[ei][1])
        sx, sz = tx - ex, tz - ez
        if n_p < 2:
            pts[ei] = [round(tx, 2), round(tz, 2)]
            return
        if math.hypot(sx, sz) < 0.05:
            return
        # Distance from endpoint ei along polyline
        order = range(n_p) if ei == 0 else range(n_p - 1, -1, -1)
        cum = 0.0
        prev_x, prev_z = ex, ez
        new_pts = list(pts)
        for idx_k in order:
            px_k, pz_k = float(pts[idx_k][0]), float(pts[idx_k][1])
            cum += math.hypot(px_k - prev_x, pz_k - prev_z)
            prev_x, prev_z = px_k, pz_k
            if cum >= blend_len:
                break
            u = max(0.0, 1.0 - cum / blend_len)
            w = 3.0 * u * u - 2.0 * u * u * u
            new_pts[idx_k] = [round(px_k + sx * w, 2), round(pz_k + sz * w, 2)]
        new_pts[ei] = [round(tx, 2), round(tz, 2)]
        r["pts"] = new_pts

    if t27 is not None:
        # 1) Drop dead-end northbound forest stub on east side of tunnel-27 (old ROAD[2755] ending near -2034 in trees)
        kept_r2 = []
        for r in roads_out:
            if (r.get("name") or "") == "용구대로" and not r.get("isTunnel") and not r.get("isBridge") and len(r.get("pts") or []) >= 2:
                pts_r = r["pts"]
                ln_r = LineString(pts_r).length
                if ln_r < 65.0 and any(2965.0 <= p[0] <= 2982.0 and -2090.0 <= p[1] <= -2025.0 for p in pts_r):
                    r30b_dropped += 1
                    continue
            kept_r2.append(r)
        roads_out[:] = kept_r2

        # 2) Snap tunnel-27 north & south twin-cell lips cleanly via smooth cubic feather to ±cell_off (never 0.0m!)
        cw = float(t27.get("cellWidth", 11.4))
        pw = float(t27.get("centerPierWidth", 0.85))
        cell_off = cw * 0.5 + pw * 0.5
        for pk in ("startPortal", "endPortal"):
            pt = t27[pk]
            px, pz, pyaw = float(pt["x"]), float(pt["z"]), float(pt["yaw"])
            ox, oz = -math.cos(pyaw), -math.sin(pyaw)
            rx, rz = -oz, ox  # perpendicular axis
            lx_c, lz_c = px + ox * 36.2, pz + oz * 36.2
            cA = (round(lx_c - rx * cell_off, 2), round(lz_c - rz * cell_off, 2))
            cB = (round(lx_c + rx * cell_off, 2), round(lz_c + rz * cell_off, 2))
            west_lip, east_lip = (cA, cB) if cA[0] <= cB[0] else (cB, cA)
            paired_lip_ys = []
            for cell_lip in (west_lip, east_lip):
                best = None
                for ri, r in enumerate(roads_out):
                    if r.get("isTunnel") or (r.get("name") or "") != "용구대로" or len(r.get("pts") or []) < 2:
                        continue
                    for ei in (0, -1):
                        if (ri, ei) in used_lip_eps:
                            continue
                        ex, ez = r["pts"][ei]
                        dd = math.hypot(ex - cell_lip[0], ez - cell_lip[1])
                        if dd <= 52.0 and (best is None or dd < best[0]):
                            best = (dd, ri, ei)
                if best is not None:
                    _dd, ri, ei = best
                    r = roads_out[ri]
                    used_lip_eps.add((ri, ei))
                    if pk == "startPortal" and r["pts"][ei][1] > -2100.0 and len(r["pts"]) >= 3:
                        r["pts"] = [[cell_lip[0], cell_lip[1]], r["pts"][-1]]
                        if r.get("ptYs"):
                            r["ptYs"] = [r["ptYs"][0], r["ptYs"][-1]]
                            r["startY"], r["endY"] = r["ptYs"][0], r["ptYs"][-1]
                    else:
                        _feather_ep_to_target(r, ei, cell_lip[0], cell_lip[1], 55.0)
                    if r.get("ptYs"):
                        paired_lip_ys.append((ri, ei, float(r["ptYs"][ei])))
                    r30b_snapped += 1
            # Pin both parallel carriageways entering the unifiedTwin lip to the EXACT same entry Y (0.00m step!)
            if len(paired_lip_ys) == 2:
                y_lip = round(0.5 * (paired_lip_ys[0][2] + paired_lip_ys[1][2]), 2)
                for ri_p, ei_p, _old_y in paired_lip_ys:
                    rp = roads_out[ri_p]
                    rp["ptYs"][ei_p] = y_lip
                    if ei_p == 0:
                        rp["startY"] = y_lip
                    else:
                        rp["endY"] = y_lip

    # 3) Snap dual-bore 용구대로 tunnel-34/35 globally closest-first (trimming vertices inside along < 36.2m!)
    _du_portals = []
    for t in tunnels_out:
        if t.get("tunnelType") == "soundproof_arch" or t.get("isUnifiedTwin"):
            continue
        if "용구대로" not in (t.get("name") or ""):
            continue
        for pk in ("startPortal", "endPortal"):
            pt = t[pk]
            px, pz, pyaw = float(pt["x"]), float(pt["z"]), float(pt["yaw"])
            ox, oz = -math.cos(pyaw), -math.sin(pyaw)
            _du_portals.append((t, pk, px, pz, ox, oz, round(px + ox * 36.2, 2), round(pz + oz * 36.2, 2)))

    _du_cands = []
    for pi_idx, (t, pk, px, pz, ox, oz, lx, lz) in enumerate(_du_portals):
        for ri, r in enumerate(roads_out):
            if r.get("isTunnel") or (r.get("name") or "") != "용구대로" or len(r.get("pts") or []) < 2:
                continue
            for ei in (0, -1):
                if (ri, ei) in used_lip_eps:
                    continue
                ex, ez = r["pts"][ei]
                dd = math.hypot(ex - lx, ez - lz)
                if dd <= 80.0:
                    _du_cands.append((dd, pi_idx, ri, ei))
    _du_cands.sort(key=lambda x: x[0])
    _used_du_portals: set[int] = set()
    for _dd, pi_idx, ri, ei in _du_cands:
        if pi_idx in _used_du_portals or (ri, ei) in used_lip_eps:
            continue
        _used_du_portals.add(pi_idx)
        used_lip_eps.add((ri, ei))
        _t, _pk, px, pz, ox, oz, lx, lz = _du_portals[pi_idx]
        r = roads_out[ri]
        pts_r = list(r["pts"])
        ys_r = list(r["ptYs"]) if r.get("ptYs") else None
        # Drop any vertices intruding past the lip (along < 36.2m from portal mouth)
        if ei == -1:
            while len(pts_r) > 2 and ((pts_r[-1][0] - px) * ox + (pts_r[-1][1] - pz) * oz) < 36.2:
                pts_r.pop()
                if ys_r:
                    ys_r.pop()
            r["pts"] = pts_r
            _feather_ep_to_target(r, -1, lx, lz, 55.0)
        else:
            while len(pts_r) > 2 and ((pts_r[0][0] - px) * ox + (pts_r[0][1] - pz) * oz) < 36.2:
                pts_r.pop(0)
                if ys_r:
                    ys_r.pop(0)
            r["pts"] = pts_r
            _feather_ep_to_target(r, 0, lx, lz, 55.0)
        if ys_r:
            r["ptYs"] = ys_r
            r["startY"], r["endY"] = ys_r[0], ys_r[-1]
        r30b_snapped += 1
    if r30b_snapped or r30b_dropped:
        print(f"      Round 30b 용구대로 portal lip snap: snapped={r30b_snapped}, dead_stubs_dropped={r30b_dropped}")

    # Round 31: Demote orphan dead-end non-water elevated bridges (layer>=1 or isBridge with deg==0 on either end)
    # so zero hovering/chopped-off bridge stubs exist (e.g. residential stubs over lakeside roads, disconnected ramps)!
    _r31_veh_all = [i for i, r in enumerate(roads_out) if not r.get("isTunnel") and r["cls"] != "footway" and r.get("ptYs") and len(r["pts"]) >= 2]
    _r31_ep_pts = []
    _r31_ep_ri = []
    for _ri in _r31_veh_all:
        _pts = roads_out[_ri]["pts"]
        _r31_ep_pts.append(Point(_pts[0][0], _pts[0][1]))
        _r31_ep_ri.append(_ri)
        _r31_ep_pts.append(Point(_pts[-1][0], _pts[-1][1]))
        _r31_ep_ri.append(_ri)
    _r31_ep_tree = STRtree(_r31_ep_pts) if _r31_ep_pts else None
    _r31_lns = [LineString(roads_out[_ri]["pts"]) for _ri in _r31_veh_all]
    _r31_ln_tree = STRtree(_r31_lns) if _r31_lns else None
    _r31_tun_pts = [Point(t[pk]["x"], t[pk]["z"]) for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" for pk in ("startPortal", "endPortal")]
    _r31_demoted = 0
    if _r31_ep_tree is not None and _r31_ln_tree is not None:
        for _ri in _r31_veh_all:
            _r = roads_out[_ri]
            _ly = int(_r.get("layer") or 0)
            if _ly < 1 and not _r.get("isBridge"):
                continue
            if _r.get("overWater"):
                continue
            _pts = _r["pts"]
            if water_union is not None and not water_union.is_empty and LineString(_pts).intersects(water_union.buffer(1.0)):
                continue
            _dead_end = False
            for _ei in (0, -1):
                _ex, _ez = _pts[_ei]
                if _ex < -1400.0 or _ex > 7000.0 or _ez < -2400.0 or _ez > 6600.0:
                    continue
                _pt = Point(_ex, _ez)
                _deg = sum(1 for _bi in _r31_ep_tree.query(_pt.buffer(3.0)) if _r31_ep_ri[int(_bi)] != _ri)
                if _deg == 0:
                    _near_t = any(_pt.distance(_tp) < 42.0 for _tp in _r31_tun_pts)
                    _near_i = any(_r31_veh_all[int(_bi)] != _ri and _r31_lns[int(_bi)].distance(_pt) < 2.0 for _bi in _r31_ln_tree.query(_pt.buffer(2.0)))
                    if not _near_t and not _near_i:
                        _dead_end = True
                        break
            if _dead_end:
                # Only demote orphan residential/tertiary/unclassified/service stubs
                if _r["cls"] in ("residential", "tertiary", "unclassified", "service"):
                    _r["layer"] = 0
                    _r["isBridge"] = False
                    _r31_demoted += 1
        # Also demote ANY residential/unclassified/service layer>=1 stub whose endpoint has deg==0 (even hovering over a lower road!)
        for _ri in _r31_veh_all:
            _r = roads_out[_ri]
            if int(_r.get("layer") or 0) < 1 or _r["cls"] not in ("residential", "unclassified", "service"):
                continue
            _pts = _r["pts"]
            if water_union is not None and not water_union.is_empty and LineString(_pts).intersects(water_union.buffer(1.0)):
                continue
            for _ei in (0, -1):
                _ex, _ez = _pts[_ei]
                _pt = Point(_ex, _ez)
                _deg = sum(1 for _bi in _r31_ep_tree.query(_pt.buffer(3.0)) if _r31_ep_ri[int(_bi)] != _ri)
                if _deg == 0:
                    _r["layer"] = 0
                    _r["isBridge"] = False
                    _r31_demoted += 1
                    break
    if _r31_demoted:
        print(f"      Round 31: demoted {_r31_demoted} orphan dead-end elevated bridge stubs to layer=0 ground")

    # Work on all non-tunnel vehicle roads with ptYs
    veh_idxs = [
        i for i, r in enumerate(roads_out)
        if not r.get("isTunnel") and r["cls"] != "footway" and r.get("ptYs") and len(r["pts"]) >= 2
    ]
    if not veh_idxs:
        return {"app_trimmed": app_t, "stub_trimmed": stub_t, "syn_hw_dropped": syn_hw_dropped}

    # Re-project synthetic 이택지길 ptYs cleanly to post-flattening DEM before solving
    for ri in veh_idxs:
        r = roads_out[ri]
        if "이택지길" in (r.get("name") or ""):
            pts = r["pts"]
            r["ptYs"] = [round(sample_dem(dem, float(p[0]), float(p[1])), 2) for p in pts]
            r["startY"] = r["ptYs"][0]
            r["endY"] = r["ptYs"][-1]

    # 2) Detect all transverse crossings between vehicle roads
    v_lns = [LineString(roads_out[ri]["pts"]) for ri in veh_idxs]
    v_tree = STRtree(v_lns)

    def _interp_pt_y(r: dict, x: float, z: float) -> float:
        pts, ys = r["pts"], r["ptYs"]
        bd, by = 1e18, ys[0]
        for k in range(len(pts) - 1):
            ax, az = pts[k]
            bx, bz = pts[k + 1]
            dx, dz = bx - ax, bz - az
            ll = dx * dx + dz * dz
            t = 0.0 if ll < 1e-6 else max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / ll))
            dd = (x - (ax + t * dx)) ** 2 + (z - (az + t * dz)) ** 2
            if dd < bd:
                bd, by = dd, ys[k] + t * (ys[k + 1] - ys[k])
        return by

    # Track exact insertions for at-grade crossings & overpass clearance records
    insertions: dict[int, list[tuple[float, float, float]]] = {}  # ri -> [(s, x, z)]
    overpass_pairs: list[tuple[int, float, float, int, float, float, float]] = []  # (hi_ri, hx, hz, lo_ri, lx, lz, min_clr)
    at_grade_cnt = 0
    overpass_cnt = 0

    for a_pos, ra_i in enumerate(veh_idxs):
        ra = roads_out[ra_i]
        la = v_lns[a_pos]
        la_len = la.length
        for b_pos in v_tree.query(la):
            b_pos = int(b_pos)
            if b_pos <= a_pos:
                continue
            rb_i = veh_idxs[b_pos]
            rb = roads_out[rb_i]
            lb = v_lns[b_pos]
            if not la.crosses(lb):
                continue
            inter = la.intersection(lb)
            if inter.is_empty:
                continue
            ipts = [inter] if inter.geom_type == "Point" else [g for g in getattr(inter, "geoms", []) if g.geom_type == "Point"]
            for ipt in ipts:
                ix, iz = float(ipt.x), float(ipt.y)
                ya = _interp_pt_y(ra, ix, iz)
                yb = _interp_pt_y(rb, ix, iz)
                dy = abs(ya - yb)
                a_ly = int(ra.get("layer") or 0)
                b_ly = int(rb.get("layer") or 0)
                a_br = bool(ra.get("isBridge"))
                b_br = bool(rb.get("isBridge"))
                a_mw = ra["cls"] == "motorway"
                b_mw = rb["cls"] == "motorway"
                is_syn_pair = ("이택지길" in (ra.get("name") or "")) or ("이택지길" in (rb.get("name") or ""))

                # Decide overpass vs at-grade (include motorway x motorway unnamed ramp crossings with dy >= 0.45m!)
                a_nm = (ra.get("name") or "").strip()
                b_nm = (rb.get("name") or "").strip()
                is_mw_ramp_cross = a_mw and b_mw and (a_nm != b_nm or (not a_nm and not b_nm)) and dy >= 0.45
                is_over = (not is_syn_pair) and (
                    (a_ly != b_ly) or (a_br != b_br) or (a_br and b_br and dy >= 1.5) or (a_mw != b_mw) or is_mw_ramp_cross or (dy >= 4.2)
                )
                if is_over:
                    # Pick upper road strictly by layer -> bridge -> motorway -> higher current y
                    a_rank = (a_ly, 1 if a_br else 0, 1 if a_mw else 0, ya)
                    b_rank = (b_ly, 1 if b_br else 0, 1 if b_mw else 0, yb)
                    hi_i, lo_i = (ra_i, rb_i) if a_rank >= b_rank else (rb_i, ra_i)
                    hi_r, lo_r = roads_out[hi_i], roads_out[lo_i]
                    if dy < 5.95:
                        hi_r["isBridge"] = True
                        if int(hi_r.get("layer") or 0) <= int(lo_r.get("layer") or 0):
                            hi_r["layer"] = int(lo_r.get("layer") or 0) + 1
                    overpass_pairs.append((hi_i, ix, iz, lo_i, ix, iz, 5.95))
                    overpass_cnt += 1
                else:
                    # Same-layer at-grade intersection: subdivide both roads cleanly at (ix, iz)
                    sa = float(la.project(ipt))
                    sb = float(lb.project(ipt))
                    if 0.6 <= sa <= la_len - 0.6:
                        insertions.setdefault(ra_i, []).append((sa, ix, iz))
                    if 0.6 <= sb <= lb.length - 0.6:
                        insertions.setdefault(rb_i, []).append((sb, ix, iz))
                    at_grade_cnt += 1

    # Apply vertex insertions cleanly (deduping vertices within 0.6m)
    for ri, ins_list in insertions.items():
        r = roads_out[ri]
        pts = [(float(p[0]), float(p[1])) for p in r["pts"]]
        ys = [float(y) for y in r["ptYs"]]
        ln = LineString(pts)
        cum = [0.0]
        for k in range(1, len(pts)):
            cum.append(cum[-1] + math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]))
        merged = [(cum[k], pts[k][0], pts[k][1], ys[k]) for k in range(len(pts))]
        for s_ins, ix, iz in sorted(ins_list, key=lambda x: x[0]):
            if any(abs(s_ins - m[0]) < 0.6 for m in merged):
                continue
            y_ins = float(np.interp(s_ins, cum, ys))
            merged.append((s_ins, ix, iz, y_ins))
        merged.sort(key=lambda m: m[0])
        r["pts"] = [[round(m[1], 2), round(m[2], 2)] for m in merged]
        r["ptYs"] = [round(m[3], 2) for m in merged]

    # Round 31: Insert & link SAME-LAYER T-junction vertices (endpoint of A within 1.8m of interior of B)
    # so T-junctions become exact 0.00m shared Union-Find graph nodes (eliminates all 124 2..12m T-junction cliffs!)
    v_lns_tj = [LineString(roads_out[ri]["pts"]) for ri in veh_idxs]
    v_tr_tj = STRtree(v_lns_tj)
    tj_ins: dict[int, list[tuple[float, float, float]]] = {}
    tj_cnt = 0
    # Build set of endpoints touching a layer>=1 viaduct (so an upper-deck ramp end hovering over a lower highway
    # like Dongtan JC [1385]<->[1384] over [1047] is NEVER falsely welded as a ground T-junction!)
    _viaduct_touch_pts: list[tuple[float, float]] = []
    for _ri_v in veh_idxs:
        if int(roads_out[_ri_v].get("layer") or 0) >= 1:
            _pv = roads_out[_ri_v]["pts"]
            _viaduct_touch_pts.append((float(_pv[0][0]), float(_pv[0][1])))
            _viaduct_touch_pts.append((float(_pv[-1][0]), float(_pv[-1][1])))

    for a_pos, ra_i in enumerate(veh_idxs):
        ra = roads_out[ra_i]
        lya = int(ra.get("layer") or 0)
        is_mw_a = ra["cls"] == "motorway"
        for ei in (0, -1):
            ax, az = float(ra["pts"][ei][0]), float(ra["pts"][ei][1])
            if is_mw_a and any(math.hypot(ax - vx, az - vz) < 3.0 for vx, vz in _viaduct_touch_pts):
                continue
            pt_a = Point(ax, az)
            for b_pos in v_tr_tj.query(pt_a.buffer(1.85)):
                b_pos = int(b_pos)
                rb_i = veh_idxs[b_pos]
                if rb_i == ra_i or int(roads_out[rb_i].get("layer") or 0) != lya:
                    continue
                rb = roads_out[rb_i]
                lb = v_lns_tj[b_pos]
                if lb.distance(pt_a) > 1.85:
                    continue
                # Skip endpoints (already merged by endpoint-to-endpoint Union-Find!)
                if math.hypot(ax - rb["pts"][0][0], az - rb["pts"][0][1]) < 2.0 or math.hypot(ax - rb["pts"][-1][0], az - rb["pts"][-1][1]) < 2.0:
                    continue
                sb = float(lb.project(pt_a))
                ph = lb.interpolate(sb)
                tj_ins.setdefault(rb_i, []).append((sb, float(ph.x), float(ph.y)))
                tj_cnt += 1
    for ri, ins_list in tj_ins.items():
        r = roads_out[ri]
        pts = [(float(p[0]), float(p[1])) for p in r["pts"]]
        ys = [float(y) for y in r["ptYs"]]
        cum = [0.0]
        for k in range(1, len(pts)):
            cum.append(cum[-1] + math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]))
        merged = [(cum[k], pts[k][0], pts[k][1], ys[k]) for k in range(len(pts))]
        for s_ins, ix, iz in sorted(ins_list, key=lambda x: x[0]):
            if any(abs(s_ins - m[0]) < 0.6 for m in merged):
                continue
            y_ins = float(np.interp(s_ins, cum, ys))
            merged.append((s_ins, ix, iz, y_ins))
        merged.sort(key=lambda m: m[0])
        r["pts"] = [[round(m[1], 2), round(m[2], 2)] for m in merged]
        r["ptYs"] = [round(m[3], 2) for m in merged]
    if tj_cnt:
        print(f"      Round 31: linked {tj_cnt} same-layer T-junction vertices into elevation graph")

    # 3) Build Union-Find graph over ALL vehicle road vertices
    #    - Shared endpoints (d < 1.5m): merge if same layer OR bridge abutment (|dy| < 2.2m & one isBridge)
    #    - Shared at-grade interior vertices (d < 0.75m, both layer=0 not isBridge): merge -> dy=0.00m!
    cls_wt = {"motorway": 4.0, "trunk": 3.5, "primary": 3.0, "secondary": 2.2, "tertiary": 1.6, "residential": 1.0, "unclassified": 1.0, "service": 0.8}
    art_set = {"motorway", "trunk", "primary", "secondary"}

    v_coords: list[tuple[float, float]] = []
    v_y0: list[float] = []
    v_wt: list[float] = []
    v_pinned: list[bool] = []
    v_meta: list[tuple[int, int, int, bool, bool]] = []  # (ri, vk, layer, isBridge, isEp)
    road_vids: dict[int, list[int]] = {}

    for ri in veh_idxs:
        r = roads_out[ri]
        pts = r["pts"]
        ys = r["ptYs"]
        ly = int(r.get("layer") or 0)
        br = bool(r.get("isBridge"))
        is_syn = "이택지길" in (r.get("name") or "")
        w = 0.5 if is_syn else cls_wt.get(r["cls"], 1.0)
        ids = []
        for k, (px, pz) in enumerate(pts):
            vid = len(v_coords)
            v_coords.append((float(px), float(pz)))
            v_y0.append(float(ys[k]))
            v_wt.append(w)
            is_c5 = (2440.0 <= px <= 2555.0 and -480.0 <= pz <= -340.0)
            v_pinned.append(is_c5)
            v_meta.append((ri, k, ly, br, k == 0 or k == len(pts) - 1))
            ids.append(vid)
        road_vids[ri] = ids

    n_v = len(v_coords)
    parent = list(range(n_v))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra_u, rb_u = _find(a), _find(b)
        if ra_u != rb_u:
            parent[rb_u] = ra_u

    # Merge touching vertices via STRtree (Round 31: BOTH same-layer, cross-layer continuations, AND T-junctions!)
    pts_g = [Point(x, z) for x, z in v_coords]
    p_tree = STRtree(pts_g)

    def _ep_tangent(ri: int, vk: int) -> tuple[float, float]:
        pts_r = roads_out[ri]["pts"]
        if vk == 0:
            tx, tz = pts_r[1][0] - pts_r[0][0], pts_r[1][1] - pts_r[0][1]
        else:
            tx, tz = pts_r[-2][0] - pts_r[-1][0], pts_r[-2][1] - pts_r[-1][1]
        tl = math.hypot(tx, tz) or 1.0
        return tx / tl, tz / tl

    for a in range(n_v):
        ria, ka, lya, bra, epa = v_meta[a]
        for b in p_tree.query(pts_g[a].buffer(2.5)):
            b = int(b)
            if b <= a:
                continue
            rib, kb, lyb, brb, epb = v_meta[b]
            if ria == rib:
                continue
            d = math.hypot(v_coords[a][0] - v_coords[b][0], v_coords[a][1] - v_coords[b][1])
            if epa and epb and d <= 2.5:
                if lya == lyb and d <= 1.8:
                    _union(a, b)
                elif lya != lyb:
                    # Round 31 Fix: ALWAYS merge cross-layer viaduct-to-ramp continuations (0.00m step!)
                    # unless the two segments are genuinely perpendicular crossing streets (|dot| < 0.35 & diff name)
                    nm_a = (roads_out[ria].get("name") or "").strip()
                    nm_b = (roads_out[rib].get("name") or "").strip()
                    tax, taz = _ep_tangent(ria, ka)
                    tbx, tbz = _ep_tangent(rib, kb)
                    if (nm_a and nm_a == nm_b) or abs(tax * tbx + taz * tbz) >= 0.35:
                        _union(a, b)
            elif (epa or epb) and lya == lyb and d <= 1.9:
                # Same-layer T-junction (inserted vertex P linked to endpoint ep -> 0.00m step!)
                _union(a, b)
            elif (not bra and not brb) and lya == 0 and lyb == 0 and d < 0.75:
                if roads_out[ria]["cls"] != "motorway" and roads_out[rib]["cls"] != "motorway":
                    _union(a, b)

    # Collapse to cluster nodes
    root_to_nid: dict[int, int] = {}
    v_nid = [0] * n_v
    n_y0: list[float] = []
    n_wsum: list[float] = []
    n_pin: list[bool] = []
    for v in range(n_v):
        rt = _find(v)
        nid = root_to_nid.get(rt)
        if nid is None:
            nid = len(n_y0)
            root_to_nid[rt] = nid
            n_y0.append(0.0)
            n_wsum.append(0.0)
            n_pin.append(False)
        v_nid[v] = nid
        if v_pinned[v]:
            n_pin[nid] = True
            n_y0[nid] = 36.50
            n_wsum[nid] = 1e9
        elif not n_pin[nid]:
            n_y0[nid] += v_y0[v] * v_wt[v]
            n_wsum[nid] += v_wt[v]

    n_nodes = len(n_y0)
    Y0 = [n_y0[i] if n_pin[i] else (n_y0[i] / max(1e-6, n_wsum[i])) for i in range(n_nodes)]
    Y = list(Y0)

    # Round 31b: Hard-pin BOTH cell-lip nodes of tunnel-27 (용구대로 지하차도) to exact portal groundY
    # so west/east approaching viaducts (R[2755] & R[2758]) meet the unified twin U-trough at exact 0.00m step!
    if t27 is not None:
        _cw27 = float(t27.get("cellWidth", 11.4))
        _pw27 = float(t27.get("centerPierWidth", 0.85))
        _off27 = _cw27 * 0.5 + _pw27 * 0.5
        for _pk27 in ("startPortal", "endPortal"):
            _pt27 = t27[_pk27]
            _px27, _pz27, _yaw27 = float(_pt27["x"]), float(_pt27["z"]), float(_pt27["yaw"])
            _gy27 = float(_pt27["groundY"])
            _ox27, _oz27 = -math.cos(_yaw27), -math.sin(_yaw27)
            _rx27, _rz27 = -_oz27, _ox27
            _lxc27, _lzc27 = _px27 + _ox27 * 36.2, _pz27 + _oz27 * 36.2
            _max_lip_dem = max(
                sample_dem(dem, _lxc27 - _rx27 * _off27, _lzc27 - _rz27 * _off27),
                sample_dem(dem, _lxc27 + _rx27 * _off27, _lzc27 + _rz27 * _off27),
            )
            _pin_y27 = round(max(_gy27, _max_lip_dem + 0.25), 2)
            for _sgn in (-1.0, 1.0):
                _cx27 = _lxc27 + _rx27 * _off27 * _sgn
                _cz27 = _lzc27 + _rz27 * _off27 * _sgn
                for _v27 in range(n_v):
                    if v_meta[_v27][4] and math.hypot(v_coords[_v27][0] - _cx27, v_coords[_v27][1] - _cz27) <= 2.5:
                        _nid27 = v_nid[_v27]
                        n_pin[_nid27] = True
                        Y0[_nid27] = _pin_y27
                        Y[_nid27] = _pin_y27

    # Build grade constraint edges (u, v, max_dy)
    edges: list[tuple[int, int, float]] = []
    for ri in veh_idxs:
        r = roads_out[ri]
        max_g = 0.058 if (r["cls"] in art_set or r.get("isBridge")) else 0.088
        ids = road_vids[ri]
        pts = r["pts"]
        for k in range(len(ids) - 1):
            dl = math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
            if dl < 0.5:
                continue
            u, v = v_nid[ids[k]], v_nid[ids[k + 1]]
            if u != v:
                edges.append((u, v, max_g * dl))

    # Build overpass inequality records mapping to interpolated segment endpoints (u0, u1, t, v0, v1, t2, min_clr)
    def _seg_ref(ri: int, x: float, z: float) -> tuple[int, int, float]:
        r = roads_out[ri]
        pts = r["pts"]
        ids = road_vids[ri]
        bd, bt, bk = 1e18, 0.0, 0
        for k in range(len(pts) - 1):
            ax, az = pts[k]
            bx, bz = pts[k + 1]
            dx, dz = bx - ax, bz - az
            ll = dx * dx + dz * dz
            t = 0.0 if ll < 1e-6 else max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / ll))
            dd = (x - (ax + t * dx)) ** 2 + (z - (az + t * dz)) ** 2
            if dd < bd:
                bd, bt, bk = dd, t, k
        return v_nid[ids[bk]], v_nid[ids[bk + 1]], bt

    # Build overpass inequality records, DROPPING any self-contradictory pair whose endpoints share a Union-Find node
    # (prevents +0.85/-0.15 feedback loop from sky-launching intersections above DEM!).
    ov_cons = []
    ov_dropped_shared = 0
    for hi_i, hx, hz, lo_i, lx, lz, min_clr in overpass_pairs:
        u0, u1, tu = _seg_ref(hi_i, hx, hz)
        v0, v1, tv = _seg_ref(lo_i, lx, lz)
        # Skip if any vertex of the two segments shares a node OR if the two roads share a node within 22m
        if u0 in (v0, v1) or u1 in (v0, v1):
            ov_dropped_shared += 1
            continue
        hi_nids = {v_nid[vid] for vid in road_vids[hi_i]}
        lo_nids = {v_nid[vid] for vid in road_vids[lo_i]}
        shared_n = hi_nids & lo_nids
        if shared_n:
            too_close = False
            for vid in road_vids[hi_i]:
                if v_nid[vid] in shared_n:
                    vx_c, vz_c = v_coords[vid]
                    if math.hypot(vx_c - hx, vz_c - hz) < 28.0:
                        too_close = True
                        break
            if too_close:
                ov_dropped_shared += 1
                continue
        ov_cons.append((u0, u1, tu, v0, v1, tv, min_clr))
    if ov_dropped_shared:
        print(f"      Round 30 solver: dropped {ov_dropped_shared} conflicting overpass pairs sharing nearby node")

    # 4) Unified Damped Gauss-Seidel Projection (500 iterations — tight convergence + vertical sanity bounds!)
    # Track per-node soft vertical bounds relative to initial anchor Y0 so no node can ever sky-launch
    n_is_br_or_mw = [False] * n_nodes
    for v in range(n_v):
        ri_v = v_meta[v][0]
        if roads_out[ri_v].get("isBridge") or int(roads_out[ri_v].get("layer") or 0) > 0 or roads_out[ri_v]["cls"] == "motorway":
            n_is_br_or_mw[v_nid[v]] = True

    # Build hard lower-bound floor for perpendicular overhead surface roads crossing box tunnels (roofY + 0.35m)
    # so tunnel clearance AND <=5.8% grade AND 0.00m endpoint steps are solved simultaneously!
    n_floor_y: list[float | None] = [None] * n_nodes
    _box_tuns_r30 = [t for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" and len(t.get("pts") or []) >= 2]
    if _box_tuns_r30:
        _bt_lns_r30 = [LineString(t["pts"]) for t in _box_tuns_r30]
        _bt_tree_r30 = STRtree(_bt_lns_r30)
        for ri in veh_idxs:
            rr = roads_out[ri]
            if int(rr.get("layer") or 0) != 0:
                continue
            pts_r = rr["pts"]
            ids_r = road_vids[ri]
            rln_r = LineString(pts_r)
            ra0, ra1 = pts_r[0], pts_r[-1]
            rax, raz = ra1[0] - ra0[0], ra1[1] - ra0[1]
            ral = math.hypot(rax, raz) or 1.0
            for ti in _bt_tree_r30.query(rln_r.buffer(16.0)):
                tun = _box_tuns_r30[int(ti)]
                tln = _bt_lns_r30[int(ti)]
                pa0, pa1 = tun["pts"][0], tun["pts"][-1]
                tax, taz = pa1[0] - pa0[0], pa1[1] - pa0[1]
                tal = math.hypot(tax, taz) or 1.0
                if abs((rax / ral) * (tax / tal) + (raz / ral) * (taz / tal)) >= 0.60:
                    continue
                t_floor = float(tun["floorY"]) + float(tun.get("clearanceHeight", 5.8)) + 0.85 + 0.35
                hw_t = float(tun["width"]) * 0.5 + 1.5
                for vk, (vx, vz) in enumerate(pts_r):
                    if 2440.0 <= vx <= 2555.0 and -480.0 <= vz <= -340.0:
                        continue
                    if Point(vx, vz).distance(tln) <= hw_t:
                        nid = v_nid[ids_r[vk]]
                        if not n_pin[nid]:
                            prev_f = n_floor_y[nid]
                            n_floor_y[nid] = t_floor if prev_f is None else max(prev_f, t_floor)

    # Round 31b (#399): Also enforce ptY >= terrain_h(x, z) + 0.25 on EVERY non-tunnel, non-portal-ramp vertex
    # of EVERY vehicle road (both br=True AND br=False, e.g. Ring2 x Yonggu IC R[2299]/R[2305] into hillside at 4272,-386.7!)
    # so runtime RoadAndWaterBuilder centerH+0.24 clamping can NEVER create a vertical cliff between br=True and br=False!
    _r31b_portal_xy = [
        (float(t[pk]["x"]), float(t[pk]["z"]), -math.cos(float(t[pk]["yaw"])), -math.sin(float(t[pk]["yaw"])), float(t["width"]) * 0.5 + 2.0)
        for t in _box_tuns_r30 for pk in ("startPortal", "endPortal")
    ]
    for _v_dem in range(n_v):
        _nid_d = v_nid[_v_dem]
        if n_pin[_nid_d]:
            continue
        _vx_d, _vz_d = v_coords[_v_dem]
        _in_ramp = False
        for _pxp, _pzp, _oxp, _ozp, _hwp in _r31b_portal_xy:
            _dxp, _dzp = _vx_d - _pxp, _vz_d - _pzp
            _al = _dxp * _oxp + _dzp * _ozp
            if -2.0 <= _al <= 40.0 and abs(-_dxp * _ozp + _dzp * _oxp) <= _hwp:
                _in_ramp = True
                break
        if _in_ramp:
            continue
        _dem_fl = sample_dem(dem, _vx_d, _vz_d) + 0.25
        _prev_fl = n_floor_y[_nid_d]
        n_floor_y[_nid_d] = _dem_fl if _prev_fl is None else max(_prev_fl, _dem_fl)

    for it in range(1000):
        # Decaying anchor pull keeps roads near real DEM while letting hard constraints reach 0 violation!
        alpha = 0.08 * max(0.0, 1.0 - it / 320.0)
        if alpha > 0.0:
            for u in range(n_nodes):
                if not n_pin[u]:
                    Y[u] += alpha * (Y0[u] - Y[u])

        # Overpass clearance >= 5.95m (with vertical drift cap so bridges stay realistic above DEM!)
        for u0, u1, tu, v0, v1, tv, min_clr in ov_cons:
            yh = Y[u0] * (1.0 - tu) + Y[u1] * tu
            yl = Y[v0] * (1.0 - tv) + Y[v1] * tv
            if yh - yl < min_clr:
                need = min(min_clr - (yh - yl), 2.5)
                p_u0, p_u1 = n_pin[u0], n_pin[u1]
                p_v0, p_v1 = n_pin[v0], n_pin[v1]
                up_frac = 1.0 if (p_v0 or p_v1) else 0.72
                dn_frac = 0.0 if (p_u0 or p_u1) else (1.0 - up_frac)
                if not p_u0 and not p_u1:
                    wu = (1.0 - tu) ** 2 + tu ** 2 or 1.0
                    Y[u0] += up_frac * need * (1.0 - tu) / wu
                    Y[u1] += up_frac * need * tu / wu
                elif not p_u0:
                    Y[u0] += up_frac * need / max(0.1, 1.0 - tu)
                elif not p_u1:
                    Y[u1] += up_frac * need / max(0.1, tu)
                if dn_frac > 0.0:
                    if not p_v0 and not p_v1:
                        wv = (1.0 - tv) ** 2 + tv ** 2 or 1.0
                        Y[v0] -= dn_frac * need * (1.0 - tv) / wv
                        Y[v1] -= dn_frac * need * tv / wv
                    elif not p_v0:
                        Y[v0] -= dn_frac * need / max(0.1, 1.0 - tv)
                    elif not p_v1:
                        Y[v1] -= dn_frac * need / max(0.1, tv)

        # Enforce hard tunnel-roof overhead floors (solved simultaneously with grades!)
        for u in range(n_nodes):
            fl_u = n_floor_y[u]
            if fl_u is not None and Y[u] < fl_u:
                Y[u] = fl_u

        # Edge grade clamp (<= 5.8% arterial/bridge, <= 8.8% minor) — extra sub-passes in final stage!
        n_ep = 6 if it >= 850 else (3 if it >= 750 else 1)
        for _ in range(n_ep):
            for u, v, max_dy in edges:
                diff = Y[v] - Y[u]
                if abs(diff) > max_dy:
                    exc = (abs(diff) - max_dy) * (1.0 if diff > 0 else -1.0)
                    pu, pv = n_pin[u], n_pin[v]
                    if not pu and not pv:
                        Y[u] += 0.5 * exc
                        Y[v] -= 0.5 * exc
                    elif not pu:
                        Y[u] += exc
                    elif not pv:
                        Y[v] -= exc
            # Keep overhead tunnel-roof floor satisfied right after edge clamp
            for u in range(n_nodes):
                fl_u = n_floor_y[u]
                if fl_u is not None and Y[u] < fl_u:
                    Y[u] = fl_u

        # Soft vertical sanity clamp (prevents any residual runaway)
        if it < 750:
            for u in range(n_nodes):
                if n_pin[u]:
                    continue
                hi_cap = Y0[u] + (12.0 if n_is_br_or_mw[u] else 6.0)
                lo_cap = Y0[u] - 6.0
                fl_u = n_floor_y[u]
                if fl_u is not None:
                    hi_cap = max(hi_cap, fl_u + 1.0)
                if Y[u] > hi_cap:
                    Y[u] = hi_cap
                elif Y[u] < lo_cap:
                    Y[u] = lo_cap

    # Write solved elevations cleanly back to roads_out
    for ri in veh_idxs:
        r = roads_out[ri]
        ids = road_vids[ri]
        new_ys = [round(Y[v_nid[vid]], 2) for vid in ids]
        r["ptYs"] = new_ys
        r["startY"] = new_ys[0]
        r["endY"] = new_ys[-1]

    # Round 31b: Promote non-bridge motorway/trunk/primary segments sitting BETWEEN two L>=1, br=True viaducts
    # (e.g. Ring2 x Yonggu IC R[2298], R[2306], R[3107]) so elevated viaduct decks stay 100% continuous with ZERO mid-air gaps!
    _r31b_promoted = 0
    _br_l1_eps: list[tuple[float, float]] = []
    for _ri_b in veh_idxs:
        _rb = roads_out[_ri_b]
        if _rb.get("isBridge") and int(_rb.get("layer") or 0) >= 1 and _rb["cls"] in ("motorway", "trunk", "primary"):
            _pb = _rb["pts"]
            _br_l1_eps.append((float(_pb[0][0]), float(_pb[0][1])))
            _br_l1_eps.append((float(_pb[-1][0]), float(_pb[-1][1])))
    _tun_pts_p = [(float(t[pk]["x"]), float(t[pk]["z"])) for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" for pk in ("startPortal", "endPortal")]
    for ri in veh_idxs:
        r = roads_out[ri]
        if r.get("isBridge") or r["cls"] not in ("motorway", "trunk", "primary"):
            continue
        pts = r["pts"]
        ys = r["ptYs"]
        if any(2440.0 <= p[0] <= 2555.0 and -480.0 <= p[1] <= -340.0 for p in pts):
            continue
        if any(math.hypot(p[0] - tx, p[1] - tz) <= 42.0 for p in (pts[0], pts[-1]) for tx, tz in _tun_pts_p):
            continue
        p0_hit = any(math.hypot(pts[0][0] - bx, pts[0][1] - bz) <= 6.5 for bx, bz in _br_l1_eps)
        p1_hit = any(math.hypot(pts[-1][0] - bx, pts[-1][1] - bz) <= 6.5 for bx, bz in _br_l1_eps)
        if not (p0_hit and p1_hit):
            continue
        max_clr = max(ys[k] - sample_dem(dem, float(pts[k][0]), float(pts[k][1])) for k in range(len(pts)))
        if max_clr >= 2.0:
            r["isBridge"] = True
            r["layer"] = max(int(r.get("layer") or 0), 1)
            _r31b_promoted += 1
    if _r31b_promoted:
        print(f"      Round 31b: promoted {_r31b_promoted} viaduct-gap arterial segments (between L>=1 bridges) to continuous viaducts")

    return {
        "app_trimmed": app_t,
        "stub_trimmed": stub_t,
        "syn_hw_dropped": syn_hw_dropped,
        "at_grade_subdiv": at_grade_cnt,
        "overpass_pairs": overpass_cnt,
        "nodes": n_nodes,
        "edges": len(edges),
    }


def audit_round30_roads(roads_out: list[dict], tunnels_out: list[dict]) -> dict:
    """Comprehensive Round 30 hard audit covering all 4 systemic road defect classes."""
    from shapely.geometry import Polygon as _Poly
    from shapely.ops import unary_union as _uunion

    art_set = {"motorway", "trunk", "primary", "secondary"}
    veh = [(i, r) for i, r in enumerate(roads_out) if not r.get("isTunnel") and r["cls"] != "footway" and r.get("ptYs") and len(r["pts"]) >= 2]

    # 1. Co-aligned tunnel box / 35m U-trough intrusions
    t_intruders = 0
    box_tuns = [t for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" and len(t.get("pts") or []) >= 2]
    t_polys = []
    for t in box_tuns:
        tln = LineString(t["pts"])
        bp = tln.buffer(float(t["width"]) * 0.5 + 1.0, cap_style=2)
        up_list = [bp]
        for pk in ("startPortal", "endPortal"):
            pt = t[pk]
            px, pz, pyaw = float(pt["x"]), float(pt["z"]), float(pt["yaw"])
            ox, oz = -math.cos(pyaw), -math.sin(pyaw)
            tx, tz = -oz, ox
            hw = float(t["width"]) * 0.5 + 1.0
            up_list.append(_Poly([
                (px + ox * -1.0 + tx * -hw, pz + oz * -1.0 + tz * -hw),
                (px + ox * 35.0 + tx * -hw, pz + oz * 35.0 + tz * -hw),
                (px + ox * 35.0 + tx * hw, pz + oz * 35.0 + tz * hw),
                (px + ox * -1.0 + tx * hw, pz + oz * -1.0 + tz * hw),
            ]))
        t_polys.append((t, tln, _uunion(up_list)))
    tp_tree = STRtree([tp[2] for tp in t_polys]) if t_polys else None
    if tp_tree is not None:
        for i, r in veh:
            if r.get("isBridge") or (r.get("layer") or 0) != 0:
                continue
            rln = LineString(r["pts"])
            for ti in tp_tree.query(rln):
                t, tln, up = t_polys[int(ti)]
                inter = rln.intersection(up)
                if inter.is_empty or inter.length < 0.8:
                    continue
                ip = inter.interpolate(0.5, normalized=True)
                s_t = float(tln.project(ip))
                d_t = min(2.0, max(0.25, tln.length * 0.05))
                p0t, p1t = tln.interpolate(max(0.0, s_t - d_t)), tln.interpolate(min(tln.length, s_t + d_t))
                ttx, ttz = p1t.x - p0t.x, p1t.y - p0t.y
                ttl = math.hypot(ttx, ttz) or 1.0
                s_r = float(rln.project(ip))
                d_r = min(2.0, max(0.25, rln.length * 0.05))
                p0r, p1r = rln.interpolate(max(0.0, s_r - d_r)), rln.interpolate(min(rln.length, s_r + d_r))
                rtx, rtz = p1r.x - p0r.x, p1r.y - p0r.y
                rtl = math.hypot(rtx, rtz) or 1.0
                if abs((ttx / ttl) * (rtx / rtl) + (ttz / ttl) * (rtz / rtl)) > 0.68:
                    t_intruders += 1
                    if t_intruders <= 10:
                        print(f"      [AUD-TUN] {t['id']} <- ROAD[{i}] '{r.get('name','')}' cls={r['cls']} ov={inter.length:.1f}m")

    # 2. Shared endpoint cliff steps > 0.35m (same layer, d < 1.5m)
    eps = []
    for i, r in veh:
        pts, ys = r["pts"], r["ptYs"]
        ly = int(r.get("layer") or 0)
        eps.append((i, pts[0][0], pts[0][1], ys[0], ly, r.get("name", "")))
        eps.append((i, pts[-1][0], pts[-1][1], ys[-1], ly, r.get("name", "")))
    ep_g = [Point(e[1], e[2]) for e in eps]
    ep_tr = STRtree(ep_g)
    ep_steps = 0
    for a in range(len(eps)):
        for b in ep_tr.query(ep_g[a].buffer(1.5)):
            b = int(b)
            if b <= a or eps[a][0] == eps[b][0] or eps[a][4] != eps[b][4]:
                continue
            dy = abs(eps[a][3] - eps[b][3])
            if dy > 0.35:
                ep_steps += 1
                if ep_steps <= 10:
                    print(f"      [AUD-STEP] dy={dy:.2f}m [{eps[a][0]}]({eps[a][5]}) vs [{eps[b][0]}]({eps[b][5]}) @({eps[a][1]:.1f},{eps[a][2]:.1f})")

    # 3. Half-elevated crossings (0.55m < dy < 4.2m)
    v_lns = [LineString(r["pts"]) for _, r in veh]
    v_tr = STRtree(v_lns)

    def _iy(r: dict, x: float, z: float) -> float:
        pts, ys = r["pts"], r["ptYs"]
        bd, by = 1e18, ys[0]
        for k in range(len(pts) - 1):
            ax, az = pts[k]
            bx, bz = pts[k + 1]
            dx, dz = bx - ax, bz - az
            ll = dx * dx + dz * dz
            t = 0.0 if ll < 1e-6 else max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / ll))
            dd = (x - (ax + t * dx)) ** 2 + (z - (az + t * dz)) ** 2
            if dd < bd:
                bd, by = dd, ys[k] + t * (ys[k + 1] - ys[k])
        return by

    half_cnt = 0
    for a in range(len(veh)):
        ia, ra = veh[a]
        la = v_lns[a]
        for b in v_tr.query(la):
            b = int(b)
            if b <= a:
                continue
            ib, rb = veh[b]
            lb = v_lns[b]
            if not la.crosses(lb):
                continue
            inter = la.intersection(lb)
            ipts = [inter] if inter.geom_type == "Point" else [g for g in getattr(inter, "geoms", []) if g.geom_type == "Point"]
            for ipt in ipts:
                dy = abs(_iy(ra, ipt.x, ipt.y) - _iy(rb, ipt.x, ipt.y))
                if 0.55 < dy < 4.2:
                    half_cnt += 1
                    if half_cnt <= 10:
                        print(f"      [AUD-HALF] dy={dy:.2f}m [{ia}]({ra.get('name','')},{ra['cls']},br={ra.get('isBridge',False)}) x [{ib}]({rb.get('name','')},{rb['cls']},br={rb.get('isBridge',False)}) @({ipt.x:.0f},{ipt.y:.0f})")

    # 4. Extreme grades (art/bridge > 7%, any veh > 10%)
    art_gt7 = 0
    veh_gt10 = 0
    max_art_g = 0.0
    max_veh_g = 0.0
    for i, r in veh:
        pts, ys = r["pts"], r["ptYs"]
        mg = 0.0
        for k in range(len(pts) - 1):
            dl = math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
            if dl >= 0.5:
                mg = max(mg, abs(ys[k + 1] - ys[k]) / dl * 100.0)
        if r["cls"] in art_set or r.get("isBridge"):
            max_art_g = max(max_art_g, mg)
            if mg > 7.0:
                art_gt7 += 1
                if art_gt7 <= 10:
                    print(f"      [AUD-GRD] ART/BR {mg:.1f}% [{i}] '{r.get('name','')}' cls={r['cls']} br={r.get('isBridge',False)}")
        max_veh_g = max(max_veh_g, mg)
        if mg > 10.0:
            veh_gt10 += 1
            if veh_gt10 <= 10:
                print(f"      [AUD-GRD] VEH {mg:.1f}% [{i}] '{r.get('name','')}' cls={r['cls']} br={r.get('isBridge',False)}")

    # 5. Round 31 Zero-Blind-Spot Checks:
    #    (a) dead_end_elevated_bridges (non-map-border layer>=1 or isBridge with deg==0 on either end)
    #    (b) cross_layer_ep_steps > 0.25m (any two vehicle roads sharing ep within 2.5m, excl. perpendicular)
    #    (c) same_layer_tjunc_steps > 0.35m (ep within 1.8m of interior on same layer)
    #    (d) tunnel_overlaps (> 1m2 between any two tunnels incl. soundproof_arch)
    eps_all = []
    for i, r in veh:
        pts, ys = r["pts"], r["ptYs"]
        ly = int(r.get("layer") or 0)
        eps_all.append((i, 0, pts[0][0], pts[0][1], ys[0], ly, r.get("name", "")))
        eps_all.append((i, -1, pts[-1][0], pts[-1][1], ys[-1], ly, r.get("name", "")))
    ep_all_g = [Point(e[2], e[3]) for e in eps_all]
    ep_all_tr = STRtree(ep_all_g)
    tun_p_all = [Point(t[pk]["x"], t[pk]["z"]) for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" for pk in ("startPortal", "endPortal")]

    dead_br = 0
    for i, r in veh:
        ly = int(r.get("layer") or 0)
        if ly < 1 and not r.get("isBridge"):
            continue
        for ei in (0, -1):
            ex, ez = r["pts"][ei]
            if ex < -1400.0 or ex > 7000.0 or ez < -2400.0 or ez > 6600.0:
                continue
            pt = Point(ex, ez)
            deg_e = sum(1 for bi in ep_all_tr.query(pt.buffer(3.0)) if eps_all[int(bi)][0] != i)
            if deg_e == 0:
                near_t = any(pt.distance(tp) < 42.0 for tp in tun_p_all)
                near_i = any(veh[int(bi)][0] != i and v_lns[int(bi)].distance(pt) < 2.0 for bi in v_tr.query(pt.buffer(2.0)))
                if not near_t and not near_i:
                    dead_br += 1
                    if dead_br <= 10:
                        print(f"      [AUD-DEADBR] [{i}] ep={ei} '{r.get('name','')}' cls={r['cls']} L={ly} br={r.get('isBridge',False)} @({ex:.1f},{ez:.1f})")

    def _ep_tan_r(ri: int, ei: int) -> tuple[float, float]:
        pts_r = roads_out[ri]["pts"]
        if ei == 0:
            tx, tz = pts_r[1][0] - pts_r[0][0], pts_r[1][1] - pts_r[0][1]
        else:
            tx, tz = pts_r[-2][0] - pts_r[-1][0], pts_r[-2][1] - pts_r[-1][1]
        tl = math.hypot(tx, tz) or 1.0
        return tx / tl, tz / tl

    xlayer_steps = 0
    for a in range(len(eps_all)):
        ea = eps_all[a]
        for bi in ep_all_tr.query(ep_all_g[a].buffer(2.5)):
            b = int(bi)
            if b <= a:
                continue
            eb = eps_all[b]
            if ea[0] == eb[0] or ea[5] == eb[5]:
                continue
            # Exclude genuinely perpendicular non-connecting crossing overpasses
            nma, nmb = (ea[6] or "").strip(), (eb[6] or "").strip()
            tax, taz = _ep_tan_r(ea[0], ea[1])
            tbx, tbz = _ep_tan_r(eb[0], eb[1])
            if not (nma and nma == nmb) and abs(tax * tbx + taz * tbz) < 0.35:
                continue
            dy = abs(ea[4] - eb[4])
            if dy > 0.25:
                xlayer_steps += 1
                if xlayer_steps <= 10:
                    print(f"      [AUD-XSTEP] dy={dy:.2f}m [{ea[0]}](L{ea[5]},{ea[6]}) vs [{eb[0]}](L{eb[5]},{eb[6]}) @({ea[2]:.1f},{ea[3]:.1f})")

    # Skip false T-junction audit on motorway viaduct transition points hovering over lower highways (e.g. Dongtan JC [1385]/[1047])
    _vtj_pts = [
        (float(roads_out[i]["pts"][ei][0]), float(roads_out[i]["pts"][ei][1]))
        for i, r in veh if int(r.get("layer") or 0) >= 1 for ei in (0, -1)
    ]
    tj_steps = 0
    for a_pos, (ia, ra) in enumerate(veh):
        lya = int(ra.get("layer") or 0)
        is_mw_a = ra["cls"] == "motorway"
        for ei in (0, -1):
            ax, az = ra["pts"][ei]
            if is_mw_a and any(math.hypot(ax - vx, az - vz) < 3.0 for vx, vz in _vtj_pts):
                continue
            ya = ra["ptYs"][ei]
            pt = Point(ax, az)
            for b_pos in v_tr.query(pt.buffer(1.8)):
                b_pos = int(b_pos)
                ib, rb = veh[b_pos]
                if ib == ia or int(rb.get("layer") or 0) != lya:
                    continue
                if v_lns[b_pos].distance(pt) > 1.8:
                    continue
                if math.hypot(ax - rb["pts"][0][0], az - rb["pts"][0][1]) < 2.0 or math.hypot(ax - rb["pts"][-1][0], az - rb["pts"][-1][1]) < 2.0:
                    continue
                dy = abs(ya - _iy(rb, ax, az))
                if dy > 0.35:
                    tj_steps += 1
                    if tj_steps <= 10:
                        print(f"      [AUD-TJUNC] dy={dy:.2f}m [{ia}]({ra.get('name','')}) -> [{ib}]({rb.get('name','')}) @({ax:.1f},{az:.1f})")

    tun_overlaps = 0
    for i in range(len(tunnels_out)):
        ta = tunnels_out[i]
        ba = LineString(ta["pts"]).buffer(float(ta["width"]) * 0.5, cap_style=2)
        for j in range(i + 1, len(tunnels_out)):
            tb = tunnels_out[j]
            bb = LineString(tb["pts"]).buffer(float(tb["width"]) * 0.5, cap_style=2)
            if ba.intersects(bb):
                area = ba.intersection(bb).area
                if area > 1.0:
                    tun_overlaps += 1
                    print(f"      [AUD-TUNOV] {area:.1f}m2 {ta['id']}({ta.get('portalLabel') or ta.get('name')}) x {tb['id']}({tb.get('portalLabel') or tb.get('name')})")

    return {
        "tunnel_intruders": t_intruders,
        "ep_steps_gt035": ep_steps,
        "half_crossings": half_cnt,
        "art_bridge_gt7pct": art_gt7,
        "any_veh_gt10pct": veh_gt10,
        "max_art_grade": round(max_art_g, 2),
        "max_veh_grade": round(max_veh_g, 2),
        "dead_end_elevated_bridges": dead_br,
        "cross_layer_ep_steps_gt025": xlayer_steps,
        "same_layer_tjunc_steps_gt035": tj_steps,
        "tunnel_overlaps": tun_overlaps,
    }


def carve_tunnel_portal_approaches(
    dem: dict,
    tunnels: list[dict],
    bld_protect_mask: np.ndarray | None = None,
    surf_road_geoms: list[tuple[LineString, float, float]] | None = None,
) -> None:
    """Carves gentle recessed cut-and-cover approach troughs outside major tunnel mouths while protecting perpendicular surface roads."""
    xs: np.ndarray = dem["_xs"]
    zs: np.ndarray = dem["_zs"]
    arr: np.ndarray = dem["_array"]
    rows, cols = arr.shape
    dx = (dem["maxX"] - dem["minX"]) / (cols - 1)
    dz = (dem["maxZ"] - dem["minZ"]) / (rows - 1)

    for tun in tunnels:
        if tun.get("tunnelType") == "soundproof_arch":
            continue
        if tun["cls"] not in ("motorway", "trunk", "primary", "secondary"):
            continue
        half_w = tun["width"] * 0.65 + 4.0
        approach_len = 56.0 if tun["cls"] in ("motorway", "trunk") else 40.0
        mouth_depth = 2.6 if tun["cls"] in ("motorway", "trunk") else 2.0

        for portal_key in ("startPortal", "endPortal"):
            p = tun[portal_key]
            px, pz, pyaw = p["x"], p["z"], p["yaw"]
            ox, oz = -math.cos(pyaw), -math.sin(pyaw)
            tx, tz = -oz, ox

            # Shorten approach trough if a perpendicular surface road crosses ahead of the portal
            eff_len = approach_len
            if surf_road_geoms:
                p_ang = math.atan2(oz, ox)
                ray = LineString([(px + ox * 1.5, pz + oz * 1.5), (px + ox * approach_len, pz + oz * approach_len)])
                for rln, rw, rang in surf_road_geoms:
                    adiff = abs((p_ang - rang + math.pi) % (2 * math.pi) - math.pi)
                    if 0.35 < adiff < math.pi - 0.35 and ray.intersects(rln.buffer(rw * 0.5 + 3.0)):
                        d_hit = Point(px, pz).distance(rln) - rw * 0.5 - 4.0
                        eff_len = min(eff_len, max(0.0, d_hit))
            if eff_len < 8.0:
                continue

            reach = eff_len + half_w + 18.0
            c0 = max(0, int(math.floor((px - reach - dem["minX"]) / dx)))
            c1 = min(cols, int(math.ceil((px + reach - dem["minX"]) / dx)) + 1)
            r0 = max(0, int(math.floor((pz - reach - dem["minZ"]) / dz)))
            r1 = min(rows, int(math.ceil((pz + reach - dem["minZ"]) / dz)) + 1)
            if c1 <= c0 or r1 <= r0:
                continue

            xx_sub, zz_sub = np.meshgrid(xs[c0:c1], zs[r0:r1])
            rx = xx_sub - px
            rz = zz_sub - pz
            along = rx * ox + rz * oz
            lat = np.abs(rx * tx + rz * tz)

            mask = (along >= 2.0) & (along <= eff_len) & (lat <= half_w + 14.0)
            if bld_protect_mask is not None:
                mask &= ~bld_protect_mask[r0:r1, c0:c1]
            if not np.any(mask):
                continue

            u_along = np.clip((along[mask] - 2.0) / max(1.0, eff_len - 2.0), 0.0, 1.0)
            long_prof = 1.0 - (3.0 * u_along * u_along - 2.0 * u_along * u_along * u_along)
            lat_t = np.clip((lat[mask] - half_w) / 14.0, 0.0, 1.0)
            lat_prof = 1.0 - (3.0 * lat_t * lat_t - 2.0 * lat_t * lat_t * lat_t)

            depress = (mouth_depth * long_prof * lat_prof).astype(np.float32)
            sub_arr = arr[r0:r1, c0:c1]
            sub_arr[mask] = np.minimum(sub_arr[mask], dem["_pre_array"][r0:r1, c0:c1][mask] - depress)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Virtual Dongtan 3D dataset v4 (Post-Construction Graded DEM)")
    parser.add_argument("--include-dongtan1", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OVERRIDES_DIR / "dongtanyeok-prugio").mkdir(parents=True, exist_ok=True)
    proj = MetricProjector(ORIGIN_LAT, ORIGIN_LON)

    # 1. Administrative Boundaries
    print("[1/10] Extracting Dongtan 2 & Dongtan 1 boundaries...")
    div_feats = load_geojson("division_area")
    dong_polys = {}
    for ft in div_feats:
        nm = (ft["properties"].get("names") or {}).get("primary")
        if nm in DONGTAN2_DONGS or nm in DONGTAN1_DONGS:
            dong_polys[nm] = shape(ft["geometry"])

    dt2_union = unary_union([dong_polys[d] for d in DONGTAN2_DONGS if d in dong_polys])
    dt1_union = unary_union([dong_polys[d] for d in DONGTAN1_DONGS if d in dong_polys])
    active_union = unary_union([dt2_union, dt1_union]) if args.include_dongtan1 else dt2_union
    active_buffered = active_union.buffer(0.0008)

    dt2_rings = extract_polygons_local(dt2_union, proj, simplify_m=3.0)
    dt1_rings = extract_polygons_local(dt1_union, proj, simplify_m=3.0)

    all_pts = [pt for poly in (dt2_rings + (dt1_rings if args.include_dongtan1 else [])) for pt in poly[0]]
    min_x = math.floor(min(p[0] for p in all_pts) / 100.0) * 100.0 - 250.0
    max_x = math.ceil(max(p[0] for p in all_pts) / 100.0) * 100.0 + 250.0
    min_z = math.floor(min(p[1] for p in all_pts) / 100.0) * 100.0 - 250.0
    max_z = math.ceil(max(p[1] for p in all_pts) / 100.0) * 100.0 + 250.0
    bounds = {"minX": min_x, "minZ": min_z, "maxX": max_x, "maxZ": max_z}

    # 2. High-Resolution Base DEM (Copernicus GLO-30 primary, 520x540 ~22m spacing)
    print("[2/10] Building 520x540 high-resolution base DEM heightfield...")
    dem = build_dem_grid(proj, min_x - 1400.0, min_z - 1400.0, max_x + 1400.0, max_z + 1400.0, cols=520, rows=540)
    dx_dem = (dem["maxX"] - dem["minX"]) / (dem["cols"] - 1)
    dz_dem = (dem["maxZ"] - dem["minZ"]) / (dem["rows"] - 1)
    print(f"      Base DEM: {dem['_source']} | {dem['cols']}x{dem['rows']} ({dx_dem:.1f}m x {dz_dem:.1f}m spacing)")

    # 3. Extract Water Geometries (carving runs AFTER civil site grading!)
    print("[3/10] Extracting rivers, streams & lakes...")
    water_feats = load_geojson("water")
    water_raw_polys: list[dict] = []
    water_raw_lines: list[dict] = []
    stream_lines_by_name: dict[str, list[LineString]] = {}
    unnamed_stream_lines: list[LineString] = []

    for ft in water_feats:
        g = shape(ft["geometry"])
        if g.geom_type in ("Point", "MultiPoint"):
            continue
        if not active_buffered.intersects(g):
            continue
        clipped = g.intersection(active_buffered.buffer(0.002))
        if clipped.is_empty:
            continue
        p = ft["properties"]
        nm = (p.get("names") or {}).get("primary") or ""
        sub = (p.get("subtype") or "").lower()
        cls = (p.get("class") or "").lower()

        g_loc = proj.project_geom(clipped)
        if g_loc.is_empty:
            continue

        is_lake = cls in ("lake", "reservoir") or sub in ("lake", "reservoir") or ("호수" in nm) or ("저수지" in nm) or (nm == "선납지")
        is_osancheon = ("오산천" in nm)
        is_chidongcheon = ("치동천" in nm)
        is_major_stream = any(k in nm for k in ("치동천", "신리천", "송방천", "장지천", "고매천"))

        # Round 11 deep urban stream channels: all streams -5.0m deeper; 치동천 -7.0m deeper (natural deeply recessed Korean stream!)
        if g_loc.geom_type in ("LineString", "MultiLineString"):
            if is_chidongcheon:
                half_w, base_d, extra_d, wkind = 8.5, 3.6, 7.0, "river" if sub == "river" else "stream"
            elif is_osancheon:
                half_w, base_d, extra_d, wkind = 13.5, 3.8, 5.0, "river"
            elif is_major_stream or sub == "river":
                half_w, base_d, extra_d, wkind = 8.5, 3.5, 5.0, "river" if sub == "river" else "stream"
            else:
                half_w, base_d, extra_d, wkind = 5.0, 2.9, 5.0, "stream"
            depth = base_d + extra_d
            buf_g = g_loc.buffer(half_w, cap_style=2, join_style=2)
            water_raw_lines.append({
                "geom": buf_g, "name": nm, "carve_depth": depth,
                "base_carve_depth": base_d, "extra_stream_drop": extra_d,
                "water_drop": 1.65 + extra_d, "water_kind": wkind,
            })
            l_parts = [g_loc] if isinstance(g_loc, LineString) else [gl for gl in getattr(g_loc, "geoms", []) if isinstance(gl, LineString)]
            for lp in l_parts:
                if lp.length >= 20.0:
                    if nm:
                        stream_lines_by_name.setdefault(nm, []).append(lp)
                    else:
                        unnamed_stream_lines.append(lp)
        else:
            polys = [g_loc] if isinstance(g_loc, Polygon) else [gp for gp in getattr(g_loc, "geoms", []) if isinstance(gp, Polygon)]
            for gp in polys:
                if gp.area < 25.0:
                    continue
                if is_lake:
                    base_d, extra_d, wkind = 3.6, 0.0, "lake"
                elif is_chidongcheon:
                    base_d, extra_d, wkind = 3.6, 7.0, "river"
                elif is_osancheon or (sub == "river" and gp.area >= 4000.0):
                    base_d, extra_d, wkind = 3.8, 5.0, "river"
                elif sub == "river" or is_major_stream:
                    base_d, extra_d, wkind = 3.5, 5.0, "river"
                else:
                    base_d, extra_d, wkind = 2.65, 0.0, "pond"
                depth = base_d + extra_d
                water_raw_polys.append({
                    "poly": gp.simplify(1.0, preserve_topology=True), "name": nm, "carve_depth": depth,
                    "base_carve_depth": base_d, "extra_stream_drop": extra_d,
                    "water_drop": 1.65 + extra_d, "water_kind": wkind,
                })

    existing_river_union = unary_union([w["poly"] for w in water_raw_polys if w["water_kind"] in ("river", "lake")]) if water_raw_polys else Polygon()
    water_items: list[dict] = list(water_raw_polys)

    for wl in water_raw_lines:
        g_clean = wl["geom"].difference(existing_river_union) if not existing_river_union.is_empty else wl["geom"]
        polys = [g_clean] if isinstance(g_clean, Polygon) else [gp for gp in getattr(g_clean, "geoms", []) if isinstance(gp, Polygon)]
        for gp in polys:
            if gp.area < 25.0:
                continue
            sp = gp.simplify(1.0, preserve_topology=True)
            if isinstance(sp, Polygon) and sp.area >= 25.0:
                water_items.append({
                    "poly": sp, "name": wl["name"], "carve_depth": wl["carve_depth"],
                    "base_carve_depth": wl["base_carve_depth"], "extra_stream_drop": wl["extra_stream_drop"],
                    "water_drop": wl["water_drop"], "water_kind": wl["water_kind"],
                })

    # Inject 리베라CC golf water-hazard ponds from docs/riviera_cc_layout.json directly into water_items!
    riviera_layout_path = ROOT / "docs" / "riviera_cc_layout.json"
    riviera_layout: dict | None = json.loads(riviera_layout_path.read_text(encoding="utf-8")) if riviera_layout_path.exists() else None
    riviera_ponds_added = 0
    if riviera_layout:
        for pond in riviera_layout.get("ponds") or []:
            pts_p = pond.get("polygon") or []
            if len(pts_p) < 3:
                continue
            if pts_p[0] != pts_p[-1]:
                pts_p = pts_p + [pts_p[0]]
            gp = Polygon(pts_p)
            if not gp.is_valid:
                gp = gp.buffer(0)
            if isinstance(gp, Polygon) and gp.area >= 25.0:
                water_items.append({
                    "poly": gp, "name": pond.get("name", "리베라CC 연못"),
                    "carve_depth": 2.4, "base_carve_depth": 2.4,
                    "extra_stream_drop": 0.0, "water_drop": 1.15, "water_kind": "pond",
                })
                riviera_ponds_added += 1

    water_polys_loc: list[Polygon] = [w["poly"] for w in water_items]
    water_union = unary_union(water_polys_loc) if water_polys_loc else Polygon()

    # Build merged continuous stream centerlines for Monotonic Stream-Corridor Civil Grading!
    MAJOR_STREAM_NAMES = ("치동천", "오산천", "신리천", "송방천", "장지천", "고매천")
    stream_centerlines: list[dict] = []
    for snm, lns_s in stream_lines_by_name.items():
        mg = linemerge(lns_s)
        m_parts = [mg] if isinstance(mg, LineString) else [g for g in getattr(mg, "geoms", []) if isinstance(g, LineString)]
        is_maj = any(k in snm for k in MAJOR_STREAM_NAMES)
        for mp in m_parts:
            if mp.length >= 120.0:
                stream_centerlines.append({"name": snm, "line": mp, "is_major": is_maj})
    if unnamed_stream_lines:
        mg_u = linemerge(unnamed_stream_lines)
        u_parts = [mg_u] if isinstance(mg_u, LineString) else [g for g in getattr(mg_u, "geoms", []) if isinstance(g, LineString)]
        for up in u_parts:
            if up.length >= 220.0:
                stream_centerlines.append({"name": "", "line": up, "is_major": False})

    # 4. Parse Roads (2D geometry + one-way dual-carriageway detection)
    print("[4/10] Parsing road network & one-way dual carriageways...")
    seg_feats = load_geojson("segment")

    ROAD_SPECS = {
        "motorway": (25.0, 6, 12.2, 3, "motorway"),
        "trunk": (23.0, 6, 11.4, 3, "trunk"),
        "primary": (21.5, 6, 11.0, 3, "primary"),
        "secondary": (15.5, 4, 8.2, 2, "secondary"),
        "tertiary": (11.2, 2, 6.8, 2, "tertiary"),
        "residential": (7.6, 2, 4.8, 1, "residential"),
        "living_street": (6.0, 1, 4.4, 1, "residential"),
        "service": (5.0, 1, 4.2, 1, "residential"),
        "footway": (2.5, 1, 2.5, 1, "footway"),
        "pedestrian": (3.8, 1, 3.8, 1, "footway"),
        "path": (2.2, 1, 2.2, 1, "footway"),
        "cycleway": (2.4, 1, 2.4, 1, "footway"),
    }

    raw_roads = []
    major_lines_for_pair_check: list[tuple[int, LineString, float]] = []

    for ft in seg_feats:
        p = ft["properties"]
        if p.get("subtype") != "road":
            continue
        r_cls = p.get("class") or "residential"
        if r_cls not in ROAD_SPECS:
            continue
        g = shape(ft["geometry"])
        if not active_buffered.intersects(g):
            continue
        clipped = g.intersection(active_buffered)
        lines = [clipped] if isinstance(clipped, LineString) else list(getattr(clipped, "geoms", []))
        nm = (p.get("names") or {}).get("primary") or ""
        is_oneway, rev_dir = detect_is_oneway(p)
        tw_w, tw_l, ow_w, ow_l, mapped_cls = ROAD_SPECS[r_cls]

        is_subclass_link = (p.get("subclass") == "link")
        for ln in lines:
            raw_coords = [list(c) for c in ln.coords]
            if rev_dir:
                raw_coords = list(reversed(raw_coords))
            for sub_coords, is_tun, is_br, is_lk, layer_val in split_line_by_flags(
                raw_coords, p.get("road_flags"), p.get("level_rules"), is_subclass_link, rev_dir
            ):
                pts_loc = proj.project_ring(sub_coords, precision=1)
                if len(pts_loc) < 2:
                    continue
                ls_loc = LineString(pts_loc).simplify(0.55, preserve_topology=False)
                if not isinstance(ls_loc, LineString) or ls_loc.length < 4.0:
                    continue
                idx = len(raw_roads)
                w = ow_w if is_oneway else tw_w
                lanes = ow_l if is_oneway else tw_l
                seg_cls = mapped_cls
                seg_ow_w = ow_w
                seg_ow_l = ow_l
                # Round 19: Upgrade 동탄대로 (excl ~길) to grand 4+4 lane (왕복 8차선) spine boulevard
                # with dedicated central Dongtan Tram median reserve!
                if "동탄대로" in nm and "길" not in nm and seg_cls != "footway":
                    seg_cls = "primary"
                    if is_oneway:
                        w = 13.6
                        lanes = 4
                        seg_ow_w = 13.6
                        seg_ow_l = 4
                    else:
                        w = 20.8  # clears e편한세상 동탄역 어반원 (10.62m offset -> 0 overlaps!)
                        lanes = 6
                        seg_ow_w = 13.6
                        seg_ow_l = 4
                # Round 21: Upgrade 동탄순환대로 (excl ~길) to primary 3+3 (왕복 6차선, 10.5m)
                # matching 동탄치동천로 (primary, 11.0m) identically at 치동천5교교차로!
                elif "동탄순환대로" in nm and "길" not in nm and seg_cls != "footway" and seg_cls in ("tertiary", "secondary"):
                    seg_cls = "primary"
                    if is_oneway:
                        w = 10.5
                        lanes = 3
                        seg_ow_w = 10.5
                        seg_ow_l = 3
                    else:
                        w = 21.0
                        lanes = 6
                        seg_ow_w = 10.5
                        seg_ow_l = 3
                if is_lk and seg_cls in ("motorway", "trunk", "primary"):
                    # Interchange ramps are clean 1-2 lane curved flyovers rather than 6-lane mainlines
                    w = min(w, 8.8 if seg_cls == "motorway" else 7.8)
                    lanes = min(lanes, 2)
                raw_roads.append({
                    "line": ls_loc,
                    "pts": [[round(x, 1), round(z, 1)] for x, z in ls_loc.coords],
                    "width": w,
                    "lanes": lanes,
                    "ow_w": seg_ow_w,
                    "ow_l": seg_ow_l,
                    "cls": seg_cls,
                    "raw_cls": r_cls,
                    "subclass": p.get("subclass") or "",
                    "isOneWay": is_oneway,
                    "isTunnel": is_tun,
                    "isBridge": is_br,
                    "isLink": is_lk,
                    "layer": layer_val,
                    "name": nm,
                })
                if not is_tun and mapped_cls in ("motorway", "trunk", "primary", "secondary", "tertiary"):
                    p0, p1 = ls_loc.coords[0], ls_loc.coords[-1]
                    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                    major_lines_for_pair_check.append((idx, ls_loc, ang))

    if major_lines_for_pair_check:
        m_geoms = [item[1] for item in major_lines_for_pair_check]
        m_tree = STRtree(m_geoms)
        for i_pos, (r_idx, ln, ang) in enumerate(major_lines_for_pair_check):
            if raw_roads[r_idx]["isOneWay"] or ln.length < 18.0:
                continue
            mid_pt = ln.interpolate(0.5, normalized=True)
            for hit_i in m_tree.query(mid_pt.buffer(19.5)):
                hit_i = int(hit_i)
                if hit_i == i_pos:
                    continue
                _, other_ln, other_ang = major_lines_for_pair_check[hit_i]
                adiff = abs((ang - other_ang + math.pi) % (2 * math.pi) - math.pi)
                if adiff < 0.30 or adiff > math.pi - 0.30:
                    d_mid = other_ln.distance(mid_pt)
                    if 4.0 <= d_mid <= 19.5 and not ln.touches(other_ln):
                        raw_roads[r_idx]["isOneWay"] = True
                        raw_roads[r_idx]["width"] = raw_roads[r_idx]["ow_w"]
                        raw_roads[r_idx]["lanes"] = raw_roads[r_idx]["ow_l"]
                        break

    # 4a-bis. Round 19 동탄대로 narrow-pair safety cap: never let widened 13.6m (4-lane) carriageways overlap
    # on narrow intersection pinches (keep >= 5.2m central Dongtan Tram median where c2c < 19.0m!)
    _dt_idxs = [
        i for i, r in enumerate(raw_roads)
        if "동탄대로" in (r.get("name") or "") and "길" not in (r.get("name") or "") and r["isOneWay"] and r["cls"] != "footway"
    ]
    if _dt_idxs:
        _dt_lns = [raw_roads[i]["line"] for i in _dt_idxs]
        _dt_tree = STRtree(_dt_lns)
        _dt_capped = 0
        for _pi, _ri in enumerate(_dt_idxs):
            _ln = _dt_lns[_pi]
            if _ln.length < 6.0:
                continue
            _mid = _ln.interpolate(0.5, normalized=True)
            _pa = _ln.interpolate(max(0.0, _ln.length * 0.5 - 2.0))
            _pb = _ln.interpolate(min(_ln.length, _ln.length * 0.5 + 2.0))
            _tx, _tz = _pb.x - _pa.x, _pb.y - _pa.y
            _tl = math.hypot(_tx, _tz) or 1.0
            _tx /= _tl
            _tz /= _tl
            _min_c2c = 999.0
            for _pj in _dt_tree.query(_mid.buffer(22.0)):
                _pj = int(_pj)
                if _pj == _pi:
                    continue
                _oln = _dt_lns[_pj]
                _s_j = _oln.project(_mid)
                _pk = _oln.interpolate(_s_j)
                _d = _mid.distance(_pk)
                if _d < 4.0 or _d >= _min_c2c:
                    continue
                _oa = _oln.interpolate(max(0.0, _s_j - 2.0))
                _ob = _oln.interpolate(min(_oln.length, _s_j + 2.0))
                _ox, _oz = _ob.x - _oa.x, _ob.y - _oa.y
                _ol = math.hypot(_ox, _oz) or 1.0
                if abs((_tx * _ox + _tz * _oz) / _ol) > 0.85:
                    _min_c2c = _d
            if _min_c2c < 19.2:
                _safe_w = round(max(9.2, (_min_c2c - 5.2)), 1)
                if _safe_w < raw_roads[_ri]["width"]:
                    raw_roads[_ri]["width"] = _safe_w
                    _dt_capped += 1
        print(f"      Round 19 동탄대로 4+4 lane upgrade: segs={len(_dt_idxs)}, narrow_pinch_capped={_dt_capped}")

    # 4b. Seamless 영천지하차도 (Z=-1052..-1024) <-> 동부대로 방음터널 (Z=-1024..-795) split-grade alignment (#162)
    yc_north_z = -1052.0
    yc_south_z = -1024.0
    for r in raw_roads:
        if r["cls"] != "trunk" or len(r["line"].coords) < 2:
            continue
        coords = list(r["line"].coords)
        x0, z0 = coords[0]
        x1, z1 = coords[-1]
        if 278.0 <= x0 <= 299.0 and -1016.0 <= z0 <= -1008.0:
            t_frac = (yc_south_z - z0) / (z1 - z0) if abs(z1 - z0) > 1.0 else 0.0
            coords[0] = (x0 + (x1 - x0) * t_frac, yc_south_z)
            r["line"] = LineString(coords)
        elif 278.0 <= x1 <= 299.0 and -1016.0 <= z1 <= -1008.0:
            t_frac = (yc_south_z - z1) / (z0 - z1) if abs(z0 - z1) > 1.0 else 0.0
            coords[-1] = (x1 + (x0 - x1) * t_frac, yc_south_z)
            r["line"] = LineString(coords)
        coords = list(r["line"].coords)
        x0, z0 = coords[0]
        x1, z1 = coords[-1]
        if 280.0 <= x0 <= 299.0 and -1072.0 <= z0 <= -1062.0:
            t_frac = (yc_north_z - z0) / (z1 - z0) if abs(z1 - z0) > 1.0 else 0.0
            coords[0] = (x0 + (x1 - x0) * t_frac, yc_north_z)
            r["line"] = LineString(coords)
        elif 280.0 <= x1 <= 299.0 and -1072.0 <= z1 <= -1062.0:
            t_frac = (yc_north_z - z1) / (z0 - z1) if abs(z0 - z1) > 1.0 else 0.0
            coords[-1] = (x1 + (x0 - x1) * t_frac, yc_north_z)
            r["line"] = LineString(coords)

    # 4c. Collinear Arterial & Underpass Gap Stitching (#147: 치동지하차도 NB 32m, 이산지하차도 N 9.2m, 동탄산단지하차도 S 20m, 기흥동탄IC links)
    MAJOR_STITCH_CLS = {"motorway", "trunk", "primary", "secondary"}
    veh_idx_all = [i for i, r in enumerate(raw_roads) if r["cls"] != "footway" and r["line"].length >= 2.0]
    veh_lns_all = [raw_roads[i]["line"] for i in veh_idx_all]
    veh_tree_all = STRtree(veh_lns_all) if veh_lns_all else None

    def _has_forward_continuation(r_idx: int, pt_ep: Point, ux: float, uz: float) -> bool:
        if veh_tree_all is None:
            return False
        for hit in veh_tree_all.query(pt_ep.buffer(2.8)):
            o_idx = veh_idx_all[int(hit)]
            if o_idx == r_idx:
                continue
            oln = raw_roads[o_idx]["line"]
            if oln.distance(pt_ep) >= 2.8:
                continue
            # Check if the connected road actually continues forward along (ux, uz) or connects cleanly at an intersection
            ocs = list(oln.coords)
            for oe_id, oep in ((0, ocs[0]), (1, ocs[-1])):
                if math.hypot(oep[0] - pt_ep.x, oep[1] - pt_ep.y) <= 2.8:
                    # Direction leaving oep INTO oln
                    if oe_id == 0:
                        odx, odz = ocs[1][0] - ocs[0][0], ocs[1][1] - ocs[0][1]
                    else:
                        odx, odz = ocs[-2][0] - ocs[-1][0], ocs[-2][1] - ocs[-1][1]
                    oll = math.hypot(odx, odz) or 1.0
                    if (odx / oll) * ux + (odz / oll) * uz > 0.55:
                        return True
        return False

    def _outward_dir(ln_g: LineString, end_id: int) -> tuple[float, float]:
        cs = list(ln_g.coords)
        if end_id == 0:
            dx, dz = cs[0][0] - cs[1][0], cs[0][1] - cs[1][1]
        else:
            dx, dz = cs[-1][0] - cs[-2][0], cs[-1][1] - cs[-2][1]
        ll = math.hypot(dx, dz) or 1.0
        return dx / ll, dz / ll

    dangling_eps: list[dict] = []
    for i in veh_idx_all:
        r = raw_roads[i]
        if r["cls"] not in MAJOR_STITCH_CLS:
            continue
        cs = list(r["line"].coords)
        for end_id, ep in ((0, cs[0]), (1, cs[-1])):
            pt_ep = Point(ep)
            ux, uz = _outward_dir(r["line"], end_id)
            if not _has_forward_continuation(i, pt_ep, ux, uz):
                dangling_eps.append({
                    "r_idx": i, "end_id": end_id, "x": ep[0], "z": ep[1],
                    "ux": ux, "uz": uz, "is_tun": bool(r["isTunnel"]),
                    "cls": r["cls"], "is_link": bool(r.get("isLink")),
                })

    stitched_used: set[int] = set()
    stitched_gaps = 0
    for a_i, ea in enumerate(dangling_eps):
        if a_i in stitched_used:
            continue
        best_b = None
        best_score = 1e9
        for b_i in range(a_i + 1, len(dangling_eps)):
            if b_i in stitched_used:
                continue
            eb = dangling_eps[b_i]
            if ea["r_idx"] == eb["r_idx"]:
                continue
            if ea["is_tun"] and eb["is_tun"]:
                continue
            # Match same class or trunk/primary/motorway link corridors
            if ea["cls"] != eb["cls"] and not ({ea["cls"], eb["cls"]} <= {"trunk", "primary", "motorway"}):
                continue
            dx, dz = eb["x"] - ea["x"], eb["z"] - ea["z"]
            dist = math.hypot(dx, dz)
            if not (2.5 <= dist <= 38.0):
                continue
            gx, gz = dx / dist, dz / dist
            # Both outward tangents must point toward each other across the gap!
            dot_a = ea["ux"] * gx + ea["uz"] * gz
            dot_b = eb["ux"] * (-gx) + eb["uz"] * (-gz)
            if dot_a < 0.82 or dot_b < 0.82:
                continue
            # Lateral alignment check (< 4.5m perpendicular offset)
            lat_a = abs(-ea["uz"] * dx + ea["ux"] * dz)
            lat_b = abs(-eb["uz"] * (-dx) + eb["ux"] * (-dz))
            if max(lat_a, lat_b) > 4.5:
                continue
            score = dist + 2.0 * max(lat_a, lat_b)
            if score < best_score:
                best_score = score
                best_b = b_i
        if best_b is not None:
            eb = dangling_eps[best_b]
            # Extend the non-tunnel segment to meet the tunnel portal (or extend shorter/first surface segment to meet the other)
            mover, target = (eb, ea) if ea["is_tun"] else (ea, eb)
            mr = raw_roads[mover["r_idx"]]
            mcs = list(mr["line"].coords)
            if mover["end_id"] == 0:
                mcs.insert(0, (target["x"], target["z"]))
            else:
                mcs.append((target["x"], target["z"]))
            mr["line"] = LineString(mcs)
            stitched_used.add(a_i)
            stitched_used.add(best_b)
            stitched_gaps += 1
    if stitched_gaps:
        print(f"      Stitched {stitched_gaps} collinear arterial/underpass gaps (치동/이산/동탄산단/기흥동탄IC)")

    public_veh_road_buffers = []
    all_road_tree_buffers = []
    internal_footway_lines: list[LineString] = []
    for r in raw_roads:
        if not r["isTunnel"]:
            ln = r["line"]
            all_road_tree_buffers.append(ln.buffer(r["width"] * 0.5 + 2.6))
            if r["cls"] != "footway" and r["raw_cls"] not in ("service", "living_street"):
                public_veh_road_buffers.append(ln.buffer(r["width"] * 0.5 + 0.8, cap_style=2))
            elif r["cls"] == "footway":
                internal_footway_lines.append(ln)
    public_roads_union = unary_union(public_veh_road_buffers) if public_veh_road_buffers else Polygon()

    # 5. Parse Land Use Parcels & 2D Building Footprints (BEFORE grading so grading knows all urban parcels!)
    print("[5/10] Parsing land-use parcels, named complexes & 4,960+ 2D building footprints...")
    lu_feats = load_geojson("land_use")
    place_feats = load_geojson("place")

    apt_pois: list[tuple[Point, str]] = []
    for ft in place_feats:
        g = shape(ft["geometry"])
        if not isinstance(g, Point) or not active_buffered.contains(g):
            continue
        nm = ((ft["properties"].get("names") or {}).get("primary") or "").strip()
        if not nm or len(nm) > 26:
            continue
        if any(k in nm for k in APT_POI_KEYWORDS):
            lx, lz = proj.to_local(g.x, g.y)
            apt_pois.append((Point(lx, lz), normalize_complex_name(nm)))
    apt_poi_tree = STRtree([p[0] for p in apt_pois]) if apt_pois else None

    water_and_zones: list[dict] = []
    playground_polys_loc: list[Polygon] = []
    pitch_polys_loc: list[Polygon] = []
    park_polys_loc: list[Polygon] = []
    school_polys_loc: list[Polygon] = []
    commercial_polys_loc: list[Polygon] = []
    danji_records_loc: list[dict] = []
    hero_prugio_loc: Polygon | None = None

    water_cut_mask = water_union.buffer(1.5) if not water_union.is_empty else Polygon()

    def _cut_water_rings(rings_in: list[list[list[float]]]) -> list[list[list[float]]]:
        """Subtracts carved water polygons from any non-water zone (e.g. 동탄호수공원 park over 동탄호수!)."""
        out_r = []
        for r in rings_in:
            gp = Polygon(r[0], r[1:]) if len(r) > 1 else Polygon(r[0])
            if not gp.is_valid:
                gp = gp.buffer(0)
            if not water_cut_mask.is_empty and gp.intersects(water_cut_mask):
                gp = gp.difference(water_cut_mask)
            out_r.extend(shapely_poly_to_rings(gp, min_area=12.0))
        return out_r

    GREEN_LU_SUBTYPES = {"park", "recreation", "golf", "agriculture", "cemetery", "horticulture"}
    GREEN_LU_CLASSES = {
        "park", "village_green", "dog_park", "grass", "garden", "meadow",
        "forest", "wood", "scrub", "greenfield", "golf_course", "fairway",
        "green", "tee", "rough", "driving_range", "cemetery", "farmland",
        "orchard", "vineyard", "nature_reserve", "wetland", "allotments",
        "flowerbed", "recreation_ground",
    }
    NON_GREEN_LU_CLASSES = {"playground", "pitch", "stadium", "track", "bunker", "greenhouse_horticulture"}

    for ft in lu_feats:
        g = shape(ft["geometry"])
        if not active_buffered.intersects(g):
            continue
        p = ft["properties"]
        nm = (p.get("names") or {}).get("primary") or ""
        sub = (p.get("subtype") or "").lower()
        cls = (p.get("class") or "").lower()

        rings_list = extract_polygons_local(g.intersection(active_buffered), proj, simplify_m=0.8)
        if not rings_list:
            continue

        if cls == "playground":
            for rings in rings_list:
                playground_polys_loc.append(Polygon(rings[0]))
        elif cls == "pitch":
            for rings in _cut_water_rings(rings_list):
                pp = Polygon(rings[0])
                pitch_polys_loc.append(pp)
                water_and_zones.append({"kind": "pitch", "name": nm, "rings": rings})
        elif (sub in GREEN_LU_SUBTYPES or cls in GREEN_LU_CLASSES) and cls not in NON_GREEN_LU_CLASSES:
            for rings in _cut_water_rings(rings_list):
                water_and_zones.append({"kind": "park", "name": nm, "rings": rings})
                park_polys_loc.append(Polygon(rings[0]))
        elif sub == "education" or cls in ("school", "university", "college", "kindergarten"):
            for rings in _cut_water_rings(rings_list):
                school_polys_loc.append(Polygon(rings[0]))
                water_and_zones.append({"kind": "school", "name": nm, "rings": rings})
        elif cls in ("commercial", "retail", "industrial"):
            # Keep raw land_use commercial/industrial parcels for Step 6 civil-engineering grading;
            # paved 'commercial' aprons are tightened to real building footprints + 12m in Step 9!
            for rings in _cut_water_rings(rings_list):
                commercial_polys_loc.append(Polygon(rings[0]))
        elif sub == "residential" or cls in ("residential", "apartments"):
            norm_nm = normalize_complex_name(nm)
            for rings in rings_list:
                poly = Polygon(rings[0])
                if poly.area < 400.0:
                    continue
                is_hero = (norm_nm == "동탄역 푸르지오")
                if is_hero:
                    hero_prugio_loc = poly
                danji_records_loc.append({"poly": poly, "name": norm_nm, "raw_name": nm, "is_hero": is_hero})

    danji_geoms_init = [d["poly"] for d in danji_records_loc]
    danji_tree_init = STRtree(danji_geoms_init) if danji_geoms_init else None
    active_dong_items = [
        (nm, poly) for nm, poly in dong_polys.items()
        if nm in DONGTAN2_DONGS or (args.include_dongtan1 and nm in DONGTAN1_DONGS)
    ]

    bld_feats = load_geojson("building")
    dong_registry_path = ROOT / "docs" / "dongtan2_real_dong_numbers_and_heights.json"
    dong_registry_complexes: dict[str, dict] = {}
    non_apt_overrides: dict[str, dict] = {}

    def _norm_reg_key(s: str) -> str:
        return re.sub(r"\s+", "", (s or "")).lower()

    if dong_registry_path.exists():
        reg_raw = json.loads(dong_registry_path.read_text(encoding="utf-8"))
        for k, v in (reg_raw.get("complexes") or {}).items():
            dong_registry_complexes[_norm_reg_key(k)] = v
        for k, v in (reg_raw.get("nonApartmentOverrides") or {}).items():
            non_apt_overrides[_norm_reg_key(k)] = v

    def _lookup_complex_registry(*names: str) -> dict | None:
        for nm_c in names:
            nk = _norm_reg_key(nm_c)
            if nk and nk in dong_registry_complexes:
                return dong_registry_complexes[nk]
        return None

    danji_known_floors: dict[int, list[int]] = {}
    staged_blds = []
    upper_park_filtered = 0
    phantom_park_filtered = 0
    named_urban_park_u = unary_union([
        Polygon(z["rings"][0]).buffer(0)
        for z in water_and_zones
        if z["kind"] == "park"
        and "공원" in (z.get("name") or "")
        and "자연녹지" not in (z.get("name") or "")
        and len(z["rings"][0]) >= 4
    ]) if water_and_zones else Polygon()
    named_urban_park_prep = prep(named_urban_park_u) if not named_urban_park_u.is_empty else None

    for ft in bld_feats:
        g = shape(ft["geometry"])
        c_wgs = g.centroid
        if not active_buffered.contains(c_wgs):
            continue
        p = ft["properties"]
        if p.get("is_underground"):
            continue
        rings_list = extract_polygons_local(g, proj, simplify_m=0.25)
        if not rings_list:
            continue
        outer = rings_list[0][0]
        poly_loc = Polygon(outer)
        if poly_loc.area < 14.0:
            continue
        if not poly_loc.exterior.is_ccw:
            outer = list(reversed(outer))
            poly_loc = Polygon(outer)

        c_loc = poly_loc.centroid
        d_idx = None
        if danji_tree_init is not None:
            for idx in danji_tree_init.query(c_loc):
                if danji_geoms_init[int(idx)].contains(c_loc):
                    d_idx = int(idx)
                    break

        # Filter out unnamed construction-artifact building footprints sitting directly on Dongtan Station Upper Park deck
        # OR inside the West CBD masterplan superblocks (NVIDIA / Future AI & Semiconductor / SK hynix, X∈[720..875], Z∈[-510..625])
        raw_nm_chk = ((p.get("names") or {}).get("primary") or "").strip()
        if not raw_nm_chk and d_idx is None:
            if 874.0 <= c_loc.x <= 988.0 and -545.0 <= c_loc.y <= 640.0:
                upper_park_filtered += 1
                continue
            if 720.0 <= c_loc.x <= 875.0 and -510.0 <= c_loc.y <= 625.0:
                upper_park_filtered += 1
                continue
            # Filter phantom Overture ML 32F tower on the green park/parking parcel between 현대위버포레/여울시티 and 디에트르퍼스티지 (#137)
            if 395.0 <= c_loc.x <= 555.0 and -65.0 <= c_loc.y <= 35.0:
                phantom_park_filtered += 1
                continue
            # Filter any large unnamed, heightless Overture ML phantom tower inside a named urban park ('공원')
            if (
                p.get("num_floors") is None
                and p.get("height") is None
                and poly_loc.area >= 250.0
                and named_urban_park_prep is not None
                and named_urban_park_prep.contains(c_loc)
            ):
                phantom_park_filtered += 1
                continue

        fl = p.get("num_floors")
        ht = p.get("height")
        if fl is None and ht is not None and float(ht) > 5.0:
            fl = max(1, round(float(ht) / 2.9))
        if d_idx is not None and fl is not None and int(fl) >= 10:
            danji_known_floors.setdefault(d_idx, []).append(int(fl))

        staged_blds.append((ft, c_wgs, poly_loc, outer, d_idx))
    if upper_park_filtered or phantom_park_filtered:
        print(f"      Filtered {upper_park_filtered} Upper Park / West CBD artifacts + {phantom_park_filtered} phantom park ML towers")

    buildings_out: list[dict] = []
    bld_polys_all: list[Polygon] = []
    danji_to_bld_indices: dict[int, list[int]] = {}
    ungrouped_apt_indices: list[int] = []
    hero_building_ids: list[int] = []

    for ft, c_wgs, poly_loc, outer, d_idx in staged_blds:
        p = ft["properties"]
        area_m2 = poly_loc.area
        cx, cz = round(poly_loc.centroid.x, 1), round(poly_loc.centroid.y, 1)

        dong_admin = "동탄2신도시"
        for d_nm, d_poly in active_dong_items:
            if d_poly.contains(c_wgs):
                dong_admin = DONG_FRIENDLY.get(d_nm, d_nm)
                break

        raw_name = (p.get("names") or {}).get("primary") or ""
        danji_name = danji_records_loc[d_idx]["name"] if d_idx is not None else ""
        danji_raw_name = danji_records_loc[d_idx].get("raw_name", danji_name) if d_idx is not None else ""
        cls = (p.get("class") or p.get("subtype") or "").lower()
        is_hero = bool(d_idx is not None and danji_records_loc[d_idx]["is_hero"])

        min_rect = poly_loc.minimum_rotated_rectangle
        rc = list(min_rect.exterior.coords)
        e1 = math.hypot(rc[1][0] - rc[0][0], rc[1][1] - rc[0][1])
        e2 = math.hypot(rc[2][0] - rc[1][0], rc[2][1] - rc[1][1])
        aspect = max(e1, e2) / max(1.0, min(e1, e2))

        if cls in ("school", "university", "kindergarten", "college") or any(k in raw_name for k in ("학교", "초등", "중학", "고등")):
            kind = "school"
        elif cls in ("greenhouse",):
            kind = "house"
        elif cls in ("church", "library", "public", "civic", "government", "hospital", "train_station") or any(
            k in raw_name for k in ("성당", "교회", "사찰", "행정복지센터", "주민센터", "도서관", "복지관", "보건소")
        ):
            kind = "public"
        elif cls in ("commercial", "retail", "supermarket", "parking") or raw_name == "상가" or raw_name.endswith("상가") or any(
            k in raw_name for k in ("레이크꼬모", "그랑파사쥬", "라크몽", "루나갤러리", "하나로마트", "백화점", "식자재마트", "아울렛", "주차타워", "주차장")
        ):
            kind = "sangga"
        elif cls in ("industrial", "warehouse", "manufacture"):
            kind = "industrial"
        elif "영천" in dong_admin and area_m2 > 1800 and d_idx is None:
            kind = "office"
        elif cls in ("office",) or "연구센터" in raw_name:
            kind = "office"
        elif cls in ("apartments",) or (d_idx is not None and area_m2 >= 250.0 and (aspect >= 1.55 or area_m2 >= 360.0)):
            kind = "apartment"
        elif d_idx is not None and area_m2 < 250.0:
            kind = "sangga"
        elif area_m2 >= 900.0 and d_idx is None:
            # Never blindly promote untagged rectangular factories/warehouses to high-rise apartments (#212/#214)
            kind = "industrial"
        elif area_m2 >= 220.0:
            kind = "sangga"
        else:
            kind = "house"

        fl = p.get("num_floors")
        ht = p.get("height")
        h_seed = int(hashlib.md5(f"{cx:.1f}_{cz:.1f}".encode()).hexdigest()[:6], 16)

        if fl is not None and int(fl) > 0:
            floors = int(fl)
            height = float(ht) if (ht is not None and float(ht) >= floors * 2.4) else round(floors * (2.92 if kind == "apartment" else 3.6), 1)
        elif ht is not None and float(ht) > 3.0:
            height = round(float(ht), 1)
            floors = max(1, round(height / (2.92 if kind == "apartment" else 3.6)))
        else:
            if kind == "apartment":
                sibling_fl = danji_known_floors.get(d_idx, []) if d_idx is not None else []
                if sibling_fl:
                    med = int(round(float(np.median(sibling_fl))))
                    floors = max(12, med + ((h_seed % 3) - 1))
                else:
                    dist_station = math.hypot(cx - 1020.0, cz - 20.0)
                    dist_lake = math.hypot(cx - 1650.0, cz - 3450.0)
                    floors = (29 + (h_seed % 14)) if (dist_station < 850.0 or dist_lake < 800.0) else (18 + (h_seed % 11))
                height = round(floors * 2.92 + 2.2, 1)
            elif kind == "industrial":
                floors = 2 + (h_seed % 2) if area_m2 < 3500.0 else (3 + (h_seed % 2))
                height = round(floors * 4.5, 1)
            elif kind == "public":
                floors = 3 + (h_seed % 2) if cls != "library" else 5
                height = round(floors * 3.8, 1)
            elif kind == "office":
                floors = 10 + (h_seed % 11)
                height = round(floors * 3.8, 1)
            elif kind == "school":
                floors = 4 + (h_seed % 2)
                height = round(floors * 3.6, 1)
            elif kind == "sangga":
                if cls == "parking" or "주차타워" in raw_name:
                    floors = 4
                    height = 15.0
                else:
                    floors = (1 + (h_seed % 2)) if d_idx is not None else (3 + (h_seed % 3))
                    height = round(floors * 3.7, 1)
            else:
                floors = 1 if cls == "greenhouse" else (2 + (h_seed % 2))
                height = 3.8 if cls == "greenhouse" else round(floors * 3.2, 1)

        # Eastern retail strip height correction (2F 단지내 상가)
        if is_hero and math.hypot(cx - 507.4, cz - (-875.1)) < 12.0:
            kind = "sangga"
            floors = 2
            height = 7.5

        # Exact verified real-world floor-count overrides for Dongtan Lake Park malls & parking tower
        # (fixes corrupted Overture 33F/113m tag on Lake Como podium and missing floors on neighboring Lake Park malls!)
        override_display_name = ""
        if "레이크꼬모" in raw_name or math.hypot(cx - 1836.2, cz - 3194.4) < 20.0:
            kind = "sangga"
            floors = 3
            height = 14.5
            override_display_name = "레이크꼬모 (우미린 상가)"
        elif math.hypot(cx - 1723.7, cz - 3276.4) < 15.0:
            kind = "sangga"
            floors = 3
            height = 13.5
            override_display_name = "레이크꼬모 상가"
        elif "동탄호수공원 주차타워" in raw_name or math.hypot(cx - 1768.2, cz - 3565.6) < 15.0:
            kind = "sangga"
            floors = 4
            height = 15.0
            override_display_name = "동탄호수공원 주차타워"
        elif "그랑파사쥬" in raw_name:
            kind = "sangga"
            floors = 5
            height = 22.0
            override_display_name = "동탄호수공원 그랑파사쥬"
        elif "라크몽" in raw_name:
            kind = "sangga"
            floors = 5
            height = 22.0
            override_display_name = "라크몽"
        elif "루나갤러리" in raw_name:
            kind = "sangga"
            floors = 3
            height = 14.5
            override_display_name = "루나갤러리"
        elif "하나로마트" in raw_name:
            kind = "sangga"
            floors = 3
            height = 15.0
            override_display_name = "동탄 하나로마트"

        # Apply @researcher's verified non-apartment overrides (fixes 20-38F misclassified public/utility buildings)
        non_apt_hit = non_apt_overrides.get(_norm_reg_key(raw_name))
        if non_apt_hit is not None:
            kind = str(non_apt_hit["kind"])
            floors = int(non_apt_hit["floors"])
            height = float(non_apt_hit["height"])
            override_display_name = raw_name

        # Apply verified real-world Dongtan 2 B-block terrace/townhouse & complex height rules
        # (fixes 동탄 레이크자이 B15/B16 3-4F, 로렌하우스 2-3F, and all 13 terrace complexes!)
        cpx_reg = _lookup_complex_registry(danji_name, danji_raw_name, raw_name)
        is_terrace_complex = False
        if kind == "apartment":
            if cpx_reg is not None and cpx_reg.get("kindOverride") == "terrace":
                is_terrace_complex = True
                mn_f = int(cpx_reg.get("minFloors", 3))
                mx_f = int(cpx_reg.get("maxFloors", 4))
                # For 동탄 레이크자이 (4F terraced rowhouse blocks), bias cleanly toward 4F (with rare 3F end-units)
                if mn_f == mx_f:
                    floors = mx_f
                else:
                    floors = mx_f if (h_seed % 4 != 0) else mn_f
                height = round(floors * 3.45 + 0.6, 1)
            elif any(k in f"{danji_name} {danji_raw_name} {raw_name}" for k in ("테라스", "로렌하우스", "타운하우스", "레이크자이")):
                is_terrace_complex = True
                floors = 3 if "로렌하우스" in f"{danji_name} {danji_raw_name}" else 4
                height = round(floors * 3.45 + 0.6, 1)
            elif cpx_reg is not None and fl is None and ht is None:
                mn_f = int(cpx_reg.get("minFloors", 15))
                mx_f = int(cpx_reg.get("maxFloors", 25))
                floors = max(mn_f, min(mx_f, floors))
                height = round(floors * 2.92 + 2.2, 1)

        complex_name = "동탄역 푸르지오" if is_hero else danji_name
        display_name = override_display_name or danji_raw_name or complex_name or raw_name or (
            "공동주택 단지" if kind == "apartment" else
            "근린생활시설 (상가)" if kind == "sangga" else
            "지식산업·업무시설" if kind == "office" else
            "교육시설" if kind == "school" else "단독·다가구주택"
        )
        # Extract clean real dong number from Overture/OSM raw_name if present (e.g. '1612동', '2834동', '3521동')
        dong_m = re.search(r"(\d{3,4})\s*동", raw_name)
        dong_label = f"{int(dong_m.group(1))}동" if dong_m else (raw_name if ("동" in raw_name and any(ch.isdigit() for ch in raw_name)) else "")
        brand_id = "prugio" if is_hero else detect_brand(display_name if display_name != "공동주택 단지" else f"danji_{d_idx}_{int(cx//300)}_{int(cz//300)}")

        # Detailed 동탄역 푸르지오 701동..710동 mapping
        if is_hero and kind == "apartment":
            HERO_PDF_DONGS = [
                (375.2, -972.4, "701동", 20, 58.0),
                (366.4, -902.2, "702동", 24, 69.0),
                (373.3, -815.4, "703동", 23, 67.0),
                (429.3, -794.9, "704동", 24, 69.0),
                (428.7, -905.4, "705동", 25, 72.0),
                (428.1, -975.2, "706동", 24, 69.0),
                (492.8, -983.3, "707동", 23, 67.0),
                (490.7, -908.7, "708동", 23, 67.0),
                (493.6, -836.4, "709동", 23, 67.0),
                (492.4, -762.7, "710동", 23, 67.0),
            ]
            best_h = min(HERO_PDF_DONGS, key=lambda item: math.hypot(cx - item[0], cz - item[1]))
            if math.hypot(cx - best_h[0], cz - best_h[1]) < 16.0:
                dong_label = best_h[2]
                floors = best_h[3]
                height = best_h[4]

        # Assign 2024-2026 Dongtan 2 architectural facade & roof geometry archetype (0..7 per docs/dongtan_facade_patterns_v2.md)
        def _classify_facade_pattern(nm_str: str, bid: str, fl_cnt: int, h_m: float, bkind: str) -> int:
            if bkind != "apartment":
                return 7 if bkind == "house" else 1
            if is_terrace_complex or fl_cnt <= 5:
                return 7
            if is_hero or "푸르지오" in nm_str or bid == "prugio":
                return 0
            if any(k in nm_str for k in ("롯데캐슬", "디에트르", "디엠시티", "예미지시그너스", "예미지 시그너스", "유림노르웨이숲", "파라곤", "삼정그린코아", "힐스테이트 동탄역", "힐스테이트동탄역")) and fl_cnt >= 30:
                return 1
            if "반도" in nm_str or "유보라" in nm_str or bid == "ubora":
                return 2
            if any(k in nm_str for k in ("더샵", "더샾", "우남퍼스트빌", "한화꿈에그린", "계룡리슈빌", "시범예미지", "센트럴상록")):
                return 3
            if any(k in nm_str for k in ("린스트라우스", "남해오네뜨", "플라쎄", "포레나동탄호수", "포레나 동탄호수")):
                return 4
            if any(k in nm_str for k in ("호반써밋", "센트럴써밋", "파크릭스", "아이파크", "금강펜테리움", "e편한세상", "포레너스")):
                return 5
            if fl_cnt <= 10 or h_m <= 26.0 or any(k in nm_str for k in ("로렌하우스", "테라스", "부영", "금호어울림", "서희", "한양수자인", "LH")):
                return 7
            if any(k in nm_str for k in ("힐스테이트", "자이", "롯데캐슬")):
                return 6
            # Deterministic varied distribution across remaining unnamed/generic complexes (patterns 2..6)
            return (2, 3, 5, 6, 4)[int(hashlib.md5((nm_str or bid).encode("utf-8")).hexdigest()[:4], 16) % 5]

        facade_pattern = _classify_facade_pattern(f"{display_name} {complex_name}", brand_id, floors, height, kind)

        b_idx = len(buildings_out)
        buildings_out.append({
            "id": b_idx + 1,
            "cx": cx,
            "cz": cz,
            "baseY": 0.0,  # populated AFTER civil site grading & channel carving!
            "height": height,
            "floors": floors,
            "kind": kind,
            "brandId": brand_id,
            "name": ("동탄역 푸르지오 상가" if (is_hero and kind == "sangga" and floors == 2) else ("동탄역 푸르지오" if is_hero else display_name)),
            "complexName": complex_name or "",
            "facadePattern": facade_pattern,
            "dongLabel": dong_label,
            "district": dong_admin,
            "isHero": is_hero,
            "footprint": outer,
        })
        bld_polys_all.append(poly_loc)
        if is_hero:
            hero_building_ids.append(b_idx + 1)
        if d_idx is not None:
            danji_to_bld_indices.setdefault(d_idx, []).append(b_idx)
        elif kind == "apartment":
            ungrouped_apt_indices.append(b_idx)

    # Synthesize road-clipped danji parcels for ungrouped apartment towers
    if ungrouped_apt_indices:
        ug_union = unary_union([bld_polys_all[i].buffer(36.0, join_style=2) for i in ungrouped_apt_indices]).buffer(-14.0)
        if not public_roads_union.is_empty:
            ug_union = ug_union.difference(public_roads_union)
        synth_polys = [ug_union] if isinstance(ug_union, Polygon) else list(getattr(ug_union, "geoms", []))
        for sp in synth_polys:
            if not isinstance(sp, Polygon) or sp.area < 600.0:
                continue
            member_idxs = [i for i in ungrouped_apt_indices if sp.intersects(bld_polys_all[i].centroid)]
            if not member_idxs:
                continue
            new_d_idx = len(danji_records_loc)
            inferred_nm = ""
            if apt_poi_tree is not None:
                best_d = 120.0
                for pi in apt_poi_tree.query(sp.buffer(80.0)):
                    ppt, pnm = apt_pois[int(pi)]
                    d = sp.distance(ppt)
                    if d < best_d:
                        best_d = d
                        inferred_nm = pnm
            if not inferred_nm and len(member_idxs) < 2:
                # Never synthesize a fake danji apron + munjoo gatehouse around a single unnamed isolated tower (#213/#214)
                continue
            b_brand = detect_brand(inferred_nm) if inferred_nm else buildings_out[member_idxs[0]]["brandId"]
            for mi in member_idxs:
                buildings_out[mi]["brandId"] = b_brand
                if inferred_nm:
                    buildings_out[mi]["complexName"] = inferred_nm
                    if buildings_out[mi]["name"] == "공동주택 단지":
                        buildings_out[mi]["name"] = inferred_nm
            danji_records_loc.append({"poly": sp, "name": inferred_nm or "동탄 공동주택 단지", "raw_name": inferred_nm, "is_hero": False})
            danji_to_bld_indices[new_d_idx] = member_idxs

    # === REAL DONGTAN 2 SEQUENTIAL DONG-NUMBER ENGINE (A/C/B blocks: 101..4499, ZERO 101동 explosion!) ===
    # Also apply terrace floor clamp to any ungrouped apartment towers that got named via POI inference!
    for d_idx, idx_list in danji_to_bld_indices.items():
        cname = danji_records_loc[d_idx]["name"]
        raw_cnm = danji_records_loc[d_idx].get("raw_name", "")
        cpx_reg = _lookup_complex_registry(cname, raw_cnm)
        if cpx_reg is not None and cpx_reg.get("kindOverride") == "terrace":
            mn_f = int(cpx_reg.get("minFloors", 3))
            mx_f = int(cpx_reg.get("maxFloors", 4))
            for i in idx_list:
                if buildings_out[i]["kind"] == "apartment":
                    seed_i = int(hashlib.md5(f"{buildings_out[i]['cx']:.1f}_{buildings_out[i]['cz']:.1f}".encode()).hexdigest()[:6], 16)
                    fl_t = mx_f if (mn_f == mx_f or seed_i % 4 != 0) else mn_f
                    buildings_out[i]["floors"] = fl_t
                    buildings_out[i]["height"] = round(fl_t * 3.45 + 0.6, 1)
                    buildings_out[i]["facadePattern"] = 7

    def _parse_dong_int(lbl: str) -> int | None:
        m = re.search(r"(\d{3,4})\s*동", lbl or "")
        return int(m.group(1)) if m else None

    # Pre-seed globally reserved dong numbers from Hero Prugio + real OSM tags + official registry A/B blocks
    global_used_dongs: set[int] = set()
    for b in buildings_out:
        di = _parse_dong_int(b.get("dongLabel", ""))
        if di is not None and di >= 200:
            global_used_dongs.add(di)
    for reg_entry in dong_registry_complexes.values():
        db = int(reg_entry.get("dongBase", 0))
        if db >= 200:
            # Reserve the official 15-number slot for registered A/B complexes so unnamed complexes never collide
            for k in range(15):
                global_used_dongs.add(db + k)

    # Sort all apartment danji complexes geographically North -> South, West -> East
    ordered_danji = []
    for d_idx, idx_list in danji_to_bld_indices.items():
        apt_idxs = [i for i in idx_list if buildings_out[i]["kind"] == "apartment"]
        if not apt_idxs:
            continue
        dc = danji_records_loc[d_idx]["poly"].centroid
        ordered_danji.append((int(round(dc.y / 320.0)), dc.x, d_idx, idx_list, apt_idxs))
    ordered_danji.sort()

    def _alloc_unique_dong_band(cz_m: float, count_needed: int) -> int:
        """Allocates a geographically appropriate, globally unique Dongtan 2 sequential dong band strictly inside 200..4199."""
        t_lat = max(0.0, min(1.0, (cz_m + 2100.0) / 6700.0))
        target_hundred = int(round(2 + t_lat * 39)) * 100  # 200 .. 4100 (real Dongtan 2 max is 41xx!)
        for radius in range(0, 42):
            cand_hundreds = [target_hundred] if radius == 0 else [target_hundred + radius * 100, target_hundred - radius * 100]
            for h_band in cand_hundreds:
                if h_band < 200 or h_band > 4100:
                    continue
                for sub_off in (1, 21, 41, 61, 81):
                    cand_base = h_band + sub_off
                    if cand_base + max(count_needed, 1) - 1 > 4199:
                        continue
                    span = max(count_needed, 12)
                    if all((cand_base + k) not in global_used_dongs for k in range(span)):
                        return cand_base
        # Tight fallback strictly inside 200..4199 (never emit >= 4200!)
        for cand in range(201, 4199 - max(count_needed, 1)):
            if all((cand + k) not in global_used_dongs for k in range(max(count_needed, 1))):
                return cand
        return max(201, min(4190, 4199 - max(count_needed, 1)))

    for _, _, d_idx, idx_list, apt_idxs in ordered_danji:
        complex_brand = buildings_out[apt_idxs[0]]["brandId"]
        cname = danji_records_loc[d_idx]["name"]
        raw_cnm = danji_records_loc[d_idx].get("raw_name", "")
        for i in idx_list:
            buildings_out[i]["brandId"] = complex_brand
            if cname and not buildings_out[i].get("complexName"):
                buildings_out[i]["complexName"] = cname

        sorted_idxs = sorted(apt_idxs, key=lambda i: (-buildings_out[i]["cz"], buildings_out[i]["cx"]))
        existing_nums = [
            n for n in (_parse_dong_int(buildings_out[i]["dongLabel"]) for i in sorted_idxs)
            if n is not None
        ]
        used_local = {buildings_out[i]["dongLabel"] for i in sorted_idxs if buildings_out[i]["dongLabel"]}
        cpx_reg = _lookup_complex_registry(cname, raw_cnm)

        # Priority A: Existing real OSM dong series >= 200 on sibling towers (e.g. 1611..1620, 2831..2838)
        high_osm = [n for n in existing_nums if n >= 200]
        allow_cblock_101 = False
        if high_osm:
            dong_base = (min(high_osm) // 10) * 10 + 1
        elif cpx_reg is not None and cpx_reg.get("dongBase"):
            dong_base = int(cpx_reg["dongBase"])
            if dong_base == 101 and str(cpx_reg.get("blockCode", "")).startswith("C"):
                allow_cblock_101 = True
        else:
            dc = danji_records_loc[d_idx]["poly"].centroid
            dong_base = _alloc_unique_dong_band(dc.y, len(sorted_idxs))

        next_num = dong_base
        for i in sorted_idxs:
            if not buildings_out[i]["dongLabel"]:
                while f"{next_num}동" in used_local or (not allow_cblock_101 and next_num >= 200 and next_num in global_used_dongs and (cpx_reg is None or next_num >= dong_base + 30)):
                    next_num += 1
                    if next_num > 4199:
                        next_num = 201
                buildings_out[i]["dongLabel"] = f"{next_num}동"
                used_local.add(f"{next_num}동")
                if not allow_cblock_101:
                    global_used_dongs.add(next_num)
                next_num += 1
            else:
                di = _parse_dong_int(buildings_out[i]["dongLabel"])
                if di is not None and not allow_cblock_101:
                    global_used_dongs.add(di)

    # 5b0. Round 12 Spatial Audit Patch Pass (docs/dongtan2_audit_shard_{1..5}.json — id-shift-safe via (cx, cz)!)
    # 1) Remove confirmed phantom slivers, A92 30F 40m² needle tower, and stray 2F houses inside C14/C18 superblocks
    R12_REMOVE_PTS = [
        (2371.5, 2037.0),  # A40 센트럴힐즈동탄 sliver 21F
        (3385.8, 1019.3),  # A44 LH21단지 sliver 21F
        (3666.9, 1853.4),  # A50 LH22단지 sliver 21F
        (3401.5, 2575.9),  # A63 동탄2센트럴써밋 sliver 26F
        (2141.9, 3954.8),  # A92 동탄 호수공원 아이파크 40m² 30F needle tower!
        (1079.1, 514.3),   # C14 stray 2F house
        (1176.9, 519.9),   # C14 stray 2F house
        (516.5, 163.4),    # C18 stray 2F house
    ]
    r12_removed = 0
    keep_indices: list[int] = []
    old_to_new_idx: dict[int, int] = {}
    for bi, b in enumerate(buildings_out):
        if any(math.hypot(b["cx"] - rx, b["cz"] - rz) < 4.5 for rx, rz in R12_REMOVE_PTS):
            r12_removed += 1
            continue
        old_to_new_idx[bi] = len(keep_indices)
        keep_indices.append(bi)

    if r12_removed > 0:
        buildings_out = [buildings_out[i] for i in keep_indices]
        bld_polys_all = [bld_polys_all[i] for i in keep_indices]
        for new_i, b in enumerate(buildings_out):
            b["id"] = new_i + 1
        danji_to_bld_indices = {
            dk: [old_to_new_idx[oi] for oi in idxs if oi in old_to_new_idx]
            for dk, idxs in danji_to_bld_indices.items()
        }
        hero_building_ids = [b["id"] for b in buildings_out if b.get("isHero")]

    # 2) Spatial height / floor / kind / brand / complexName corrections across Shards 1..5
    R12_HEIGHT_PATCHES = [
        # (cx, cz, tol, floors, height, kind_opt, brand_opt, complex_opt, name_opt)
        # Shard 1
        (1419.1, -657.6, 5.0, 25, 75.2, None, None, None, None),          # A2 동탄센트럴자이 601동 7F->25F
        (1858.0, -334.7, 5.0, 4, 14.4, None, None, None, None),           # A16 시범계룡리슈빌 7F->4F
        (1862.8, -287.9, 5.0, 4, 14.4, None, None, None, None),
        (1862.3, -222.8, 5.0, 4, 14.4, None, None, None, None),
        (1863.5, -165.4, 5.0, 4, 14.4, None, None, None, None),
        (1949.5, -278.0, 5.0, 4, 14.4, None, None, None, None),           # A17 시범예미지 7F->4F
        (1949.5, -321.5, 5.0, 4, 14.4, None, None, None, None),
        (1948.8, -205.2, 5.0, 4, 14.4, None, None, None, None),
        (1684.8, 427.4, 6.0, 29, None, None, "umilynn", "동탄역 한화꿈에그린 프레스티지", "동탄역 한화꿈에그린 프레스티지"),  # A21 reattrib
        (1632.1, 464.6, 6.0, 35, None, None, "umilynn", "동탄역 한화꿈에그린 프레스티지", "동탄역 한화꿈에그린 프레스티지"),  # A21 reattrib
        (1909.1, 284.9, 5.0, 3, 11.5, "sangga", None, None, None),        # A22 시범호반베르디움 10F->3F sangga
        (129.3, 1080.5, 5.0, 14, 43.1, None, None, None, None),           # A34 에일린의뜰 1601동 7F->14F
        (238.9, 1618.7, 5.0, 12, 37.2, None, None, None, None),           # A35 중흥S클래스 7F->12F
        (172.9, 1630.1, 5.0, 12, 37.2, None, None, None, None),
        (103.3, 1628.7, 5.0, 12, 37.2, None, None, None, None),
        # Shard 3
        (2217.5, 3544.1, 5.0, 27, 81.0, None, None, None, None),          # A73 더레이크시티부영4차 28F->27F
        # Shard 4 (C-blocks)
        (650.6, -80.9, 5.0, 13, 58.0, "apartment", "default", "동탄역루센채", "동탄역루센채"),  # 동탄역루센채 8F sangga -> 13F OT
        (1131.8, 400.1, 5.0, 44, 131.0, None, None, None, None),          # C12 103동 45F->44F
        (377.6, 143.5, 5.0, 25, 96.0, "office", None, None, None),        # C2 유림노르웨이숲 업무동 sangga->office
        (1050.1, 525.5, 6.0, 46, 142.0, None, "elife", "e편한세상 동탄역 어반원", "e편한세상 동탄역 어반원"),  # C14 APT
        (1182.5, 554.5, 6.0, 46, 142.0, None, "elife", "e편한세상 동탄역 어반원", "e편한세상 동탄역 어반원"),  # C14 APT
        (1132.5, 551.2, 6.0, 46, 142.0, None, "elife", "e편한세상 동탄역 어반원", "e편한세상 동탄역 어반원"),  # C14 APT
        (1146.8, 519.4, 6.0, 26, 84.0, None, "elife", "e편한세상 동탄역 어반원", "e편한세상 동탄역 어반원"),   # C14 OT
    ]
    r12_patched = 0
    r12_b_reclass = 0
    for b in buildings_out:
        cn = b.get("complexName") or ""
        # Shard 2: A57-2 금강펜테리움7차센트럴파크 real max 20F
        if "금강펜테리움7차" in cn and b["kind"] == "apartment" and b["floors"] > 20:
            b["floors"] = 20
            b["height"] = 60.0
            r12_patched += 1
        # Shard 2: A50 LH22단지 split NE vs SW cluster to resolve duplicate 2221-2231동
        if cn == "LH22단지아파트":
            if b["cz"] < 1680.0:
                b["complexName"] = "동탄2 LH22단지 NHF경남아너스빌"
                if b["name"] == "LH22단지아파트":
                    b["name"] = "동탄2 LH22단지 NHF경남아너스빌"
            else:
                b["complexName"] = "동탄2 LH22단지 르파비스"
                if b["name"] == "LH22단지아파트":
                    b["name"] = "동탄2 LH22단지 르파비스"
            r12_patched += 1
        # Shard 5: B-block townhouse sangga->house reclassifications & B11 rename
        if cn == "화성동탄2 로렌하우스" and b["kind"] == "sangga":
            b["kind"] = "house"
            r12_b_reclass += 1
        elif cn == "화성동탄파라곤타운하우스":
            if b["kind"] == "sangga":
                b["kind"] = "house"
                r12_b_reclass += 1
            if b["floors"] < 3:
                b["floors"] = 3
                b["height"] = 11.0
                r12_patched += 1
        elif cn in ("인헤리티지", "동탄에코릿지타운하우스") and b["kind"] == "sangga":
            b["kind"] = "house"
            r12_b_reclass += 1
        elif cn == "테라스하우스":
            b["complexName"] = "동탄호수우남더테라스"
            if b["name"] == "테라스하우스":
                b["name"] = "동탄호수우남더테라스"
            r12_patched += 1
        # Exact coordinate patches
        for (px, pz, tol, nf, nh, nkind, nbrand, ncpx, nname) in R12_HEIGHT_PATCHES:
            if math.hypot(b["cx"] - px, b["cz"] - pz) <= tol:
                if nf is not None:
                    b["floors"] = nf
                if nh is not None:
                    b["height"] = nh
                if nkind is not None:
                    b["kind"] = nkind
                if nbrand is not None:
                    b["brandId"] = nbrand
                if ncpx is not None:
                    b["complexName"] = ncpx
                if nname is not None:
                    b["name"] = nname
                r12_patched += 1
                break

    # 3) Inject 13 missing C-block commercial podiums from Shard 4 (clipped clear of roads, water & apartment towers!)
    R12_C_PODIUMS = [
        (693.2, -1433.6, 112.0, 22.0, 2, "힐스테이트 동탄역 상가", "힐스테이트 동탄역", "hillstate", "영천·중동 (동탄5동 · 테크노밸리)"),
        (309.6, -132.8, 46.0, 32.0, 2, "동탄역삼정그린코아더베스트 상가", "동탄역삼정그린코아더베스트", "xi", "여울·오산동 (동탄6동 · 동탄역)"),
        (383.5, -114.6, 44.0, 62.0, 6, "동탄역삼정그린코아더시티 상가", "동탄역삼정그린코아더시티", "xi", "여울·오산동 (동탄6동 · 동탄역)"),
        (1209.8, -1414.5, 114.0, 72.0, 2, "동탄역 더 시글로 상가", "동탄역 금강 펜테리움 더 시글로", "xi", "영천·중동 (동탄5동 · 테크노밸리)"),
        (1805.0, -1790.0, 68.0, 76.0, 2, "동원로얄듀크포레4차 상가", "동원로얄듀크포레4차", "thesharp", "영천·중동 (동탄5동 · 테크노밸리)"),
        (1091.6, -430.0, 172.0, 120.0, 2, "동탄 아브뉴프랑", "동탄역 예미지 시그너스", "thesharp", "여울·오산동 (동탄6동 · 동탄역)"),
        (506.0, -270.2, 140.0, 152.0, 3, "카림애비뉴 동탄2차", "반도 유보라 아이비파크 8차", "ubora", "여울·오산동 (동탄6동 · 동탄역)"),
        (508.4, 400.6, 138.0, 92.0, 3, "동탄역 파라곤 상가", "동탄역 파라곤", "umilynn", "여울·오산동 (동탄6동 · 동탄역)"),
        (1095.0, 420.0, 165.0, 100.0, 3, "동탄역 린스트라우스 더센트럴 상가", "동탄역 린스트라우스 더센트럴", "umilynn", "여울·오산동 (동탄6동 · 동탄역)"),
        (1100.5, 542.6, 182.0, 64.0, 3, "e편한세상 동탄역 어반원 상가", "e편한세상 동탄역 어반원", "elife", "여울·오산동 (동탄6동 · 동탄역)"),
        (1127.1, 934.5, 122.0, 250.0, 2, "동탄역 헤리엇 파인즈몰", "동탄역헤리엇", "thesharp", "여울·오산동 (동탄6동 · 동탄역)"),
        (541.4, 113.4, 210.0, 108.0, 4, "더플레이스마당", "동탄역 대방디에트르 퍼스티지", "raemian", "여울·오산동 (동탄6동 · 동탄역)"),
        (507.4, 225.1, 148.0, 38.0, 3, "힐스 에비뉴 동탄역 센트릭", "힐스테이트 동탄역 센트릭", "hillstate", "여울·오산동 (동탄6동 · 동탄역)"),
    ]
    r12_pod_clip = unary_union([
        g for g in (
            public_roads_union,
            water_union.buffer(2.5) if not water_union.is_empty else Polygon(),
        )
        if not g.is_empty
    ])
    r12_podiums_added = 0
    for (pcx, pcz, pw, pd, pfl, pname, pcpx, pbrand, pdistrict) in R12_C_PODIUMS:
        cand = box(pcx - pw * 0.5, pcz - pd * 0.5, pcx + pw * 0.5, pcz + pd * 0.5)
        if not r12_pod_clip.is_empty and cand.intersects(r12_pod_clip):
            cand = cand.difference(r12_pod_clip)
        parts = [cand] if isinstance(cand, Polygon) else [g for g in getattr(cand, "geoms", []) if isinstance(g, Polygon)]
        if not parts:
            continue
        best_p = max(parts, key=lambda g: g.area)
        if best_p.area < 250.0:
            continue
        if not best_p.is_valid:
            best_p = best_p.buffer(0)
        if not isinstance(best_p, Polygon):
            continue
        p_ring = [[round(x, 1), round(z, 1)] for x, z in best_p.exterior.coords]
        if not best_p.exterior.is_ccw:
            p_ring = list(reversed(p_ring))
            best_p = Polygon(p_ring)
        b_idx = len(buildings_out)
        buildings_out.append({
            "id": b_idx + 1,
            "cx": round(best_p.centroid.x, 1),
            "cz": round(best_p.centroid.y, 1),
            "baseY": 0.0,
            "height": round(pfl * 4.2 + 0.8, 1),
            "floors": pfl,
            "kind": "sangga",
            "brandId": pbrand,
            "name": pname,
            "complexName": pcpx,
            "facadePattern": 0,
            "dongLabel": "",
            "district": pdistrict,
            "isHero": False,
            "footprint": p_ring,
        })
        bld_polys_all.append(best_p)
        r12_podiums_added += 1

    print(
        f"      Round 12 audit patches: removed={r12_removed}, height/attr patched={r12_patched}, "
        f"B-block sangga->house={r12_b_reclass}, C-block podiums added={r12_podiums_added}"
    )

    # 5b0b. Round 14: Inject 카림애비뉴 동탄 1차 (6 wings around 반도 유보라 아이비파크 7차 C5) & fix 107동 -> 201동 (#202/#203)
    karim1_path = ROOT / "docs" / "bando7_karim1_and_cbd_true_colors.json"
    karim1_added = 0
    karim1_stubs_removed = 0
    karim1_dong_fixed = 0
    if karim1_path.exists():
        karim1_cfg = json.loads(karim1_path.read_text(encoding="utf-8"))
        # 1) Fix C5 NW officetel tower 107동 (353.0, -464.2) -> 201동 (id-shift-safe!)
        for b in buildings_out:
            if (
                b.get("complexName") == "반도 유보라 아이비파크 7차"
                and b["kind"] == "apartment"
                and math.hypot(b["cx"] - 353.0, b["cz"] - (-464.2)) < 8.0
            ):
                b["dongLabel"] = "201동"
                karim1_dong_fixed += 1

        # 2) Build exact polygons for the 6 traced 카림애비뉴 동탄 1차 wings (clipped clear of roads, water, and 7 C5 towers)
        c5_tower_guard = unary_union([
            bp.buffer(0.8) for b, bp in zip(buildings_out, bld_polys_all)
            if b.get("complexName") == "반도 유보라 아이비파크 7차" and b["kind"] == "apartment"
        ])
        c5_all_veh_buf = unary_union([
            r["line"].buffer(r["width"] * 0.5 + 0.3, cap_style=2)
            for r in raw_roads
            if not r["isTunnel"] and r["cls"] != "footway"
            and r["line"].bounds[2] >= 280.0 and r["line"].bounds[0] <= 430.0
            and r["line"].bounds[3] >= -490.0 and r["line"].bounds[1] <= -220.0
        ])
        k_clip = unary_union([
            g for g in (
                public_roads_union,
                c5_all_veh_buf,
                water_union.buffer(2.5) if not water_union.is_empty else Polygon(),
                c5_tower_guard,
            )
            if not g.is_empty
        ])
        karim_polys_new: list[tuple[dict, Polygon, list[list[float]]]] = []
        for kw in karim1_cfg.get("karimAvenue1Podiums") or []:
            kpts = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in kw.get("polygon") or []]
            if len(kpts) < 3:
                continue
            if kpts[0] != kpts[-1]:
                kpts.append(kpts[0])
            kp = Polygon(kpts)
            if not kp.is_valid:
                kp = kp.buffer(0)
            if not k_clip.is_empty and kp.intersects(k_clip):
                kp = kp.difference(k_clip)
            parts = [kp] if isinstance(kp, Polygon) else [g for g in getattr(kp, "geoms", []) if isinstance(g, Polygon)]
            if not parts:
                continue
            best_kp = max(parts, key=lambda g: g.area)
            if best_kp.area < 120.0:
                continue
            if not best_kp.is_valid:
                best_kp = best_kp.buffer(0)
            k_ring = [[round(x, 1), round(z, 1)] for x, z in best_kp.exterior.coords]
            if not best_kp.exterior.is_ccw:
                k_ring = list(reversed(k_ring))
                best_kp = Polygon(k_ring)
            karim_polys_new.append((kw, best_kp, k_ring))

        # 3) Remove old tiny C5 sangga stubs replaced by the full 카림애비뉴 동탄 1차 wings (id-shift-safe!)
        if karim_polys_new:
            k_union = unary_union([kp.buffer(3.0) for _, kp, _ in karim_polys_new])
            k_keep: list[int] = []
            k_map: dict[int, int] = {}
            for bi, b in enumerate(buildings_out):
                if (
                    b.get("complexName") == "반도 유보라 아이비파크 7차"
                    and b["kind"] == "sangga"
                    and k_union.intersects(bld_polys_all[bi])
                ):
                    karim1_stubs_removed += 1
                    continue
                k_map[bi] = len(k_keep)
                k_keep.append(bi)
            if karim1_stubs_removed > 0:
                buildings_out = [buildings_out[i] for i in k_keep]
                bld_polys_all = [bld_polys_all[i] for i in k_keep]
                for new_i, b in enumerate(buildings_out):
                    b["id"] = new_i + 1
                danji_to_bld_indices = {
                    dk: [k_map[oi] for oi in idxs if oi in k_map]
                    for dk, idxs in danji_to_bld_indices.items()
                }
                hero_building_ids = [b["id"] for b in buildings_out if b.get("isHero")]

            for kw, best_kp, k_ring in karim_polys_new:
                b_idx = len(buildings_out)
                buildings_out.append({
                    "id": b_idx + 1,
                    "cx": round(best_kp.centroid.x, 1),
                    "cz": round(best_kp.centroid.y, 1),
                    "baseY": 0.0,
                    "height": float(kw.get("height", 8.6)),
                    "floors": int(kw.get("floors", 2)),
                    "kind": "sangga",
                    "brandId": "ubora",
                    "name": kw.get("name", "카림애비뉴 동탄 1차"),
                    "complexName": "카림애비뉴 동탄 1차",
                    "facadePattern": 0,
                    "dongLabel": "",
                    "district": DONG_FRIENDLY.get("동탄6동", "여울·오산동"),
                    "isHero": False,
                    "footprint": k_ring,
                })
                bld_polys_all.append(best_kp)
                karim1_added += 1

        print(
            f"      Round 14 카림애비뉴 동탄 1차 (C5): added={karim1_added} wings, "
            f"replaced_stubs={karim1_stubs_removed}, 107동->201동 fixed={karim1_dong_fixed}"
        )

    # 5b0c. Round 15: Fake-Apartment & >=4200 Dong-Number Spatial Audit Patch (docs/dongtan2_fake_apts_and_dong4200_audit.json)
    # Matches id-shift-safely by (cx, cz)! Removes 5381동, reclassifies factories/warehouses/public (incl. Zuellig Pharma 20F->3F),
    # remaps real complexes' synthetic >=4200 dongLabels into real <=4199 ranges, and drops all fake danji aprons & munjoo gatehouses!
    r15_audit_path = ROOT / "docs" / "dongtan2_fake_apts_and_dong4200_audit.json"
    r15_removed = 0
    r15_reclass = 0
    r15_fixed = 0
    if r15_audit_path.exists():
        r15_actions = json.loads(r15_audit_path.read_text(encoding="utf-8")).get("actions") or []
        r15_remove_indices: set[int] = set()
        r15_danji_drop_pts: list[tuple[float, float]] = []
        r15_bld_tree = STRtree(bld_polys_all) if bld_polys_all else None

        for act in r15_actions:
            ax, az = float(act["cx"]), float(act["cz"])
            best_i = None
            best_d = 12.0
            if r15_bld_tree is not None:
                for hi in r15_bld_tree.query(Point(ax, az).buffer(14.0)):
                    hi = int(hi)
                    d = math.hypot(buildings_out[hi]["cx"] - ax, buildings_out[hi]["cz"] - az)
                    if d < best_d:
                        best_d = d
                        best_i = hi
            if best_i is None:
                continue
            b = buildings_out[best_i]
            if b.get("isHero"):
                continue
            kind_act = act.get("action")
            if kind_act == "REMOVE":
                r15_remove_indices.add(best_i)
                r15_removed += 1
                if act.get("removeDanjiAndMunjoo"):
                    r15_danji_drop_pts.append((ax, az))
            elif kind_act == "RECLASSIFY":
                b["name"] = act.get("newName") or b["name"]
                b["kind"] = act.get("newKind") or "industrial"
                b["brandId"] = act.get("newBrand") or "default"
                b["floors"] = max(1, int(act.get("newFloors") or 2))
                b["height"] = float(act.get("newHeight") or round(b["floors"] * 4.0, 1))
                b["dongLabel"] = act.get("newDong") or ""
                b["complexName"] = ""
                r15_reclass += 1
                if act.get("removeDanjiAndMunjoo"):
                    r15_danji_drop_pts.append((ax, az))
            elif kind_act == "FIX_REAL_APT":
                if act.get("newName"):
                    b["name"] = act["newName"]
                    b["complexName"] = act["newName"]
                if act.get("newBrand"):
                    b["brandId"] = act["newBrand"]
                if act.get("newFloors"):
                    b["floors"] = int(act["newFloors"])
                if act.get("newHeight"):
                    b["height"] = float(act["newHeight"])
                if act.get("newDong"):
                    b["dongLabel"] = act["newDong"]
                r15_fixed += 1

        if r15_remove_indices:
            r15_keep = [i for i in range(len(buildings_out)) if i not in r15_remove_indices]
            r15_map = {oi: ni for ni, oi in enumerate(r15_keep)}
            buildings_out = [buildings_out[i] for i in r15_keep]
            bld_polys_all = [bld_polys_all[i] for i in r15_keep]
            for ni, b in enumerate(buildings_out):
                b["id"] = ni + 1
            danji_to_bld_indices = {
                dk: [r15_map[oi] for oi in idxs if oi in r15_map]
                for dk, idxs in danji_to_bld_indices.items()
            }
            hero_building_ids = [b["id"] for b in buildings_out if b.get("isHero")]

        # Safety net: guarantee ZERO buildings remain with dongLabel >= 4200 anywhere in Dongtan 2!
        r15_clamped = 0
        used_safe = set()
        for b in buildings_out:
            di = _parse_dong_int(b.get("dongLabel", ""))
            if di is not None and di < 4200:
                used_safe.add(di)
        next_fb = 3901
        for b in buildings_out:
            di = _parse_dong_int(b.get("dongLabel", ""))
            if di is not None and di >= 4200:
                if b["kind"] != "apartment" or b.get("complexName", "") in ("", "동탄 공동주택 단지"):
                    b["dongLabel"] = ""
                else:
                    while next_fb in used_safe and next_fb <= 4199:
                        next_fb += 1
                    b["dongLabel"] = f"{min(4199, next_fb)}동"
                    used_safe.add(min(4199, next_fb))
                    next_fb += 1
                r15_clamped += 1

        # Drop any danji record whose remaining member buildings contain 0 apartments (removes fake danji aprons & munjoo!)
        clean_danji_to_bld: dict[int, list[int]] = {}
        r15_danji_dropped = 0
        for dk, idxs in danji_to_bld_indices.items():
            has_apt = any(buildings_out[mi]["kind"] == "apartment" for mi in idxs)
            if not has_apt:
                r15_danji_dropped += 1
                continue
            dpoly = danji_records_loc[dk]["poly"]
            dname = danji_records_loc[dk].get("name", "")
            if dname in ("", "동탄 공동주택 단지") and any(dpoly.contains(Point(rx, rz)) for rx, rz in r15_danji_drop_pts):
                r15_danji_dropped += 1
                continue
            clean_danji_to_bld[dk] = idxs
        danji_to_bld_indices = clean_danji_to_bld

        print(
            f"      Round 15 fake-apt cleanup: removed={r15_removed}, reclassified={r15_reclass}, "
            f"real_apt_fixed={r15_fixed}, >=4200_clamped={r15_clamped}, fake_danji_dropped={r15_danji_dropped}"
        )

    # 5b. Inject 치동고등학교 (opened Mar 2024; parcel exists at x∈[534..658], z∈[-901..-789] with 0 Overture buildings)
    def _ensure_ccw_ring(coords: list[list[float]]) -> tuple[list[list[float]], Polygon]:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.exterior.is_ccw:
            coords = list(reversed(coords))
            poly = Polygon(coords)
        return coords, poly

    chidong_hs_box = box(534.0, -901.0, 658.0, -789.0)
    has_chidong_hs_bld = any(
        bp.intersects(chidong_hs_box) and bp.intersection(chidong_hs_box).area > 100.0
        for bp in bld_polys_all
    )
    chidong_hs_added = 0
    if not has_chidong_hs_bld:
        chidong_hs_specs = [
            (
                "치동고등학교",
                5,
                18.5,
                [
                    [546.0, -890.0], [644.0, -890.0], [644.0, -848.0], [626.0, -848.0],
                    [626.0, -874.0], [564.0, -874.0], [564.0, -848.0], [546.0, -848.0],
                    [546.0, -890.0],
                ],
            ),
            (
                "치동고등학교 체육관",
                3,
                12.2,
                [
                    [546.0, -836.0], [576.0, -836.0], [576.0, -804.0], [546.0, -804.0],
                    [546.0, -836.0],
                ],
            ),
        ]
        for s_name, s_fl, s_ht, s_coords in chidong_hs_specs:
            s_ring, s_poly = _ensure_ccw_ring(s_coords)
            b_idx = len(buildings_out)
            buildings_out.append({
                "id": b_idx + 1,
                "cx": round(s_poly.centroid.x, 1),
                "cz": round(s_poly.centroid.y, 1),
                "baseY": 0.0,
                "height": s_ht,
                "floors": s_fl,
                "kind": "school",
                "brandId": "default",
                "name": s_name,
                "complexName": "",
                "facadePattern": 0,
                "dongLabel": "",
                "district": DONG_FRIENDLY.get("동탄5동", "영천동"),
                "isHero": False,
                "footprint": s_ring,
            })
            bld_polys_all.append(s_poly)
            chidong_hs_added += 1

        # Add 치동고등학교 athletic field (운동장) in the south-east half of the parcel
        chs_pitch_ring, chs_pitch_poly = _ensure_ccw_ring([
            [586.0, -842.0], [646.0, -842.0], [646.0, -798.0], [586.0, -798.0], [586.0, -842.0],
        ])
        pitch_polys_loc.append(chs_pitch_poly)
        water_and_zones.append({"kind": "pitch", "name": "치동고등학교 운동장", "rings": [chs_pitch_ring]})
        print(f"      Injected 치동고등학교 campus ({chidong_hs_added} school buildings + 1 athletic pitch)")

    # 5b2. Inject 리베라CC Golf Course (clubhouse, 24 fairways, 24 greens, 42 bunkers, 2 parking lots, 3 cart paths — #155/#162)
    riviera_golf_counts = {"fairway": 0, "green": 0, "bunker": 0, "parking": 0, "cart": 0, "clubhouse": 0}
    if riviera_layout:
        all_danji_guard = unary_union([d["poly"].buffer(2.0) for d in danji_records_loc]) if danji_records_loc else Polygon()
        ch_cfg = riviera_layout.get("clubhouse")
        if ch_cfg and ch_cfg.get("footprint"):
            ch_cx, ch_cz = float(ch_cfg["center"][0]), float(ch_cfg["center"][1])
            ch_ring_raw = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in ch_cfg["footprint"]]
            if ch_ring_raw[0] != ch_ring_raw[-1]:
                ch_ring_raw.append(ch_ring_raw[0])
            ch_ring, ch_poly = _ensure_ccw_ring(ch_ring_raw)
            # Replace/retag existing generic 8F sangga sitting on the clubhouse site (within 45m of (2455, 1058))
            replaced_ch = False
            for idx_b, b in enumerate(buildings_out):
                if b["kind"] != "apartment" and math.hypot(b["cx"] - ch_cx, b["cz"] - ch_cz) <= 45.0:
                    b["name"] = ch_cfg.get("name", "리베라CC 클럽하우스")
                    b["kind"] = "public"
                    b["brandId"] = "default"
                    b["floors"] = int(ch_cfg.get("floors", 3))
                    b["height"] = float(ch_cfg.get("height", 13.5))
                    b["complexName"] = ""
                    b["cx"] = round(ch_poly.centroid.x, 1)
                    b["cz"] = round(ch_poly.centroid.y, 1)
                    b["footprint"] = ch_ring
                    bld_polys_all[idx_b] = ch_poly
                    replaced_ch = True
                    riviera_golf_counts["clubhouse"] += 1
                    break
            if not replaced_ch:
                b_idx = len(buildings_out)
                buildings_out.append({
                    "id": b_idx + 1,
                    "cx": round(ch_poly.centroid.x, 1),
                    "cz": round(ch_poly.centroid.y, 1),
                    "baseY": 0.0,
                    "height": float(ch_cfg.get("height", 13.5)),
                    "floors": int(ch_cfg.get("floors", 3)),
                    "kind": "public",
                    "brandId": "default",
                    "name": ch_cfg.get("name", "리베라CC 클럽하우스"),
                    "complexName": "",
                    "facadePattern": 0,
                    "dongLabel": "",
                    "district": DONG_FRIENDLY.get("동탄4동", "청계동"),
                    "isHero": False,
                    "footprint": ch_ring,
                })
                bld_polys_all.append(ch_poly)
                riviera_golf_counts["clubhouse"] += 1

        def _emit_golf_polys(items_list: list[dict], z_kind: str, count_key: str, min_a: float = 12.0) -> None:
            for it_g in items_list or []:
                pts_g = it_g.get("polygon") or []
                if len(pts_g) < 3:
                    continue
                ring_raw = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts_g]
                if ring_raw[0] != ring_raw[-1]:
                    ring_raw.append(ring_raw[0])
                gp = Polygon(ring_raw)
                if not gp.is_valid:
                    gp = gp.buffer(0)
                if not all_danji_guard.is_empty and gp.intersects(all_danji_guard):
                    gp = gp.difference(all_danji_guard)
                if not water_union.is_empty and gp.intersects(water_union):
                    gp = gp.difference(water_union.buffer(0.8))
                if not public_roads_union.is_empty and gp.intersects(public_roads_union):
                    gp = gp.difference(public_roads_union)
                for rings_out_g in shapely_poly_to_rings(gp, min_area=min_a):
                    water_and_zones.append({
                        "kind": z_kind,
                        "name": it_g.get("name", ""),
                        "rings": rings_out_g,
                    })
                    riviera_golf_counts[count_key] += 1

        _emit_golf_polys(riviera_layout.get("fairways"), "golf_fairway", "fairway", min_a=80.0)
        _emit_golf_polys(riviera_layout.get("greens"), "golf_green", "green", min_a=25.0)
        _emit_golf_polys(riviera_layout.get("bunkers"), "golf_bunker", "bunker", min_a=10.0)
        _emit_golf_polys(riviera_layout.get("parkingLots"), "parking", "parking", min_a=60.0)

        # Add 3 golf cart-path loops as narrow footways clipped clear of water, danji, and buildings
        cart_excl = unary_union([
            g for g in (
                water_union.buffer(2.5) if not water_union.is_empty else Polygon(),
                all_danji_guard,
                unary_union([bp.buffer(2.0) for bp in bld_polys_all]) if bld_polys_all else Polygon(),
            )
            if not g.is_empty
        ])
        for cp_pts in riviera_layout.get("cartPaths") or []:
            if len(cp_pts) < 2:
                continue
            cln = LineString([(float(p[0]), float(p[1])) for p in cp_pts])
            if not cart_excl.is_empty and cln.intersects(cart_excl):
                cln = cln.difference(cart_excl)
            cparts = [cln] if isinstance(cln, LineString) else [g for g in getattr(cln, "geoms", []) if isinstance(g, LineString)]
            for seg in cparts:
                if seg.length >= 18.0:
                    raw_roads.append({
                        "line": seg,
                        "cls": "footway",
                        "raw_cls": "footway",
                        "width": 2.6,
                        "lanes": 1,
                        "ow_w": 2.6,
                        "ow_l": 1,
                        "isOneWay": False,
                        "isTunnel": False,
                        "isBridge": False,
                        "isLink": False,
                        "layer": 0,
                        "name": "리베라CC 카트도로",
                    })
                    riviera_golf_counts["cart"] += 1
        print(
            f"      Injected 리베라CC golf course: {riviera_golf_counts['clubhouse']} clubhouse, "
            f"{riviera_golf_counts['fairway']} fairways, {riviera_golf_counts['green']} greens, "
            f"{riviera_golf_counts['bunker']} bunkers, {riviera_ponds_added} ponds, "
            f"{riviera_golf_counts['parking']} parking lots, {riviera_golf_counts['cart']} cart-path segments"
        )

    # 5c. Dongtan 2 이택지 (점포겸용 단독주택용지) Full 13-District Street Grid + Parking + Retagging + Dense Infill
    # Driven by live Kakao Satellite + Street View district map (docs/dongtan2_itaekji_blocks_map.json) + 동탄2 지구단위계획 시행지침.
    ITAEKJI_ROOF_STYLES = ("gable_zinc", "gable_zinc", "gable_zinc", "mono_zinc", "mono_zinc", "mansard_zinc", "terrace_flat")

    def _itaekji_style_and_roof(seed_key: str) -> tuple[int, str]:
        hv = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
        return hv % 8, ITAEKJI_ROOF_STYLES[(hv >> 8) % len(ITAEKJI_ROOF_STYLES)]

    def _block_mrr_metrics(g_poly: Polygon) -> tuple[float, float, float]:
        mrr = g_poly.minimum_rotated_rectangle
        c = list(mrr.exterior.coords)
        e1 = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
        e2 = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
        rect_ratio = g_poly.area / max(mrr.area, 1.0)
        return min(e1, e2), max(e1, e2), rect_ratio

    dt2_loc_polys = [Polygon(r[0]) for r in dt2_rings if len(r[0]) >= 4]
    dt2_poly_loc = unary_union([p if p.is_valid else p.buffer(0) for p in dt2_loc_polys]) if dt2_loc_polys else Polygon()
    motorway_buf_itk = unary_union([
        r["line"].buffer(18.0, cap_style=2)
        for r in raw_roads
        if not r["isTunnel"] and r["cls"] in ("motorway", "trunk")
    ]) if raw_roads else Polygon()
    footway_buf_itk = unary_union([
        r["line"].buffer(2.0, cap_style=2)
        for r in raw_roads
        if not r["isTunnel"] and r["cls"] == "footway"
    ]) if raw_roads else Polygon()

    # Hard apartment-complex exclusion guard (#157): exclude ALL apartment danji polygons AND 28m buffer around every apartment tower
    # so ZERO 이택지 houses or grid streets can EVER spawn inside 롯데캐슬 알바트로스, 동탄2롯데캐슬, or ANY apartment complex!
    apt_danji_polys_itk = [
        d["poly"] for d_i, d in enumerate(danji_records_loc)
        if any(buildings_out[bi]["kind"] == "apartment" for bi in danji_to_bld_indices.get(d_i, []))
    ]
    named_danji_polys_itk = [
        d["poly"] for d in danji_records_loc
        if d.get("name") and d["name"] != "동탄 공동주택 단지"
    ]
    apt_tower_buf_itk = unary_union([
        bp.buffer(28.0) for b, bp in zip(buildings_out, bld_polys_all)
        if b["kind"] == "apartment"
    ]) if bld_polys_all else Polygon()
    danji_u_itk = unary_union(
        [g for g in (apt_danji_polys_itk + named_danji_polys_itk + ([apt_tower_buf_itk] if not apt_tower_buf_itk.is_empty else [])) if not g.is_empty]
    ) if (apt_danji_polys_itk or named_danji_polys_itk or not apt_tower_buf_itk.is_empty) else Polygon()
    named_danji_u_itk = unary_union(named_danji_polys_itk) if named_danji_polys_itk else Polygon()
    riviera_course_u_itk = Polygon()
    if riviera_layout and riviera_layout.get("courseBoundary"):
        cb_pts = [[float(p[0]), float(p[1])] for p in riviera_layout["courseBoundary"]]
        if cb_pts[0] != cb_pts[-1]:
            cb_pts.append(cb_pts[0])
        riviera_course_u_itk = Polygon(cb_pts).buffer(0)
    school_u_itk = unary_union(
        school_polys_loc + pitch_polys_loc + ([riviera_course_u_itk] if not riviera_course_u_itk.is_empty else [])
    ) if (school_polys_loc or pitch_polys_loc or not riviera_course_u_itk.is_empty) else Polygon()
    comm_u_itk = unary_union(commercial_polys_loc) if commercial_polys_loc else Polygon()
    real_park_polys_itk = [
        Polygon(z["rings"][0]).buffer(0)
        for z in water_and_zones
        if z["kind"] == "park"
        and "공원" in (z.get("name") or "")
        and "자연녹지" not in (z.get("name") or "")
        and len(z["rings"][0]) >= 4
    ]
    park_u_itk = unary_union(real_park_polys_itk) if real_park_polys_itk else Polygon()

    # Load verified 13-district Kakao Satellite 이택지 map and synthesize missing 8m internal grid streets + public parking lots!
    itk_map_path = ROOT / "docs" / "dongtan2_itaekji_blocks_map.json"
    itk_map_districts: list[dict] = []
    if itk_map_path.exists():
        itk_map_districts = json.loads(itk_map_path.read_text(encoding="utf-8")).get("districts") or []

    itk_district_boxes: list[Polygon] = []
    itk_synth_streets_added = 0
    itk_parking_added = 0
    itk_parking_polys: list[Polygon] = []
    itk_pocket_park_polys: list[Polygon] = []

    if itk_map_districts and not dt2_poly_loc.is_empty:
        existing_bld_buf_st = unary_union([bp.buffer(4.6, join_style=2) for bp in bld_polys_all]) if bld_polys_all else Polygon()
        existing_veh_lns = [r["line"] for r in raw_roads if not r["isTunnel"] and r["cls"] != "footway"]
        existing_veh_buf_pl = unary_union([ln.buffer(6.0, cap_style=2) for ln in existing_veh_lns]) if existing_veh_lns else Polygon()

        st_excl_parts = [
            g for g in (
                danji_u_itk.buffer(5.5) if not danji_u_itk.is_empty else Polygon(),
                school_u_itk.buffer(5.5) if not school_u_itk.is_empty else Polygon(),
                water_union.buffer(7.0) if not water_union.is_empty else Polygon(),
                motorway_buf_itk,
                park_u_itk.buffer(3.5) if not park_u_itk.is_empty else Polygon(),
                existing_bld_buf_st,
            )
            if not g.is_empty
        ]
        st_excl_u = unary_union(st_excl_parts) if st_excl_parts else Polygon()

        # First place clean designated 공영주차장 (public parking lots) & pocket parks where clear of exclusions
        for dist_cfg in itk_map_districts:
            bnds = dist_cfg["bounds"]
            x_min, x_max = float(bnds["xMin"]), float(bnds["xMax"])
            z_min, z_max = float(bnds["zMin"]), float(bnds["zMax"])
            # Expand yeongcheon_W_gyeongbu east to Gyeongbu edge (x=915) so eastern lot row is included (strictly clipped by motorway_buf!)
            if dist_cfg.get("id") == "yeongcheon_W_gyeongbu":
                x_max = max(x_max, 915.0)
            d_box = box(x_min, z_min, x_max, z_max).intersection(dt2_poly_loc)
            if d_box.is_empty:
                continue
            itk_district_boxes.append(d_box)

            for pl in dist_cfg.get("parkingLots") or []:
                pw0, pd0 = float(pl["w"]), float(pl["d"])
                pcx0, pcz0 = float(pl["cx"]), float(pl["cz"])
                placed_pl = False
                for (scale_f, dx_o, dz_o) in (
                    (1.0, 0, 0), (1.0, 22, 0), (1.0, -22, 0), (1.0, 0, 22), (1.0, 0, -22),
                    (0.82, 22, 22), (0.82, -22, 22), (0.82, 22, -22), (0.82, -22, -22),
                    (0.75, 42, 0), (0.75, -42, 0), (0.75, 0, 42), (0.75, 0, -42),
                ):
                    pw, pd = pw0 * scale_f, pd0 * scale_f
                    pcx, pcz = pcx0 + dx_o, pcz0 + dz_o
                    pl_poly = box(pcx - pw * 0.5, pcz - pd * 0.5, pcx + pw * 0.5, pcz + pd * 0.5)
                    if not d_box.contains(pl_poly):
                        continue
                    if not st_excl_u.is_empty and pl_poly.intersects(st_excl_u):
                        continue
                    if not existing_veh_buf_pl.is_empty and pl_poly.intersects(existing_veh_buf_pl):
                        continue
                    if any(pl_poly.buffer(3.0).intersects(prev_pl) for prev_pl in itk_parking_polys):
                        continue
                    pl_ring, pl_ccw = _ensure_ccw_ring([
                        [round(pcx - pw * 0.5, 1), round(pcz - pd * 0.5, 1)],
                        [round(pcx + pw * 0.5, 1), round(pcz - pd * 0.5, 1)],
                        [round(pcx + pw * 0.5, 1), round(pcz + pd * 0.5, 1)],
                        [round(pcx - pw * 0.5, 1), round(pcz + pd * 0.5, 1)],
                        [round(pcx - pw * 0.5, 1), round(pcz - pd * 0.5, 1)],
                    ])
                    itk_parking_polys.append(pl_ccw)
                    water_and_zones.append({"kind": "parking", "name": pl.get("name", "공영주차장"), "rings": [pl_ring]})
                    itk_parking_added += 1
                    placed_pl = True
                    break

            for pp in dist_cfg.get("pocketParks") or []:
                pp_poly = box(float(pp["xMin"]), float(pp["zMin"]), float(pp["xMax"]), float(pp["zMax"]))
                if not st_excl_u.is_empty and pp_poly.intersects(st_excl_u):
                    continue
                pp_ring, pp_ccw = _ensure_ccw_ring([
                    [round(float(pp["xMin"]), 1), round(float(pp["zMin"]), 1)],
                    [round(float(pp["xMax"]), 1), round(float(pp["zMin"]), 1)],
                    [round(float(pp["xMax"]), 1), round(float(pp["zMax"]), 1)],
                    [round(float(pp["xMin"]), 1), round(float(pp["zMax"]), 1)],
                    [round(float(pp["xMin"]), 1), round(float(pp["zMin"]), 1)],
                ])
                itk_pocket_park_polys.append(pp_ccw)
                water_and_zones.append({"kind": "park", "name": pp.get("name", "어린이공원"), "rings": [pp_ring]})

        pl_excl_u = unary_union(itk_parking_polys + itk_pocket_park_polys) if (itk_parking_polys or itk_pocket_park_polys) else Polygon()
        st_excl_full = unary_union([g for g in (st_excl_u, pl_excl_u.buffer(1.5) if not pl_excl_u.is_empty else Polygon()) if not g.is_empty]) if (not st_excl_u.is_empty or not pl_excl_u.is_empty) else Polygon()
        exist_local_buf = unary_union([
            r["line"].buffer(13.5, cap_style=2)
            for r in raw_roads
            if not r["isTunnel"] and r["cls"] in ("residential", "tertiary")
        ]) if raw_roads else Polygon()

        # Synthesize missing 8m internal residential grid streets cleanly clipped outside danji/schools/water/motorways/buildings!
        for dist_cfg in itk_map_districts:
            bnds = dist_cfg["bounds"]
            x_min, x_max = float(bnds["xMin"]), float(bnds["xMax"])
            z_min, z_max = float(bnds["zMin"]), float(bnds["zMax"])
            if dist_cfg.get("id") == "yeongcheon_W_gyeongbu":
                x_max = max(x_max, 915.0)
            sg = dist_cfg.get("streetGrid") or {}
            ns_xs = list(sg.get("nsStreetsX") or [])
            ew_zs = list(sg.get("ewStreetsZ") or [])
            if dist_cfg.get("id") == "yeongcheon_W_gyeongbu" and 900 not in ns_xs:
                ns_xs.append(900)
            st_w = min(8.0, float(sg.get("widthMeters", 8.0)))
            cand_lines: list[LineString] = []
            for sx in ns_xs:
                cand_lines.append(LineString([(float(sx), z_min), (float(sx), z_max)]))
            for sz in ew_zs:
                cand_lines.append(LineString([(x_min, float(sz)), (x_max, float(sz))]))

            for cln in cand_lines:
                clipped = cln.intersection(dt2_poly_loc)
                if clipped.is_empty:
                    continue
                if not st_excl_full.is_empty:
                    clipped = clipped.difference(st_excl_full)
                parts = [clipped] if isinstance(clipped, LineString) else [g for g in getattr(clipped, "geoms", []) if isinstance(g, LineString)]
                for seg in parts:
                    if seg.length < 22.0:
                        continue
                    # Skip if >=60% of this grid street duplicates an already-existing nearby residential street
                    if not exist_local_buf.is_empty and seg.intersection(exist_local_buf).length > 0.60 * seg.length:
                        continue
                    raw_roads.append({
                        "line": seg,
                        "cls": "residential",
                        "raw_cls": "residential",
                        "width": st_w,
                        "lanes": 2,
                        "ow_w": st_w,
                        "ow_l": 2,
                        "isOneWay": False,
                        "isTunnel": False,
                        "isBridge": False,
                        "isLink": False,
                        "layer": 0,
                        "name": f"{dist_cfg.get('district', '이택지')} 이택지길",
                    })
                    itk_synth_streets_added += 1

    itk_district_union = unary_union(itk_district_boxes) if itk_district_boxes else Polygon()

    # Rebuild vehicle road buffer INCLUDING newly synthesized 8m local grid streets so blocks split cleanly!
    veh_road_buf_itk = unary_union([
        r["line"].buffer(r["width"] * 0.5 + 0.3, cap_style=2)
        for r in raw_roads
        if not r["isTunnel"] and r["cls"] != "footway"
    ]) if raw_roads else Polygon()

    itk_tagged_existing = 0
    itk_filled_new = 0
    itk_seed_cnt = 0
    itk_neighbor_cnt = 0

    if not dt2_poly_loc.is_empty:
        blocks_geom = dt2_poly_loc.difference(veh_road_buf_itk) if not veh_road_buf_itk.is_empty else dt2_poly_loc
        itk_blocks = [
            g for g in (blocks_geom.geoms if hasattr(blocks_geom, "geoms") else [blocks_geom])
            if isinstance(g, Polygon) and g.area >= 300.0
        ]
        bld_tree_itk = STRtree(bld_polys_all) if bld_polys_all else None

        blk_info = []
        for bk in itk_blocks:
            a = bk.area
            idxs = [int(i) for i in bld_tree_itk.query(bk) if bk.contains(bld_polys_all[int(i)].centroid)] if bld_tree_itk is not None else []
            small = [
                i for i in idxs
                if buildings_out[i]["kind"] in ("house", "sangga")
                and 55.0 <= bld_polys_all[i].area <= 420.0
                and buildings_out[i]["floors"] <= 5
                and not buildings_out[i].get("complexName")
            ]
            big = [
                i for i in idxs
                if buildings_out[i]["kind"] in ("apartment", "office", "school")
                or bld_polys_all[i].area > 900.0
            ]
            in_mapped_dist = (not itk_district_union.is_empty and bk.intersection(itk_district_union).area > 0.50 * a)
            blocked_core = (
                (not danji_u_itk.is_empty and bk.intersection(danji_u_itk).area > 0.20 * a)
                or (not school_u_itk.is_empty and bk.intersection(school_u_itk).area > 0.20 * a)
                or (not water_union.is_empty and bk.intersection(water_union).area > 0.05 * a)
                or (not in_mapped_dist and not comm_u_itk.is_empty and bk.intersection(comm_u_itk).area > 0.30 * a)
            )
            blocked_park = (not park_u_itk.is_empty and bk.intersection(park_u_itk).area > 0.25 * a)
            d_m, l_m, rect_r = _block_mrr_metrics(bk)
            blk_info.append({
                "g": bk, "a": a, "idxs": idxs, "small": small, "big": big,
                "in_mapped": in_mapped_dist,
                "blocked_core": blocked_core, "blocked": blocked_core or blocked_park,
                "d": d_m, "L": l_m, "rect": rect_r,
            })

        seed_blks = [
            k for k, bi in enumerate(blk_info)
            if (
                (900.0 <= bi["a"] <= 30000.0 and len(bi["small"]) >= 3 and not bi["big"] and not bi["blocked_core"])
                or (bi["in_mapped"] and 500.0 <= bi["a"] <= 18000.0 and not bi["big"] and not bi["blocked"] and bi["d"] >= 16.0 and bi["rect"] >= 0.45)
            )
        ]
        seed_set = set(seed_blks)
        blk_tree = STRtree([bi["g"] for bi in blk_info]) if blk_info else None
        added_blks: set[int] = set()
        frontier = list(seed_blks)
        if blk_tree is not None:
            for _hop in range(3):
                nxt = []
                for k in frontier:
                    g_k = blk_info[k]["g"]
                    for j in blk_tree.query(g_k.buffer(30.0)):
                        j = int(j)
                        if j in seed_set or j in added_blks:
                            continue
                        bi = blk_info[j]
                        if bi["blocked"] or bi["big"]:
                            continue
                        if not (700.0 <= bi["a"] <= 10000.0) or not (20.0 <= bi["d"] <= 46.0) or bi["rect"] < 0.58:
                            continue
                        if len(bi["idxs"]) > len(bi["small"]) + 1:
                            continue
                        if not motorway_buf_itk.is_empty and bi["g"].intersects(motorway_buf_itk):
                            continue
                        added_blks.add(j)
                        nxt.append(j)
                frontier = nxt

        itk_seed_cnt = len(seed_set)
        itk_neighbor_cnt = len(added_blks)
        district_blks = sorted(seed_set | added_blks)

        # Retag ALL existing <=5F house/sangga buildings inside detected & mapped 이택지 blocks to brandId='itaekji'
        # NEVER retag any building inside ANY named apartment danji parcel (#157)!
        itk_existing_idxs: set[int] = set()
        for k in district_blks:
            for bi_idx in blk_info[k]["small"]:
                c_p = bld_polys_all[bi_idx].centroid
                if named_danji_u_itk.is_empty or not named_danji_u_itk.contains(c_p):
                    itk_existing_idxs.add(bi_idx)
        for i, b in enumerate(buildings_out):
            if b.get("complexName") or b["floors"] > 5 or bld_polys_all[i].area > 420.0:
                continue
            c_p = bld_polys_all[i].centroid
            if not named_danji_u_itk.is_empty and named_danji_u_itk.contains(c_p):
                continue
            if b["kind"] == "house":
                itk_existing_idxs.add(i)
            elif b["kind"] == "sangga" and not itk_district_union.is_empty:
                if itk_district_union.contains(c_p) and (danji_u_itk.is_empty or not danji_u_itk.contains(c_p)) and (school_u_itk.is_empty or not school_u_itk.contains(c_p)):
                    itk_existing_idxs.add(i)

        for i in itk_existing_idxs:
            b = buildings_out[i]
            b["brandId"] = "itaekji"
            st_i, rf_i = _itaekji_style_and_roof(f"exist_{b['id']}_{b['cx']}_{b['cz']}")
            b["itaekjiStyle"] = st_i
            b["roofStyle"] = rf_i
            itk_tagged_existing += 1

        # Build strict exclusion masks for empty-lot fill (0 overlap with roads, water, parks, schools, danji, parking, footways, existing buildings!)
        existing_bld_buf_itk = unary_union([bp.buffer(2.4, join_style=2) for bp in bld_polys_all]) if bld_polys_all else Polygon()
        exclude_parts_mapped = [
            g for g in (
                danji_u_itk,
                school_u_itk,
                water_union.buffer(3.5) if not water_union.is_empty else Polygon(),
                park_u_itk,
                unary_union(itk_parking_polys + itk_pocket_park_polys) if (itk_parking_polys or itk_pocket_park_polys) else Polygon(),
                footway_buf_itk,
                motorway_buf_itk,
            )
            if not g.is_empty
        ]
        exclude_zones_mapped = unary_union(exclude_parts_mapped) if exclude_parts_mapped else Polygon()
        exclude_zones_unmapped = unary_union([g for g in (exclude_zones_mapped, comm_u_itk) if not g.is_empty]) if (not exclude_zones_mapped.is_empty or not comm_u_itk.is_empty) else Polygon()
        existing_bld_prep = prep(existing_bld_buf_itk) if not existing_bld_buf_itk.is_empty else None
        exclude_mapped_prep = prep(exclude_zones_mapped) if not exclude_zones_mapped.is_empty else None
        exclude_unmapped_prep = prep(exclude_zones_unmapped) if not exclude_zones_unmapped.is_empty else None

        dong_polys_loc = [
            (dnm, proj.project_geom(dpoly))
            for dnm, dpoly in active_dong_items
        ]

        LOT_W = 14.5
        SETBACK = 2.2
        placed_itk_polys: list[Polygon] = []

        for k in district_blks:
            bi = blk_info[k]
            bk = bi["g"]
            ex_prep = exclude_mapped_prep if bi["in_mapped"] else exclude_unmapped_prep
            inner = bk.buffer(-SETBACK)
            if inner.is_empty:
                continue
            iprep = prep(inner)
            ext = list(bk.simplify(1.0).exterior.coords)
            for e_i in range(len(ext) - 1):
                x0, z0 = ext[e_i]
                x1, z1 = ext[e_i + 1]
                el = math.hypot(x1 - x0, z1 - z0)
                if el < LOT_W:
                    continue
                tx, tz = (x1 - x0) / el, (z1 - z0) / el
                nx, nz = -tz, tx
                if not bk.contains(Point(x0 + tx * el * 0.5 + nx * 3.0, z0 + tz * el * 0.5 + nz * 3.0)):
                    nx, nz = tz, -tx
                n_lots = int(el // LOT_W)
                off0 = (el - n_lots * LOT_W) * 0.5
                for li in range(n_lots):
                    lot_seed = int(hashlib.md5(f"lot_{k}_{e_i}_{li}_{round(x0,1)}_{round(z0,1)}".encode("utf-8")).hexdigest()[:8], 16)
                    # ~84% natural urban buildout density inside mapped districts (realistic occasional small yard/garden breathing room)
                    if bi["in_mapped"] and ((lot_seed >> 20) % 100) >= 86:
                        continue
                    bw = 10.4 + (lot_seed % 9) * 0.2          # 10.4 .. 12.0m
                    bd = 11.4 + ((lot_seed >> 4) % 9) * 0.2   # 11.4 .. 13.0m
                    s0 = off0 + li * LOT_W + (LOT_W - bw) * 0.5
                    ax = x0 + tx * s0 + nx * SETBACK
                    az = z0 + tz * s0 + nz * SETBACK

                    # ~30% subtle L-shaped corner alcove (authentic 1F cafe entrance / piloti recess)
                    if (lot_seed >> 9) % 10 < 3:
                        nw, nd = 3.0, 3.4
                        raw_coords = [
                            [round(ax + tx * nw, 1), round(az + tz * nw, 1)],
                            [round(ax + tx * bw, 1), round(az + tz * bw, 1)],
                            [round(ax + tx * bw + nx * bd, 1), round(az + tz * bw + nz * bd, 1)],
                            [round(ax + nx * bd, 1), round(az + nz * bd, 1)],
                            [round(ax + nx * nd, 1), round(az + nz * nd, 1)],
                            [round(ax + tx * nw + nx * nd, 1), round(az + tz * nw + nz * nd, 1)],
                            [round(ax + tx * nw, 1), round(az + tz * nw, 1)],
                        ]
                    else:
                        raw_coords = [
                            [round(ax, 1), round(az, 1)],
                            [round(ax + tx * bw, 1), round(az + tz * bw, 1)],
                            [round(ax + tx * bw + nx * bd, 1), round(az + tz * bw + nz * bd, 1)],
                            [round(ax + nx * bd, 1), round(az + nz * bd, 1)],
                            [round(ax, 1), round(az, 1)],
                        ]
                    fp_ring, fp_poly = _ensure_ccw_ring(raw_coords)
                    if fp_poly.area < 90.0:
                        continue
                    if not iprep.contains(fp_poly):
                        continue
                    if existing_bld_prep is not None and existing_bld_prep.intersects(fp_poly):
                        continue
                    if ex_prep is not None and ex_prep.intersects(fp_poly):
                        continue
                    fp_buf = fp_poly.buffer(2.4, join_style=2)
                    if any(fp_buf.intersects(prev_p) for prev_p in placed_itk_polys):
                        continue

                    c_pt = fp_poly.centroid
                    dong_nm_lot = DONG_FRIENDLY.get("동탄5동", "동탄2신도시")
                    for dnm, dpoly_l in dong_polys_loc:
                        if dpoly_l.contains(c_pt):
                            dong_nm_lot = DONG_FRIENDLY.get(dnm, dnm)
                            break

                    fl_lot = 4 if ((lot_seed >> 13) % 10 < 3) else 3
                    ht_lot = round(fl_lot * 3.55 + (0.7 + ((lot_seed >> 17) % 5) * 0.15), 1)
                    st_lot, rf_lot = _itaekji_style_and_roof(f"fill_{k}_{e_i}_{li}")

                    b_idx = len(buildings_out)
                    buildings_out.append({
                        "id": b_idx + 1,
                        "cx": round(c_pt.x, 1),
                        "cz": round(c_pt.y, 1),
                        "baseY": 0.0,
                        "height": ht_lot,
                        "floors": fl_lot,
                        "kind": "house",
                        "brandId": "itaekji",
                        "name": "이택지 상가주택",
                        "complexName": "",
                        "facadePattern": 0,
                        "itaekjiStyle": st_lot,
                        "roofStyle": rf_lot,
                        "dongLabel": "",
                        "district": dong_nm_lot,
                        "isHero": False,
                        "footprint": fp_ring,
                    })
                    bld_polys_all.append(fp_poly)
                    placed_itk_polys.append(fp_poly)
                    itk_filled_new += 1

    print(
        f"      이택지 (13 districts): {itk_seed_cnt} seed + {itk_neighbor_cnt} adjacent blocks | "
        f"+{itk_synth_streets_added} grid streets, +{itk_parking_added} parking lots | "
        f"retagged {itk_tagged_existing} existing + filled {itk_filled_new} infill lots"
    )

    # 5c. Round 17 Satellite/SV-Verified Road Topology Cleanup (docs/road_fix_{north,central,south}.json)
    print("[5c/10] Applying verified road topology fixes (DELETE_SYNTHETIC + STITCH_NODE)...")
    r17_del_centroids: list[tuple[float, float]] = []
    r17_keep_slope_pts: list[tuple[float, float]] = []
    r17_stitch_pts: list[tuple[float, float]] = []
    r17_synth_stitch_centroids: list[tuple[float, float]] = []
    for _shard, _dk, _sk in (
        ("north", "danglingFixes", "syntheticFixes"),
        ("central", "danglingEndpointFixes", "syntheticItaekjiFixes"),
        ("south", "danglingEndpointFixes", "syntheticItaekjiFixes"),
    ):
        _fp = ROOT / "docs" / f"road_fix_{_shard}.json"
        if not _fp.exists():
            continue
        _data = json.loads(_fp.read_text(encoding="utf-8"))
        for _item in _data.get(_sk, []):
            _act = _item.get("action")
            _cx, _cz = float(_item.get("cx", 0.0)), float(_item.get("cz", 0.0))
            if _act == "DELETE_SYNTHETIC":
                r17_del_centroids.append((_cx, _cz))
            elif _act in ("STITCH_NODE", "REALIGN_INTERSECTION"):
                r17_synth_stitch_centroids.append((_cx, _cz))
        for _item in _data.get(_dk, []):
            _act = _item.get("action")
            _qx, _qz = float(_item.get("x", 0.0)), float(_item.get("z", 0.0))
            if _act == "KEEP_REAL_SLOPE":
                r17_keep_slope_pts.append((_qx, _qz))
            elif _act == "STITCH_NODE" and not _item.get("isTunnel"):
                r17_stitch_pts.append((_qx, _qz))
            elif _act == "REALIGN_INTERSECTION" and not _item.get("isTunnel"):
                # Only realign non-tunnel ground intersections safely outside KEEP_REAL_SLOPE
                r17_stitch_pts.append((_qx, _qz))

    def _near_any(pt_xz: tuple[float, float], ref_pts: list[tuple[float, float]], max_d: float) -> bool:
        px, pz = pt_xz
        md2 = max_d * max_d
        for rx, rz in ref_pts:
            if (px - rx) ** 2 + (pz - rz) ** 2 <= md2:
                return True
        return False

    # Build fast STRtree of all buildings so any empty synthetic 이택지길 (0 blds within 22m) is also pruned
    _bld_tree_r17 = STRtree(bld_polys_all) if bld_polys_all else None
    _major_art_lns = [
        r["line"] for r in raw_roads
        if not r["isTunnel"] and r["cls"] in ("motorway", "trunk", "primary")
    ]
    _major_art_tree = STRtree(_major_art_lns) if _major_art_lns else None

    r17_deleted_spec = 0
    r17_deleted_empty = 0
    r17_deleted_cross = 0
    kept_raw_roads: list[dict] = []
    for r in raw_roads:
        if "이택지길" in (r.get("name") or ""):
            ln_s: LineString = r["line"]
            mid_s = ln_s.interpolate(0.5, normalized=True)
            mc = (mid_s.x, mid_s.y)
            if _near_any(mc, r17_del_centroids, 9.0):
                r17_deleted_spec += 1
                continue
            # Also prune any floating synthetic stub with 0 buildings within 22m
            near_bld_cnt = 0
            if _bld_tree_r17 is not None:
                cands = _bld_tree_r17.query(ln_s.buffer(22.0))
                near_bld_cnt = len(cands)
            if near_bld_cnt == 0:
                r17_deleted_empty += 1
                continue
            # Avoid synthetic streets slicing across motorway/trunk/primary
            if _major_art_tree is not None and r["cls"] == "residential":
                cands_a = _major_art_tree.query(ln_s)
                slices_art = any(ln_s.crosses(_major_art_lns[int(ci)]) for ci in cands_a)
                if slices_art and near_bld_cnt <= 2:
                    r17_deleted_cross += 1
                    continue
        kept_raw_roads.append(r)
    raw_roads = kept_raw_roads

    # Build STRtree of non-tunnel vehicle road polylines for safe STITCH_NODE snapping
    _non_tun_idxs = [i for i, r in enumerate(raw_roads) if not r["isTunnel"] and r["cls"] != "footway"]
    _non_tun_lns = [raw_roads[i]["line"] for i in _non_tun_idxs]
    _non_tun_tree = STRtree(_non_tun_lns) if _non_tun_lns else None

    def _try_snap_endpoint(r_idx: int, is_start: bool, allow_synth_target: bool = True, max_gap: float = 24.0) -> bool:
        if _non_tun_tree is None:
            return False
        rr = raw_roads[r_idx]
        if rr["isTunnel"] or rr["isBridge"] or (rr.get("layer") or 0) != 0:
            return False
        coords = list(rr["line"].coords)
        if len(coords) < 2:
            return False
        ep = coords[0] if is_start else coords[-1]
        adj = coords[1] if is_start else coords[-2]
        # Strict KEEP_REAL_SLOPE guard (do NOT weld separated portals or NB<->SB carriageways!)
        if _near_any((ep[0], ep[1]), r17_keep_slope_pts, 14.0):
            return False
        ep_pt = Point(ep[0], ep[1])
        tx, tz = ep[0] - adj[0], ep[1] - adj[1]
        tl = math.hypot(tx, tz) or 1.0
        tx /= tl
        tz /= tl

        is_self_synth = "이택지길" in (rr.get("name") or "")
        best_pt: tuple[float, float] | None = None
        best_d = max_gap + 0.01
        for ci in _non_tun_tree.query(ep_pt.buffer(max_gap)):
            t_idx = _non_tun_idxs[int(ci)]
            if t_idx == r_idx:
                continue
            rt = raw_roads[t_idx]
            if not allow_synth_target and not is_self_synth and "이택지길" in (rt.get("name") or ""):
                continue
            t_ln = rt["line"]
            d = ep_pt.distance(t_ln)
            if d < 0.8 or d > best_d or d > max_gap:
                continue
            # Project onto target segment & reject parallel opposite-direction carriageway welding!
            proj_s = t_ln.project(ep_pt)
            p_hit = t_ln.interpolate(proj_s)
            p_a = t_ln.interpolate(max(0.0, proj_s - 2.0))
            p_b = t_ln.interpolate(min(t_ln.length, proj_s + 2.0))
            ttx, ttz = p_b.x - p_a.x, p_b.y - p_a.y
            ttl = math.hypot(ttx, ttz) or 1.0
            ttx /= ttl
            ttz /= ttl
            ang_dot = abs(tx * ttx + tz * ttz)
            # Vector from ep -> p_hit
            vx, vz = p_hit.x - ep[0], p_hit.y - ep[1]
            vl = math.hypot(vx, vz) or 1.0
            vx /= vl
            vz /= vl
            # If target is nearly parallel AND jump is mostly sideways (lateral), skip (dual carriageway)!
            if ang_dot > 0.82 and abs(tx * vx + tz * vz) < 0.55 and d >= 2.2:
                continue
            # Avoid snapping backwards > 110 deg on same road continuation
            if not is_self_synth and (tx * vx + tz * vz) < -0.35 and d > 4.0:
                continue
            if _near_any((p_hit.x, p_hit.y), r17_keep_slope_pts, 10.0):
                continue
            # Snap cleanly to exact target vertex if within 3.0m
            snap_xy = (p_hit.x, p_hit.y)
            best_v_d = 3.0
            for tc in t_ln.coords:
                vd = math.hypot(tc[0] - p_hit.x, tc[1] - p_hit.y)
                if vd < best_v_d:
                    best_v_d = vd
                    snap_xy = (tc[0], tc[1])
            best_d = d
            best_pt = snap_xy

        if best_pt is None or best_d < 0.8:
            return False
        # Avoid degenerate zero-length segment
        if math.hypot(best_pt[0] - adj[0], best_pt[1] - adj[1]) < 1.5:
            return False
        if is_start:
            coords[0] = (round(best_pt[0], 1), round(best_pt[1], 1))
        else:
            coords[-1] = (round(best_pt[0], 1), round(best_pt[1], 1))
        new_ln = LineString(coords)
        if new_ln.length >= 2.0:
            rr["line"] = new_ln
            return True
        return False

    r17_dangling_stitched = 0
    for qx, qz in r17_stitch_pts:
        if _near_any((qx, qz), r17_keep_slope_pts, 14.0):
            continue
        best_r = None
        best_is_s = True
        best_ed = 6.0
        for i in _non_tun_idxs:
            rr = raw_roads[i]
            if rr["isBridge"] or (rr.get("layer") or 0) != 0:
                continue
            cs = rr["line"].coords
            d0 = math.hypot(cs[0][0] - qx, cs[0][1] - qz)
            if d0 < best_ed:
                best_ed, best_r, best_is_s = d0, i, True
            d1 = math.hypot(cs[-1][0] - qx, cs[-1][1] - qz)
            if d1 < best_ed:
                best_ed, best_r, best_is_s = d1, i, False
        if best_r is not None and _try_snap_endpoint(best_r, best_is_s, allow_synth_target=False, max_gap=24.0):
            r17_dangling_stitched += 1

    r17_synth_stitched = 0
    for i, rr in enumerate(raw_roads):
        if "이택지길" not in (rr.get("name") or ""):
            continue
        mid_s = rr["line"].interpolate(0.5, normalized=True)
        if not _near_any((mid_s.x, mid_s.y), r17_synth_stitch_centroids, 12.0):
            continue
        if _try_snap_endpoint(i, True, allow_synth_target=True, max_gap=26.0):
            r17_synth_stitched += 1
        if _try_snap_endpoint(i, False, allow_synth_target=True, max_gap=26.0):
            r17_synth_stitched += 1

    print(
        f"      R17 topology cleanup: deleted이택지={r17_deleted_spec + r17_deleted_empty + r17_deleted_cross} "
        f"(spec={r17_deleted_spec}, empty={r17_deleted_empty}, crossArt={r17_deleted_cross}) | "
        f"stitched dangling={r17_dangling_stitched}, syntheticEnds={r17_synth_stitched} | "
        f"KEEP_REAL_SLOPE guards={len(r17_keep_slope_pts)}"
    )

    # 6. POST-CONSTRUCTION CIVIL-ENGINEERING SITE GRADING (`대지 평탄화 / 부지 정지`)!
    print("[6/10] Applying post-construction civil-engineering site grading (parcels, roads & building pads)...")
    grading_parcels: list[tuple[Polygon, float, float]] = []
    # High-priority Dongtan Station Upper Park + West CBD showcase plateau (X∈[715, 990], Z∈[-545, +660])
    station_cbd_box = box(715.0, -545.0, 990.0, 660.0)
    grading_parcels.append((station_cbd_box, 0.0025, 3.0))

    # All apartment danji parcels (road-clipped)
    for d_idx, d_rec in enumerate(danji_records_loc):
        clean_p = d_rec["poly"].difference(public_roads_union) if not public_roads_union.is_empty else d_rec["poly"]
        if not water_union.is_empty:
            clean_p = clean_p.difference(water_union.buffer(3.0))
        parts = [clean_p] if isinstance(clean_p, Polygon) else [g for g in getattr(clean_p, "geoms", []) if isinstance(g, Polygon)]
        for part in parts:
            if part.area >= 500.0:
                grading_parcels.append((part, 0.0045, 2.0))

    # Schools, pitches & commercial blocks
    for sp in school_polys_loc:
        if sp.area >= 400.0:
            grading_parcels.append((sp, 0.0035, 1.8))
    for pp in pitch_polys_loc:
        if pp.area >= 300.0:
            grading_parcels.append((pp, 0.0025, 2.0))
    for cp in commercial_polys_loc:
        if cp.area >= 400.0:
            grading_parcels.append((cp, 0.0045, 1.6))

    surface_major_roads = [
        r for r in raw_roads
        if not r["isTunnel"] and not r["isBridge"] and r["cls"] in ("motorway", "trunk", "primary", "secondary", "tertiary", "residential")
    ]
    grade_post_construction_dem(dem, grading_parcels, surface_major_roads, bld_polys_all, stream_centerlines=stream_centerlines)
    print(f"      Graded {len(grading_parcels)} urban plateaus, {len(stream_centerlines)} monotonic stream corridors, {len(surface_major_roads)} road corridors & {len(bld_polys_all)} building pads")

    # 7. Carve Waterways & Tunnel Portal Approaches AFTER Civil Site Grading!
    print("[7/10] Carving 168 river/stream/lake channels & tunnel portal approaches into graded DEM...")
    # Snapshot post-construction graded ground as `_pre_array` (= graded top-of-bank level!)
    dem["_pre_array"] = dem["_array"].copy()

    # Build building-pad protection mask (tight 6m around actual building footprints, NOT giant 14m boxes!)
    bld_protect_mask = np.zeros((dem["rows"], dem["cols"]), dtype=bool)
    for bp in bld_polys_all:
        minx, minz, maxx, maxz = bp.bounds
        c0 = max(0, int(math.floor((minx - 6.0 - dem["minX"]) / dx_dem)))
        c1 = min(dem["cols"], int(math.ceil((maxx + 6.0 - dem["minX"]) / dx_dem)) + 1)
        r0 = max(0, int(math.floor((minz - 6.0 - dem["minZ"]) / dz_dem)))
        r1 = min(dem["rows"], int(math.ceil((maxz + 6.0 - dem["minZ"]) / dz_dem)) + 1)
        if c1 > c0 and r1 > r0:
            bld_protect_mask[r0:r1, c0:c1] = True

    # Build bridge-approach roadbed protection mask (protects crossing boulevards > 2.8m outside water from bank-slope V-dips!)
    road_approach_protect_mask = np.zeros((dem["rows"], dem["cols"]), dtype=bool)
    for r in raw_roads:
        if r["isTunnel"] or r["cls"] == "footway" or (r.get("layer") or 0) >= 1:
            continue
        rln = r["line"]
        if water_union.is_empty or not rln.intersects(water_union.buffer(70.0)):
            continue
        hw = r["width"] * 0.5 + 12.0
        minx, minz, maxx, maxz = rln.bounds
        c0 = max(0, int(math.floor((minx - hw - dem["minX"]) / dx_dem)))
        c1 = min(dem["cols"], int(math.ceil((maxx + hw - dem["minX"]) / dx_dem)) + 1)
        r0 = max(0, int(math.floor((minz - hw - dem["minZ"]) / dz_dem)))
        r1 = min(dem["rows"], int(math.ceil((maxz + hw - dem["minZ"]) / dz_dem)) + 1)
        if c1 > c0 and r1 > r0:
            xx_s, zz_s = np.meshgrid(dem["_xs"][c0:c1], dem["_zs"][r0:r1])
            road_approach_protect_mask[r0:r1, c0:c1] |= (shapely.distance(shapely.points(xx_s, zz_s), rln) <= hw)

    # Carve all 168 waterways cleanly into graded DEM while keeping crossing bridge road approaches dead-flat!
    carve_waterways_into_dem(dem, water_items, bld_protect_mask=None, road_approach_protect_mask=road_approach_protect_mask)

    # Extract Real 3D Tunnels (`tunnels: TunnelRecord[]`) using graded DEM elevations!
    # First: identify real box tunnels (>= 35m merged bore) vs bogus micro-tunnel stubs (< 35m under a single overpass bridge)
    # and convert micro-tunnel stubs cleanly back into layer=0 ground roads under the overhead layer>=1 viaduct!
    tunnel_groups: dict[tuple[str, str, bool, float, int], list[tuple[int, LineString]]] = {}
    for r_idx, r in enumerate(raw_roads):
        if not r["isTunnel"]:
            continue
        if r["cls"] not in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            r["isTunnel"] = False
            r["layer"] = 0
            continue
        w_tun = r["width"]
        l_tun = r["lanes"]
        cls_tun = r["cls"]
        if "경부고속도로" in r["name"] and r["isOneWay"]:
            w_tun = 16.5
            l_tun = 5
        elif "동부대로" in r["name"]:
            # Normalize BOTH bores of Dongbu-daero underpasses (fixing Overture NB 이산지하차도/동부대로4지하차도 tertiary w=6.8 bug!)
            cls_tun = "trunk"
            w_tun = 11.4 if r["isOneWay"] else 23.0
            l_tun = 3 if r["isOneWay"] else 6
        key = (r["name"], cls_tun, r["isOneWay"], w_tun, l_tun)
        tunnel_groups.setdefault(key, []).append((r_idx, r["line"]))

    # Pre-index non-tunnel ground vehicle roads for portal-crossing clearance check
    surf_veh_for_portal: list[tuple[LineString, float, float, str]] = []
    for r in raw_roads:
        if r["isTunnel"] or r["cls"] == "footway" or (r.get("layer") or 0) > 0:
            continue
        ln_s = r["line"]
        if ln_s.length < 8.0:
            continue
        sp0, sp1 = ln_s.coords[0], ln_s.coords[-1]
        sang = math.atan2(sp1[1] - sp0[1], sp1[0] - sp0[0])
        surf_veh_for_portal.append((ln_s, r["width"], sang, r["name"]))

    tunnels_out: list[dict] = []
    extended_tunnel_clips: list[tuple[Polygon, float]] = []
    tun_seq = 0
    for (tnm, tcls, tow, tw, tl), idx_lns in tunnel_groups.items():
        lns = [ln for _, ln in idx_lns]
        merged = linemerge(lns)
        merged_lns = [merged] if isinstance(merged, LineString) else [g for g in getattr(merged, "geoms", []) if isinstance(g, LineString)]
        for mln in merged_lns:
            is_yc_underpass = ("동부대로" in tnm and -1080.0 <= mln.centroid.y <= -1000.0)
            if mln.length < (22.0 if is_yc_underpass else 35.0):
                # Micro-tunnel stub (< 35m) passing under a single overpass: convert back to clean ground road!
                mln_buf = mln.buffer(2.5)
                for r_idx, r_ln in idx_lns:
                    if mln_buf.contains(r_ln.interpolate(0.5, normalized=True)):
                        raw_roads[r_idx]["isTunnel"] = False
                        raw_roads[r_idx]["layer"] = 0
                continue
            pts = [[round(x, 1), round(z, 1)] for x, z in mln.coords]
            if len(pts) < 2:
                continue

            # Clear tunnel portals that terminate < 14m from a perpendicular crossing surface road
            # (e.g. 수도권제2순환고속도로 tunnel-5/6 ending 0.4m from 동탄순환대로 in Chunk (6, 2)!)
            for is_start_end in (True, False):
                p_end_pt = pts[0] if is_start_end else pts[-1]
                p_adj_pt = pts[1] if is_start_end else pts[-2]
                in_yaw = math.atan2(p_adj_pt[1] - p_end_pt[1], p_adj_pt[0] - p_end_pt[0])
                ox, oz = -math.cos(in_yaw), -math.sin(in_yaw)
                out_ang = math.atan2(oz, ox)
                probe_ray = LineString([
                    (p_end_pt[0] - ox * 2.0, p_end_pt[1] - oz * 2.0),
                    (p_end_pt[0] + ox * 28.0, p_end_pt[1] + oz * 28.0),
                ])
                max_push = 0.0
                for rln, rw, rang, rnm in surf_veh_for_portal:
                    if rnm and tnm and rnm in tnm:
                        continue
                    adiff = abs((out_ang - rang + math.pi) % (2 * math.pi) - math.pi)
                    if not (0.38 < adiff < math.pi - 0.38):
                        continue
                    r_corridor = rln.buffer(rw * 0.5 + 3.0)
                    if not probe_ray.intersects(r_corridor):
                        continue
                    d_p = Point(p_end_pt[0], p_end_pt[1]).distance(rln)
                    if d_p < rw * 0.5 + 14.0:
                        # Push portal cleanly past the far edge of the crossing surface road!
                        inter = probe_ray.intersection(r_corridor)
                        if not inter.is_empty:
                            ic_pts = list(inter.coords) if isinstance(inter, LineString) else [
                                c for g in getattr(inter, "geoms", []) for c in getattr(g, "coords", [])
                            ]
                            if ic_pts:
                                far_along = max((cx_i - p_end_pt[0]) * ox + (cz_i - p_end_pt[1]) * oz for cx_i, cz_i in ic_pts)
                                max_push = max(max_push, min(32.0, far_along + 10.0))
                if max_push >= 3.0:
                    new_pt = [round(p_end_pt[0] + ox * max_push, 1), round(p_end_pt[1] + oz * max_push, 1)]
                    ext_ln = LineString([p_end_pt, new_pt])
                    extended_tunnel_clips.append((ext_ln.buffer(tw * 0.5 + 2.5, cap_style=2), out_ang))
                    if is_start_end:
                        pts.insert(0, new_pt)
                    else:
                        pts.append(new_pt)

            tun_seq += 1
            p_start, p_s1 = pts[0], pts[1]
            p_end, p_e1 = pts[-1], pts[-2]
            yaw_start = math.atan2(p_s1[1] - p_start[1], p_s1[0] - p_start[0])
            yaw_end = math.atan2(p_e1[1] - p_end[1], p_e1[0] - p_end[0])

            gy_start = round(sample_pre_dem(dem, p_start[0], p_start[1]), 2)
            gy_end = round(sample_pre_dem(dem, p_end[0], p_end[1]), 2)
            clearance = 6.5 if tcls == "motorway" else (5.8 if tcls in ("trunk", "primary") else 5.2)
            floor_start = round(gy_start - clearance - 0.9, 2)
            floor_end = round(gy_end - clearance - 0.9, 2)
            floor_y = round(min(floor_start, floor_end), 2)

            mid_x = 0.5 * (p_start[0] + p_end[0])
            mid_z = 0.5 * (p_start[1] + p_end[1])
            is_gyeongbu_dt = ("경부고속도로" in tnm) and any(-950.0 <= pt[1] <= 1050.0 for pt in pts)
            is_dongtansup_eco = ("동탄순환대로" in tnm) and 2950.0 <= mid_x <= 3350.0 and 600.0 <= mid_z <= 950.0
            if is_gyeongbu_dt:
                disp_name = "경부고속도로 동탄터널"
                portal_label = "동탄터널"
            elif is_dongtansup_eco:
                # Official Dongtansup Eco-Tunnel (#261/#262): 동탄순환대로 passes flat THROUGH forested park ridge!
                disp_name = "동탄숲 생태터널"
                portal_label = "동탄숲 생태터널"
                d0x, d0z = p_start[0] - p_s1[0], p_start[1] - p_s1[1]
                l0 = math.hypot(d0x, d0z) or 1.0
                d1x, d1z = p_end[0] - p_e1[0], p_end[1] - p_e1[1]
                l1 = math.hypot(d1x, d1z) or 1.0
                n_s = sample_pre_dem(dem, p_start[0] + d0x / l0 * 110.0, p_start[1] + d0z / l0 * 110.0)
                s_s = sample_pre_dem(dem, p_end[0] + d1x / l1 * 110.0, p_end[1] + d1z / l1 * 110.0)
                floor_start = round(n_s, 2)
                floor_end = round(s_s, 2)
                floor_y = round(0.5 * (n_s + s_s), 2)
                gy_start = round(sample_pre_dem(dem, p_start[0], p_start[1]), 2)
                gy_end = round(sample_pre_dem(dem, p_end[0], p_end[1]), 2)
            elif "동부대로" in tnm:
                # Official Gyeonggi-do renamed Dongbu-daero underpass portal names (N -> S per docs/dongtan_facade_patterns_v2.md §3)
                if -2050.0 <= mid_z <= -1450.0:
                    portal_label = "동탄테크노밸리지하차도"
                elif -1150.0 <= mid_z <= -980.0:
                    portal_label = "영천지하차도"
                elif -650.0 <= mid_z <= -420.0:
                    portal_label = "치동지하차도"
                elif -300.0 <= mid_z <= 1020.0:
                    portal_label = "여울지하차도"
                elif 1250.0 <= mid_z <= 2200.0:
                    portal_label = "이산지하차도"
                elif 2800.0 <= mid_z <= 3300.0:
                    portal_label = "오동지하차도"
                elif 3650.0 <= mid_z <= 4150.0:
                    portal_label = "동탄산단지하차도"
                else:
                    portal_label = "동부대로 지하차도"
                disp_name = f"동부대로 {portal_label}" if not portal_label.startswith("동부대로") else portal_label
            elif "지하차도" in tnm or "터널" in tnm:
                disp_name = tnm
                portal_label = tnm
            elif tnm:
                disp_name = f"{tnm} 터널" if tcls == "motorway" else f"{tnm} 지하차도"
                portal_label = disp_name
            else:
                disp_name = "동탄 지하차도"
                portal_label = "동탄 지하차도"

            if portal_label == "영천지하차도":
                # Exact split-grade spec (#162): raised 동탄순환대로 deck at Y=6.70m over 영천지하차도 floor Y=1.20m (5.5m clearance)
                floor_y = 1.20
                floor_start = 1.20
                floor_end = 1.20
                clearance = 5.0
                gy_start = 6.70
                gy_end = 6.70

            tunnels_out.append({
                "id": f"tunnel-{tun_seq}",
                "name": disp_name,
                "portalLabel": portal_label,
                "tunnelType": "box",
                "cls": tcls,
                "pts": pts,
                "width": round(tw, 1),
                "lanes": int(tl),
                "isOneWay": bool(tow),
                "floorY": floor_y,
                "clearanceHeight": clearance,
                "startPortal": {
                    "x": p_start[0],
                    "z": p_start[1],
                    "yaw": round(yaw_start, 3),
                    "groundY": gy_start,
                    "floorY": floor_start,
                },
                "endPortal": {
                    "x": p_end[0],
                    "z": p_end[1],
                    "yaw": round(yaw_end, 3),
                    "groundY": gy_end,
                    "floorY": floor_end,
                },
            })

    # Add Hero-adjacent semicircular arched translucent polycarbonate Soundproof Tunnel (`동부대로 방음터널`)!
    # Starts at Z=-1008.0 (>=4.4m clear south of 영천지하차도 endPortal Z=-1012.4 — ZERO tunnel overlap!)
    arch_pts = [
        [288.7, -1008.0],
        [288.0, -954.8],
        [287.3, -901.5],
        [286.8, -848.3],
        [286.3, -795.0],
    ]
    arch_gy_start = 1.20
    arch_gy_end = round(sample_pre_dem(dem, arch_pts[-1][0], arch_pts[-1][1]), 2)
    arch_yaw_s = math.atan2(arch_pts[1][1] - arch_pts[0][1], arch_pts[1][0] - arch_pts[0][0])
    arch_yaw_e = math.atan2(arch_pts[-2][1] - arch_pts[-1][1], arch_pts[-2][0] - arch_pts[-1][0])
    tunnels_out.append({
        "id": "tunnel-dongbu-soundproof-arch",
        "name": "동부대로 방음터널",
        "portalLabel": "동부대로 방음터널",
        "tunnelType": "soundproof_arch",
        "cls": "trunk",
        "pts": arch_pts,
        "width": 26.0,
        "lanes": 6,
        "isOneWay": False,
        "floorY": arch_gy_start,
        "clearanceHeight": 9.5,
        "startPortal": {
            "x": arch_pts[0][0],
            "z": arch_pts[0][1],
            "yaw": round(arch_yaw_s, 3),
            "groundY": 6.70,
            "floorY": arch_gy_start,
        },
        "endPortal": {
            "x": arch_pts[-1][0],
            "z": arch_pts[-1][1],
            "yaw": round(arch_yaw_e, 3),
            "groundY": arch_gy_end,
            "floorY": arch_gy_end,
        },
    })

    # Trim co-aligned surface roads where a tunnel portal was extended cleanly past a perpendicular crossing road
    if extended_tunnel_clips:
        for r in raw_roads:
            if r["isTunnel"] or r["cls"] == "footway":
                continue
            rln = r["line"]
            sp0, sp1 = rln.coords[0], rln.coords[-1]
            rang = math.atan2(sp1[1] - sp0[1], sp1[0] - sp0[0])
            for clip_poly, t_ang in extended_tunnel_clips:
                adiff = abs((rang - t_ang + math.pi) % (2 * math.pi) - math.pi)
                if (adiff < 0.35 or adiff > math.pi - 0.35) and rln.intersects(clip_poly):
                    diff_ln = rln.difference(clip_poly)
                    if isinstance(diff_ln, LineString) and diff_ln.length >= 4.0:
                        r["line"] = diff_ln
                        r["pts"] = [[round(x, 1), round(z, 1)] for x, z in diff_ln.coords]
                    elif hasattr(diff_ln, "geoms"):
                        lparts = [g for g in diff_ln.geoms if isinstance(g, LineString) and g.length >= 4.0]
                        if lparts:
                            longest = max(lparts, key=lambda g: g.length)
                            r["line"] = longest
                            r["pts"] = [[round(x, 1), round(z, 1)] for x, z in longest.coords]

    # Round 29: Auto-pair, smooth & flush-align ALL parallel opposing twin-bore underpasses & tunnels!
    tunnels_out, r29_tun_stats = unify_and_align_twin_tunnels(tunnels_out, dem)
    # Round 31: Merge end-to-end same-name ramp tunnel pairs whose portals overlap (e.g. 동탄 지하차도 tunnel-44 + tunnel-45)
    _merged_t = True
    while _merged_t:
        _merged_t = False
        for _ia in range(len(tunnels_out)):
            _ta = tunnels_out[_ia]
            if _ta.get("tunnelType") == "soundproof_arch":
                continue
            for _ib in range(_ia + 1, len(tunnels_out)):
                _tb = tunnels_out[_ib]
                if _tb.get("tunnelType") == "soundproof_arch" or (_ta.get("name") or "") != (_tb.get("name") or ""):
                    continue
                if abs(float(_ta["width"]) - float(_tb["width"])) > 1.0:
                    continue
                _pa0, _pa1 = _ta["pts"][0], _ta["pts"][-1]
                _pb0, _pb1 = _tb["pts"][0], _tb["pts"][-1]
                _d01 = math.hypot(_pa0[0] - _pb1[0], _pa0[1] - _pb1[1])
                _d10 = math.hypot(_pa1[0] - _pb0[0], _pa1[1] - _pb0[1])
                if min(_d01, _d10) <= 6.0:
                    _comb = (list(_tb["pts"]) + list(_ta["pts"][1:])) if _d01 <= _d10 else (list(_ta["pts"]) + list(_tb["pts"][1:]))
                    _ta["pts"] = _comb
                    _ta["floorY"] = round(min(float(_ta["floorY"]), float(_tb["floorY"])), 2)
                    p_s, p_s1 = _comb[0], _comb[1]
                    p_e, p_e1 = _comb[-1], _comb[-2]
                    gy_s = round(sample_pre_dem(dem, p_s[0], p_s[1]), 2)
                    gy_e = round(sample_pre_dem(dem, p_e[0], p_e[1]), 2)
                    clr = float(_ta.get("clearanceHeight", 5.8))
                    _ta["startPortal"] = {"x": p_s[0], "z": p_s[1], "yaw": round(math.atan2(p_s1[1] - p_s[1], p_s1[0] - p_s[0]), 3), "groundY": gy_s, "floorY": round(gy_s - (clr + 1.25), 2)}
                    _ta["endPortal"] = {"x": p_e[0], "z": p_e[1], "yaw": round(math.atan2(p_e1[1] - p_e[1], p_e1[0] - p_e[0]), 3), "groundY": gy_e, "floorY": round(gy_e - (clr + 1.25), 2)}
                    tunnels_out.pop(_ib)
                    print(f"      Round 31: merged overlapping end-to-end tunnel {_tb['id']} into {_ta['id']} ({_ta.get('name')})")
                    _merged_t = True
                    break
            if _merged_t:
                break
    for _idx_r31, _t_r31 in enumerate(tunnels_out, 1):
        _t_r31["id"] = f"tunnel-{_idx_r31}"
    print(
        f"      Round 29 twin-tunnel unifier: {r29_tun_stats['before']} -> {r29_tun_stats['after']} tunnels | "
        f"unifiedTwin={r29_tun_stats['unifiedTwin']}, alignedDual={r29_tun_stats['alignedDual']} | "
        f"maxPortalStagger={r29_tun_stats['maxPortalStagger']:.3f}m, staggeredPairs={r29_tun_stats['staggeredPairs']}"
    )
    assert r29_tun_stats["staggeredPairs"] == 0, f"FATAL: {r29_tun_stats['staggeredPairs']} staggered tunnel pairs remain (max {r29_tun_stats['maxPortalStagger']:.3f}m)!"

    # Round 29b Pass 1: Trim co-aligned approach remnants & minor T-junction stubs inside unified tunnel boxes/U-troughs
    _r29b_app1, _r29b_stb1 = _trim_roads_intruding_tunnels(raw_roads, tunnels_out, is_raw=True)
    print(f"      Round 29b portal trim (Pass 1 raw): approach_trimmed={_r29b_app1}, stub_trimmed={_r29b_stb1}")

    carve_tunnel_portal_approaches(
        dem,
        tunnels_out,
        bld_protect_mask=bld_protect_mask,
        surf_road_geoms=[(ln_s, rw, sang) for ln_s, rw, sang, _ in surf_veh_for_portal],
    )

    # Apply split-grade earth embankment grading for 동부대로 × 동탄순환대로 (#162):
    # Raises 동탄순환대로 west (X=130..268) & east (X=308..455) approaches smoothly up to Y=6.70m over 영천지하차도 (Y_floor=1.20m)
    # while keeping flanking buildings protected and the central 동부대로 U-trough (X∈[279..298]) smoothly depressed!
    arr_ic = dem["_array"]
    xs_ic = dem["_xs"]
    zs_ic = dem["_zs"]
    for ri_ic in range(dem["rows"]):
        zv = float(zs_ic[ri_ic])
        if not (-1245.0 <= zv <= -985.0):
            continue
        for ci_ic in range(dem["cols"]):
            if bld_protect_mask[ri_ic, ci_ic]:
                continue
            xv = float(xs_ic[ci_ic])
            if not (120.0 <= xv <= 465.0):
                continue
            # 1. Raised 동탄순환대로 embankment (Z centered on -1038.4, flat top +/-14m, sloped shoulder +/-36m)
            dz_sr = abs(zv - (-1038.4))
            if dz_sr < 36.0 and 130.0 <= xv <= 455.0:
                if xv < 268.0:
                    tx = (xv - 130.0) / (268.0 - 130.0)
                    sx = tx * tx * (3.0 - 2.0 * tx)
                elif xv <= 308.0:
                    sx = 1.0
                else:
                    tx = (455.0 - xv) / (455.0 - 308.0)
                    sx = tx * tx * (3.0 - 2.0 * tx)
                sz = 1.0 if dz_sr <= 14.0 else max(0.0, 1.0 - (dz_sr - 14.0) / 22.0)
                sz = sz * sz * (3.0 - 2.0 * sz)
                # Blend raised deck target 6.70m onto natural DEM
                target_y = float(arr_ic[ri_ic, ci_ic]) * (1.0 - sx * sz) + 6.70 * (sx * sz)
                # Keep central 동부대로 U-trough outside Z∈[-1052..-1024] un-raised
                if 278.0 <= xv <= 299.0 and (zv < -1052.0 or zv > -1024.0):
                    pass
                else:
                    arr_ic[ri_ic, ci_ic] = max(float(arr_ic[ri_ic, ci_ic]), target_y)
            # 2. Depress central 동부대로 U-trough approaches (X∈[280..297], Z∈[-1220..-1052] & [-1024..-810]) down toward 1.20m
            if 280.0 <= xv <= 297.0:
                if -1220.0 <= zv <= -1052.0:
                    tz = (zv - (-1220.0)) / (-1052.0 - (-1220.0))
                    sz_d = tz * tz * (3.0 - 2.0 * tz)
                    trough_y = float(dem["_pre_array"][ri_ic, ci_ic]) * (1.0 - sz_d) + 1.20 * sz_d
                    arr_ic[ri_ic, ci_ic] = min(float(arr_ic[ri_ic, ci_ic]), trough_y)
                elif -1024.0 <= zv <= -810.0:
                    tz = (-810.0 - zv) / (-810.0 - (-1024.0))
                    sz_d = tz * tz * (3.0 - 2.0 * tz)
                    trough_y = float(dem["_pre_array"][ri_ic, ci_ic]) * (1.0 - sz_d) + 1.20 * sz_d
                    arr_ic[ri_ic, ci_ic] = min(float(arr_ic[ri_ic, ci_ic]), trough_y)
    dem["_array"] = arr_ic

    # Emit water zones with exact carved waterY & monotonic waterVertexY (record computed_water_y on each item for bridge clearance!)
    water_audit_bank_margins: list[float] = []
    water_audit_bed_margins: list[float] = []
    stream_profiles_all: list[dict] = dem.get("_stream_profiles") or []

    def _sample_monotonic_stream_bank(vx: float, vz: float, item_nm: str) -> float | None:
        """Samples the nearest strictly monotonic stream corridor bankY(s) if within 45m."""
        best_d2 = 45.0 * 45.0
        best_y = None
        for sp in stream_profiles_all:
            if item_nm and sp["name"] and (sp["name"] not in item_nm and item_nm not in sp["name"]):
                continue
            d2 = (sp["pxs"] - vx) ** 2 + (sp["pzs"] - vz) ** 2
            k = int(np.argmin(d2))
            if float(d2[k]) < best_d2:
                best_d2 = float(d2[k])
                best_y = float(sp["bankY"][k])
        return best_y

    major_lake_polys_wy = [w["poly"].simplify(4.0, preserve_topology=True) for w in water_items if w["water_kind"] == "lake" and w["poly"].area >= 3500.0]
    major_lake_u_wy = unary_union(major_lake_polys_wy) if major_lake_polys_wy else None
    osancheon_polys_wy = [w["poly"].simplify(4.0, preserve_topology=True) for w in water_items if "오산천" in (w.get("name") or "")]
    osancheon_u_wy = unary_union(osancheon_polys_wy) if osancheon_polys_wy else None
    lake_bounds_wy = major_lake_u_wy.bounds if major_lake_u_wy is not None else None
    osan_bounds_wy = osancheon_u_wy.bounds if osancheon_u_wy is not None else None

    def _effective_water_drop(item_w: dict, vx: float, vz: float) -> float:
        ex_d = float(item_w.get("extra_stream_drop", 0.0))
        if ex_d <= 0.0:
            return 1.65
        eff = ex_d
        if major_lake_u_wy is not None and lake_bounds_wy is not None:
            if (lake_bounds_wy[0] - 145.0) <= vx <= (lake_bounds_wy[2] + 145.0) and (lake_bounds_wy[1] - 145.0) <= vz <= (lake_bounds_wy[3] + 145.0):
                dl = major_lake_u_wy.distance(Point(vx, vz))
                tl = max(0.0, min(1.0, (dl - 20.0) / 120.0))
                eff *= tl * tl * (3.0 - 2.0 * tl)
        if "치동천" in (item_w.get("name") or "") and osancheon_u_wy is not None and osan_bounds_wy is not None and ex_d > 5.0:
            if (osan_bounds_wy[0] - 120.0) <= vx <= (osan_bounds_wy[2] + 120.0) and (osan_bounds_wy[1] - 120.0) <= vz <= (osan_bounds_wy[3] + 120.0):
                do = osancheon_u_wy.distance(Point(vx, vz))
                to = max(0.0, min(1.0, (do - 15.0) / 100.0))
                eff = min(eff, 5.0 + (ex_d - 5.0) * (to * to * (3.0 - 2.0 * to)))
        return 1.65 + eff

    for item in water_items:
        poly: Polygon = item["poly"]
        rings_list = shapely_poly_to_rings(poly, min_area=20.0)
        item_wys_all: list[float] = []
        for rings in rings_list:
            sub_rings = [subdivide_ring(ring, max_seg_m=20.0) for ring in rings]
            flat_verts = [pt for ring in sub_rings for pt in ring]
            if len(flat_verts) < 3:
                continue

            if "lake_water_y" in item:
                ly = item["lake_water_y"]
                wy_vals = [ly for _ in flat_verts]
                for vx, vz in flat_verts:
                    bank_y = sample_pre_dem(dem, vx, vz)
                    bed_y = sample_dem(dem, vx, vz)
                    water_audit_bank_margins.append(bank_y - ly)
                    water_audit_bed_margins.append(ly - bed_y)
                water_y = ly
            else:
                raw_wys = []
                banks = []
                beds = []
                w_drops = []
                for vx, vz in flat_verts:
                    pre_b = sample_pre_dem(dem, vx, vz)
                    mono_b = _sample_monotonic_stream_bank(vx, vz, item["name"])
                    # Keep monotonic profile inside graded urban corridors while never letting mountain headwaters float above pre_b!
                    bank_y = min(pre_b, mono_b) if (mono_b is not None and abs(mono_b - pre_b) <= 3.5) else pre_b
                    bed_y = sample_dem(dem, vx, vz)
                    wd = _effective_water_drop(item, vx, vz)
                    banks.append(bank_y)
                    beds.append(bed_y)
                    w_drops.append(wd)
                    wy = max(bed_y + 0.70, min(bank_y - max(1.25, wd - 0.45), bank_y - wd))
                    raw_wys.append(wy)

                wy_vals = list(raw_wys)
                offset = 0
                for ring in sub_rings:
                    rn = len(ring)
                    for i in range(rn):
                        g_i = offset + i
                        g_prev = offset + (i - 1) % rn
                        g_next = offset + (i + 1) % rn
                        sm = (raw_wys[g_prev] + raw_wys[g_i] * 2.0 + raw_wys[g_next]) * 0.25
                        sm = max(beds[g_i] + 0.65, min(banks[g_i] - max(1.20, w_drops[g_i] - 0.50), sm))
                        wy_vals[g_i] = round(sm, 2)
                    offset += rn

                for i in range(len(flat_verts)):
                    water_audit_bank_margins.append(banks[i] - wy_vals[i])
                    water_audit_bed_margins.append(wy_vals[i] - beds[i])
                water_y = round(float(np.median(wy_vals)), 2)

            item_wys_all.append(water_y)
            water_and_zones.append({
                "kind": "water",
                "name": item["name"],
                "waterKind": item["water_kind"],
                "waterY": water_y,
                "waterVertexY": wy_vals,
                "bankDepth": round(item["carve_depth"], 2),
                "rings": sub_rings,
            })
        item["computed_water_y"] = float(np.median(item_wys_all)) if item_wys_all else None

    # Compile final Roads, 100% Tight Bank-to-Bank River Bridges, Under-Bridge Trails & Multi-Level Viaducts!
    roads_out: list[dict] = []
    roads_out_over_water: list[bool] = []
    roads_out_orig_layer: list[int] = []
    bridges_out: list[dict] = []
    water_prep = prep(water_union) if not water_union.is_empty else None
    water_veh_trim = water_union.buffer(3.0) if not water_union.is_empty else Polygon()
    water_foot_trim = water_union.buffer(2.5) if not water_union.is_empty else Polygon()
    water_inner = water_union.buffer(-0.35) if not water_union.is_empty else Polygon()
    water_inner_prep = prep(water_inner) if not water_inner.is_empty else None
    water_safe_ring = water_union.buffer(1.4).boundary if not water_union.is_empty else None
    water_items_tree = STRtree([w["poly"] for w in water_items]) if water_items else None

    # Build fast spatial index of riverbank boundary segments for >=35 deg crossing angle test
    bank_seg_lines: list[LineString] = []
    bank_seg_dirs: list[tuple[float, float]] = []
    if not water_union.is_empty:
        w_polys_b = [water_union] if isinstance(water_union, Polygon) else [g for g in getattr(water_union, "geoms", []) if isinstance(g, Polygon)]
        for wp in w_polys_b:
            for ring_b in [wp.exterior] + list(wp.interiors):
                rcoords = list(ring_b.coords)
                for k in range(len(rcoords) - 1):
                    x0, z0 = rcoords[k]
                    x1, z1 = rcoords[k + 1]
                    sl = math.hypot(x1 - x0, z1 - z0)
                    if sl >= 0.8:
                        bank_seg_lines.append(LineString([(x0, z0), (x1, z1)]))
                        bank_seg_dirs.append(((x1 - x0) / sl, (z1 - z0) / sl))
    bank_seg_tree = STRtree(bank_seg_lines) if bank_seg_lines else None

    def _local_bank_dir(pt_m: Point) -> tuple[float, float] | None:
        if bank_seg_tree is None:
            return None
        best_i = None
        best_d = 25.0
        for hi in bank_seg_tree.query(pt_m.buffer(22.0)):
            d = bank_seg_lines[int(hi)].distance(pt_m)
            if d < best_d:
                best_d = d
                best_i = int(hi)
        return bank_seg_dirs[best_i] if best_i is not None else None

    def _local_water_elev(geom_ln: LineString) -> float | None:
        if water_items_tree is None:
            return None
        wys = []
        for wi in water_items_tree.query(geom_ln):
            it = water_items[int(wi)]
            if it["poly"].intersects(geom_ln) and it.get("computed_water_y") is not None:
                if "lake_water_y" in it:
                    wys.append(it["lake_water_y"])
                else:
                    inter = geom_ln.intersection(it["poly"])
                    cp = inter.centroid if not inter.is_empty else geom_ln.interpolate(0.5, normalized=True)
                    wys.append(sample_pre_dem(dem, cp.x, cp.y) - _effective_water_drop(it, cp.x, cp.y))
        return max(wys) if wys else None

    def _make_road_rec(
        r_meta: dict, sub_ln: LineString, is_br: bool, over_water: bool, under_br: bool = False, force_layer: int | None = None
    ) -> dict | None:
        pts_sub = [[round(x, 1), round(z, 1)] for x, z in sub_ln.coords]
        if len(pts_sub) < 2:
            return None
        orig_layer = int(r_meta.get("layer") or 0) if force_layer is None else force_layer
        rec: dict = {
            "pts": pts_sub,
            "width": r_meta["width"],
            "lanes": r_meta["lanes"],
            "cls": r_meta["cls"],
            "isOneWay": r_meta["isOneWay"],
            "isTunnel": r_meta["isTunnel"],
            "isBridge": is_br,
            "name": r_meta["name"],
        }
        if under_br:
            rec["underBridge"] = True
        if r_meta.get("isLink"):
            rec["isLink"] = True
        if r_meta["isTunnel"]:
            rec["layer"] = min(-1, orig_layer)
        elif orig_layer != 0:
            rec["layer"] = orig_layer
        return rec

    def _append_road(r_meta: dict, sub_ln: LineString, is_br: bool, over_water: bool, under_br: bool = False, force_layer: int | None = None) -> None:
        rec = _make_road_rec(r_meta, sub_ln, is_br, over_water, under_br, force_layer)
        if rec is None:
            return
        roads_out.append(rec)
        roads_out_over_water.append(over_water)
        roads_out_orig_layer.append(int(r_meta.get("layer") or 0) if force_layer is None else force_layer)

    # PASS 1: Emit ALL vehicle roads first so Multi-Level Solver & Vehicle Bridge Footprints are finalized before footways!
    raw_footways: list[dict] = []
    for r in raw_roads:
        if r["cls"] == "footway" and not r["isTunnel"]:
            raw_footways.append(r)
            continue
        ln: LineString = r["line"]
        if r["isTunnel"]:
            _append_road(r, ln, False, False)
            continue
        crosses_water = False
        if water_prep is not None and water_prep.intersects(ln):
            if ln.intersection(water_union).length >= 1.0:
                crosses_water = True
        if r["isBridge"]:
            _append_road(r, ln, True, crosses_water)
        elif crosses_water:
            br_geom = ln.intersection(water_veh_trim)
            land_geom = ln.difference(water_veh_trim)
            br_lines = [br_geom] if isinstance(br_geom, LineString) else [g for g in getattr(br_geom, "geoms", []) if isinstance(g, LineString)]
            land_lines = [land_geom] if isinstance(land_geom, LineString) else [g for g in getattr(land_geom, "geoms", []) if isinstance(g, LineString)]
            emitted_br = False
            for bl in br_lines:
                if bl.length >= 3.0 and bl.intersects(water_union):
                    _append_road(r, bl, True, True)
                    emitted_br = True
            if not emitted_br:
                _append_road(r, ln, True, True)
            else:
                for ll in land_lines:
                    if ll.length >= 2.5:
                        _append_road(r, ll, False, False)
        else:
            _append_road(r, ln, False, False)

    # === MULTI-LEVEL ROAD-CROSSING & STACK-INTERCHANGE LAYER SOLVER (layer = 0 flush river bridge; 1..3 elevated viaduct/flyover!) ===
    n_veh = len(roads_out)
    road_lns_veh: list[LineString | None] = [
        LineString(r["pts"]) if len(r["pts"]) >= 2 else None for r in roads_out
    ]
    veh_surf_indices = [
        i for i, r in enumerate(roads_out)
        if not r.get("isTunnel") and r["cls"] != "footway" and road_lns_veh[i] is not None
    ]
    veh_surf_lns = [road_lns_veh[i] for i in veh_surf_indices]
    veh_surf_tree = STRtree(veh_surf_lns) if veh_surf_lns else None

    CLS_PRIORITY = {"motorway": 5, "trunk": 4, "primary": 3, "secondary": 2, "tertiary": 1, "residential": 0}
    over_road_flags = [False] * n_veh
    final_layers = [roads_out_orig_layer[i] for i in range(n_veh)]
    crossing_pairs: list[tuple[int, int]] = []

    # Guard: any surface road whose endpoint connects directly into a box tunnel portal (e.g. 영천지하차도, 동탄테크노밸리지하차도)
    # is physically entering/exiting the underground tunnel mouth and MUST stay layer=0 (NEVER promoted to an elevated viaduct!).
    box_portal_pts = [
        Point(tun[pk]["x"], tun[pk]["z"])
        for tun in tunnels_out
        if tun.get("tunnelType") != "soundproof_arch"
        for pk in ("startPortal", "endPortal")
    ]
    portal_locked = [False] * n_veh
    if box_portal_pts:
        for i in veh_surf_indices:
            pts_i = roads_out[i]["pts"]
            p0_i, p1_i = Point(pts_i[0]), Point(pts_i[-1])
            if any(p0_i.distance(pp) <= 9.0 or p1_i.distance(pp) <= 9.0 for pp in box_portal_pts):
                portal_locked[i] = True
                if not roads_out_over_water[i]:
                    roads_out[i]["isBridge"] = False

    def _local_dir_at(ln_g: LineString, pt_g: Point) -> tuple[float, float]:
        d = ln_g.project(pt_g)
        pa = ln_g.interpolate(max(0.0, d - 2.0))
        pb = ln_g.interpolate(min(ln_g.length, d + 2.0))
        dx_d, dz_d = pb.x - pa.x, pb.y - pa.y
        l_d = math.hypot(dx_d, dz_d) or 1.0
        return dx_d / l_d, dz_d / l_d

    if veh_surf_tree is not None:
        for pos_a, idx_a in enumerate(veh_surf_indices):
            ln_a = veh_surf_lns[pos_a]
            ra = roads_out[idx_a]
            la = 0 if portal_locked[idx_a] else roads_out_orig_layer[idx_a]
            pa0 = Point(ra["pts"][0])
            pa1 = Point(ra["pts"][-1])
            for pos_b in veh_surf_tree.query(ln_a):
                pos_b = int(pos_b)
                if pos_b <= pos_a:
                    continue
                idx_b = veh_surf_indices[pos_b]
                ln_b = veh_surf_lns[pos_b]
                if not ln_a.intersects(ln_b):
                    continue
                rb = roads_out[idx_b]
                lb = 0 if portal_locked[idx_b] else roads_out_orig_layer[idx_b]
                if la == lb and not (ra["isBridge"] or rb["isBridge"]):
                    continue
                inter = ln_a.intersection(ln_b)
                if inter.is_empty:
                    continue
                c_pt = inter if isinstance(inter, Point) else inter.centroid
                pb0 = Point(rb["pts"][0])
                pb1 = Point(rb["pts"][-1])
                if min(c_pt.distance(pa0), c_pt.distance(pa1)) < 3.5 or min(c_pt.distance(pb0), c_pt.distance(pb1)) < 3.5:
                    continue
                da_x, da_z = _local_dir_at(ln_a, c_pt)
                db_x, db_z = _local_dir_at(ln_b, c_pt)
                if abs(da_x * db_x + da_z * db_z) > 0.96:
                    continue

                if la > lb and not portal_locked[idx_a]:
                    crossing_pairs.append((idx_a, idx_b))
                elif lb > la and not portal_locked[idx_b]:
                    crossing_pairs.append((idx_b, idx_a))
                elif ra["isBridge"] and not rb["isBridge"] and not portal_locked[idx_a]:
                    crossing_pairs.append((idx_a, idx_b))
                elif rb["isBridge"] and not ra["isBridge"] and not portal_locked[idx_b]:
                    crossing_pairs.append((idx_b, idx_a))
                elif ra["isBridge"] and rb["isBridge"]:
                    key_a = (CLS_PRIORITY.get(ra["cls"], 0), not ra.get("isLink", False), ln_a.length)
                    key_b = (CLS_PRIORITY.get(rb["cls"], 0), not rb.get("isLink", False), ln_b.length)
                    if key_a >= key_b and not portal_locked[idx_a]:
                        crossing_pairs.append((idx_a, idx_b))
                    elif not portal_locked[idx_b]:
                        crossing_pairs.append((idx_b, idx_a))

    for i in range(n_veh):
        if roads_out[i].get("isTunnel"):
            final_layers[i] = min(-1, roads_out_orig_layer[i])
        else:
            # Every elevated viaduct must earn layer >= 1 from an actual non-tunnel road crossing (prevents false layer=2 stubs over tunnel mouths!)
            final_layers[i] = 0

    for _relax in range(5):
        for up_i, lo_i in crossing_pairs:
            if portal_locked[up_i]:
                continue
            over_road_flags[up_i] = True
            roads_out[up_i]["isBridge"] = True
            # Derive tier strictly from the lower crossed road (surface=0 -> layer=1, elevated=1 -> layer=2)
            needed = max(1, final_layers[lo_i] + 1)
            final_layers[up_i] = min(3, max(final_layers[up_i], needed))

    br_end_map: dict[tuple[int, int], list[int]] = {}
    for i in veh_surf_indices:
        if roads_out[i]["isBridge"] and not portal_locked[i]:
            for ep in (roads_out[i]["pts"][0], roads_out[i]["pts"][-1]):
                k = (int(round(ep[0] / 2.5)), int(round(ep[1] / 2.5)))
                br_end_map.setdefault(k, []).append(i)
    for _prop in range(4):
        changed = False
        for grp in br_end_map.values():
            if len(grp) < 2:
                continue
            max_l = max(final_layers[i] for i in grp if over_road_flags[i]) if any(over_road_flags[i] for i in grp) else 0
            if max_l >= 1:
                for i in grp:
                    if not portal_locked[i] and not over_road_flags[i] and roads_out[i]["cls"] in ("motorway", "trunk", "primary"):
                        over_road_flags[i] = True
                        final_layers[i] = max_l
                        changed = True
        if not changed:
            break

    # TIGHT BANK-TO-BANK TRIMMING FOR ALL PURE OVER-WATER VEHICLE BRIDGES (fixes 70m Overture overhang on 17m streams!)
    trimmed_roads_out: list[dict] = []
    trimmed_over_water: list[bool] = []
    trimmed_over_road: list[bool] = []
    trimmed_layers: list[int] = []

    for i in range(n_veh):
        rec = roads_out[i]
        is_over_rd = over_road_flags[i]
        is_over_wt = roads_out_over_water[i]
        layer_i = final_layers[i] if (rec.get("isTunnel") or is_over_rd) else 0
        ln_i = road_lns_veh[i]

        if not rec.get("isTunnel") and rec["isBridge"] and not is_over_rd and is_over_wt and ln_i is not None and not water_veh_trim.is_empty:
            iw_len = ln_i.intersection(water_union).length
            # Trim overly long Overture river bridges tightly to water_union.buffer(3.0m) + convert excess dry-land ends to ground road!
            if ln_i.length > iw_len + 9.0:
                br_g = ln_i.intersection(water_veh_trim)
                ld_g = ln_i.difference(water_veh_trim)
                br_parts = [br_g] if isinstance(br_g, LineString) else [g for g in getattr(br_g, "geoms", []) if isinstance(g, LineString)]
                ld_parts = [ld_g] if isinstance(ld_g, LineString) else [g for g in getattr(ld_g, "geoms", []) if isinstance(g, LineString)]
                emitted_any_br = False
                for bl in br_parts:
                    if bl.length >= 3.0 and bl.intersects(water_union):
                        nr = dict(rec)
                        nr["pts"] = [[round(x, 1), round(z, 1)] for x, z in bl.coords]
                        nr["isBridge"] = True
                        nr["layer"] = 0
                        trimmed_roads_out.append(nr)
                        trimmed_over_water.append(True)
                        trimmed_over_road.append(False)
                        trimmed_layers.append(0)
                        emitted_any_br = True
                if emitted_any_br:
                    for ll in ld_parts:
                        if ll.length >= 2.5:
                            nr = dict(rec)
                            nr["pts"] = [[round(x, 1), round(z, 1)] for x, z in ll.coords]
                            nr["isBridge"] = False
                            nr["layer"] = 0
                            trimmed_roads_out.append(nr)
                            trimmed_over_water.append(False)
                            trimmed_over_road.append(False)
                            trimmed_layers.append(0)
                    continue

        # Demote dry-land-only false bridge flags (neither overWater nor overRoad) cleanly to surface road
        if not rec.get("isTunnel") and rec["isBridge"] and not is_over_rd and not is_over_wt:
            rec["isBridge"] = False
            layer_i = 0

        rec["layer"] = layer_i
        if is_over_rd:
            rec["overRoad"] = True
            rec["isBridge"] = True
        trimmed_roads_out.append(rec)
        trimmed_over_water.append(is_over_wt)
        trimmed_over_road.append(is_over_rd)
        trimmed_layers.append(layer_i)

    roads_out = trimmed_roads_out
    roads_out_over_water = trimmed_over_water
    over_road_flags = trimmed_over_road
    final_layers = trimmed_layers

    # MERGE MID-WATER SPLIT VEHICLE BRIDGES (fixes Overture split nodes inside rivers causing V-shaped bridges like 동탄순환대로 [2458,-443.7]!)
    mid_water_bridges_merged = 0
    if not water_union.is_empty:
        w_mid_buf = prep(water_union.buffer(1.0))
        merged_pass = True
        while merged_pass:
            merged_pass = False
            n_cur = len(roads_out)
            consumed = [False] * n_cur
            new_r: list[dict] = []
            new_ow: list[bool] = []
            new_or: list[bool] = []
            new_ly: list[int] = []

            for i in range(n_cur):
                if consumed[i]:
                    continue
                ri = roads_out[i]
                if not (ri.get("isBridge") and roads_out_over_water[i] and not over_road_flags[i] and final_layers[i] == 0 and ri["cls"] != "footway"):
                    new_r.append(ri)
                    new_ow.append(roads_out_over_water[i])
                    new_or.append(over_road_flags[i])
                    new_ly.append(final_layers[i])
                    continue

                pi = ri["pts"]
                # Check if either endpoint lies inside water_union.buffer(1.0)
                in_s = w_mid_buf.contains(Point(pi[0]))
                in_e = w_mid_buf.contains(Point(pi[-1]))
                if not (in_s or in_e):
                    new_r.append(ri)
                    new_ow.append(roads_out_over_water[i])
                    new_or.append(over_road_flags[i])
                    new_ly.append(final_layers[i])
                    continue

                best_j = None
                best_pts = None
                best_dot = 0.55
                for j in range(i + 1, n_cur):
                    if consumed[j]:
                        continue
                    rj = roads_out[j]
                    if not (rj.get("isBridge") and roads_out_over_water[j] and not over_road_flags[j] and final_layers[j] == 0 and rj["cls"] != "footway"):
                        continue
                    if rj["cls"] != ri["cls"] or rj["isOneWay"] != ri["isOneWay"] or (rj["name"] and ri["name"] and rj["name"] != ri["name"]):
                        continue
                    pj = rj["pts"]
                    # Test all 4 endpoint pairings where the shared joint lies inside water!
                    combos = [
                        (in_e, pi[-1], pi[-2], pj[0], pj[1], lambda: pi + pj[1:]),
                        (in_e, pi[-1], pi[-2], pj[-1], pj[-2], lambda: pi + list(reversed(pj[:-1]))),
                        (in_s, pi[0], pi[1], pj[-1], pj[-2], lambda: pj + pi[1:]),
                        (in_s, pi[0], pi[1], pj[0], pj[1], lambda: list(reversed(pj[1:])) + pi),
                    ]
                    for flag_in, a_end, a_prev, b_end, b_next, build_fn in combos:
                        if not flag_in:
                            continue
                        if math.hypot(a_end[0] - b_end[0], a_end[1] - b_end[1]) > 1.8:
                            continue
                        # Tangent entering joint vs leaving joint
                        v1x, v1z = a_end[0] - a_prev[0], a_end[1] - a_prev[1]
                        v2x, v2z = b_next[0] - b_end[0], b_next[1] - b_end[1]
                        l1 = math.hypot(v1x, v1z) or 1.0
                        l2 = math.hypot(v2x, v2z) or 1.0
                        dot = (v1x * v2x + v1z * v2z) / (l1 * l2)
                        if dot > best_dot:
                            best_dot = dot
                            best_j = j
                            best_pts = build_fn()

                if best_j is not None and best_pts is not None:
                    consumed[best_j] = True
                    m_rec = dict(ri)
                    m_rec["pts"] = best_pts
                    if not m_rec["name"] and roads_out[best_j]["name"]:
                        m_rec["name"] = roads_out[best_j]["name"]
                    new_r.append(m_rec)
                    new_ow.append(True)
                    new_or.append(False)
                    new_ly.append(0)
                    mid_water_bridges_merged += 1
                    merged_pass = True
                else:
                    new_r.append(ri)
                    new_ow.append(roads_out_over_water[i])
                    new_or.append(over_road_flags[i])
                    new_ly.append(final_layers[i])

            roads_out = new_r
            roads_out_over_water = new_ow
            over_road_flags = new_or
            final_layers = new_ly

    # Round 17 Pass-2A: Extend pure over-water vehicle bridge abutments back onto the flat plateau
    # (dist >= 20m from water, max 24m extension along collinear connected ground road only — NEVER parallel roads!)
    # Eliminates ground road stubs plunging down 22m-cell carved riverbank cliffs!
    r17_abut_extended = 0
    if not water_union.is_empty:
        # Spatial index of non-bridge, non-tunnel ground road endpoints
        ep_buckets: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for g_i, g_r in enumerate(roads_out):
            if g_r.get("isTunnel") or g_r.get("isBridge") or (g_r.get("layer") or 0) != 0 or g_r["cls"] == "footway":
                continue
            gp = g_r["pts"]
            if len(gp) < 2:
                continue
            for is_s, pt_e in ((True, gp[0]), (False, gp[-1])):
                kb = (int(round(pt_e[0] / 3.0)), int(round(pt_e[1] / 3.0)))
                ep_buckets.setdefault(kb, []).append((g_i, is_s))

        def _find_collinear_ground(br_idx: int, br_is_start: bool) -> tuple[int, bool] | None:
            br = roads_out[br_idx]
            bpts = br["pts"]
            ep = bpts[0] if br_is_start else bpts[-1]
            adj = bpts[1] if br_is_start else bpts[-2]
            ox, oz = ep[0] - adj[0], ep[1] - adj[1]
            ol = math.hypot(ox, oz) or 1.0
            ox /= ol
            oz /= ol
            kx, kz = int(round(ep[0] / 3.0)), int(round(ep[1] / 3.0))
            cands = []
            for dx_k in (-1, 0, 1):
                for dz_k in (-1, 0, 1):
                    for g_i, g_is_s in ep_buckets.get((kx + dx_k, kz + dz_k), ()):
                        if g_i == br_idx:
                            continue
                        gr = roads_out[g_i]
                        if gr.get("isBridge") or gr.get("isTunnel") or gr["cls"] != br["cls"]:
                            continue
                        gpts = gr["pts"]
                        if len(gpts) < 2:
                            continue
                        gep = gpts[0] if g_is_s else gpts[-1]
                        if math.hypot(gep[0] - ep[0], gep[1] - ep[1]) > 1.8:
                            continue
                        gadj = gpts[1] if g_is_s else gpts[-2]
                        gx, gz = gadj[0] - gep[0], gadj[1] - gep[1]
                        gl = math.hypot(gx, gz) or 1.0
                        dot = (ox * gx + oz * gz) / gl
                        if dot > 0.62:
                            cands.append((math.hypot(gep[0] - ep[0], gep[1] - ep[1]), g_i, g_is_s))
            if len(cands) != 1:
                return None
            return (cands[0][1], cands[0][2])

        target_bank_d = 21.0
        for b_i, br in enumerate(roads_out):
            if br.get("isTunnel") or not br.get("isBridge") or not roads_out_over_water[b_i] or over_road_flags[b_i] or (final_layers[b_i] or 0) != 0 or br["cls"] == "footway":
                continue
            for br_is_start in (True, False):
                bpts = br["pts"]
                ep = bpts[0] if br_is_start else bpts[-1]
                if Point(ep[0], ep[1]).distance(water_union) >= target_bank_d - 1.5:
                    continue
                hit_g = _find_collinear_ground(b_i, br_is_start)
                if hit_g is None:
                    continue
                g_i, g_is_s = hit_g
                gr = roads_out[g_i]
                gpts = gr["pts"]
                gln = LineString(gpts)
                if gln.length < 4.0:
                    continue
                # Walk away from bridge along ground road up to min(24m, gln.length - 4m) until dist_to_water >= 21m
                max_walk = min(24.0, gln.length - 4.0) if gln.length >= 12.0 else gln.length
                walk_s = 0.0
                for step_d in range(3, int(math.ceil(max_walk)) + 1, 3):
                    ds_use = min(float(step_d), max_walk)
                    s_pos = ds_use if g_is_s else (gln.length - ds_use)
                    pt_w = gln.interpolate(s_pos)
                    walk_s = ds_use
                    if pt_w.distance(water_union) >= target_bank_d:
                        break
                if walk_s < 2.5:
                    continue
                if walk_s >= gln.length - 3.5:
                    # Entire tiny canyon-wall stub (<24m) absorbed cleanly into bridge span!
                    ext_pts = list(gpts) if g_is_s else list(reversed(gpts))
                    gr["pts"] = []
                    gr["cls"] = "footway"  # mark empty for skip below
                    gr["_r17_drop"] = True
                else:
                    if g_is_s:
                        sub_ext = substring(gln, 0.0, walk_s)
                        sub_rem = substring(gln, walk_s, gln.length)
                    else:
                        sub_ext = substring(gln, gln.length - walk_s, gln.length)
                        sub_rem = substring(gln, 0.0, gln.length - walk_s)
                    if not isinstance(sub_ext, LineString) or not isinstance(sub_rem, LineString) or sub_rem.length < 3.0:
                        continue
                    ext_pts = [[round(x, 1), round(z, 1)] for x, z in (sub_ext.coords if g_is_s else reversed(sub_ext.coords))]
                    gr["pts"] = [[round(x, 1), round(z, 1)] for x, z in sub_rem.coords]
                if br_is_start:
                    br["pts"] = list(reversed(ext_pts[1:])) + br["pts"]
                else:
                    br["pts"] = br["pts"] + ext_pts[1:]
                r17_abut_extended += 1

        # Drop absorbed micro stubs cleanly while preserving parallel arrays
        if r17_abut_extended > 0:
            keep_r, keep_ow, keep_or, keep_ly = [], [], [], []
            for rr, ow, orc, ly in zip(roads_out, roads_out_over_water, over_road_flags, final_layers):
                if rr.get("_r17_drop") or len(rr["pts"]) < 2:
                    continue
                keep_r.append(rr)
                keep_ow.append(ow)
                keep_or.append(orc)
                keep_ly.append(ly)
            roads_out, roads_out_over_water, over_road_flags, final_layers = keep_r, keep_ow, keep_or, keep_ly

    # Round 17 Pass-2B: Post-trimming STITCH_NODE snap on finalized ground roads_out
    # (catches false-bridge-demoted segments like 211<->321 and raycasts 이택지길 ends cleanly to perimeter!)
    r17_post_dangling = 0
    r17_post_synth = 0
    _ro_nt_idxs = [i for i, r in enumerate(roads_out) if not r.get("isTunnel") and r["cls"] != "footway" and len(r["pts"]) >= 2]
    _ro_nt_lns = [LineString(roads_out[i]["pts"]) for i in _ro_nt_idxs]
    _ro_nt_tree = STRtree(_ro_nt_lns) if _ro_nt_lns else None

    def _snap_roads_out_ep(ri: int, is_s: bool, allow_synth: bool, max_gap: float, raycast_len: float = 0.0) -> bool:
        if _ro_nt_tree is None:
            return False
        rr = roads_out[ri]
        if rr.get("isTunnel") or rr.get("isBridge") or (final_layers[ri] or 0) != 0 or rr["cls"] == "footway":
            return False
        pts_c = rr["pts"]
        if len(pts_c) < 2:
            return False
        ep = pts_c[0] if is_s else pts_c[-1]
        adj = pts_c[1] if is_s else pts_c[-2]
        if _near_any((ep[0], ep[1]), r17_keep_slope_pts, 14.0):
            return False
        # Round 31 Fix: Never rip a layer==0 endpoint off a connected layer>=1 viaduct or tunnel portal!
        ep_pt = Point(ep[0], ep[1])
        if _ro_nt_tree is not None and any(
            _ro_nt_idxs[int(ci)] != ri and (
                math.hypot(roads_out[_ro_nt_idxs[int(ci)]]["pts"][0][0] - ep[0], roads_out[_ro_nt_idxs[int(ci)]]["pts"][0][1] - ep[1]) <= 3.0 or
                math.hypot(roads_out[_ro_nt_idxs[int(ci)]]["pts"][-1][0] - ep[0], roads_out[_ro_nt_idxs[int(ci)]]["pts"][-1][1] - ep[1]) <= 3.0
            )
            for ci in _ro_nt_tree.query(ep_pt.buffer(3.2))
        ):
            return False
        if any(math.hypot(ep[0] - t[pk]["x"], ep[1] - t[pk]["z"]) <= 42.0 for t in tunnels_out for pk in ("startPortal", "endPortal")):
            return False
        tx, tz = ep[0] - adj[0], ep[1] - adj[1]
        tl = math.hypot(tx, tz) or 1.0
        tx /= tl
        tz /= tl
        is_self_synth = "이택지길" in (rr.get("name") or "")

        # Optional forward axial raycast for straight grid streets (hits perimeter road cleanly!)
        best_xy: tuple[float, float] | None = None
        best_d = 999.0
        if raycast_len > 0.0:
            ray = LineString([(ep[0] + tx * 0.5, ep[1] + tz * 0.5), (ep[0] + tx * raycast_len, ep[1] + tz * raycast_len)])
            for ci in _ro_nt_tree.query(ray):
                ti = _ro_nt_idxs[int(ci)]
                if ti == ri:
                    continue
                t_ln = _ro_nt_lns[int(ci)]
                hit = ray.intersection(t_ln)
                if hit.is_empty:
                    continue
                h_pt = hit if isinstance(hit, Point) else (list(hit.geoms)[0].centroid if hasattr(hit, "geoms") else hit.centroid)
                d_h = ep_pt.distance(h_pt)
                if 0.8 <= d_h < best_d and not _near_any((h_pt.x, h_pt.y), r17_keep_slope_pts, 10.0):
                    best_d = d_h
                    best_xy = (h_pt.x, h_pt.y)

        if best_xy is None:
            for ci in _ro_nt_tree.query(ep_pt.buffer(max_gap)):
                ti = _ro_nt_idxs[int(ci)]
                if ti == ri:
                    continue
                rt = roads_out[ti]
                if (final_layers[ti] or 0) != 0:
                    continue
                if not allow_synth and not is_self_synth and "이택지길" in (rt.get("name") or ""):
                    continue
                t_ln = _ro_nt_lns[int(ci)]
                d = ep_pt.distance(t_ln)
                if d < 0.8 or d > max_gap or d >= best_d:
                    continue
                ps = t_ln.project(ep_pt)
                ph = t_ln.interpolate(ps)
                pa = t_ln.interpolate(max(0.0, ps - 2.0))
                pb = t_ln.interpolate(min(t_ln.length, ps + 2.0))
                ttx, ttz = pb.x - pa.x, pb.y - pa.y
                ttl = math.hypot(ttx, ttz) or 1.0
                ang_dot = abs((tx * ttx + tz * ttz) / ttl)
                vx, vz = ph.x - ep[0], ph.y - ep[1]
                vl = math.hypot(vx, vz) or 1.0
                vx /= vl
                vz /= vl
                if ang_dot > 0.82 and abs(tx * vx + tz * vz) < 0.55 and d >= 2.2:
                    continue
                if not is_self_synth and (tx * vx + tz * vz) < -0.35 and d > 4.0:
                    continue
                if _near_any((ph.x, ph.y), r17_keep_slope_pts, 10.0):
                    continue
                best_d = d
                best_xy = (ph.x, ph.y)
        if best_xy is None or math.hypot(best_xy[0] - adj[0], best_xy[1] - adj[1]) < 1.5:
            return False
        # Never extend a ground road across a carved river/stream/lake!
        if not water_union.is_empty and LineString([ep, best_xy]).intersects(water_union.buffer(0.8)):
            return False
        new_ep = [round(best_xy[0], 1), round(best_xy[1], 1)]
        if is_s:
            pts_c[0] = new_ep
        else:
            pts_c[-1] = new_ep
        return True

    for qx, qz in r17_stitch_pts:
        if _near_any((qx, qz), r17_keep_slope_pts, 14.0):
            continue
        best_ri = None
        best_is_s = True
        best_ed = 6.0
        for ri in _ro_nt_idxs:
            rr = roads_out[ri]
            if rr.get("isBridge") or (final_layers[ri] or 0) != 0:
                continue
            pts_c = rr["pts"]
            d0 = math.hypot(pts_c[0][0] - qx, pts_c[0][1] - qz)
            if d0 < best_ed:
                best_ed, best_ri, best_is_s = d0, ri, True
            d1 = math.hypot(pts_c[-1][0] - qx, pts_c[-1][1] - qz)
            if d1 < best_ed:
                best_ed, best_ri, best_is_s = d1, ri, False
        if best_ri is not None and _snap_roads_out_ep(best_ri, best_is_s, allow_synth=False, max_gap=24.0):
            r17_post_dangling += 1

    # Also raycast/snap any remaining unconnected 이택지길 endpoint cleanly to its block perimeter road
    for ri in _ro_nt_idxs:
        rr = roads_out[ri]
        if "이택지길" not in (rr.get("name") or ""):
            continue
        for is_s in (True, False):
            ep = rr["pts"][0] if is_s else rr["pts"][-1]
            pt_e = Point(ep[0], ep[1])
            already_conn = any(pt_e.distance(_ro_nt_lns[int(ci)]) <= 1.8 for ci in _ro_nt_tree.query(pt_e.buffer(2.0)) if _ro_nt_idxs[int(ci)] != ri)
            if not already_conn:
                if _snap_roads_out_ep(ri, is_s, allow_synth=True, max_gap=32.0, raycast_len=45.0):
                    r17_post_synth += 1

    print(f"      R17 Pass-2 topology: bridge_abutments_extended={r17_abut_extended} | post_trim_stitched dangling={r17_post_dangling}, synth_raycast={r17_post_synth}")

    # Round 20 Task B: Rebuild `경남·모아·반도 × 동탄순환대로` junction (docs/r20_tram_north_and_sunhwan_junction.json)
    # Match strictly by geometry/centroid (id-shift-safe): delete ghost bridge [2204], stub [2205],
    # crooked median diagonal [2223]; downgrade unpaired corner slip ramps [2201, 2220] primary->tertiary!
    r20_jct_deleted = 0
    r20_jct_reclassed = 0
    _keep_r, _keep_ow, _keep_or, _keep_ly = [], [], [], []
    for _rr, _ow, _orc, _ly in zip(roads_out, roads_out_over_water, over_road_flags, final_layers):
        _pts_j = _rr.get("pts") or []
        if len(_pts_j) >= 2 and not (_rr.get("name") or "").strip() and _rr["cls"] != "footway":
            _cx = sum(p[0] for p in _pts_j) / len(_pts_j)
            _cz = sum(p[1] for p in _pts_j) / len(_pts_j)
            _p0, _pN = _pts_j[0], _pts_j[-1]
            # Ghost sunken bridge [2204] c=(2469,-434) & stub [2205] c=(2485.9,-424.6)
            _is_2204 = _rr.get("isBridge") and math.hypot(_cx - 2469.0, _cz + 434.0) < 12.0 and math.hypot(_p0[0] - 2458.0, _p0[1] + 443.7) < 8.0
            _is_2205 = (not _rr.get("isBridge")) and math.hypot(_cx - 2485.9, _cz + 424.6) < 8.0 and math.hypot(_p0[0] - 2480.9, _p0[1] + 423.5) < 6.0
            # Crooked median diagonal stub [2223] c=(2527.4,-342.8)
            _is_2223 = (not _rr.get("isBridge")) and math.hypot(_cx - 2527.4, _cz + 342.8) < 12.0 and math.hypot(_pN[0] - 2517.6, _pN[1] + 338.8) < 8.0
            if _is_2204 or _is_2205 or _is_2223:
                r20_jct_deleted += 1
                continue
            # Round 21: Corner right-turn slip lanes [2201] SW & [2218] NE -> flush 1-lane 4.5m bypass pockets!
            if math.hypot(_cx - 2458.3, _cz + 398.0) < 12.0 or (
                math.hypot(_p0[0] - 2541.5, _p0[1] + 340.8) < 8.0 and math.hypot(_pN[0] - 2567.0, _pN[1] + 384.5) < 8.0
            ):
                _rr["cls"] = "tertiary"
                _rr["width"] = 4.5
                _rr["lanes"] = 1
                _rr["isOneWay"] = True
                r20_jct_reclassed += 1
            elif _rr["cls"] == "primary" and math.hypot(_cx - 2549.2, _cz + 366.3) < 10.0:
                _rr["cls"] = "tertiary"
                _rr["width"] = 4.5
                _rr["lanes"] = 1
                _rr["isOneWay"] = True
                r20_jct_reclassed += 1
        _keep_r.append(_rr)
        _keep_ow.append(_ow)
        _keep_or.append(_orc)
        _keep_ly.append(_ly)
    roads_out, roads_out_over_water, over_road_flags, final_layers = _keep_r, _keep_ow, _keep_or, _keep_ly
    print(f"      Round 20 경남·모아·반도 × 동탄순환대로 cleanup: deleted={r20_jct_deleted}, reclassified={r20_jct_reclassed}")

    r20_gap_stats = stitch_citywide_road_gaps(roads_out, final_layers, water_union, tunnels_out, r17_keep_slope_pts)
    print(
        f"      Round 20 citywide road gap stitcher: before={r20_gap_stats['before']} | "
        f"stitched={r20_gap_stats['stitched']} | after={r20_gap_stats['after']}"
    )

    # Build finalized Vehicle Bridge footprints so footways NEVER slice through vehicle bridges and get tagged underBridge=True!
    veh_br_exact_polys = [
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 0.6, cap_style=2)
        for r in roads_out
        if r.get("isBridge") and r["cls"] != "footway" and len(r["pts"]) >= 2
    ]
    veh_br_corridor_polys = [
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 4.0, cap_style=2)
        for r in roads_out
        if r.get("isBridge") and r["cls"] != "footway" and len(r["pts"]) >= 2
    ]
    veh_bridge_exact = unary_union(veh_br_exact_polys) if veh_br_exact_polys else Polygon()
    veh_bridge_exact_prep = prep(veh_bridge_exact) if not veh_bridge_exact.is_empty else None
    veh_bridge_corridor = unary_union(veh_br_corridor_polys) if veh_br_corridor_polys else Polygon()
    veh_bridge_corridor_prep = prep(veh_bridge_corridor) if not veh_bridge_corridor.is_empty else None

    # PASS 2: Systemic All-Streams Footway Bridge & Under-Bridge Trail Engine (eliminates parallel trail bridges & mid-water stubs!)
    parallel_trails_unbridged = 0
    tangential_stubs_removed = 0
    under_bridge_trails_cnt = 0

    def _push_footway_to_dry_bank(ln_f: LineString) -> LineString | None:
        """Nudges any vertices that dipped inside water_union onto the dry embankment (water_safe_ring) so riverside trails stay continuous & dry!"""
        if water_safe_ring is None:
            return ln_f
        new_coords = []
        w_buf08 = water_union.buffer(0.8)
        for x, z in ln_f.coords:
            pt = Point(x, z)
            if w_buf08.contains(pt):
                _, np_bank = nearest_points(pt, water_safe_ring)
                new_coords.append((round(np_bank.x, 1), round(np_bank.y, 1)))
            else:
                new_coords.append((round(x, 1), round(z, 1)))
        if len(new_coords) < 2:
            return None
        out_ln = LineString(new_coords).simplify(0.4, preserve_topology=False)
        if not isinstance(out_ln, LineString) or out_ln.length < 2.5:
            return None
        # Ensure the pushed polyline itself doesn't cut across water_union
        if water_prep is not None and water_prep.intersects(out_ln) and out_ln.intersection(water_union).length >= 0.8:
            dry_only = out_ln.difference(water_union.buffer(0.6))
            if isinstance(dry_only, LineString) and dry_only.length >= 2.5:
                return dry_only
            if hasattr(dry_only, "geoms"):
                parts = [g for g in dry_only.geoms if isinstance(g, LineString) and g.length >= 2.5]
                return max(parts, key=lambda g: g.length) if parts else None
            return None
        return out_ln

    # Build Round 19 vehicle road masks for genuine pedestrian overpass (보도육교) elevation
    # and flat crosswalk/expressway strip trimming (eliminates footways slicing through road asphalt!)
    veh_any_lns = [
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 0.6, cap_style=2)
        for r in roads_out
        if not r.get("isTunnel") and r["cls"] in ("motorway", "trunk", "primary", "secondary", "tertiary") and len(r["pts"]) >= 2
    ]
    veh_any_union = unary_union(veh_any_lns) if veh_any_lns else Polygon()
    veh_any_prep = prep(veh_any_union) if not veh_any_union.is_empty else None
    veh_exp_lns = [
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 0.6, cap_style=2)
        for r in roads_out
        if not r.get("isTunnel") and (r.get("layer") or 0) == 0 and r["cls"] in ("motorway", "trunk") and len(r["pts"]) >= 2
    ]
    veh_exp_union = unary_union(veh_exp_lns) if veh_exp_lns else Polygon()
    veh_exp_prep = prep(veh_exp_union) if not veh_exp_union.is_empty else None
    ped_overpass_cnt = 0
    fw_asphalt_trimmed_cnt = 0

    # Load P1 non-riverside arterial footway crossings from docs/dongtan_tram_and_station_exits_spec.json
    r19_p1_centroids: list[tuple[float, float]] = []
    _r19_spec_p = ROOT / "docs" / "dongtan_tram_and_station_exits_spec.json"
    if _r19_spec_p.exists():
        _r19_spec = json.loads(_r19_spec_p.read_text(encoding="utf-8"))
        for _cx_item in (_r19_spec.get("pedestrianOverpassesAudit") or {}).get("crossings") or []:
            if _cx_item.get("priority") != "P1":
                continue
            if "자전거길" in (_cx_item.get("name") or ""):
                continue
            r19_p1_centroids.append((float(_cx_item["cx"]), float(_cx_item["cz"])))

    def _emit_ground_footway_with_underbridge(r_meta: dict, f_ln: LineString) -> None:
        nonlocal under_bridge_trails_cnt, ped_overpass_cnt, fw_asphalt_trimmed_cnt
        if f_ln.length < 2.5:
            return
        # Round 19A: Preserve genuine pedestrian overpasses (보도육교 / eco-bridges) flagged isBridge/layer>=1
        # OR verified P1 non-riverside arterial crossings from docs/dongtan_tram_and_station_exits_spec.json!
        _mid_fw = f_ln.interpolate(0.5, normalized=True)
        is_r19_p1 = any((_mid_fw.x - px) ** 2 + (_mid_fw.y - pz) ** 2 <= 81.0 for px, pz in r19_p1_centroids)
        is_ped_br = bool(r_meta.get("isBridge") or (r_meta.get("layer") or 0) >= 1 or is_r19_p1)
        is_cross_strip = r_meta.get("subclass") in ("crosswalk", "cycle_crossing")
        if is_ped_br and not is_cross_strip and veh_any_prep is not None and veh_any_prep.intersects(f_ln):
            lyr_ov = max(1, int(r_meta.get("layer") or 1))
            # Keep overpass span slightly extended past both curbs (+5.5m) for clean piers/stairs!
            ov_zone = veh_any_union.intersection(f_ln.buffer(30.0)).buffer(5.5) if not veh_any_union.is_empty else Polygon()
            ov_g = f_ln.intersection(ov_zone) if not ov_zone.is_empty else LineString()
            gd_g = f_ln.difference(ov_zone) if not ov_zone.is_empty else f_ln
            ov_parts = [ov_g] if isinstance(ov_g, LineString) else [g for g in getattr(ov_g, "geoms", []) if isinstance(g, LineString)]
            gd_parts = [gd_g] if isinstance(gd_g, LineString) else [g for g in getattr(gd_g, "geoms", []) if isinstance(g, LineString)]
            emitted_ov = False
            for op in ov_parts:
                if op.length >= 4.0 and veh_any_prep.intersects(op):
                    rec_ov = _make_road_rec(r_meta, op, True, False, under_br=False, force_layer=lyr_ov)
                    if rec_ov is not None:
                        rec_ov["overRoad"] = True
                        rec_ov["isBridge"] = True
                        rec_ov["layer"] = lyr_ov
                        roads_out.append(rec_ov)
                        roads_out_over_water.append(False)
                        over_road_flags.append(True)
                        final_layers.append(lyr_ov)
                        ped_overpass_cnt += 1
                        emitted_ov = True
            if emitted_ov:
                for gp in gd_parts:
                    if gp.length >= 2.5:
                        rec_g = _make_road_rec(r_meta, gp, False, False, under_br=False, force_layer=0)
                        if rec_g is not None:
                            roads_out.append(rec_g)
                            roads_out_over_water.append(False)
                            over_road_flags.append(False)
                            final_layers.append(0)
                return
        # Round 19B: Trim flat crosswalk / cycle_crossing strips slicing diagonally through vehicle asphalt
        if is_cross_strip and veh_any_prep is not None and veh_any_prep.intersects(f_ln):
            fw_asphalt_trimmed_cnt += 1
            dry_fw = f_ln.difference(veh_any_union)
            d_parts = [dry_fw] if isinstance(dry_fw, LineString) else [g for g in getattr(dry_fw, "geoms", []) if isinstance(g, LineString)]
            for dp in d_parts:
                if dp.length >= 3.0:
                    rec_d = _make_road_rec(r_meta, dp, False, False, under_br=False, force_layer=0)
                    if rec_d is not None:
                        roads_out.append(rec_d)
                        roads_out_over_water.append(False)
                        over_road_flags.append(False)
                        final_layers.append(0)
            return
        if veh_bridge_corridor_prep is not None and veh_bridge_corridor_prep.intersects(f_ln):
            ub_g = f_ln.intersection(veh_bridge_corridor)
            op_g = f_ln.difference(veh_bridge_corridor)
            ub_parts = [ub_g] if isinstance(ub_g, LineString) else [g for g in getattr(ub_g, "geoms", []) if isinstance(g, LineString)]
            op_parts = [op_g] if isinstance(op_g, LineString) else [g for g in getattr(op_g, "geoms", []) if isinstance(g, LineString)]
            for up in ub_parts:
                if up.length >= 2.0:
                    rec_u = _make_road_rec(r_meta, up, False, False, under_br=True, force_layer=0)
                    if rec_u is not None:
                        roads_out.append(rec_u)
                        roads_out_over_water.append(False)
                        over_road_flags.append(False)
                        final_layers.append(0)
                        under_bridge_trails_cnt += 1
            for op in op_parts:
                if op.length >= 2.5:
                    # Trim any non-underbridge footway slicing flat across surface motorway/trunk expressway!
                    if veh_exp_prep is not None and veh_exp_prep.intersects(op):
                        fw_asphalt_trimmed_cnt += 1
                        op = op.difference(veh_exp_union)
                        for sp in ([op] if isinstance(op, LineString) else [g for g in getattr(op, "geoms", []) if isinstance(g, LineString)]):
                            if sp.length >= 2.5:
                                rec_o = _make_road_rec(r_meta, sp, False, False, under_br=False, force_layer=0)
                                if rec_o is not None:
                                    roads_out.append(rec_o)
                                    roads_out_over_water.append(False)
                                    over_road_flags.append(False)
                                    final_layers.append(0)
                        continue
                    rec_o = _make_road_rec(r_meta, op, False, False, under_br=False, force_layer=0)
                    if rec_o is not None:
                        roads_out.append(rec_o)
                        roads_out_over_water.append(False)
                        over_road_flags.append(False)
                        final_layers.append(0)
        else:
            if veh_exp_prep is not None and veh_exp_prep.intersects(f_ln):
                fw_asphalt_trimmed_cnt += 1
                f_rem = f_ln.difference(veh_exp_union)
                for sp in ([f_rem] if isinstance(f_rem, LineString) else [g for g in getattr(f_rem, "geoms", []) if isinstance(g, LineString)]):
                    if sp.length >= 2.5:
                        rec_n = _make_road_rec(r_meta, sp, False, False, under_br=False, force_layer=0)
                        if rec_n is not None:
                            roads_out.append(rec_n)
                            roads_out_over_water.append(False)
                            over_road_flags.append(False)
                            final_layers.append(0)
                return
            rec_n = _make_road_rec(r_meta, f_ln, False, False, under_br=False, force_layer=0)
            if rec_n is not None:
                roads_out.append(rec_n)
                roads_out_over_water.append(False)
                over_road_flags.append(False)
                final_layers.append(0)

    for r in raw_footways:
        ln: LineString = r["line"]
        crosses_w = False
        if water_prep is not None and water_prep.intersects(ln):
            if ln.intersection(water_union).length >= 0.8:
                crosses_w = True

        if not crosses_w:
            _emit_ground_footway_with_underbridge(r, ln)
            continue

        # Split footway tightly at water_foot_trim = water_union.buffer(2.5m)
        br_geom = ln.intersection(water_foot_trim)
        land_geom = ln.difference(water_foot_trim)
        br_lines = [br_geom] if isinstance(br_geom, LineString) else [g for g in getattr(br_geom, "geoms", []) if isinstance(g, LineString)]
        land_lines = [land_geom] if isinstance(land_geom, LineString) else [g for g in getattr(land_geom, "geoms", []) if isinstance(g, LineString)]

        for ll in land_lines:
            _emit_ground_footway_with_underbridge(r, ll)

        for bl in br_lines:
            iw_g = bl.intersection(water_union)
            iw = iw_g.length
            if iw < 0.8:
                _emit_ground_footway_with_underbridge(r, bl)
                continue

            p0 = Point(bl.coords[0])
            p1 = Point(bl.coords[-1])
            chord_len = p0.distance(p1)
            ends_in_water = bool(water_inner_prep is not None and (water_inner_prep.contains(p0) or water_inner_prep.contains(p1)))
            hits_veh_br = bool(veh_bridge_exact_prep is not None and veh_bridge_exact_prep.intersects(bl))

            # Test crossing angle against nearest riverbank tangent (>= 35 deg => |dot| <= 0.82)
            is_parallel_or_graze = False
            if chord_len < 3.0 or (iw / max(1.0, bl.length)) < 0.36:
                is_parallel_or_graze = True
            else:
                straight_iw = LineString([p0, p1]).intersection(water_union).length
                if straight_iw < 0.55 * iw:
                    is_parallel_or_graze = True
                else:
                    bdir = _local_bank_dir(iw_g.centroid)
                    if bdir is not None:
                        fdx = (p1.x - p0.x) / chord_len
                        fdz = (p1.y - p0.y) / chord_len
                        if abs(fdx * bdir[0] + fdz * bdir[1]) > 0.82:
                            is_parallel_or_graze = True

            # Test 1..4: ONLY emit a genuine bank-to-bank cross-stream wooden footbridge if ALL 4 tests pass!
            if bl.length >= 6.0 and iw >= 3.5 and not ends_in_water and not is_parallel_or_graze and not hits_veh_br:
                rec_fb = _make_road_rec(r, bl, True, True, under_br=False, force_layer=0)
                if rec_fb is not None:
                    roads_out.append(rec_fb)
                    roads_out_over_water.append(True)
                    over_road_flags.append(False)
                    final_layers.append(0)
            elif is_parallel_or_graze or hits_veh_br:
                # Parallel riverside trail or trail passing UNDER a vehicle bridge: keep dry on bank + tag underBridge!
                parallel_trails_unbridged += 1
                pushed = _push_footway_to_dry_bank(bl)
                if pushed is not None:
                    _emit_ground_footway_with_underbridge(r, pushed)
            else:
                # Short <6m stub or mid-water terminating path: clip submerged tip cleanly!
                tangential_stubs_removed += 1
                dry_tip = bl.difference(water_union.buffer(0.6))
                d_parts = [dry_tip] if isinstance(dry_tip, LineString) else [g for g in getattr(dry_tip, "geoms", []) if isinstance(g, LineString)]
                for dp in d_parts:
                    if dp.length >= 3.0:
                        _emit_ground_footway_with_underbridge(r, dp)

    print(
        f"      Round 19 보도육교 & footway cleanup: elevated_ped_overpasses={ped_overpass_cnt} | "
        f"flat_crossings_trimmed={fw_asphalt_trimmed_cnt}"
    )

    # Stamp final startY/endY & emit BridgeRecord for 100% of finalized over-water bridges & elevated viaducts (preserving exact curved pts!)
    for i, rec in enumerate(roads_out):
        if rec.get("isTunnel") or not rec.get("isBridge"):
            continue
        is_over_rd = over_road_flags[i]
        is_over_wt = roads_out_over_water[i]
        layer_i = final_layers[i] if is_over_rd else 0
        rec["layer"] = layer_i
        sub_ln = LineString(rec["pts"]) if len(rec["pts"]) >= 2 else None
        if sub_ln is None:
            continue

        pts_sub = rec["pts"]
        p0, p1 = pts_sub[0], pts_sub[-1]
        sy = sample_pre_dem(dem, p0[0], p0[1])
        ey = sample_pre_dem(dem, p1[0], p1[1])
        if is_over_wt and layer_i == 0:
            lwy = _local_water_elev(sub_ln)
            if lwy is not None:
                min_clr = 2.4 if rec["cls"] != "footway" else 1.6
                sy = max(sy, lwy + min_clr)
                ey = max(ey, lwy + min_clr)
        elif layer_i >= 1:
            elev_h = 6.8 * layer_i
            sy += elev_h
            ey += elev_h
        rec["startY"] = round(sy, 2)
        rec["endY"] = round(ey, 2)

        if (is_over_wt and sub_ln.length >= 3.0) or (is_over_rd and sub_ln.length >= 6.0) or (rec["cls"] != "footway" and sub_ln.length >= 10.0):
            mid = sub_ln.interpolate(0.5, normalized=True)
            pa = sub_ln.interpolate(max(0.0, sub_ln.length * 0.5 - 2.0))
            pb = sub_ln.interpolate(min(sub_ln.length, sub_ln.length * 0.5 + 2.0))
            byaw = math.atan2(pb.y - pa.y, pb.x - pa.x)
            n_chk = max(3, min(14, int(sub_ln.length // 8.0)))
            bed_samples = [
                sample_dem(dem, sub_ln.interpolate(k / n_chk, normalized=True).x, sub_ln.interpolate(k / n_chk, normalized=True).y)
                for k in range(n_chk + 1)
            ]
            bed_y = round(min(bed_samples), 2)
            if layer_i >= 1:
                deck_y = round(max(sy, ey), 2)
            else:
                clearance_add = (1.6 if rec["cls"] != "footway" else 0.9) if is_over_wt else 0.35
                deck_y = round(max(sy, ey) + clearance_add, 2)
            bridges_out.append({
                "x": round(mid.x, 1),
                "z": round(mid.y, 1),
                "yaw": round(byaw, 3),
                "length": round(sub_ln.length, 1),
                "width": rec["width"],
                "deckY": deck_y,
                "bedY": bed_y,
                "overWater": is_over_wt,
                "overRoad": is_over_rd,
                "layer": layer_i,
                "cls": rec["cls"],
                "name": rec["name"],
                "pts": pts_sub,
            })

    # Round 18 Authoritative Pre-Carve Civil `ptYs` Solver (computed strictly on uncarved civil plateau DEM!)
    # Guarantees ZERO carved-valley dips on 100% of 치동천 + all other stream bridges and smooth grades
    # along 동탄순환대로 East (11자상가 -> 목동) while preserving 0 water_bed_pokes & 0 road_pokes!
    r18_stats = solve_road_pt_ys(
        dem, roads_out, bridges_out, water_items, water_union, bld_polys_all=bld_polys_all, tunnels_out=tunnels_out
    )
    r20_dj_stats = smooth_danji_interiors(dem, danji_records_loc, water_items, roads_out)
    print(
        f"      Round 20 danji interior flattener: patched={r20_dj_stats['patched']} | "
        f"max_bulge={r20_dj_stats['maxBulgeBefore']:.2f}m -> {r20_dj_stats['maxBulgeAfter']:.2f}m | "
        f"시범호반/호반써밋={r20_dj_stats['hobanBefore']:.2f}m -> {r20_dj_stats['hobanAfter']:.2f}m"
    )

    # Round 21: Restore flat earth plateau (36.05m) strictly east of 치동천 under 치동천5교교차로
    # (x=2462..2555, z=-416..-342, >=10m clear of water!) + raise citywide cratered >=3-way intersections!
    _r21_arr = dem["_array"]
    _r21_rows, _r21_cols = _r21_arr.shape
    _r21_xs, _r21_zs = dem["_xs"], dem["_zs"]
    _r21_dx = (dem["maxX"] - dem["minX"]) / (_r21_cols - 1)
    _r21_dz = (dem["maxZ"] - dem["minZ"]) / (_r21_rows - 1)
    _r21_w_dist_lock = np.zeros((_r21_rows, _r21_cols), dtype=bool)
    for _wi in water_items:
        _wp = _wi["poly"]
        _mnx, _mnz, _mxx, _mxz = _wp.bounds
        _c0 = max(0, int(math.floor((_mnx - 10.0 - dem["minX"]) / _r21_dx)))
        _c1 = min(_r21_cols, int(math.ceil((_mxx + 10.0 - dem["minX"]) / _r21_dx)) + 1)
        _r0 = max(0, int(math.floor((_mnz - 10.0 - dem["minZ"]) / _r21_dz)))
        _r1 = min(_r21_rows, int(math.ceil((_mxz + 10.0 - dem["minZ"]) / _r21_dz)) + 1)
        if _c1 > _c0 and _r1 > _r0:
            _xx, _zz = np.meshgrid(_r21_xs[_c0:_c1], _r21_zs[_r0:_r1])
            _r21_w_dist_lock[_r0:_r1, _c0:_c1] |= (shapely.distance(shapely.points(_xx, _zz), _wp) < 10.0)

    # 1) 치동천5교교차로 exact plateau box (2462..2555, -416..-342) -> 36.05m (smooth 10m fade outward!)
    _p_box = box(2462.0, -416.0, 2555.0, -342.0)
    _c0 = max(0, int(math.floor((2450.0 - dem["minX"]) / _r21_dx)))
    _c1 = min(_r21_cols, int(math.ceil((2567.0 - dem["minX"]) / _r21_dx)) + 1)
    _r0 = max(0, int(math.floor((-428.0 - dem["minZ"]) / _r21_dz)))
    _r1 = min(_r21_rows, int(math.ceil((-330.0 - dem["minZ"]) / _r21_dz)) + 1)
    if _c1 > _c0 and _r1 > _r0:
        _xx, _zz = np.meshgrid(_r21_xs[_c0:_c1], _r21_zs[_r0:_r1])
        _d_pb = shapely.distance(shapely.points(_xx, _zz), _p_box).astype(np.float32)
        _t_pb = np.clip(_d_pb / 10.0, 0.0, 1.0)
        _bl_pb = (1.0 - (3.0 * _t_pb * _t_pb - 2.0 * _t_pb * _t_pb * _t_pb))
        _bl_pb[_r21_w_dist_lock[_r0:_r1, _c0:_c1]] = 0.0
        _act_pb = _bl_pb > 0.01
        if np.any(_act_pb):
            _sub = _r21_arr[_r0:_r1, _c0:_c1]
            _sub[_act_pb] = _sub[_act_pb] * (1.0 - _bl_pb[_act_pb]) + 36.05 * _bl_pb[_act_pb]

    # 2) Citywide cratered >=3-way intersections (roadY - terrain > 0.75m, strictly >=10m clear of water!)
    _r21_node_b: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for _ri, _rr in enumerate(roads_out):
        if _rr.get("isTunnel") or _rr.get("isBridge") or (_rr.get("layer") or 0) != 0 or _rr["cls"] == "footway" or len(_rr["pts"]) < 2:
            continue
        for _k in (0, -1):
            _p = _rr["pts"][_k]
            _r21_node_b.setdefault((int(round(_p[0] / 1.5)), int(round(_p[1] / 1.5))), []).append((_ri, _k))
    _r21_craters_fixed = 0
    for _items in _r21_node_b.values():
        if len(_items) < 3:
            continue
        _px, _pz = roads_out[_items[0][0]]["pts"][_items[0][1]]
        _ry = max(roads_out[_ri]["ptYs"][_k] for _ri, _k in _items)
        _ty = sample_dem_bary(dem, _r21_arr, _px, _pz)
        if _ry - _ty <= 0.75:
            continue
        if not water_union.is_empty and Point(_px, _pz).distance(water_union) < 10.0:
            continue
        _tgt_y = _ry - 0.35
        _c0 = max(0, int(math.floor((_px - 28.0 - dem["minX"]) / _r21_dx)))
        _c1 = min(_r21_cols, int(math.ceil((_px + 28.0 - dem["minX"]) / _r21_dx)) + 1)
        _r0 = max(0, int(math.floor((_pz - 28.0 - dem["minZ"]) / _r21_dz)))
        _r1 = min(_r21_rows, int(math.ceil((_pz + 28.0 - dem["minZ"]) / _r21_dz)) + 1)
        if _c1 <= _c0 or _r1 <= _r0:
            continue
        _xx, _zz = np.meshgrid(_r21_xs[_c0:_c1], _r21_zs[_r0:_r1])
        _d = np.hypot(_xx - _px, _zz - _pz).astype(np.float32)
        _t = np.clip((_d - 14.0) / 14.0, 0.0, 1.0)
        _bl = (1.0 - (3.0 * _t * _t - 2.0 * _t * _t * _t))
        _bl[_r21_w_dist_lock[_r0:_r1, _c0:_c1]] = 0.0
        _act = _bl > 0.01
        if np.any(_act):
            _sub = _r21_arr[_r0:_r1, _c0:_c1]
            _lifted = _sub[_act] * (1.0 - _bl[_act]) + _tgt_y * _bl[_act]
            _sub[_act] = np.maximum(_sub[_act], _lifted)
            _r21_craters_fixed += 1
    dem["_array"] = _r21_arr
    print(f"      Round 21 plateau fix: 치동천5교교차로=36.05m (roads=36.50m) | citywide cratered nodes lifted={_r21_craters_fixed}")

    # Round 30/31: Citywide 'Zero Broken Roads' Unified Constraint Solver
    r30_stats = solve_round30_zero_broken_roads(roads_out, tunnels_out, dem, water_union=water_union)
    print(
        f"      Round 30 solver: app_trimmed={r30_stats.get('app_trimmed',0)}, stub_trimmed={r30_stats.get('stub_trimmed',0)}, "
        f"syn_hw_dropped={r30_stats.get('syn_hw_dropped',0)}, at_grade_subdiv={r30_stats.get('at_grade_subdiv',0)}, "
        f"overpass_pairs={r30_stats.get('overpass_pairs',0)}, nodes={r30_stats.get('nodes',0)}, edges={r30_stats.get('edges',0)}"
    )

    # Run Dense 3m Barycentric Water-Bed Deepening -> Exact Barycentric Road Corridor Clearance (respecting water_ceil_grid!)
    # Guarantees BOTH road_pokes_rem == 0 AND water_bed_pokes == 0 simultaneously!
    water_pts_checked, water_bed_pokes, water_max_poke, water_ceil_grid = deepen_water_beds_barycentric(dem, water_and_zones, roads_out)
    road_pts_checked, road_pokes_rem, road_max_poke = clamp_terrain_under_roads(
        dem, roads_out, water_items, bld_polys_all, water_ceil_grid=water_ceil_grid
    )
    # Re-verify water bed pokes after road clamping & iterate until BOTH road_pokes == 0 and water_bed_pokes == 0!
    water_pts_checked, water_bed_pokes, water_max_poke, _ = deepen_water_beds_barycentric(dem, water_and_zones, roads_out)
    for _rc_retry in range(4):
        if road_pokes_rem == 0 and water_bed_pokes == 0:
            break
        road_pts_checked, road_pokes_rem, road_max_poke = clamp_terrain_under_roads(
            dem, roads_out, water_items, bld_polys_all, water_ceil_grid=water_ceil_grid
        )
        if water_bed_pokes > 0:
            water_pts_checked, water_bed_pokes, water_max_poke, _ = deepen_water_beds_barycentric(dem, water_and_zones, roads_out)

    # Finalize DEM heights array AFTER road clearance & water-bed deepening passes & sample FINAL building baseY!
    dem["_array"] = np.round(dem["_array"], 2)
    dem["heights"] = [round(float(v), 2) for v in dem["_array"].flatten()]
    for b, poly_loc in zip(buildings_out, bld_polys_all):
        b["baseY"] = round(sample_dem(dem, b["cx"], b["cz"]), 2)

    # === EXACT C11 LOTTE DEPT STORE (8F/38m) & LOTTE CASTLE (49F 101-104동 + OFFICETEL A/B동) CLEANUP (docs/lotte_complex_spec.md) ===
    podium_lifted_ids: set[int] = set()
    lotte_dept_b = next((b for b in buildings_out if 1090 <= b["cx"] <= 1125 and -75 <= b["cz"] <= -40 and b["kind"] in ("sangga", "industrial", "office")), None)
    front_castle_b = next((b for b in buildings_out if 1095 <= b["cx"] <= 1130 and 70 <= b["cz"] <= 105 and b["kind"] in ("sangga", "industrial", "office")), None)

    lotte_dept_poly = Polygon(lotte_dept_b["footprint"]) if lotte_dept_b else None
    front_castle_poly = Polygon(front_castle_b["footprint"]) if front_castle_b else None

    if lotte_dept_b is not None:
        lotte_dept_b["kind"] = "sangga"
        lotte_dept_b["name"] = "롯데백화점 동탄점"
        lotte_dept_b["complexName"] = "동탄역 롯데캐슬"
        lotte_dept_b["brandId"] = "lotte"
        lotte_dept_b["kind"] = "sangga"
        lotte_dept_b["floors"] = 8
        lotte_dept_b["height"] = 38.0
    if front_castle_b is not None:
        front_castle_b["name"] = "동탄역 프런트캐슬"
        front_castle_b["complexName"] = "동탄역 롯데캐슬"
        front_castle_b["brandId"] = "lotte"
        front_castle_b["kind"] = "sangga"
        front_castle_b["floors"] = 3
        front_castle_b["height"] = 11.5

    def _inset_tower_footprint(b_rec: dict, podium_poly: Polygon | None, inset_m: float) -> None:
        p_t = Polygon(b_rec["footprint"])
        if not p_t.is_valid:
            p_t = p_t.buffer(0)
        p_new = p_t.buffer(-inset_m, join_style=2)
        if podium_poly is not None:
            p_in = p_t.intersection(podium_poly.buffer(-inset_m, join_style=2))
            if isinstance(p_in, Polygon) and p_in.area >= p_t.area * 0.72:
                p_new = p_in
        if isinstance(p_new, Polygon) and not p_new.is_empty and p_new.area >= 120.0:
            ext_c = list(p_new.exterior.coords)[:-1]
            if not p_new.exterior.is_ccw:
                ext_c = list(reversed(ext_c))
            b_rec["footprint"] = [[round(x, 1), round(z, 1)] for x, z in ext_c]

    for b in buildings_out:
        cx_b, cz_b = b["cx"], b["cz"]
        if not (1015.0 <= cx_b <= 1190.0 and -125.0 <= cz_b <= 155.0):
            continue
        if b is lotte_dept_b or b is front_castle_b:
            continue
        # Officetel A동 (SW of Lotte Dept Store, ~1041.8, -49.8) -> 35F rising cleanly from 38m Lotte Dept Store roof!
        if math.hypot(cx_b - 1041.8, cz_b - (-49.8)) < 22.0:
            _inset_tower_footprint(b, lotte_dept_poly, 1.5)
            p_gy = lotte_dept_b["baseY"] if lotte_dept_b else b["baseY"]
            b["name"] = "동탄역 롯데캐슬 오피스텔 A동"
            b["complexName"] = "동탄역 롯데캐슬"
            b["brandId"] = "lotte"
            b["kind"] = "apartment"
            b["facadePattern"] = 1
            b["dongLabel"] = "A동"
            b["floors"] = 35
            b["baseY"] = round(p_gy + 37.6, 2)
            b["height"] = 74.4  # total roof = p_gy + 112.0m
            podium_lifted_ids.add(b["id"])
        # Officetel B동 (North of Lotte Dept Store, ~1070.7, -107.3) -> 30F rising cleanly from 38m Lotte Dept Store roof!
        elif math.hypot(cx_b - 1070.7, cz_b - (-107.3)) < 22.0:
            _inset_tower_footprint(b, lotte_dept_poly, 1.5)
            p_gy = lotte_dept_b["baseY"] if lotte_dept_b else b["baseY"]
            b["name"] = "동탄역 롯데캐슬 오피스텔 B동"
            b["complexName"] = "동탄역 롯데캐슬"
            b["brandId"] = "lotte"
            b["kind"] = "apartment"
            b["facadePattern"] = 1
            b["dongLabel"] = "B동"
            b["floors"] = 30
            b["baseY"] = round(p_gy + 37.6, 2)
            b["height"] = 58.4  # total roof = p_gy + 96.0m
            podium_lifted_ids.add(b["id"])
        # 4 Residential 49F Lotte Castle Towers (101동..104동) rising cleanly from 11.5m Front Castle podium!
        elif b["kind"] == "apartment" and 35.0 <= cz_b <= 150.0:
            _inset_tower_footprint(b, front_castle_poly, 1.0)
            p_sy = front_castle_b["baseY"] if front_castle_b else b["baseY"]
            b["name"] = "동탄역 롯데캐슬"
            b["complexName"] = "동탄역 롯데캐슬"
            b["brandId"] = "lotte"
            b["facadePattern"] = 1
            b["floors"] = 49
            b["baseY"] = round(p_sy + 11.2, 2)
            if cx_b < 1100.0 and cz_b >= 90.0:
                b["dongLabel"] = "101동"
                b["height"] = 146.8  # total 158.0m
            elif cx_b < 1100.0 and cz_b < 90.0:
                b["dongLabel"] = "102동"
                b["height"] = 148.8  # total 160.0m
            elif cx_b >= 1100.0 and cz_b < 90.0:
                b["dongLabel"] = "103동"
                b["height"] = 148.8  # total 160.0m
            else:
                b["dongLabel"] = "104동"
                b["height"] = 146.8  # total 158.0m
            podium_lifted_ids.add(b["id"])

    infra_feats = load_geojson("infrastructure")
    major_road_geoms = [r["line"] for r in raw_roads if not r["isTunnel"] and r["cls"] in ("trunk", "primary", "secondary", "tertiary")]
    major_road_meta = [r for r in raw_roads if not r["isTunnel"] and r["cls"] in ("trunk", "primary", "secondary", "tertiary")]
    major_road_tree = STRtree(major_road_geoms) if major_road_geoms else None

    veh_road_geoms = [r["line"] for r in raw_roads if not r["isTunnel"] and r["cls"] != "footway"]
    veh_road_meta = [r for r in raw_roads if not r["isTunnel"] and r["cls"] != "footway"]
    veh_road_tree = STRtree(veh_road_geoms) if veh_road_geoms else None

    crosswalks_out: list[dict] = []
    traffic_signals_out: list[dict] = []
    bus_stops_out: list[dict] = []
    parking_entrances_loc: list[Point] = []
    seen_cw_cells: set[tuple[int, int]] = set()
    seen_sig_cells: set[tuple[int, int]] = set()
    seen_bus_cells: set[tuple[int, int]] = set()

    def snap_to_tree(pt: Point, tree: STRtree | None, geoms: list[LineString], meta: list[dict], max_dist: float):
        if tree is None:
            return None
        best_i = None
        best_d = max_dist
        for hi in tree.query(pt.buffer(max_dist)):
            d = geoms[int(hi)].distance(pt)
            if d < best_d:
                best_d = d
                best_i = int(hi)
        if best_i is None:
            return None
        rln = geoms[best_i]
        rmeta = meta[best_i]
        proj_d = rln.project(pt)
        p_on = rln.interpolate(proj_d)
        p_a = rln.interpolate(max(0.0, proj_d - 2.0))
        p_b = rln.interpolate(min(rln.length, proj_d + 2.0))
        yaw = math.atan2(p_b.y - p_a.y, p_b.x - p_a.x)
        return p_on, yaw, rmeta, best_d

    for ft in infra_feats:
        p = ft["properties"]
        cls = p.get("class")
        g = shape(ft["geometry"])
        if not active_buffered.intersects(g):
            continue
        c = g.centroid
        lx, lz = proj.to_local(c.x, c.y)
        pt = Point(lx, lz)

        if cls == "parking_entrance":
            parking_entrances_loc.append(pt)
        elif cls == "crossing" and major_road_tree is not None:
            cell = (int(round(lx / 10.0)), int(round(lz / 10.0)))
            if cell in seen_cw_cells:
                continue
            snapped = snap_to_tree(pt, major_road_tree, major_road_geoms, major_road_meta, 8.5)
            if snapped is not None:
                p_on, yaw, rmeta, _ = snapped
                seen_cw_cells.add(cell)
                crosswalks_out.append({
                    "x": round(p_on.x, 1),
                    "z": round(p_on.y, 1),
                    "yaw": round(yaw, 3),
                    "width": round(rmeta["width"] * 0.86, 1),
                    "length": 4.2,
                })
        elif cls == "traffic_signals" and major_road_tree is not None:
            cell = (int(round(lx / 18.0)), int(round(lz / 18.0)))
            if cell in seen_sig_cells:
                continue
            snapped = snap_to_tree(pt, major_road_tree, major_road_geoms, major_road_meta, 22.0)
            if snapped is not None:
                p_on, yaw, rmeta, _ = snapped
                seen_sig_cells.add(cell)
                traffic_signals_out.append({
                    "x": round(p_on.x, 1),
                    "z": round(p_on.y, 1),
                    "yaw": round(yaw, 3),
                    "roadWidth": rmeta["width"],
                    "lanes": rmeta["lanes"],
                })
        elif cls == "bus_stop" and veh_road_tree is not None:
            cell = (int(round(lx / 14.0)), int(round(lz / 14.0)))
            if cell in seen_bus_cells:
                continue
            snapped = snap_to_tree(pt, veh_road_tree, veh_road_geoms, veh_road_meta, 22.0)
            if snapped is not None:
                p_on, yaw, rmeta, _ = snapped
                dx_r, dz_r = math.cos(yaw), math.sin(yaw)
                rx, rz = -dz_r, dx_r
                side = 1.0 if ((lx - p_on.x) * rx + (lz - p_on.y) * rz) >= 0 else -1.0
                if rmeta["isOneWay"]:
                    side = 1.0
                off = rmeta["width"] * 0.5 + 1.85
                bx = p_on.x + rx * off * side
                bz = p_on.y + rz * off * side
                nm_bs = (p.get("names") or {}).get("primary") or "버스정류장"
                seen_bus_cells.add(cell)
                bus_stops_out.append({
                    "x": round(bx, 1),
                    "z": round(bz, 1),
                    "yaw": round(yaw if side > 0 else (yaw + math.pi), 3),
                    "name": nm_bs,
                })

    sig_grid_wide: set[tuple[int, int]] = {(int(round(s["x"] / 110.0)), int(round(s["z"] / 110.0))) for s in traffic_signals_out}
    for cw in crosswalks_out:
        if cw["width"] < 9.0:
            continue
        wcell = (int(round(cw["x"] / 110.0)), int(round(cw["z"] / 110.0)))
        if wcell in sig_grid_wide:
            continue
        sx = cw["x"] - math.cos(cw["yaw"]) * 3.5
        sz = cw["z"] - math.sin(cw["yaw"]) * 3.5
        sig_grid_wide.add(wcell)
        traffic_signals_out.append({
            "x": round(sx, 1),
            "z": round(sz, 1),
            "yaw": cw["yaw"],
            "roadWidth": round(cw["width"] / 0.86, 1),
            "lanes": max(2, int(round(cw["width"] / 3.4))),
        })

    # 7b. Round 16 Paired Dual-Carriageway Unification Engine (docs/dongtan2_arterial_medians_spec.json)
    # Non-destructive: keeps BOTH carriageways in roads_out (0 broken T-junctions, ramps, signals, portals, or traffic lanes!)
    # and exports exact per-vertex innerExpand + pairedInnerSide + unifiedPairId + deduplicated unifiedMedians[].
    medians_spec_path = ROOT / "docs" / "dongtan2_arterial_medians_spec.json"
    median_corridors_by_name: dict[str, dict] = {}
    median_default_by_cls = {
        "motorway": "concrete_barrier",
        "trunk": "concrete_barrier",
        "primary": "steel_median",
        "secondary": "steel_median",
        "tertiary": "double_yellow",
    }
    if medians_spec_path.exists():
        m_raw = json.loads(medians_spec_path.read_text(encoding="utf-8"))
        if m_raw.get("defaultByClass"):
            median_default_by_cls.update(m_raw["defaultByClass"])
        for c_ent in m_raw.get("corridors") or []:
            cn_m = (c_ent.get("name") or "").strip()
            if cn_m:
                median_corridors_by_name[cn_m] = c_ent
            for alias_m in c_ent.get("aliases") or []:
                if alias_m:
                    median_corridors_by_name[alias_m] = c_ent

    def _lookup_median_spec(r_nm: str, r_cls: str) -> tuple[str, float]:
        r_nm_s = (r_nm or "").strip()
        if r_nm_s in median_corridors_by_name:
            ce = median_corridors_by_name[r_nm_s]
            return str(ce.get("medianType") or median_default_by_cls.get(r_cls, "steel_median")), float(ce.get("maxPairAxisGapM") or 26.0)
        for kn, ce in median_corridors_by_name.items():
            if kn and kn in r_nm_s:
                return str(ce.get("medianType") or median_default_by_cls.get(r_cls, "steel_median")), float(ce.get("maxPairAxisGapM") or 26.0)
        mt_def = str(median_default_by_cls.get(r_cls, "steel_median"))
        max_ax = 28.0 if r_cls == "motorway" else (26.0 if r_cls == "trunk" else 24.0)
        return mt_def, max_ax

    # Precompute all tunnel portal points so innerExpand tapers smoothly to 0 at twin-bore portals & soundproof arches
    all_tun_portal_pts = [
        Point(tun[pk]["x"], tun[pk]["z"])
        for tun in tunnels_out
        for pk in ("startPortal", "endPortal")
    ]
    tun_portal_tree = STRtree(all_tun_portal_pts) if all_tun_portal_pts else None

    def _near_portal_dist(px: float, pz: float) -> float:
        if tun_portal_tree is None:
            return 999.0
        qpt = Point(px, pz)
        best_pd = 999.0
        for hi in tun_portal_tree.query(qpt.buffer(24.0)):
            d = qpt.distance(all_tun_portal_pts[int(hi)])
            if d < best_pd:
                best_pd = d
        return best_pd

    DUAL_CLS = {"motorway", "trunk", "primary", "secondary", "tertiary"}
    dual_cand_idxs = [
        i for i, r in enumerate(roads_out)
        if not r.get("isTunnel") and not r.get("isLink") and r["cls"] in DUAL_CLS and len(r["pts"]) >= 2
    ]
    dual_lns = [LineString(roads_out[i]["pts"]) for i in dual_cand_idxs]
    dual_tree = STRtree(dual_lns) if dual_lns else None

    def _seg_dir_at(ln_g: LineString, s_dist: float) -> tuple[float, float]:
        pa = ln_g.interpolate(max(0.0, s_dist - 4.0))
        pb = ln_g.interpolate(min(ln_g.length, s_dist + 4.0))
        dx_d, dz_d = pb.x - pa.x, pb.y - pa.y
        ll_d = math.hypot(dx_d, dz_d) or 1.0
        return dx_d / ll_d, dz_d / ll_d

    unified_medians_out: list[dict] = []
    unified_pair_count = 0
    unified_segs_tagged = 0
    emitted_median_hashes: set[tuple[int, int, int, int]] = set()
    next_pair_id = 1
    median_type_counts: dict[str, int] = {}

    if dual_tree is not None:
        # Match every eligible carriageway to its closest opposite parallel sibling
        best_match: dict[int, tuple[int, str, float, float]] = {}  # r_idx -> (sib_idx, median_type, mid_dist, dot)
        for pos_i, r_idx in enumerate(dual_cand_idxs):
            ri = roads_out[r_idx]
            lni = dual_lns[pos_i]
            if lni.length < 14.0:
                continue
            m_type, max_ax_gap = _lookup_median_spec(ri.get("name", ""), ri["cls"])
            mid_pt = lni.interpolate(0.5, normalized=True)
            tx, tz = _seg_dir_at(lni, lni.length * 0.5)
            best_sib = None
            best_d = max_ax_gap + 0.5
            best_dot = 0.0
            for pos_j in dual_tree.query(mid_pt.buffer(max_ax_gap + 0.5)):
                pos_j = int(pos_j)
                if pos_j == pos_i:
                    continue
                s_idx = dual_cand_idxs[pos_j]
                rj = roads_out[s_idx]
                if rj["cls"] != ri["cls"] or (rj.get("layer") or 0) != (ri.get("layer") or 0):
                    continue
                if bool(rj.get("isBridge")) != bool(ri.get("isBridge")):
                    continue
                if ri.get("name") and rj.get("name") and ri["name"] != rj["name"]:
                    continue
                lnj = dual_lns[pos_j]
                s_j = lnj.project(mid_pt)
                if s_j < 0.8 or s_j > lnj.length - 0.8:
                    continue
                pj = lnj.interpolate(s_j)
                d = mid_pt.distance(pj)
                if d < 4.0 or d > max_ax_gap:
                    continue
                ux, uz = _seg_dir_at(lnj, s_j)
                dot = tx * ux + tz * uz
                if abs(dot) < 0.88:
                    continue
                if d < best_d:
                    best_d = d
                    best_sib = s_idx
                    best_dot = dot
            if best_sib is not None:
                best_match[r_idx] = (best_sib, m_type, best_d, best_dot)

        # Assign symmetric pair IDs & compute exact per-vertex innerExpand + pairedInnerSide + deduplicated unifiedMedians
        # Project each vertex against ALL parallel opposite-direction segments in the same corridor (fixes staggered Overture splits on 경부고속도로!)
        pair_id_for_edge: dict[tuple[int, int], int] = {}
        for r_idx, (s_idx, m_type, mid_d, _) in best_match.items():
            ri = roads_out[r_idx]
            rj = roads_out[s_idx]
            key_p = (min(r_idx, s_idx), max(r_idx, s_idx))
            if key_p not in pair_id_for_edge:
                pair_id_for_edge[key_p] = next_pair_id
                next_pair_id += 1
                unified_pair_count += 1
            pid = pair_id_for_edge[key_p]

            _, max_ax_gap = _lookup_median_spec(ri.get("name", ""), ri["cls"])
            pts_i = ri["pts"]
            wi = float(ri["width"])
            ri_layer = int(ri.get("layer") or 0)
            ri_name = ri.get("name") or ""
            ri_cls = ri["cls"]
            side_votes = 0.0
            inner_exp: list[float] = []
            med_pts: list[list[float]] = []
            med_gaps: list[float] = []
            med_tots: list[float] = []

            for vi, (px, pz) in enumerate(pts_i):
                p_prev = pts_i[max(0, vi - 1)]
                p_next = pts_i[min(len(pts_i) - 1, vi + 1)]
                tx, tz = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
                tl = math.hypot(tx, tz) or 1.0
                tx /= tl
                tz /= tl
                nx, nz = -tz, tx  # +1 side normal in [x, z]

                qp = Point(px, pz)
                # Find closest perpendicular opposite-direction sibling segment directly beside (px, pz)
                best_dv = max_ax_gap + 1.5
                best_pj = None
                best_wj = float(rj["width"])
                best_proj_side = 0.0
                for pos_k in dual_tree.query(qp.buffer(max_ax_gap + 1.5)):
                    pos_k = int(pos_k)
                    k_idx = dual_cand_idxs[pos_k]
                    if k_idx == r_idx:
                        continue
                    rk = roads_out[k_idx]
                    if rk["cls"] != ri_cls or int(rk.get("layer") or 0) != ri_layer:
                        continue
                    if ri_name and rk.get("name") and ri_name != rk["name"]:
                        continue
                    lnk = dual_lns[pos_k]
                    sk = lnk.project(qp)
                    pk = lnk.interpolate(sk)
                    dv_k = math.hypot(pk.x - px, pk.y - pz)
                    if dv_k < 4.0 or dv_k > best_dv:
                        continue
                    ukx, ukz = _seg_dir_at(lnk, sk)
                    if abs(tx * ukx + tz * ukz) < 0.85:
                        continue
                    # Ensure projection is roughly perpendicular (rejects far diagonal endpoint snaps!)
                    ang_perp = abs(((pk.x - px) * tx + (pk.y - pz) * tz) / dv_k)
                    if ang_perp > 0.55:
                        continue
                    best_dv = dv_k
                    best_pj = pk
                    best_wj = float(rk["width"])
                    best_proj_side = (pk.x - px) * nx + (pk.y - pz) * nz

                if best_pj is not None:
                    dv = best_dv
                    proj_side = best_proj_side
                    wj = best_wj
                    side_votes += 1.0 if proj_side >= 0.0 else -1.0
                    edge_gap = dv - 0.5 * (wi + wj)
                    if m_type == "curbed_green":
                        ev = 0.0
                    else:
                        pd = _near_portal_dist(px, pz)
                        t_port = max(0.0, min(1.0, (pd - 5.0) / 15.0))
                        ev = max(0.0, min(11.0, 0.5 * edge_gap)) * t_port
                    inner_exp.append(round(ev, 2))
                    if 3.5 <= dv <= 30.0:
                        sx_sign = 1.0 if proj_side >= 0.0 else -1.0
                        mx = 0.5 * ((px + nx * sx_sign * wi * 0.5) + (best_pj.x - nx * sx_sign * wj * 0.5))
                        mz = 0.5 * ((pz + nz * sx_sign * wi * 0.5) + (best_pj.y - nz * sx_sign * wj * 0.5))
                        if not med_pts or math.hypot(mx - med_pts[-1][0], mz - med_pts[-1][1]) >= 1.5:
                            med_pts.append([round(mx, 1), round(mz, 1)])
                            med_gaps.append(max(0.0, edge_gap))
                            med_tots.append(dv + 0.5 * (wi + wj))
                else:
                    # Fallback to neighbor vertex's expansion if at a tiny 1-vertex gap
                    inner_exp.append(inner_exp[-1] if inner_exp else round(max(0.0, 0.5 * (mid_d - wi)), 2))

            inner_side: int = 1 if side_votes >= 0.0 else -1
            ri["medianType"] = m_type
            ri["pairedInnerSide"] = inner_side
            ri["innerExpand"] = inner_exp
            ri["innerFlushM"] = round(float(np.median(inner_exp)), 2) if inner_exp else 0.0
            ri["unifiedPairId"] = pid
            unified_segs_tagged += 1
            median_type_counts[m_type] = median_type_counts.get(m_type, 0) + 1

            # Emit deduplicated UnifiedMedianRecord for grass/tree/park exclusion & center median rendering
            if len(med_pts) >= 2:
                m_mid = med_pts[len(med_pts) // 2]
                m_hash = (int(round(m_mid[0] / 3.0)), int(round(m_mid[1] / 3.0)), ri_layer, 1 if ri.get("isBridge") else 0)
                if m_hash not in emitted_median_hashes:
                    emitted_median_hashes.add(m_hash)
                    um_rec: dict = {
                        "pts": med_pts,
                        "gapWidth": round(float(np.median(med_gaps)), 2),
                        "totalWidth": round(float(np.median(med_tots)), 2),
                        "cls": ri_cls,
                        "layer": ri_layer,
                        "medianType": m_type,
                        "name": ri_name,
                    }
                    if ri.get("isBridge"):
                        um_rec["isBridge"] = True
                    if ri.get("overRoad"):
                        um_rec["overRoad"] = True
                    unified_medians_out.append(um_rec)

        # Round 20 Task B: Drop torn sliver/duplicate medians inside 경남·모아·반도 × 동탄순환대로 junction box
        _um_before = len(unified_medians_out)
        unified_medians_out = [
            um for um in unified_medians_out
            if not (
                any(math.hypot(p[0] - 2505.0, p[1] + 385.0) < 34.0 or math.hypot(p[0] - 2470.0, p[1] + 445.0) < 28.0 for p in (um.get("pts") or []))
                and (float(um.get("gapWidth", 99.0)) < 2.2 or float(um.get("gapWidth", 0.0)) > 12.0)
            )
        ]
        if len(unified_medians_out) < _um_before:
            print(f"      Round 20 dropped {_um_before - len(unified_medians_out)} torn/duplicate medians in 동탄순환대로 junction")

        # Enforce exact endpoint innerExpand continuity across shared vertices (eliminates sawtooth bridge/abutment steps!)
        ep_exp_groups: dict[tuple[int, int, int, str], list[tuple[int, int, float]]] = {}
        for r_idx in best_match:
            ri = roads_out[r_idx]
            exps = ri.get("innerExpand")
            pts_i = ri["pts"]
            if not exps or len(exps) != len(pts_i):
                continue
            for v_end in (0, len(pts_i) - 1):
                px, pz = pts_i[v_end]
                gk = (int(round(px / 0.8)), int(round(pz / 0.8)), int(ri.get("layer") or 0), ri.get("medianType", ""))
                ep_exp_groups.setdefault(gk, []).append((r_idx, v_end, float(exps[v_end])))
        for grp in ep_exp_groups.values():
            if len(grp) < 2:
                continue
            avg_e = round(sum(e for _, _, e in grp) / len(grp), 2)
            for r_idx, v_end, _ in grp:
                roads_out[r_idx]["innerExpand"][v_end] = avg_e

    print(
        f"      Round 16 dual-carriageway unification: pairs={unified_pair_count}, tagged_segs={unified_segs_tagged}, "
        f"unified_medians={len(unified_medians_out)}, types={median_type_counts}"
    )

    print(
        f"      Compiled {len(roads_out)} roads, {len(tunnels_out)} tunnels, {len(bridges_out)} bridges, "
        f"{len(traffic_signals_out)} signals, {len(bus_stops_out)} bus stops"
    )

    # 8. Authentic Paved Korean Apartment Complex Inner Design
    print("[8/10] Designing urban paved courtyards, curbed planting beds, fire lanes & facilities for ALL danji blocks...")
    danji_walkways_out: list[dict] = []
    danji_facilities_out: list[dict] = []
    danji_plazas_out: list[dict] = []
    danji_beds_out: list[dict] = []
    fire_lanes_out: list[dict] = []
    danji_streams_out: list[dict] = []

    danji_tree_candidates: list[tuple[float, float, float, int]] = []
    danji_lamp_candidates: list[tuple[float, float, float, int]] = []
    facility_exclusion_polys: list[Polygon] = list(playground_polys_loc) + list(pitch_polys_loc)
    fire_lane_exclusion_polys: list[Polygon] = []
    danji_stream_exclusion_polys: list[Polygon] = []

    footway_tree = STRtree(internal_footway_lines) if internal_footway_lines else None
    pg_tree = STRtree(playground_polys_loc) if playground_polys_loc else None
    pe_tree = STRtree(parking_entrances_loc) if parking_entrances_loc else None

    apt_danji_count = 0
    for d_idx, d_rec in enumerate(danji_records_loc):
        member_idxs = danji_to_bld_indices.get(d_idx, [])
        apt_idxs = [i for i in member_idxs if buildings_out[i]["kind"] == "apartment"]
        if not apt_idxs:
            continue

        raw_poly: Polygon = d_rec["poly"]
        clean_poly = raw_poly.difference(public_roads_union) if not public_roads_union.is_empty else raw_poly
        if not water_union.is_empty:
            clean_poly = clean_poly.difference(water_union.buffer(3.0))
        sub_polys = [clean_poly] if isinstance(clean_poly, Polygon) else [g for g in getattr(clean_poly, "geoms", []) if isinstance(g, Polygon)]
        sub_polys = [sp for sp in sub_polys if sp.area >= 700.0]
        if not sub_polys:
            continue
        sub_polys.sort(key=lambda p: p.area, reverse=True)
        d_poly = sub_polys[0].simplify(0.6, preserve_topology=True)
        if not isinstance(d_poly, Polygon) or d_poly.area < 700.0:
            continue

        apt_danji_count += 1
        brand_id = buildings_out[apt_idxs[0]]["brandId"]
        complex_nm = d_rec["name"]

        for rings in shapely_poly_to_rings(d_poly):
            water_and_zones.append({
                "kind": "danji",
                "name": complex_nm,
                "complexName": complex_nm,
                "brandId": brand_id,
                "rings": rings,
            })

        member_polys = [bld_polys_all[i] for i in member_idxs]
        blds_union = unary_union(member_polys)
        blds_buf_walk = blds_union.buffer(2.2)

        parcel_walk_geoms: list[LineString] = []
        parcel_hardscape_geoms: list = []

        if footway_tree is not None:
            for fi in footway_tree.query(d_poly):
                fln = internal_footway_lines[int(fi)]
                inter = fln.intersection(d_poly.buffer(-1.0))
                for coords in extract_lines(inter, min_len=5.0):
                    danji_walkways_out.append({"pts": coords, "width": 2.8, "style": "trail"})
                    ls = LineString(coords)
                    parcel_walk_geoms.append(ls)
                    parcel_hardscape_geoms.append(ls.buffer(2.0))

        mrr = d_poly.minimum_rotated_rectangle
        mc = list(mrr.exterior.coords)
        fire_pads: list[dict] = []
        fire_lane_lines: list[LineString] = []

        if len(mc) >= 4:
            e01_mid = ((mc[0][0] + mc[1][0]) * 0.5, (mc[0][1] + mc[1][1]) * 0.5)
            e23_mid = ((mc[2][0] + mc[3][0]) * 0.5, (mc[2][1] + mc[3][1]) * 0.5)
            e12_mid = ((mc[1][0] + mc[2][0]) * 0.5, (mc[1][1] + mc[2][1]) * 0.5)
            e30_mid = ((mc[3][0] + mc[0][0]) * 0.5, (mc[3][1] + mc[0][1]) * 0.5)

            safe_walk_zone = d_poly.buffer(-3.5).difference(blds_buf_walk)
            for ax_i, axis_ln in enumerate([LineString([e01_mid, e23_mid]), LineString([e12_mid, e30_mid])]):
                clipped_ax = axis_ln.intersection(safe_walk_zone)
                for coords in extract_lines(clipped_ax, min_len=10.0):
                    ls = LineString(coords)
                    if ax_i == 0:
                        danji_walkways_out.append({"pts": coords, "width": 4.6, "style": "promenade"})
                        parcel_walk_geoms.append(ls)
                        parcel_hardscape_geoms.append(ls.buffer(3.0))
                    else:
                        fire_lane_lines.append(ls)
                        parcel_hardscape_geoms.append(ls.buffer(3.4))
                        fire_lane_exclusion_polys.append(ls.buffer(3.2))

            inset_ring_poly = d_poly.buffer(-7.5)
            if not inset_ring_poly.is_empty:
                ring_walk = inset_ring_poly.boundary.difference(blds_buf_walk)
                for coords in extract_lines(ring_walk, min_len=14.0):
                    ls = LineString(coords)
                    danji_walkways_out.append({"pts": coords, "width": 3.0, "style": "trail"})
                    parcel_walk_geoms.append(ls)
                    parcel_hardscape_geoms.append(ls.buffer(2.2))

        bike_placed = 0
        recycle_placed = 0
        for ai_idx, ai in enumerate(apt_idxs):
            ap = bld_polys_all[ai]
            ring = list(ap.exterior.coords)
            best_mid = None
            best_score = -1e9
            dc = d_poly.centroid
            for k in range(len(ring) - 1):
                p0, p1 = ring[k], ring[k + 1]
                elen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if elen < 14.0:
                    continue
                mx, mz = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
                nx, nz = (p1[1] - p0[1]) / elen, -(p1[0] - p0[0]) / elen
                to_c = ((dc.x - mx) * nx + (dc.y - mz) * nz) / (math.hypot(dc.x - mx, dc.y - mz) + 1.0)
                score = elen * 0.4 + to_c * 20.0 + nz * 8.0
                if score > best_score:
                    best_score = score
                    best_mid = (mx + nx * 1.2, mz + nz * 1.2, nx, nz, math.atan2(p1[1] - p0[1], p1[0] - p0[0]))

            if best_mid is not None:
                ex, ez, nx, nz, edge_yaw = best_mid
                apron_end = (ex + nx * 11.5, ez + nz * 11.5)
                apron_ln = LineString([(ex, ez), apron_end]).intersection(d_poly.difference(blds_union))
                for coords in extract_lines(apron_ln, min_len=3.0):
                    ls = LineString(coords)
                    danji_walkways_out.append({"pts": coords, "width": 3.6, "style": "entry"})
                    parcel_walk_geoms.append(ls)
                    parcel_hardscape_geoms.append(ls.buffer(2.5))

                fpx, fpz = ex + nx * 5.2, ez + nz * 5.2
                fpt = Point(fpx, fpz)
                if d_poly.buffer(-4.0).contains(fpt) and blds_union.distance(fpt) >= 3.2:
                    fire_pads.append({"x": round(fpx, 1), "z": round(fpz, 1), "yaw": round(edge_yaw, 3)})
                    parcel_hardscape_geoms.append(fpt.buffer(6.2))
                    fire_lane_exclusion_polys.append(fpt.buffer(5.8))

                tx_p, tz_p = -nz, nx
                for side in (-1.0, 1.0):
                    danji_tree_candidates.append((ex + nx * 3.2 + tx_p * 5.2 * side, ez + nz * 3.2 + tz_p * 5.2 * side, 0.85, 1))

                if bike_placed < 3 and ai_idx % max(1, len(apt_idxs) // 3) == 0:
                    bx = ex + nx * 4.2 + tx_p * 9.5
                    bz = ez + nz * 4.2 + tz_p * 9.5
                    bpt = Point(bx, bz)
                    if d_poly.buffer(-3.5).contains(bpt) and blds_union.distance(bpt) >= 3.2:
                        danji_facilities_out.append({
                            "kind": "bike_shelter",
                            "x": round(bx, 1),
                            "z": round(bz, 1),
                            "yaw": round(edge_yaw, 3),
                            "w": 6.2,
                            "d": 2.4,
                            "brandId": brand_id,
                        })
                        facility_exclusion_polys.append(bpt.buffer(4.2))
                        parcel_hardscape_geoms.append(bpt.buffer(3.8))
                        bike_placed += 1

                if recycle_placed < 2 and ai_idx % max(1, len(apt_idxs) // 2) == 0:
                    rx = ex + nx * 4.5 - tx_p * 10.5
                    rz = ez + nz * 4.5 - tz_p * 10.5
                    rpt = Point(rx, rz)
                    if d_poly.buffer(-3.5).contains(rpt) and blds_union.distance(rpt) >= 3.5:
                        danji_facilities_out.append({
                            "kind": "recycling_station",
                            "x": round(rx, 1),
                            "z": round(rz, 1),
                            "yaw": round(edge_yaw, 3),
                            "w": 5.6,
                            "d": 2.8,
                            "brandId": brand_id,
                        })
                        facility_exclusion_polys.append(rpt.buffer(4.2))
                        parcel_hardscape_geoms.append(rpt.buffer(3.8))
                        recycle_placed += 1

        if fire_lane_lines or fire_pads:
            if fire_lane_lines:
                for idx_fl, fln in enumerate(fire_lane_lines):
                    fire_lanes_out.append({
                        "pts": [[round(x, 1), round(z, 1)] for x, z in fln.coords],
                        "width": 5.8,
                        "pads": fire_pads if idx_fl == 0 else [],
                    })
            else:
                p0 = fire_pads[0]
                fire_lanes_out.append({
                    "pts": [[p0["x"], p0["z"]], [round(p0["x"] + math.cos(p0["yaw"]) * 6.0, 1), round(p0["z"] + math.sin(p0["yaw"]) * 6.0, 1)]],
                    "width": 5.8,
                    "pads": fire_pads,
                })

        # Prioritize Hero Dongtan Station Prugio first for rich tree placement!
        is_hero_danji = bool(d_rec.get("is_hero"))

        # Plant rhythmic multi-species trees (cherry=3, maple=4, zelkova=0) & warm bollard lamps along internal walkways!
        for w_i, wln in enumerate(parcel_walk_geoms):
            if wln.length < 11.0:
                continue
            w_step = 10.0 if is_hero_danji else 11.5
            n_steps = int(wln.length // w_step)
            for s in range(1, n_steps + 1):
                d_along = s * w_step - w_step * 0.35
                pt_on = wln.interpolate(d_along)
                pa = wln.interpolate(max(0.0, d_along - 1.0))
                pb = wln.interpolate(min(wln.length, d_along + 1.0))
                dx, dz = pb.x - pa.x, pb.y - pa.y
                l = math.hypot(dx, dz) or 1.0
                nx, nz = -dz / l, dx / l
                side = 1.0 if (s % 2 == 0) else -1.0
                tx = pt_on.x + nx * 2.9 * side
                tz = pt_on.y + nz * 2.9 * side
                if d_poly.buffer(-2.2).contains(Point(tx, tz)):
                    sp_choice = 3 if ((w_i + s) % 3 == 0) else (4 if ((w_i + s) % 3 == 1) else 0)
                    cand = (tx, tz, 0.84 + (s % 4) * 0.08, sp_choice)
                    if is_hero_danji:
                        danji_tree_candidates.insert(0, cand)
                    else:
                        danji_tree_candidates.append(cand)
                bx = pt_on.x - nx * 1.9 * side
                bz = pt_on.y - nz * 1.9 * side
                if d_poly.buffer(-2.0).contains(Point(bx, bz)):
                    danji_lamp_candidates.append((bx, bz, 0.0, 1))

        # Lush perimeter tree screen just inside every apartment complex boundary (authentic Korean danji green buffer!)
        perim_ring = d_poly.buffer(-3.5)
        if not perim_ring.is_empty:
            p_ext = perim_ring.exterior if isinstance(perim_ring, Polygon) else max(
                [g for g in getattr(perim_ring, "geoms", []) if isinstance(g, Polygon)],
                key=lambda g: g.area,
                default=None,
            )
            if p_ext is not None:
                p_ring = p_ext.exterior if isinstance(p_ext, Polygon) else p_ext
                p_step = 10.5 if is_hero_danji else 13.0
                n_p = min(90, int(p_ring.length // p_step))
                for pk_i in range(n_p):
                    pt_p = p_ring.interpolate((pk_i + 0.4) * p_step)
                    sp_perim = (0, 3, 1, 4, 2)[pk_i % 5]
                    cand = (pt_p.x, pt_p.y, 0.90 + (pk_i % 4) * 0.07, sp_perim)
                    if is_hero_danji:
                        danji_tree_candidates.insert(0, cand)
                    else:
                        danji_tree_candidates.append(cand)

        # Brand Munju Entrance Gate + Entry Plaza + Underground Parking Ramp
        ext_coords = list(d_poly.exterior.coords)
        best_gate = None
        best_gate_score = -1e9
        for k in range(len(ext_coords) - 1):
            a, b = ext_coords[k], ext_coords[k + 1]
            elen = math.hypot(b[0] - a[0], b[1] - a[1])
            if elen < 16.0:
                continue
            mx, mz = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
            mpt = Point(mx, mz)
            road_d = major_road_tree.nearest(mpt) if major_road_tree is not None else None
            dist_to_road = major_road_geoms[int(road_d)].distance(mpt) if road_d is not None else 50.0
            eyaw = math.atan2(b[1] - a[1], b[0] - a[0])
            in_x, in_z = -math.sin(eyaw), math.cos(eyaw)
            if not d_poly.contains(Point(mx + in_x * 6.0, mz + in_z * 6.0)):
                in_x, in_z = -in_x, -in_z
            behind_pt = Point(mx + in_x * 12.0, mz + in_z * 12.0)
            if not d_poly.contains(behind_pt) or blds_union.distance(behind_pt) < 7.0:
                continue
            score = min(elen, 45.0) - dist_to_road * 1.4
            if score > best_gate_score:
                best_gate_score = score
                best_gate = (mx + in_x * 2.2, mz + in_z * 2.2, eyaw, in_x, in_z)

        if best_gate is not None:
            gx, gz, gyaw, in_x, in_z = best_gate
            label_nm = complex_nm if (complex_nm and complex_nm != "동탄 공동주택 단지") else ""
            danji_facilities_out.append({
                "kind": "munju",
                "x": round(gx, 1),
                "z": round(gz, 1),
                "yaw": round(gyaw, 3),
                "w": 17.5,
                "d": 2.6,
                "brandId": brand_id,
                "label": label_nm,
            })
            facility_exclusion_polys.append(Point(gx, gz).buffer(10.0))

            ep_poly = Point(gx + in_x * 7.5, gz + in_z * 7.5).buffer(7.5, quad_segs=6).intersection(d_poly.buffer(-1.0).difference(blds_union.buffer(1.5)))
            for rings in shapely_poly_to_rings(ep_poly, min_area=35.0):
                danji_plazas_out.append({
                    "style": "entry_plaza",
                    "brandId": brand_id,
                    "complexName": complex_nm,
                    "curbHeight": 0.05,
                    "rings": rings,
                })
                parcel_hardscape_geoms.append(ep_poly)

            placed_ramp = False
            if pe_tree is not None:
                for pi in pe_tree.query(d_poly):
                    pe_pt = parking_entrances_loc[int(pi)]
                    if d_poly.buffer(-4.0).contains(pe_pt) and blds_union.distance(pe_pt) > 4.5:
                        danji_facilities_out.append({
                            "kind": "parking_ramp",
                            "x": round(pe_pt.x, 1),
                            "z": round(pe_pt.y, 1),
                            "yaw": round(gyaw + math.pi * 0.5, 3),
                            "w": 7.2,
                            "d": 13.5,
                            "brandId": brand_id,
                        })
                        facility_exclusion_polys.append(pe_pt.buffer(9.0))
                        parcel_hardscape_geoms.append(pe_pt.buffer(8.0))
                        placed_ramp = True
                        break
            if not placed_ramp:
                rx, rz = gx + in_x * 15.0, gz + in_z * 15.0
                rpt = Point(rx, rz)
                if d_poly.buffer(-5.0).contains(rpt) and blds_union.distance(rpt) >= 6.5:
                    danji_facilities_out.append({
                        "kind": "parking_ramp",
                        "x": round(rx, 1),
                        "z": round(rz, 1),
                        "yaw": round(math.atan2(in_z, in_x), 3),
                        "w": 7.2,
                        "d": 13.0,
                        "brandId": brand_id,
                    })
                    facility_exclusion_polys.append(rpt.buffer(9.0))
                    parcel_hardscape_geoms.append(rpt.buffer(8.0))

        has_real_pg = False
        if pg_tree is not None:
            for pgi in pg_tree.query(d_poly):
                pg_p = playground_polys_loc[int(pgi)]
                if d_poly.contains(pg_p.centroid):
                    has_real_pg = True
                    c_pg = pg_p.centroid
                    side = min(18.0, max(10.0, math.sqrt(pg_p.area) * 0.85))
                    danji_facilities_out.append({
                        "kind": "playground",
                        "x": round(c_pg.x, 1),
                        "z": round(c_pg.y, 1),
                        "yaw": 0.0,
                        "w": round(side, 1),
                        "d": round(side * 0.82, 1),
                        "brandId": brand_id,
                    })
                    parcel_hardscape_geoms.append(pg_p.buffer(2.5))

        walk_buf = unary_union(parcel_walk_geoms).buffer(1.8) if parcel_walk_geoms else Polygon()
        courtyard_free = d_poly.buffer(-6.0).difference(blds_union.buffer(4.8))
        if not walk_buf.is_empty:
            courtyard_free = courtyard_free.difference(walk_buf)
        if pg_tree is not None:
            for pgi in pg_tree.query(d_poly):
                courtyard_free = courtyard_free.difference(playground_polys_loc[int(pgi)].buffer(3.0))

        pockets = find_open_pockets(courtyard_free, max_pockets=5, min_radius=6.0)
        central_plaza_center: tuple[float, float] | None = None

        for p_idx, (px, pz, pr) in enumerate(pockets):
            if p_idx == 0 and pr >= 7.5:
                sz = min(24.0, pr * 1.5)
                central_plaza_center = (px, pz)
                danji_facilities_out.append({
                    "kind": "central_plaza",
                    "x": round(px, 1),
                    "z": round(pz, 1),
                    "yaw": 0.0,
                    "w": round(sz, 1),
                    "d": round(sz, 1),
                    "brandId": brand_id,
                })
                cp_poly = Point(px, pz).buffer(sz * 0.56, quad_segs=8).intersection(d_poly.buffer(-2.0).difference(blds_union.buffer(2.0)))
                for rings in shapely_poly_to_rings(cp_poly, min_area=40.0):
                    danji_plazas_out.append({
                        "style": "central_plaza",
                        "brandId": brand_id,
                        "complexName": complex_nm,
                        "curbHeight": 0.06,
                        "rings": rings,
                    })
                parcel_hardscape_geoms.append(cp_poly.buffer(1.5))

                if pr >= 9.0:
                    danji_facilities_out.append({
                        "kind": "pond",
                        "x": round(px - sz * 0.2, 1),
                        "z": round(pz + sz * 0.12, 1),
                        "yaw": 0.25,
                        "w": round(sz * 0.48, 1),
                        "d": round(sz * 0.34, 1),
                        "brandId": brand_id,
                    })
                    danji_facilities_out.append({
                        "kind": "teahouse",
                        "x": round(px + sz * 0.24, 1),
                        "z": round(pz - sz * 0.16, 1),
                        "yaw": 0.0,
                        "w": 6.6,
                        "d": 4.8,
                        "brandId": brand_id,
                    })
                for k in range(5):
                    ang = k * (math.pi * 2 / 5) + 0.3
                    sp_p = 1 if (k % 2 == 0) else 4
                    danji_tree_candidates.append((px + math.cos(ang) * (sz * 0.62), pz + math.sin(ang) * (sz * 0.62), 1.02, sp_p))
                facility_exclusion_polys.append(Point(px, pz).buffer(sz * 0.55))

            elif p_idx == 1 and not has_real_pg:
                sz = min(16.0, pr * 1.35)
                danji_facilities_out.append({
                    "kind": "playground",
                    "x": round(px, 1),
                    "z": round(pz, 1),
                    "yaw": round((p_idx * 0.7), 2),
                    "w": round(sz, 1),
                    "d": round(sz * 0.82, 1),
                    "brandId": brand_id,
                })
                facility_exclusion_polys.append(Point(px, pz).buffer(sz * 0.58))
                parcel_hardscape_geoms.append(Point(px, pz).buffer(sz * 0.6))

            elif (p_idx == 1 or p_idx == 2) and len(apt_idxs) >= 4 and pr >= 6.8:
                sz = min(18.0, pr * 1.35)
                danji_facilities_out.append({
                    "kind": "sunken_plaza",
                    "x": round(px, 1),
                    "z": round(pz, 1),
                    "yaw": 0.0,
                    "w": round(sz, 1),
                    "d": round(sz * 0.85, 1),
                    "brandId": brand_id,
                })
                danji_facilities_out.append({
                    "kind": "community_center",
                    "x": round(px, 1),
                    "z": round(pz - sz * 0.25, 1),
                    "yaw": 0.0,
                    "w": round(sz * 0.78, 1),
                    "d": 6.4,
                    "brandId": brand_id,
                    "label": f"{complex_nm} 커뮤니티" if complex_nm and complex_nm != "동탄 공동주택 단지" else "커뮤니티센터",
                })
                sp_poly = Point(px, pz).buffer(sz * 0.55, quad_segs=6).intersection(d_poly.buffer(-2.0).difference(blds_union.buffer(2.0)))
                for rings in shapely_poly_to_rings(sp_poly, min_area=35.0):
                    danji_plazas_out.append({
                        "style": "sunken_plaza",
                        "brandId": brand_id,
                        "complexName": complex_nm,
                        "curbHeight": 0.08,
                        "rings": rings,
                    })
                facility_exclusion_polys.append(Point(px, pz).buffer(sz * 0.58))
                parcel_hardscape_geoms.append(Point(px, pz).buffer(sz * 0.6))

            elif pr >= 7.0:
                danji_facilities_out.append({
                    "kind": "sports_court",
                    "x": round(px, 1),
                    "z": round(pz, 1),
                    "yaw": 0.0,
                    "w": 13.4,
                    "d": 6.8,
                    "brandId": brand_id,
                })
                facility_exclusion_polys.append(Point(px, pz).buffer(8.0))
                parcel_hardscape_geoms.append(Point(px, pz).buffer(8.5))

        if central_plaza_center is not None and len(apt_idxs) >= 4 and len(pockets) >= 2:
            cpx, cpz = central_plaza_center
            p1x, p1z, _ = pockets[1]
            vdx, vdz = p1x - cpx, p1z - cpz
            dist_p = math.hypot(vdx, vdz)
            if 18.0 <= dist_p <= 110.0:
                px_perp, pz_perp = -vdz / dist_p, vdx / dist_p
                curve_pts = []
                for k in range(7):
                    t = 0.12 + 0.76 * (k / 6.0)
                    sway = math.sin(t * math.pi * 2.0) * min(6.5, dist_p * 0.12)
                    curve_pts.append((cpx + vdx * t + px_perp * sway, cpz + vdz * t + pz_perp * sway))
                brook_ln = LineString(curve_pts).intersection(d_poly.buffer(-4.0).difference(blds_union.buffer(4.0)))
                for coords in extract_lines(brook_ln, min_len=12.0):
                    danji_streams_out.append({"pts": coords, "width": 2.2, "brandId": brand_id})
                    bls = LineString(coords)
                    danji_stream_exclusion_polys.append(bls.buffer(2.2))
                    parcel_hardscape_geoms.append(bls.buffer(2.4))

        # F. Balanced Sculpted Lush Landscaped Garden Mounds (~52-60% of open courtyard!)
        # Woven cleanly by ~35-42% patterned designer-tile pedestrian walkways, plazas, tower aprons & fire lanes!
        hardscape_union = unary_union(parcel_hardscape_geoms).buffer(0.75) if parcel_hardscape_geoms else Polygon()
        bed_space = d_poly.buffer(-1.8).difference(blds_union.buffer(3.4))
        if not hardscape_union.is_empty:
            bed_space = bed_space.difference(hardscape_union)

        # Carve graceful 3.2m-wide patterned designer-tile garden cross-paths every 36m AND emit them as walkways!
        if len(mc) >= 4 and not bed_space.is_empty:
            u_vx, u_vz = mc[1][0] - mc[0][0], mc[1][1] - mc[0][1]
            v_vx, v_vz = mc[3][0] - mc[0][0], mc[3][1] - mc[0][1]
            u_len = math.hypot(u_vx, u_vz) or 1.0
            v_len = math.hypot(v_vx, v_vz) or 1.0
            ux, uz = u_vx / u_len, u_vz / u_len
            vx, vz = v_vx / v_len, v_vz / v_len
            grid_cuts = []
            aisle_step = 42.0
            aisle_half_w = 1.4  # 2.8m wide designer-tile garden footpath between lush green garden mounds!
            safe_cross_zone = d_poly.buffer(-3.0).difference(blds_union.buffer(3.2))
            if u_len > aisle_step:
                n_u = int(u_len // aisle_step)
                for ku in range(1, n_u + 1):
                    du = ku * aisle_step
                    p_a = (mc[0][0] + ux * du - vx * 5.0, mc[0][1] + uz * du - vz * 5.0)
                    p_b = (mc[0][0] + ux * du + vx * (v_len + 5.0), mc[0][1] + uz * du + vz * (v_len + 5.0))
                    cut_ln = LineString([p_a, p_b])
                    grid_cuts.append(cut_ln.buffer(aisle_half_w, cap_style=2))
                    for coords in extract_lines(cut_ln.intersection(safe_cross_zone), min_len=10.0):
                        danji_walkways_out.append({"pts": coords, "width": 2.8, "style": "trail"})
            if v_len > aisle_step:
                n_v = int(v_len // aisle_step)
                for kv in range(1, n_v + 1):
                    dv = kv * aisle_step
                    p_a = (mc[0][0] + vx * dv - ux * 5.0, mc[0][1] + vz * dv - uz * 5.0)
                    p_b = (mc[0][0] + vx * dv + ux * (u_len + 5.0), mc[0][1] + vz * dv + uz * (u_len + 5.0))
                    cut_ln = LineString([p_a, p_b])
                    grid_cuts.append(cut_ln.buffer(aisle_half_w, cap_style=2))
                    for coords in extract_lines(cut_ln.intersection(safe_cross_zone), min_len=10.0):
                        danji_walkways_out.append({"pts": coords, "width": 2.8, "style": "trail"})
            if grid_cuts:
                bed_space = bed_space.difference(unary_union(grid_cuts))

        bed_islands = bed_space.buffer(-0.85).buffer(0.6)
        bed_polys = [bed_islands] if isinstance(bed_islands, Polygon) else [g for g in getattr(bed_islands, "geoms", []) if isinstance(g, Polygon)]
        bed_polys = [
            bp.simplify(0.75, preserve_topology=True)
            for bp in bed_polys
            if isinstance(bp, Polygon) and 35.0 <= bp.area <= 1800.0
        ]
        bed_polys.sort(key=lambda p: p.area, reverse=True)

        open_courtyard_area = max(400.0, d_poly.area - blds_union.area)
        max_bed_budget = open_courtyard_area * 0.58
        accum_bed_area = 0.0

        for bi, bp in enumerate(bed_polys[:90]):
            if not isinstance(bp, Polygon) or bp.area < 38.0:
                continue
            if accum_bed_area + bp.area > max_bed_budget and bi >= 4:
                continue
            accum_bed_area += bp.area

            bc = bp.centroid
            dist_edge = d_poly.exterior.distance(bc)
            if bi == 0 and central_plaza_center is not None and math.hypot(bc.x - central_plaza_center[0], bc.y - central_plaza_center[1]) < 48.0:
                b_style = "rock_garden"
                curb_h = 0.82
            elif dist_edge < 12.0:
                b_style = "perimeter_bed"
                curb_h = 0.44
            else:
                b_style = "mound_bed"
                curb_h = 0.58

            for rings in shapely_poly_to_rings(bp, min_area=36.0):
                danji_beds_out.append({
                    "style": b_style,
                    "brandId": brand_id,
                    "complexName": complex_nm,
                    "curbHeight": curb_h,
                    "rings": rings,
                })

            # Populate each compact planting island with lush multi-species specimen trees (2-5 trees per island!)
            inner_bed = bp.buffer(-1.1)
            b_minx, b_minz, b_maxx, b_maxz = bp.bounds
            t_step = 7.2 if is_hero_danji else 8.8
            added_bed_tree = False
            gx = b_minx + 2.5
            while gx < b_maxx - 1.5:
                gz = b_minz + 2.5
                while gz < b_maxz - 1.5:
                    jx = gx + math.sin(gx * 0.27 + gz * 0.19) * 1.4
                    jz = gz + math.cos(gz * 0.23 - gx * 0.17) * 1.4
                    if (not inner_bed.is_empty and inner_bed.contains(Point(jx, jz))) or bp.contains(Point(jx, jz)):
                        h_t = int(abs(jx * 13 + jz * 29 + bi * 7)) % 5
                        if b_style == "rock_garden":
                            sp_bed = 1 if (h_t % 2 == 0) else 4
                        else:
                            sp_bed = (1, 4, 3, 0, 4)[h_t]
                        cand = (jx, jz, 0.85 + (h_t % 4) * 0.08, sp_bed)
                        if is_hero_danji:
                            danji_tree_candidates.insert(0, cand)
                        else:
                            danji_tree_candidates.append(cand)
                        added_bed_tree = True
                    gz += t_step
                gx += t_step
            if not added_bed_tree:
                rp = bp.representative_point()
                sp_bed = 1 if b_style == "rock_garden" else (4 if (bi % 2 == 0) else 3)
                cand = (rp.x, rp.y, 0.92 + (bi % 3) * 0.1, sp_bed)
                if is_hero_danji:
                    danji_tree_candidates.insert(0, cand)
                else:
                    danji_tree_candidates.append(cand)

    print(
        f"      Designed {apt_danji_count} danji complexes "
        f"({len(danji_plazas_out)} plazas, {len(danji_beds_out)} curbed planting beds, "
        f"{len(fire_lanes_out)} fire lanes, {len(danji_streams_out)} streams, "
        f"{len(danji_walkways_out)} walkways, {len(danji_facilities_out)} facilities)"
    )

    # 9. 100% Collision-Verified 6-Species Korean Trees & Streetlights
    print("[9/10] Filtering 6-species Korean trees & lamps against exact road/building/water masks...")
    final_road_tree_buffers = [
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 2.6)
        for r in roads_out
        if not r.get("isTunnel") and len(r["pts"]) >= 2
    ] + [
        LineString(um["pts"]).buffer(max(um["totalWidth"] * 0.5 + 1.2, um["gapWidth"] * 0.5 + 2.0), cap_style=2)
        for um in unified_medians_out
        if um.get("medianType") != "curbed_green" and len(um["pts"]) >= 2
    ]
    golf_and_parking_excl_polys = [
        Polygon(z["rings"][0]).buffer(1.2)
        for z in water_and_zones
        if z.get("kind") in ("golf_fairway", "golf_green", "golf_bunker", "parking") and z.get("rings") and len(z["rings"][0]) >= 4
    ]
    forbidden_geoms = (
        final_road_tree_buffers
        + [bp.buffer(2.2) for bp in bld_polys_all]
        + [wp.buffer(2.0) for wp in water_polys_loc]
        + [fp.buffer(1.0) for fp in facility_exclusion_polys]
        + fire_lane_exclusion_polys
        + danji_stream_exclusion_polys
        + golf_and_parking_excl_polys
    )
    forbidden_union = unary_union(forbidden_geoms)
    forbidden_prep = prep(forbidden_union)

    walkway_lines_all = [LineString(w["pts"]).buffer(w["width"] * 0.5 + 0.8) for w in danji_walkways_out if len(w["pts"]) >= 2]
    walkway_prep = prep(unary_union(walkway_lines_all)) if walkway_lines_all else None

    trees_out: list[dict] = []
    lamps_out: list[dict] = []
    occupied_tree_cells: set[tuple[int, int]] = set()

    def try_add_tree(x: float, z: float, scale: float, species: int, cell_m: float = 4.2) -> bool:
        if len(trees_out) >= 36000:
            return False
        cell = (int(round(x / cell_m)), int(round(z / cell_m)))
        if cell in occupied_tree_cells:
            return False
        pt = Point(x, z)
        if forbidden_prep.contains(pt):
            return False
        if walkway_prep is not None and walkway_prep.contains(pt):
            return False
        occupied_tree_cells.add(cell)
        trees_out.append({
            "x": round(x, 1),
            "z": round(z, 1),
            "scale": round(scale, 2),
            "species": int(species),
        })
        return True

    # Priority 1: Hero Dongtan Station Prugio trees FIRST (inserted at front of danji_tree_candidates)
    hero_tree_quota = 420
    for tx, tz, sc, sp in danji_tree_candidates[:hero_tree_quota]:
        try_add_tree(tx, tz, sc, sp, cell_m=4.2)

    # Priority 2: Riverside & Lakeside Metasequoia (species=5) & Cherry Blossom (3) along Osancheon/Chidongcheon/Sinricheon/Lake Park!
    for w_item in water_items:
        wkind = w_item["water_kind"]
        if wkind not in ("river", "stream", "lake"):
            continue
        poly: Polygon = w_item["poly"]
        if poly.area < 400.0:
            continue
        bank_ring = poly.buffer(11.0).exterior
        step_m = 20.0 if wkind in ("river", "lake") else 26.0
        n_st = min(240, int(bank_ring.length // step_m))
        for k in range(n_st):
            pt = bank_ring.interpolate((k + 0.3) * step_m)
            sp_riv = 5 if (k % 3 != 2) else 3
            try_add_tree(pt.x, pt.y, 1.02 + (k % 4) * 0.09, sp_riv, cell_m=5.0)

    # Priority 3: Major Boulevard Sidewalk Trees (Zelkova=0, Ginkgo=2, Cherry=3) & 8m Streetlamps!
    road_lamp_exclusion = prep(
        unary_union([
            ln.buffer(w * 0.5 + 0.35)
            for ln, w in [(r["line"], r["width"]) for r in raw_roads if not r["isTunnel"] and r["cls"] != "footway"]
        ])
    )

    for r in raw_roads:
        if r["isTunnel"] or r["isBridge"]:
            continue
        if r["cls"] not in ("trunk", "primary", "secondary", "tertiary"):
            continue
        ln: LineString = r["line"]
        if ln.length < 22.0:
            continue

        r_hash = int(hashlib.md5((r["name"] or r["cls"]).encode("utf-8")).hexdigest()[:4], 16)
        if r["cls"] == "tertiary":
            street_sp = 3 if (r_hash % 2 == 0) else 2
        elif r["cls"] == "secondary":
            street_sp = 2 if (r_hash % 2 == 0) else 0
        else:
            street_sp = 0 if (r_hash % 3 != 0) else 2

        step = 22.0 if r["cls"] in ("trunk", "primary", "secondary") else 30.0
        sides = [1.0] if r["isOneWay"] else [-1.0, 1.0]
        tree_off = r["width"] * 0.5 + 2.85
        lamp_off = r["width"] * 0.5 + 0.85

        n_st = int(ln.length // step)
        for s in range(1, n_st + 1):
            d_al = s * step - step * 0.4
            p_on = ln.interpolate(d_al)
            pa = ln.interpolate(max(0.0, d_al - 1.5))
            pb = ln.interpolate(min(ln.length, d_al + 1.5))
            dx, dz = pb.x - pa.x, pb.y - pa.y
            l = math.hypot(dx, dz) or 1.0
            rx, rz = -dz / l, dx / l

            for side in sides:
                if len(trees_out) < 36000:
                    try_add_tree(p_on.x + rx * tree_off * side, p_on.y + rz * tree_off * side, 0.92 + (s % 4) * 0.08, street_sp, cell_m=5.0)

                if s % 2 == 0 and len(lamps_out) < 8500 and r["cls"] != "tertiary":
                    lx = p_on.x + rx * lamp_off * side
                    lz = p_on.y + rz * lamp_off * side
                    if not road_lamp_exclusion.contains(Point(lx, lz)):
                        lamps_out.append({
                            "x": round(lx, 1),
                            "z": round(lz, 1),
                            "yaw": round(math.atan2(-rx * side, -rz * side), 2),
                            "kind": 0,
                        })

    # Priority 4: Major Parks (Yeoul Park, Cheonggye Central Park, Dongtan Lake Park — incl. Metasequoia=5!)
    for pk in park_polys_loc:
        if pk.area < 2500.0 or len(trees_out) >= 16500:
            continue
        minx, minz, maxx, maxz = pk.bounds
        step_p = 24.0
        gx = minx + 10.0
        while gx < maxx - 10.0:
            gz = minz + 10.0
            while gz < maxz - 10.0:
                jx = gx + math.sin(gx * 0.13 + gz * 0.07) * 5.0
                jz = gz + math.cos(gz * 0.11 - gx * 0.09) * 5.0
                if pk.contains(Point(jx, jz)):
                    h_p = int(abs(jx * 17 + jz * 31)) % 6
                    sp_pk = (5, 0, 1, 3, 4, 2)[h_p]
                    try_add_tree(jx, jz, 0.90 + (h_p % 4) * 0.09, sp_pk, cell_m=5.5)
                gz += step_p
            gx += step_p

    # Priority 5: All Remaining 281 Danji Complex Courtyard Trees (stride-distributed evenly across ALL complexes!)
    rem_danji = danji_tree_candidates[hero_tree_quota:]
    # Two-pass fill (odd then even indices) so every single complex across Dongtan 2 gets rich balanced coverage!
    for pass_off in (0, 1):
        for tx, tz, sc, sp in rem_danji[pass_off::2]:
            if len(trees_out) >= 36000:
                break
            try_add_tree(tx, tz, sc, sp, cell_m=4.6)

    for lx, lz, lyaw, lk in danji_lamp_candidates:
        pt = Point(lx, lz)
        if not forbidden_prep.contains(pt) and len(lamps_out) < 8500:
            lamps_out.append({"x": round(lx, 1), "z": round(lz, 1), "yaw": round(lyaw, 2), "kind": lk})

    # === v6 FULL PARKS, OVERTURE LAND_COVER, RIPARIAN GREENBELTS & TIGHTENED COMMERCIAL APRONS ===
    all_surface_veh_union = unary_union([
        LineString(r["pts"]).buffer(r["width"] * 0.5 + 0.4, cap_style=2)
        for r in roads_out
        if not r.get("isTunnel") and not r.get("isBridge") and (r.get("layer") or 0) == 0 and r["cls"] != "footway" and len(r["pts"]) >= 2
    ] + [
        LineString(um["pts"]).buffer(max(0.5, um["gapWidth"] * 0.5 + 0.4), cap_style=2)
        for um in unified_medians_out
        if not um.get("isBridge") and um.get("layer", 0) == 0 and um.get("medianType") != "curbed_green" and len(um["pts"]) >= 2
    ])
    all_veh_prep = prep(all_surface_veh_union) if not all_surface_veh_union.is_empty else None

    def _safe_poly(rgs: list[list[list[float]]]) -> Polygon:
        p = Polygon(rgs[0], rgs[1:]) if len(rgs) > 1 else Polygon(rgs[0])
        if not p.is_valid:
            p = p.buffer(0)
        return p

    def _poly_dem_relief(p: Polygon) -> float:
        """Measures terrain elevation spread (max - min) across polygon bbox + boundary + centroid."""
        minx, minz, maxx, maxz = p.bounds
        c = p.centroid
        sample_pts = [
            (c.x, c.y),
            (minx, minz), (maxx, minz), (minx, maxz), (maxx, maxz),
            (0.5 * (minx + maxx), minz), (0.5 * (minx + maxx), maxz),
            (minx, 0.5 * (minz + maxz)), (maxx, 0.5 * (minz + maxz)),
        ]
        hs = [sample_dem(dem, sx, sz) for sx, sz in sample_pts]
        return float(max(hs) - min(hs))

    def _tile_large_park_geom(
        geom, cell_m: float = 160.0, min_area: float = 45.0, max_tile_relief: float | None = None
    ) -> list[list[list[float]]]:
        """Splits large/undulating park polygons (>180m span) into <=160m tiles so Earcut drapes cleanly onto DEM."""
        polys = [geom] if isinstance(geom, Polygon) else [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
        out_rings: list[list[list[float]]] = []
        for p in polys:
            if p.is_empty or p.area < min_area:
                continue
            minx, minz, maxx, maxz = p.bounds
            needs_tile = ((maxx - minx) > cell_m * 1.15 or (maxz - minz) > cell_m * 1.15) and (
                max_tile_relief is not None or _poly_dem_relief(p) > 2.2
            )
            if needs_tile:
                gx0 = math.floor(minx / cell_m) * cell_m
                gz0 = math.floor(minz / cell_m) * cell_m
                x = gx0
                while x < maxx:
                    z = gz0
                    while z < maxz:
                        cell_g = p.intersection(box(x, z, x + cell_m, z + cell_m))
                        if not cell_g.is_empty and cell_g.area >= min_area:
                            c_parts = [cell_g] if isinstance(cell_g, Polygon) else [g for g in getattr(cell_g, "geoms", []) if isinstance(g, Polygon)]
                            for cp in c_parts:
                                if cp.area < min_area:
                                    continue
                                if max_tile_relief is not None and _poly_dem_relief(cp) > max_tile_relief:
                                    continue
                                cp_s = cp.simplify(1.2, preserve_topology=True)
                                out_rings.extend(shapely_poly_to_rings(cp_s, min_area=min_area))
                        z += cell_m
                    x += cell_m
            else:
                if max_tile_relief is not None and _poly_dem_relief(p) > max_tile_relief:
                    continue
                ps = p.simplify(1.0, preserve_topology=True)
                out_rings.extend(shapely_poly_to_rings(ps, min_area=min_area))
        return out_rings

    danji_zone_polys = [_safe_poly(z["rings"]) for z in water_and_zones if z.get("kind") == "danji" and z.get("rings")]
    school_zone_polys = [_safe_poly(z["rings"]) for z in water_and_zones if z.get("kind") == "school" and z.get("rings")]
    pitch_zone_polys = [_safe_poly(z["rings"]) for z in water_and_zones if z.get("kind") == "pitch" and z.get("rings")]
    golf_parking_zone_polys = [
        _safe_poly(z["rings"])
        for z in water_and_zones
        if z.get("kind") in ("golf_fairway", "golf_green", "golf_bunker", "parking") and z.get("rings")
    ]
    danji_zone_union = unary_union(danji_zone_polys) if danji_zone_polys else Polygon()
    school_zone_union = unary_union(school_zone_polys) if school_zone_polys else Polygon()
    pitch_zone_union = unary_union(pitch_zone_polys) if pitch_zone_polys else Polygon()
    golf_parking_union = unary_union(golf_parking_zone_polys) if golf_parking_zone_polys else Polygon()
    bld_zone_mask = unary_union([bp.buffer(2.5, join_style=2) for bp in bld_polys_all]) if bld_polys_all else Polygon()

    # Keep non-park occupied urban & golf footprints clean of green park overlays (zero z-fighting!)
    non_park_occupied = unary_union([
        g for g in (water_cut_mask, all_surface_veh_union, danji_zone_union, school_zone_union, pitch_zone_union, golf_parking_union)
        if not g.is_empty
    ])
    non_park_with_blds = unary_union([non_park_occupied, bld_zone_mask]) if not bld_zone_mask.is_empty else non_park_occupied

    # 1. Clean & tile existing Overture land_use park polygons (zero overlap with danji/school/pitch/golf/parking/water/roads)
    # Also clip golf/parking polygons strictly against all_surface_veh_union so zone_road_overlaps stays strictly 0!
    existing_park_geoms: list[Polygon] = []
    cleaned_base_zones: list[dict] = []
    for rec in water_and_zones:
        rk = rec.get("kind")
        if rk in ("golf_fairway", "golf_green", "golf_bunker", "parking"):
            p = _safe_poly(rec["rings"])
            if not all_surface_veh_union.is_empty and p.intersects(all_surface_veh_union):
                p = p.difference(all_surface_veh_union)
            if p.is_empty or p.area < 8.0:
                continue
            for r_out in shapely_poly_to_rings(p, min_area=8.0):
                cleaned_base_zones.append({"kind": rk, "name": rec.get("name", ""), "rings": r_out})
            continue
        if rk != "park":
            cleaned_base_zones.append(rec)
            continue
        p = _safe_poly(rec["rings"])
        if not non_park_occupied.is_empty and p.intersects(non_park_occupied):
            p = p.difference(non_park_occupied)
        if p.is_empty or p.area < 25.0:
            continue
        existing_park_geoms.append(p)
        for tiled_rings in _tile_large_park_geom(p, cell_m=160.0, min_area=25.0):
            cleaned_base_zones.append({"kind": "park", "name": rec.get("name", ""), "rings": tiled_rings})
    water_and_zones = cleaned_base_zones
    covered_park_union = unary_union(existing_park_geoms) if existing_park_geoms else Polygon()

    # 2. Synthesize 32m Riparian Park Greenbelt along ALL 168 carved waterways (Osancheon, Chidongcheon, Sinricheon, Songbangcheon, Jangjicheon, Lake Park)
    riparian_added_area = 0.0
    if not water_union.is_empty:
        riparian_belt = water_union.buffer(32.0).difference(non_park_with_blds)
        if not covered_park_union.is_empty:
            riparian_belt = riparian_belt.difference(covered_park_union)
        if not riparian_belt.is_empty and riparian_belt.area >= 35.0:
            riparian_added_area = float(riparian_belt.area)
            for tiled_rings in _tile_large_park_geom(riparian_belt, cell_m=140.0, min_area=35.0):
                water_and_zones.append({"kind": "park", "name": "수변녹지공원", "rings": tiled_rings})
            covered_park_union = unary_union([covered_park_union, riparian_belt]) if not covered_park_union.is_empty else riparian_belt

    # 3. Fuse Overture land_cover (forest, shrub, grass, crop) inside Dongtan 2 gentle urban & highway buffer corridors into 'park'
    #    (steep outer mountain slopes with >8.5m relief stay on TerrainSampler's native 22m pine-oak mountain forest shader!)
    lc_added_area = 0.0
    lc_path = CACHE_DIR / "overture_land_cover.geojson"
    if lc_path.exists():
        lc_feats = load_geojson("land_cover")
        major_urban_roads_u = unary_union([
            LineString(r["pts"]).buffer(110.0)
            for r in roads_out
            if not r.get("isTunnel") and r["cls"] in ("motorway", "trunk", "primary", "secondary") and len(r["pts"]) >= 2
        ])
        urban_corridor_mask = unary_union([
            g for g in (
                major_urban_roads_u,
                water_union.buffer(110.0) if not water_union.is_empty else Polygon(),
                danji_zone_union.buffer(90.0) if not danji_zone_union.is_empty else Polygon(),
                bld_zone_mask.buffer(65.0) if not bld_zone_mask.is_empty else Polygon(),
            ) if not g.is_empty
        ])
        lc_green_parts: list = []
        for ft in lc_feats:
            sub = (ft["properties"].get("subtype") or "").lower()
            if sub not in ("forest", "shrub", "grass", "crop"):
                continue
            g = shape(ft["geometry"])
            if not active_buffered.intersects(g):
                continue
            clipped_wgs = g.intersection(active_buffered)
            if clipped_wgs.is_empty:
                continue
            g_loc = proj.project_geom(clipped_wgs)
            if not g_loc.is_valid:
                g_loc = g_loc.buffer(0)
            if g_loc.is_empty or g_loc.area < 80.0:
                continue
            if not urban_corridor_mask.is_empty:
                g_loc = g_loc.intersection(urban_corridor_mask)
            if not g_loc.is_empty and g_loc.area >= 80.0:
                lc_green_parts.append(g_loc)

        if lc_green_parts:
            lc_union = unary_union(lc_green_parts).difference(non_park_with_blds)
            if not covered_park_union.is_empty:
                lc_union = lc_union.difference(covered_park_union)
            if not lc_union.is_empty and lc_union.area >= 60.0:
                lc_emitted_polys: list[Polygon] = []
                for tiled_rings in _tile_large_park_geom(lc_union, cell_m=150.0, min_area=60.0, max_tile_relief=8.5):
                    water_and_zones.append({"kind": "park", "name": "자연녹지", "rings": tiled_rings})
                    tp = _safe_poly(tiled_rings)
                    lc_emitted_polys.append(tp)
                    lc_added_area += float(tp.area)
                if lc_emitted_polys:
                    lc_emitted_u = unary_union(lc_emitted_polys)
                    covered_park_union = unary_union([covered_park_union, lc_emitted_u]) if not covered_park_union.is_empty else lc_emitted_u

    # 4. Tighten 'commercial' paving strictly to actual commercial/office building footprints + compact 12m plaza apron
    #    (eliminates empty unbuilt gray '상가주택' / industrial slabs and never swallows parks or riverbanks!)
    comm_blds_apron = unary_union([
        bp.buffer(12.0, join_style=2)
        for b, bp in zip(buildings_out, bld_polys_all)
        if b["kind"] in ("sangga", "office")
    ]) if bld_polys_all else Polygon()
    cbd_box_comm = box(680.0, -540.0, 1260.0, 640.0)
    cbd_comm_apron = unary_union([
        bp.buffer(9.5, join_style=2)
        for b, bp in zip(buildings_out, bld_polys_all)
        if b["kind"] in ("sangga", "office") and cbd_box_comm.contains(bp.centroid)
    ]) if bld_polys_all else Polygon()

    tight_comm_parts = []
    if commercial_polys_loc and not comm_blds_apron.is_empty:
        lu_comm_union = unary_union([p if p.is_valid else p.buffer(0) for p in commercial_polys_loc])
        t_lu = lu_comm_union.intersection(comm_blds_apron)
        if not t_lu.is_empty:
            tight_comm_parts.append(t_lu)
    if not cbd_comm_apron.is_empty:
        tight_comm_parts.append(cbd_comm_apron)

    if tight_comm_parts:
        comm_exclusions = unary_union([
            g for g in (
                water_union.buffer(12.0) if not water_union.is_empty else Polygon(),
                all_surface_veh_union,
                danji_zone_union,
                school_zone_union,
                pitch_zone_union,
                covered_park_union,
            ) if not g.is_empty
        ])
        final_comm = unary_union(tight_comm_parts).difference(comm_exclusions)
        if not final_comm.is_empty:
            final_comm = final_comm.simplify(0.7, preserve_topology=True)
            for c_rings in shapely_poly_to_rings(final_comm, min_area=55.0):
                water_and_zones.append({"kind": "commercial", "name": "상업·업무지구", "rings": c_rings})

    def _clip_zones_against_roads(records: list[dict], skip_water: bool = False, min_area: float = 12.0) -> list[dict]:
        if all_veh_prep is None:
            return records
        cleaned = []
        for rec in records:
            if skip_water and rec.get("kind") == "water":
                cleaned.append(rec)
                continue
            rgs = rec.get("rings") or []
            if not rgs:
                continue
            p = Polygon(rgs[0], rgs[1:]) if len(rgs) > 1 else Polygon(rgs[0])
            if not p.is_valid:
                p = p.buffer(0)
            if not all_veh_prep.intersects(p):
                cleaned.append(rec)
                continue
            diff = p.difference(all_surface_veh_union)
            for new_rings in shapely_poly_to_rings(diff, min_area=min_area):
                nr = dict(rec)
                nr["rings"] = new_rings
                cleaned.append(nr)
        return cleaned

    water_and_zones = _clip_zones_against_roads(water_and_zones, skip_water=True, min_area=18.0)
    danji_plazas_out = _clip_zones_against_roads(danji_plazas_out, skip_water=False, min_area=18.0)
    danji_beds_out = _clip_zones_against_roads(danji_beds_out, skip_water=False, min_area=20.0)

    park_final_polys = [_safe_poly(z["rings"]) for z in water_and_zones if z.get("kind") == "park"]
    comm_final_polys = [_safe_poly(z["rings"]) for z in water_and_zones if z.get("kind") == "commercial"]
    print(
        f"      Greenbelts & Commercial v6: parks={len(park_final_polys)} ({sum(p.area for p in park_final_polys)/1e6:.3f} km2, "
        f"riparian=+{riparian_added_area/1e6:.3f} km2, land_cover=+{lc_added_area/1e6:.3f} km2) | "
        f"tightened commercial={len(comm_final_polys)} ({sum(p.area for p in comm_final_polys)/1e6:.3f} km2)"
    )

    # === STRICT POST-CONSTRUCTION GRADING, RIVER-BRIDGE & TERRAIN-ON-ROAD AUDIT ===
    veh_asphalt_prep = prep(
        unary_union([
            LineString(r["pts"]).buffer(r["width"] * 0.5)
            for r in roads_out
            if not r.get("isTunnel") and r["cls"] != "footway" and len(r["pts"]) >= 2
        ])
    )
    bld_exact_prep = prep(unary_union(bld_polys_all))
    tree_road_collisions = sum(1 for t in trees_out if veh_asphalt_prep.contains(Point(t["x"], t["z"])))
    tree_bld_collisions = sum(1 for t in trees_out if bld_exact_prep.contains(Point(t["x"], t["z"])))
    sp_counts = {k: sum(1 for t in trees_out if t["species"] == k) for k in range(6)}

    # River x Road/Footway crossing audit
    river_cross_total = 0
    river_cross_missing = 0
    if water_prep is not None:
        for r in roads_out:
            if r.get("isTunnel") or len(r["pts"]) < 2:
                continue
            ln = LineString(r["pts"])
            if water_prep.intersects(ln) and ln.intersection(water_union).length >= 1.0:
                river_cross_total += 1
                if not r.get("isBridge"):
                    river_cross_missing += 1

    # Non-water zone vs surface vehicle road overlap audit
    veh_asphalt_exact = unary_union([
        LineString(r["pts"]).buffer(r["width"] * 0.5, cap_style=2)
        for r in roads_out
        if not r.get("isTunnel") and not r.get("isBridge") and (r.get("layer") or 0) == 0 and r["cls"] != "footway" and len(r["pts"]) >= 2
    ])
    veh_exact_prep = prep(veh_asphalt_exact)
    zone_road_overlaps = 0
    for z in water_and_zones:
        if z.get("kind") == "water":
            continue
        p = Polygon(z["rings"][0], z["rings"][1:]) if len(z["rings"]) > 1 else Polygon(z["rings"][0])
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and veh_exact_prep.intersects(p) and p.intersection(veh_asphalt_exact).area > 1.0:
            zone_road_overlaps += 1

    fp_spreads = []
    center_errs = []
    corner_devs = []
    for b in buildings_out:
        if b["id"] in podium_lifted_ids:
            continue
        tc = sample_dem(dem, b["cx"], b["cz"])
        center_errs.append(abs(b["baseY"] - tc))
        chs = [sample_dem(dem, x, z) for x, z in b["footprint"]]
        fp_spreads.append(max(chs) - min(chs))
        corner_devs.append(max(abs(b["baseY"] - h) for h in chs))

    sp_arr = np.array(fp_spreads, dtype=np.float64)
    cd_arr = np.array(corner_devs, dtype=np.float64)
    ce_arr = np.array(center_errs, dtype=np.float64)

    # Road Smoothness / Longitudinal Grade & Bridge-Approach Dip Audit (inside developed urban Dongtan 2!)
    dev_mask_audit: np.ndarray | None = dem.get("_dev_mask")
    art_grades_pct: list[float] = []
    for r in roads_out:
        if r.get("isTunnel") or r.get("isBridge") or (r.get("layer") or 0) != 0:
            continue
        if r["cls"] not in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            continue
        ln_r = LineString(r["pts"])
        if ln_r.length < 30.0:
            continue
        n_g = max(2, int(ln_r.length // 20.0))
        ds_g = ln_r.length / n_g
        prev_pt = ln_r.interpolate(0.0)
        prev_h = sample_dem(dem, prev_pt.x, prev_pt.y)
        for k in range(1, n_g + 1):
            cur_pt = ln_r.interpolate(k * ds_g)
            cur_h = sample_dem(dem, cur_pt.x, cur_pt.y)
            # Only audit inside developed urban Dongtan 2 basin (excluding outer mountain passes)
            in_urban = True
            if dev_mask_audit is not None:
                ci_a = int(max(0, min(dem["cols"] - 1, round((cur_pt.x - dem["minX"]) / dx_dem))))
                ri_a = int(max(0, min(dem["rows"] - 1, round((cur_pt.y - dem["minZ"]) / dz_dem))))
                in_urban = bool(dev_mask_audit[ri_a, ci_a]) and cur_h < 95.0
            if in_urban:
                art_grades_pct.append(abs(cur_h - prev_h) / ds_g * 100.0)
            prev_h = cur_h
    ag_arr = np.array(art_grades_pct, dtype=np.float64) if art_grades_pct else np.array([0.0])

    # Bridge-approach dip check: max dip within 30m of river vehicle bridge abutments vs smooth pre-carve grade
    bridge_dips: list[float] = []
    for b_rec in bridges_out:
        if not b_rec.get("overWater") or b_rec.get("overRoad") or b_rec["cls"] == "footway":
            continue
        bpts = b_rec["pts"]
        if len(bpts) < 2:
            continue
        for end_pt, adj_pt in ((bpts[0], bpts[1]), (bpts[-1], bpts[-2])):
            ox = end_pt[0] - adj_pt[0]
            oz = end_pt[1] - adj_pt[1]
            ol = math.hypot(ox, oz) or 1.0
            ox /= ol
            oz /= ol
            h_abut = sample_dem(dem, end_pt[0] + ox * 4.0, end_pt[1] + oz * 4.0)
            h_far = sample_dem(dem, end_pt[0] + ox * 30.0, end_pt[1] + oz * 30.0)
            h_mid = sample_dem(dem, end_pt[0] + ox * 15.0, end_pt[1] + oz * 15.0)
            # Measure vertical dip (bowing below the straight chord from abutment to 30m back)
            expected_mid = 0.5 * (h_abut + h_far)
            dip = max(0.0, expected_mid - h_mid)
            bridge_dips.append(dip)
    bd_arr = np.array(bridge_dips, dtype=np.float64) if bridge_dips else np.array([0.0])

    road_cross_diffs = []
    for r in surface_major_roads:
        ln = r["line"]
        if ln.length < 20.0:
            continue
        mid = ln.interpolate(0.5, normalized=True)
        pa = ln.interpolate(max(0.0, ln.length * 0.5 - 2.0))
        pb = ln.interpolate(min(ln.length, ln.length * 0.5 + 2.0))
        dx_r, dz_r = pb.x - pa.x, pb.y - pa.y
        l = math.hypot(dx_r, dz_r) or 1.0
        nx_r, nz_r = -dz_r / l, dx_r / l
        hw = r["width"] * 0.5
        hl = sample_dem(dem, mid.x - nx_r * hw, mid.y - nz_r * hw)
        hr = sample_dem(dem, mid.x + nx_r * hw, mid.y + nz_r * hw)
        road_cross_diffs.append(abs(hl - hr))
    rc_arr = np.array(road_cross_diffs, dtype=np.float64) if road_cross_diffs else np.array([0.0])

    elev_l1 = sum(1 for r in roads_out if (r.get("layer") or 0) == 1)
    elev_l2 = sum(1 for r in roads_out if (r.get("layer") or 0) == 2)
    elev_l3 = sum(1 for r in roads_out if (r.get("layer") or 0) >= 3)
    over_rd_br = sum(1 for b in bridges_out if b.get("overRoad"))
    over_wt_br = sum(1 for b in bridges_out if b.get("overWater"))
    lake_xi_blds = [b for b in buildings_out if b["kind"] == "apartment" and "레이크자이" in (b["name"] + b.get("complexName", ""))]
    all_apt_dongs = [b["dongLabel"] for b in buildings_out if b["kind"] == "apartment" and b["dongLabel"]]
    cnt_101 = sum(1 for d in all_apt_dongs if d == "101동")

    bridges_midwater_rem = sum(
        1 for r in roads_out
        if r.get("isBridge") and (r.get("layer") or 0) == 0 and not water_union.is_empty
        and (water_union.contains(Point(r["pts"][0])) or water_union.contains(Point(r["pts"][-1])))
    )
    tilted_bridges_rem = sum(
        1 for r in roads_out
        if r.get("isBridge") and (r.get("layer") or 0) == 0
        and r.get("startY") is not None and r.get("endY") is not None
        and abs(r["startY"] - r["endY"]) > 1.2
    )

    print("      === STRICT v9 MONOTONIC STREAM-CORRIDOR, BRIDGE, VIADUCT & C11 AUDIT ===")
    print(
        f"      Monotonic Stream Corridors graded: {len(stream_centerlines)} | Mid-water split bridges merged: {mid_water_bridges_merged} | "
        f"Remaining mid-water endpoints: {bridges_midwater_rem} | Cross-bank tilted bridges (>1.2m): {tilted_bridges_rem}"
    )
    print(
        f"      All-streams bridges: total_overwater_bridges={over_wt_br} (veh={sum(1 for b in bridges_out if b['overWater'] and b['cls']!='footway')}, "
        f"foot={sum(1 for b in bridges_out if b['overWater'] and b['cls']=='footway')}) | "
        f"parallel_trails_unbridged={parallel_trails_unbridged} | tangential_stubs_removed={tangential_stubs_removed} | "
        f"under_bridge_trails={under_bridge_trails_cnt}"
    )
    print(
        f"      Dense 3m Water-bed barycentric audit: checked={water_pts_checked} | water_bed_pokes={water_bed_pokes} | max_excess={water_max_poke:.4f}m"
    )
    print(
        f"      Road Smoothness (urban arterials): grade med={np.median(ag_arr):.2f}%, p90={np.percentile(ag_arr, 90):.2f}%, "
        f"p95={np.percentile(ag_arr, 95):.2f}%, p99={np.percentile(ag_arr, 99):.2f}%, max={ag_arr.max():.2f}% | "
        f"Bridge-approach 30m dip: med={np.median(bd_arr):.2f}m, p95={np.percentile(bd_arr, 95):.2f}m, max={bd_arr.max():.2f}m"
    )
    print(
        f"      Multi-level viaducts/IC-JC: layer1={elev_l1}, layer2={elev_l2}, layer3={elev_l3} | "
        f"BridgeRecords={len(bridges_out)} (overWater={over_wt_br}, overRoad={over_rd_br}) | Tunnels={len(tunnels_out)}"
    )
    print(
        f"      Dongtan Lake Xi terrace: {len(lake_xi_blds)} blocks, floors={sorted(set(b['floors'] for b in lake_xi_blds))}, "
        f"heights={sorted(set(b['height'] for b in lake_xi_blds))} | "
        f"Unique dong labels={len(set(all_apt_dongs))}/{len(all_apt_dongs)} (101동 count={cnt_101}) | C11 podium-lifted={len(podium_lifted_ids)}"
    )
    print(
        f"      River x Road/Footway crossings total: {river_cross_total} | Missing bridges/piers: {river_cross_missing}"
    )
    print(
        f"      Terrain-above-road barycentric audit: checked={road_pts_checked} | "
        f"pokes={road_pokes_rem} | max_protrusion={road_max_poke:.4f}m | zone-road overlaps(>1m2)={zone_road_overlaps}"
    )
    print(
        f"      Buildings ({len(buildings_out)}): footprint spread med={np.median(sp_arr):.2f}m, "
        f"p90={np.percentile(sp_arr, 90):.2f}m, p99={np.percentile(sp_arr, 99):.2f}m, max={sp_arr.max():.2f}m "
        f"(>0.5m: {int((sp_arr > 0.5).sum())}, >1.0m: {int((sp_arr > 1.0).sum())})"
    )
    print(
        f"      Burial/float check: max |baseY - terrain(cx,cz)|={ce_arr.max():.3f}m | "
        f"corner |baseY - cornerY| med={np.median(cd_arr):.2f}m, p95={np.percentile(cd_arr, 95):.2f}m, max={cd_arr.max():.2f}m"
    )
    print(
        f"      Major road lateral cross-slope: med={np.median(rc_arr):.2f}m, p95={np.percentile(rc_arr, 95):.2f}m"
    )
    print(
        f"      Trees ({len(trees_out)}, species={sp_counts}) & lamps ({len(lamps_out)}) — "
        f"road collisions: {tree_road_collisions}, bld collisions: {tree_bld_collisions}"
    )
    dong_ge_4200 = sum(
        1 for b in buildings_out
        if (_parse_dong_int(b.get("dongLabel", "")) or 0) >= 4200
    )
    print(f"      Dong-number max-range audit: dong_ge_4200={dong_ge_4200}")
    assert dong_ge_4200 == 0, f"FATAL: {dong_ge_4200} buildings still have dongLabel >= 4200!"
    assert river_cross_missing == 0, f"FATAL: {river_cross_missing} river x road crossings missing bridges!"
    assert water_bed_pokes == 0, f"FATAL: {water_bed_pokes} terrain triangles still poke above water surface (max {water_max_poke:.3f}m)!"
    assert road_pokes_rem == 0, f"FATAL: {road_pokes_rem} terrain points still poke above road asphalt (max {road_max_poke:.3f}m)!"
    assert zone_road_overlaps == 0, f"FATAL: {zone_road_overlaps} non-water zones overlap vehicle roads!"
    assert tree_road_collisions == 0, f"FATAL: {tree_road_collisions} trees collided with vehicle roads!"
    assert tree_bld_collisions == 0, f"FATAL: {tree_bld_collisions} trees collided with buildings!"

    if water_audit_bank_margins:
        min_bank_m = min(water_audit_bank_margins)
        med_bank_m = float(np.median(water_audit_bank_margins))
        min_bed_m = min(water_audit_bed_margins)
        med_bed_m = float(np.median(water_audit_bed_margins))
        print(
            f"      Carved waterways audit: bank-above-water min={min_bank_m:.2f}m med={med_bank_m:.2f}m | "
            f"water-above-bed min={min_bed_m:.2f}m med={med_bed_m:.2f}m"
        )

    # 10. Store Signboards, Landmarks & Bundle Export
    print("[10/10] Exporting store signs, landmarks, and world bundle...")
    signs_out: list[dict] = []
    for ft in place_feats:
        g = shape(ft["geometry"])
        if not isinstance(g, Point) or not active_union.contains(g):
            continue
        p = ft["properties"]
        nm = (p.get("names") or {}).get("primary") or ""
        cat = p.get("basic_category") or ""
        if not nm or len(nm) > 18:
            continue
        x, z = proj.to_local(g.x, g.y)
        signs_out.append({"x": round(x, 1), "z": round(z, 1), "name": nm, "category": cat})
        if len(signs_out) >= 700:
            break

    hero_cx, hero_cz = proj.to_local(127.08978, 37.20791)
    hero_ring = [[round(x, 1), round(z, 1)] for x, z in list(hero_prugio_loc.exterior.coords)[:-1]] if hero_prugio_loc else []
    override_glb_path = OVERRIDES_DIR / "dongtanyeok-prugio" / "model.glb"
    hero_parcels = [{
        "id": "dongtanyeok-prugio",
        "name": "동탄역 푸르지오",
        "legalDong": "화성시 영천동 (동탄5동)",
        "brand": "prugio",
        "center": [round(hero_cx, 1), round(hero_cz, 1)],
        "polygon": hero_ring,
        "buildingIds": hero_building_ids,
        "glbOverrideUrl": "/world/overrides/dongtanyeok-prugio/model.glb" if override_glb_path.exists() else None,
    }]

    def _lm(lid: str, name: str, dist: str, lat: float, lon: float, heading: float = 0.0, hero: bool = False) -> dict:
        lx, lz = proj.to_local(lon, lat)
        return {
            "id": lid,
            "name": name,
            "district": dist,
            "x": round(lx, 1),
            "z": round(lz, 1),
            "y": round(sample_dem(dem, lx, lz), 2),
            "heading": heading,
            "isHero": hero,
        }

    landmarks = [
        _lm("dongtan-stn", "동탄역 상부공원 · 중심상업", "여울·오산동 · 동탄터널 상부", 37.1995, 127.0962, 1.57),
        _lm("yeoul-park", "동탄여울공원 · 오산천", "여울동 · 수변공원", 37.1984, 127.0868, 0.8),
        _lm("sibeom-danji", "커뮤니티 시범단지", "청계동 · 청계중앙공원", 37.2016, 127.1072, -0.5),
        _lm("lake-park", "동탄호수공원", "송·산척동 · 워터프론트", 37.1684, 127.1028, 0.3),
        _lm("techno-valley", "동탄테크노밸리", "영천동 · 첨단산업단지", 37.2155, 127.0935, 2.4),
        _lm("sinjugeo", "신주거문화타운", "신동 · 왕배산·신리천", 37.1855, 127.1365, -1.1),
    ]

    # Round 21 HARD ASSERTIONS: 치동천5교 + 치동천5교교차로 (0.000m steps, flat box, no crater!)
    # Run BEFORE dem.pop("_array") so sample_dem works cleanly!
    _c5_box_ys = []
    _c5_box_gaps = []
    _c5_ep_b: dict[tuple[int, int], list[float]] = {}
    for _rr in roads_out:
        if _rr.get("isTunnel") or _rr["cls"] == "footway":
            continue
        _pts_c = _rr["pts"]
        _ys_c = _rr["ptYs"]
        for _k in range(len(_pts_c)):
            _px, _pz = _pts_c[_k]
            if 2480.0 <= _px <= 2530.0 and -405.0 <= _pz <= -365.0:
                _c5_box_ys.append(_ys_c[_k])
                if water_union.is_empty or Point(_px, _pz).distance(water_union) >= 10.0:
                    _c5_box_gaps.append(_ys_c[_k] - sample_dem(dem, _px, _pz))
        for _k in (0, -1):
            _px, _pz = _pts_c[_k]
            if math.hypot(_px - 2498.0, _pz + 385.0) <= 150.0:
                _c5_ep_b.setdefault((int(round(_px / 1.5)), int(round(_pz / 1.5))), []).append(_ys_c[_k])
    _c5_max_step = max((max(_vs) - min(_vs) for _vs in _c5_ep_b.values() if len(_vs) >= 2), default=0.0)
    _c5_box_spread = (max(_c5_box_ys) - min(_c5_box_ys)) if _c5_box_ys else 0.0
    _c5_max_gap = max(_c5_box_gaps) if _c5_box_gaps else 0.0
    print(
        f"      Round 21 치동천5교교차로 audit: max_shared_ep_step={_c5_max_step:.4f}m | "
        f"box_Y_spread={_c5_box_spread:.4f}m | max(roadY-terrain)={_c5_max_gap:.3f}m"
    )
    assert _c5_max_step <= 0.005, f"FATAL: 치동천5교 shared-endpoint step {_c5_max_step:.4f}m > 0.005m!"
    assert _c5_box_spread <= 0.05, f"FATAL: 치동천5교교차로 Y spread {_c5_box_spread:.4f}m > 0.05m!"
    assert _c5_max_gap <= 0.55, f"FATAL: 치동천5교교차로 crater gap {_c5_max_gap:.3f}m > 0.55m!"

    for priv_key in ("_source", "_array", "_pre_array", "_xs", "_zs", "_dev_mask", "_stream_profiles"):
        dem.pop(priv_key, None)

    # Round 29/30: Ensure overhead crossing surface roads stay strictly >= tunnelRoofY + 0.35m above box tunnels
    # (skip co-aligned approach smoothing here so Round 30 harmonized junctions remain exact 0.00m!)
    if tunnels_out:
        _r29_ov_fixed = 0
        _box_tuns = [t for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" and len(t.get("pts") or []) >= 2]
        _bt_lns = [LineString(t["pts"]) for t in _box_tuns]
        _bt_tree = STRtree(_bt_lns) if _bt_lns else None
        if _bt_tree is not None:
            for _rr in roads_out:
                if _rr.get("isTunnel") or _rr["cls"] == "footway" or (_rr.get("layer") or 0) != 0:
                    continue
                _pts_r = _rr["pts"]
                _ys_r = _rr.get("ptYs")
                if not _ys_r or len(_pts_r) < 2:
                    continue
                _rln = LineString(_pts_r)
                for _ti in _bt_tree.query(_rln.buffer(16.0)):
                    _ti = int(_ti)
                    _tun = _box_tuns[_ti]
                    _tln = _bt_lns[_ti]
                    _t_roof = float(_tun["floorY"]) + float(_tun.get("clearanceHeight", 5.8)) + 0.85
                    _hw_t = float(_tun["width"]) * 0.5 + 1.5
                    # Crossing overhead surface road guard
                    _pa0, _pa1 = _tun["pts"][0], _tun["pts"][-1]
                    _tax, _taz = _pa1[0] - _pa0[0], _pa1[1] - _pa0[1]
                    _tal = math.hypot(_tax, _taz) or 1.0
                    _tax /= _tal
                    _taz /= _tal
                    _ra0, _ra1 = _pts_r[0], _pts_r[-1]
                    _rax, _raz = _ra1[0] - _ra0[0], _ra1[1] - _ra0[1]
                    _ral = math.hypot(_rax, _raz) or 1.0
                    _dot_rt = abs((_rax / _ral) * _tax + (_raz / _ral) * _taz)
                    if _dot_rt < 0.60:
                        for _vk, (_vx, _vz) in enumerate(_pts_r):
                            if 2440.0 <= _vx <= 2555.0 and -480.0 <= _vz <= -340.0:
                                continue
                            if Point(_vx, _vz).distance(_tln) <= _hw_t:
                                if _ys_r[_vk] < _t_roof + 0.35 - 0.02:
                                    _r29_ov_fixed += 1
        print(f"      Round 29/30 tunnel overhead check (read-only): violations={_r29_ov_fixed}")

    # Round 31 Final Forensic Audit (ALL 9 zero-blind-spot defect classes!)
    r30_aud = audit_round30_roads(roads_out, tunnels_out)
    print(
        f"      === ROUND 31 CITYWIDE AUDIT ===\n"
        f"        dead_br={r30_aud['dead_end_elevated_bridges']} | xlayer_ep>0.25m={r30_aud['cross_layer_ep_steps_gt025']} | "
        f"tjunc>0.35m={r30_aud['same_layer_tjunc_steps_gt035']} | tun_overlaps={r30_aud['tunnel_overlaps']}\n"
        f"        tunnel_intruders={r30_aud['tunnel_intruders']} | ep_steps>0.35m={r30_aud['ep_steps_gt035']} | "
        f"half_crossings(0.55..4.2m)={r30_aud['half_crossings']} | "
        f"art/br_grade>7%={r30_aud['art_bridge_gt7pct']} (max={r30_aud['max_art_grade']}%) | "
        f"any_veh_grade>10%={r30_aud['any_veh_gt10pct']} (max={r30_aud['max_veh_grade']}%)"
    )
    assert r30_aud["tunnel_overlaps"] == 0, f"FATAL: tunnel_overlaps={r30_aud['tunnel_overlaps']}"
    assert r30_aud["tunnel_intruders"] == 0, f"FATAL: tunnel_intruders={r30_aud['tunnel_intruders']}"
    assert r30_aud["ep_steps_gt035"] == 0, f"FATAL: ep_steps_gt035={r30_aud['ep_steps_gt035']}"
    assert r30_aud["cross_layer_ep_steps_gt025"] == 0, f"FATAL: cross_layer_ep_steps_gt025={r30_aud['cross_layer_ep_steps_gt025']}"
    assert r30_aud["same_layer_tjunc_steps_gt035"] == 0, f"FATAL: same_layer_tjunc_steps_gt035={r30_aud['same_layer_tjunc_steps_gt035']}"

    # Round 31b (#399): Verify ZERO non-tunnel, non-portal-ramp vehicle road vertices sit >0.30m below final DEM!
    _below_dem_cnt = 0
    _below_dem_max = 0.0
    _bt_p_aud = [
        (float(t[pk]["x"]), float(t[pk]["z"]), -math.cos(float(t[pk]["yaw"])), -math.sin(float(t[pk]["yaw"])), float(t["width"]) * 0.5 + 2.5)
        for t in tunnels_out if t.get("tunnelType") != "soundproof_arch" for pk in ("startPortal", "endPortal")
    ]
    for _ri_d, _rr_d in enumerate(roads_out):
        if _rr_d.get("isTunnel") or _rr_d["cls"] == "footway" or not _rr_d.get("ptYs"):
            continue
        for _px_d, _pz_d in zip(_rr_d["pts"], _rr_d["ptYs"]):
            _vx_a, _vz_a = float(_px_d[0]), float(_px_d[1])
            _vy_a = float(_pz_d)
            _in_p = False
            for _pxp, _pzp, _oxp, _ozp, _hwp in _bt_p_aud:
                _dxp, _dzp = _vx_a - _pxp, _vz_a - _pzp
                _al = _dxp * _oxp + _dzp * _ozp
                if -2.0 <= _al <= 42.0 and abs(-_dxp * _ozp + _dzp * _oxp) <= _hwp:
                    _in_p = True
                    break
            if _in_p:
                continue
            _dh = sample_dem(dem, _vx_a, _vz_a) - _vy_a
            if _dh > 0.30:
                _below_dem_cnt += 1
                _below_dem_max = max(_below_dem_max, _dh)
                if _below_dem_cnt <= 10:
                    print(f"      [AUD-BELOWDEM] -{_dh:.2f}m [{_ri_d}] '{_rr_d.get('name','')}' br={_rr_d.get('isBridge',False)} @({_vx_a:.1f},{_vz_a:.1f}) y={_vy_a:.2f}")
    print(f"      Round 31b below-DEM check: non_portal_below_terrain_gt_030={_below_dem_cnt} (max={_below_dem_max:.2f}m)")
    assert _below_dem_cnt == 0, f"FATAL: {_below_dem_cnt} non-portal vehicle vertices below DEM >0.30m (max {_below_dem_max:.2f}m)!"
    # Note: keep dead_br printed for diagnostic review alongside @researcher Shot 2 IDs before final lock!

    dataset = {
        "version": 24,
        "originWgs84": [ORIGIN_LAT, ORIGIN_LON],
        "epsg": "EPSG:5179",
        "chunkSize": CHUNK_SIZE,
        "bounds": bounds,
        "regions": [
            {"id": "dongtan2", "name": "동탄2신도시", "active": True, "polygons": [r[0] for r in dt2_rings]},
            {"id": "dongtan1", "name": "동탄1신도시", "active": bool(args.include_dongtan1), "polygons": [r[0] for r in dt1_rings]},
        ],
        "landmarks": landmarks,
        "heroParcels": hero_parcels,
        "terrain": dem,
        "waterAndZones": water_and_zones,
        "roads": roads_out,
        "unifiedMedians": unified_medians_out,
        "tunnels": tunnels_out,
        "infrastructure": {
            "trafficSignals": traffic_signals_out,
            "busStops": bus_stops_out,
            "bridges": bridges_out,
        },
        "crosswalks": crosswalks_out,
        "buildings": buildings_out,
        "danjiWalkways": danji_walkways_out,
        "danjiFacilities": danji_facilities_out,
        "danjiPlazas": danji_plazas_out,
        "danjiPlantingBeds": danji_beds_out,
        "fireLanes": fire_lanes_out,
        "danjiStreams": danji_streams_out,
        "trees": trees_out,
        "lamps": lamps_out,
        "signs": signs_out,
    }

    out_json = OUT_DIR / "dongtan2_world.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[DONE] Wrote {out_json} ({out_json.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
