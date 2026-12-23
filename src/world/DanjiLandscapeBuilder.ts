import * as THREE from 'three';
import earcut from 'earcut';
import type {
  BuildingRecord,
  DanjiFacilityRecord,
  DanjiStreamRecord,
  DanjiSubZoneRecord,
  DanjiWalkwayRecord,
  FireLaneRecord,
  LampPlacementRecord,
  TreePlacementRecord,
} from '../types/world';
import { getBrandPalette } from './BrandPalettes';
import type { TerrainSystem } from './TerrainSampler';
import type { NightLightFieldUniforms } from './SkyAndLightingSystem';

export interface DanjiExtraData {
  danjiPlazas?: DanjiSubZoneRecord[];
  danjiPlantingBeds?: DanjiSubZoneRecord[];
  fireLanes?: FireLaneRecord[];
  danjiStreams?: DanjiStreamRecord[];
  buildings?: BuildingRecord[];
}

interface MeshBuf {
  pos: number[];
  norm: number[];
  col: number[];
  idx: number[];
  vOff: number;
}

type BufTarget = 'solid' | 'metal' | 'glass' | 'water' | 'glow';

interface LocalFrame {
  cx: number;
  cy: number;
  cz: number;
  cosY: number;
  sinY: number;
}

interface LodChunkEntry {
  object: THREE.Object3D;
  box: THREE.Box3;
  maxVisibleDist: number;
  maxShadowDist: number;
}

function createBuf(): MeshBuf {
  return { pos: [], norm: [], col: [], idx: [], vOff: 0 };
}

function hash1(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function pointInRing(x: number, z: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0], zi = ring[i][1];
    const xj = ring[j][0], zj = ring[j][1];
    const intersect = (zi > z) !== (zj > z) && x < ((xj - xi) * (z - zi)) / (zj - zi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolygonRings(x: number, z: number, rings: [number, number][][]): boolean {
  if (!rings.length || !pointInRing(x, z, rings[0])) return false;
  for (let r = 1; r < rings.length; r++) {
    if (pointInRing(x, z, rings[r])) return false;
  }
  return true;
}

function distPointToSegSq(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number
): number {
  const dx = bx - ax;
  const dz = bz - az;
  const lenSq = dx * dx + dz * dz;
  if (lenSq < 1e-8) return (px - ax) * (px - ax) + (pz - az) * (pz - az);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / lenSq));
  const qx = ax + dx * t;
  const qz = az + dz * t;
  return (px - qx) * (px - qx) + (pz - qz) * (pz - qz);
}

function minDistToRing(px: number, pz: number, ring: [number, number][]): number {
  let minSq = Infinity;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const dSq = distPointToSegSq(px, pz, a[0], a[1], b[0], b[1]);
    if (dSq < minSq) minSq = dSq;
  }
  return Math.sqrt(minSq);
}

function minDistToPolygonRings(px: number, pz: number, rings: [number, number][][]): number {
  let minD = Infinity;
  for (let r = 0; r < rings.length; r++) {
    const d = minDistToRing(px, pz, rings[r]);
    if (d < minD) minD = d;
  }
  return minD;
}

/**
 * Pure-TS Bowyer-Watson Delaunay triangulation on 2D [x, z] points.
 * Returns flat triangle index triples [a, b, c, ...].
 */
function bowyerWatsonDelaunay(pts: [number, number][]): number[] {
  const n = pts.length;
  if (n < 3) return [];

  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pts[i][0], z = pts[i][1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const dx = maxX - minX;
  const dz = maxZ - minZ;
  const dmax = Math.max(dx, dz, 1.0);
  const midX = (minX + maxX) * 0.5;
  const midZ = (minZ + maxZ) * 0.5;

  // Super-triangle vertices appended after real points
  const all: [number, number][] = pts.slice();
  const s0 = n, s1 = n + 1, s2 = n + 2;
  all.push(
    [midX - 20 * dmax, midZ - dmax],
    [midX, midZ + 20 * dmax],
    [midX + 20 * dmax, midZ - dmax]
  );

  interface DTri {
    a: number;
    b: number;
    c: number;
    cx: number;
    cz: number;
    r2: number;
  }

  const makeTri = (a: number, b: number, c: number): DTri | null => {
    const ax = all[a][0], az = all[a][1];
    const bx = all[b][0], bz = all[b][1];
    const cx = all[c][0], cz = all[c][1];
    const d = 2 * (ax * (bz - cz) + bx * (cz - az) + cx * (az - bz));
    if (Math.abs(d) < 1e-10) return null;
    const a2 = ax * ax + az * az;
    const b2 = bx * bx + bz * bz;
    const c2 = cx * cx + cz * cz;
    const ux = (a2 * (bz - cz) + b2 * (cz - az) + c2 * (az - bz)) / d;
    const uz = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    const r2 = (ax - ux) * (ax - ux) + (az - uz) * (az - uz);
    return { a, b, c, cx: ux, cz: uz, r2 };
  };

  const root = makeTri(s0, s1, s2);
  if (!root) return [];
  let triangles: DTri[] = [root];

  for (let p = 0; p < n; p++) {
    const px = all[p][0], pz = all[p][1];
    const bad: DTri[] = [];
    const nextTris: DTri[] = [];

    for (let ti = 0; ti < triangles.length; ti++) {
      const t = triangles[ti];
      const ex = px - t.cx;
      const ez = pz - t.cz;
      if (ex * ex + ez * ez <= t.r2 + 1e-9) {
        bad.push(t);
      } else {
        nextTris.push(t);
      }
    }

    // Extract boundary polygon edges of the cavity (edges occurring exactly once)
    const edgeCount = new Map<string, [number, number, number]>();
    const addEdge = (u: number, v: number) => {
      const key = u < v ? `${u}_${v}` : `${v}_${u}`;
      const prev = edgeCount.get(key);
      if (prev) prev[2]++;
      else edgeCount.set(key, [u, v, 1]);
    };

    for (let bi = 0; bi < bad.length; bi++) {
      const t = bad[bi];
      addEdge(t.a, t.b);
      addEdge(t.b, t.c);
      addEdge(t.c, t.a);
    }

    edgeCount.forEach((e) => {
      if (e[2] === 1) {
        const nt = makeTri(e[0], e[1], p);
        if (nt) nextTris.push(nt);
      }
    });

    triangles = nextTris;
  }

  const out: number[] = [];
  for (let ti = 0; ti < triangles.length; ti++) {
    const t = triangles[ti];
    if (t.a >= n || t.b >= n || t.c >= n) continue;
    out.push(t.a, t.b, t.c);
  }
  return out;
}

/**
 * Triangulates a polygon (with optional holes) using boundary edge subdivision + interior
 * Steiner grid + Bowyer-Watson Delaunay so every triangle tightly conforms to the DEM terrain.
 * Falls back cleanly to `earcut` when no interior Steiner points exist or coverage is incomplete.
 */
function triangulateTerrainConformingPolygon(
  rings: [number, number][][],
  maxEdgeStep: number,
  steinerStep: number
): { pts: [number, number][]; tris: number[] } {
  const flatCoords: number[] = [];
  const holeIndices: number[] = [];
  const boundaryPts: [number, number][] = [];
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;

  for (let r = 0; r < rings.length; r++) {
    const ring = rings[r];
    if (ring.length < 3) continue;
    if (r > 0) holeIndices.push(flatCoords.length / 2);
    for (let i = 0; i < ring.length; i++) {
      const p0 = ring[i];
      const p1 = ring[(i + 1) % ring.length];
      if (r === 0) {
        if (p0[0] < minX) minX = p0[0];
        if (p0[0] > maxX) maxX = p0[0];
        if (p0[1] < minZ) minZ = p0[1];
        if (p0[1] > maxZ) maxZ = p0[1];
      }
      const d = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
      const steps = Math.max(1, Math.min(12, Math.ceil(d / maxEdgeStep)));
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        const px = p0[0] + (p1[0] - p0[0]) * t;
        const pz = p0[1] + (p1[1] - p0[1]) * t;
        flatCoords.push(px, pz);
        boundaryPts.push([px, pz]);
      }
    }
  }

  if (boundaryPts.length < 3) return { pts: [], tris: [] };

  // Compute earcut baseline (and reference area for safety fallback)
  const earTris = earcut(flatCoords, holeIndices, 2);
  let refArea = 0;
  for (let i = 0; i < earTris.length; i += 3) {
    const ia = earTris[i], ib = earTris[i + 1], ic = earTris[i + 2];
    const ax = boundaryPts[ia][0], az = boundaryPts[ia][1];
    const bx = boundaryPts[ib][0], bz = boundaryPts[ib][1];
    const cx = boundaryPts[ic][0], cz = boundaryPts[ic][1];
    refArea += Math.abs((bx - ax) * (cz - az) - (bz - az) * (cx - ax)) * 0.5;
  }

  // Generate interior Steiner grid points strictly inside polygon & away from edges
  const interiorPts: [number, number][] = [];
  const margin = steinerStep * 0.28;
  const spanX = maxX - minX;
  const spanZ = maxZ - minZ;
  if (spanX > steinerStep * 0.8 && spanZ > steinerStep * 0.8) {
    const cols = Math.min(18, Math.max(1, Math.floor(spanX / steinerStep)));
    const rows = Math.min(18, Math.max(1, Math.floor(spanZ / steinerStep)));
    const stepX = spanX / (cols + 1);
    const stepZ = spanZ / (rows + 1);
    for (let ix = 1; ix <= cols; ix++) {
      const gx = minX + ix * stepX;
      for (let iz = 1; iz <= rows; iz++) {
        const gz = minZ + iz * stepZ;
        if (!pointInPolygonRings(gx, gz, rings)) continue;
        if (minDistToPolygonRings(gx, gz, rings) < margin) continue;
        interiorPts.push([gx, gz]);
      }
    }
  }

  if (interiorPts.length === 0) {
    // Orient earcut triangles upward (+Y)
    const out: number[] = [];
    for (let i = 0; i < earTris.length; i += 3) {
      const ia = earTris[i], ib = earTris[i + 1], ic = earTris[i + 2];
      const ax = boundaryPts[ia][0], az = boundaryPts[ia][1];
      const bx = boundaryPts[ib][0], bz = boundaryPts[ib][1];
      const cx = boundaryPts[ic][0], cz = boundaryPts[ic][1];
      if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) out.push(ia, ib, ic);
      else out.push(ia, ic, ib);
    }
    return { pts: boundaryPts, tris: out };
  }

  // Deduplicate points (tolerance 0.05m) before Delaunay
  const pts: [number, number][] = [];
  const seen = new Set<string>();
  const addPt = (p: [number, number]) => {
    const key = `${Math.round(p[0] * 20)}_${Math.round(p[1] * 20)}`;
    if (!seen.has(key)) {
      seen.add(key);
      pts.push(p);
    }
  };
  for (const p of boundaryPts) addPt(p);
  for (const p of interiorPts) addPt(p);

  const rawTris = bowyerWatsonDelaunay(pts);
  const kept: number[] = [];
  let keptArea = 0;

  const insideOrEdge = (x: number, z: number): boolean =>
    pointInPolygonRings(x, z, rings) || minDistToPolygonRings(x, z, rings) < 0.08;

  for (let i = 0; i < rawTris.length; i += 3) {
    const ia = rawTris[i], ib = rawTris[i + 1], ic = rawTris[i + 2];
    const ax = pts[ia][0], az = pts[ia][1];
    const bx = pts[ib][0], bz = pts[ib][1];
    const cx = pts[ic][0], cz = pts[ic][1];
    const cross = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
    const area = Math.abs(cross) * 0.5;
    if (area < 1e-4) continue;

    // Reject triangles outside polygon or bridging across concave notches/holes
    const centX = (ax + bx + cx) / 3;
    const centZ = (az + bz + cz) / 3;
    if (!pointInPolygonRings(centX, centZ, rings)) continue;
    if (
      !insideOrEdge((ax + bx) * 0.5, (az + bz) * 0.5) ||
      !insideOrEdge((bx + cx) * 0.5, (bz + cz) * 0.5) ||
      !insideOrEdge((cx + ax) * 0.5, (cz + az) * 0.5)
    ) {
      continue;
    }

    keptArea += area;
    if (cross < 0) kept.push(ia, ib, ic);
    else kept.push(ia, ic, ib);
  }

  // Safety fallback if Delaunay dropped >10% of area on a pathological narrow polygon
  if (refArea > 1.0 && keptArea < refArea * 0.90) {
    const out: number[] = [];
    for (let i = 0; i < earTris.length; i += 3) {
      const ia = earTris[i], ib = earTris[i + 1], ic = earTris[i + 2];
      const ax = boundaryPts[ia][0], az = boundaryPts[ia][1];
      const bx = boundaryPts[ib][0], bz = boundaryPts[ib][1];
      const cx = boundaryPts[ic][0], cz = boundaryPts[ic][1];
      if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) out.push(ia, ib, ic);
      else out.push(ia, ic, ib);
    }
    return { pts: boundaryPts, tris: out };
  }

  return { pts, tris: kept };
}

/**
 * High-detail Korean Apartment Complex Inner Design (단지내 설계) Builder for all ~281 Dongtan 2 complexes:
 * - Architectural granite/brick plazas, fire-lane boulevards + statutory `소방차 전용구역` markings
 * - Raised granite-curbed planting islands (`화강석 경계석 조경 화단 마운딩`) with multi-layer 3D shrubs,
 *   azalea accents, ornamental grasses & landscape rock gardens (replacing flat grass lawns!)
 * - Winding ecological streams (`단지 실개천`) with river cobbles, animated water & arched wooden footbridges
 * - High-detail multi-part 3D Korean danji facilities:
 *   Brand Munju gates (with atlased backlit complex signage), curved glass-ribbed underground parking ramps
 *   (`2.3m` bar), terraced central plazas + pergolas, Seokgasan rockery waterfalls & ponds, glass-and-timber
 *   tea-house cafes, sunken community amphitheater plazas, community centers, themed playgrounds (`조합놀이대`
 *   with pitched roofs, curved slides, swings, shade sails & colorful EPDM), fenced sports courts + outdoor
 *   fitness machines, covered bicycle shelters, and louvered clean-house recycling pavilions.
 * - Boulevard streetlamps & warm 3000K garden bollards (`잔디등`).
 * - Trees are owned and mounted separately by `HighQualityTrees` (zero low-poly dodecahedron trees here).
 */
export class DanjiLandscapeBuilder {
  public readonly group = new THREE.Group();
  private streetBulbMat!: THREE.MeshStandardMaterial;
  private bollardGlowMat!: THREE.MeshStandardMaterial;
  private facilityGlowMat!: THREE.MeshStandardMaterial;
  private munjuSignMat!: THREE.MeshStandardMaterial;
  private readonly lodChunks: LodChunkEntry[] = [];
  private readonly gridN = 4;
  private gridMinX = -2400;
  private gridMinZ = -2400;
  private gridSpanX = 4800;
  private gridSpanZ = 4800;
  private waterUniforms = {
    uTime: { value: 0 },
    uNightMix: { value: 0 },
  };

  constructor(
    walkways: DanjiWalkwayRecord[],
    facilities: DanjiFacilityRecord[],
    _trees: TreePlacementRecord[],
    lamps: LampPlacementRecord[],
    private readonly terrain: TerrainSystem,
    extra?: DanjiExtraData
  ) {
    this.group.name = 'DanjiInnerLandscape';

    const danjiPlazas = extra?.danjiPlazas ?? [];
    const danjiPlantingBeds = extra?.danjiPlantingBeds ?? [];
    const fireLanes = extra?.fireLanes ?? [];
    const danjiStreams = extra?.danjiStreams ?? [];

    this.initSpatialGrid(danjiPlantingBeds, facilities, lamps);
    this.buildDanjiPlazas(danjiPlazas);
    this.buildFireLanes(fireLanes);
    this.buildDanjiWalkways(walkways);
    this.buildPlantingBeds(danjiPlantingBeds);
    this.buildDanjiStreams(danjiStreams);
    this.buildDanjiFacilities(facilities);
    this.buildLamps(lamps);
    this.buildPodiumRooftopSkyGardens(extra?.buildings ?? []);
  }

  private initSpatialGrid(
    beds: DanjiSubZoneRecord[],
    facilities: DanjiFacilityRecord[],
    lamps: LampPlacementRecord[]
  ): void {
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    const expand = (x: number, z: number) => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    };
    for (const f of facilities) expand(f.x, f.z);
    for (const l of lamps) expand(l.x, l.z);
    for (const b of beds) {
      if (b.rings.length && b.rings[0].length) expand(b.rings[0][0][0], b.rings[0][0][1]);
    }
    if (!Number.isFinite(minX) || maxX - minX < 100 || maxZ - minZ < 100) {
      minX = -2400; maxX = 2400; minZ = -2400; maxZ = 2400;
    }
    this.gridMinX = minX - 20;
    this.gridMinZ = minZ - 20;
    this.gridSpanX = Math.max(200, maxX - minX + 40);
    this.gridSpanZ = Math.max(200, maxZ - minZ + 40);
  }

  private getCellIndex(x: number, z: number): number {
    const col = Math.max(
      0,
      Math.min(this.gridN - 1, Math.floor(((x - this.gridMinX) / this.gridSpanX) * this.gridN))
    );
    const row = Math.max(
      0,
      Math.min(this.gridN - 1, Math.floor(((z - this.gridMinZ) / this.gridSpanZ) * this.gridN))
    );
    return row * this.gridN + col;
  }

  private registerLodChunk(
    object: THREE.Object3D,
    box: THREE.Box3,
    maxVisibleDist: number,
    maxShadowDist: number
  ): void {
    this.group.add(object);
    this.lodChunks.push({ object, box, maxVisibleDist, maxShadowDist });
  }

  private readonly nightLightDummyTex = (() => {
    const t = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, THREE.RGBAFormat);
    t.needsUpdate = true;
    return t;
  })();
  private readonly nightLightUniforms = {
    uNightLightMap: { value: this.nightLightDummyTex as THREE.DataTexture },
    uNightLightBounds: { value: new THREE.Vector4(0, 0, 0.0001, 0.0001) },
    uNightLightIntensity: { value: 0 },
  };
  private readonly compiledNightShaders: Array<Record<string, THREE.IUniform>> = [];

  /** Connects the shared baked urban streetlight field to courtyard plazas, walkways, fire lanes, garden mounds & rooftop sky-gardens. */
  public setNightLightField(uniforms: NightLightFieldUniforms): void {
    this.nightLightUniforms.uNightLightMap = uniforms.uNightLightMap;
    this.nightLightUniforms.uNightLightBounds = uniforms.uNightLightBounds;
    this.nightLightUniforms.uNightLightIntensity = uniforms.uNightLightIntensity;
    for (const s of this.compiledNightShaders) {
      s.uNightLightMap = uniforms.uNightLightMap;
      s.uNightLightBounds = uniforms.uNightLightBounds;
      s.uNightLightIntensity = uniforms.uNightLightIntensity;
    }
  }

  /**
   * Adds baked streetlamp/courtyard light pools (zero GPU point lights) plus a gentle warm bollard-glow ambient
   * to an existing standard material. Zero effect in daytime (`uNightLightIntensity === 0`).
   */
  private attachNightLightField(
    mat: THREE.MeshStandardMaterial,
    cacheTag: string,
    rScale: number,
    gScale: number,
    bScale: number,
    baseLift: number,
    warmAmbient: number
  ): void {
    const prevCompile = mat.onBeforeCompile;
    const prevCacheKey = mat.customProgramCacheKey?.bind(mat);
    mat.customProgramCacheKey = () => `${prevCacheKey ? prevCacheKey() : ''}_dnl_${cacheTag}`;
    mat.onBeforeCompile = (shader, renderer) => {
      if (prevCompile) prevCompile(shader, renderer);
      shader.uniforms.uNightLightMap = this.nightLightUniforms.uNightLightMap;
      shader.uniforms.uNightLightBounds = this.nightLightUniforms.uNightLightBounds;
      shader.uniforms.uNightLightIntensity = this.nightLightUniforms.uNightLightIntensity;
      this.compiledNightShaders.push(shader.uniforms);

      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vDnlWorld;')
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
          vec4 dnlWp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            dnlWp = instanceMatrix * dnlWp;
          #endif
          vDnlWorld = (modelMatrix * dnlWp).xyz;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform sampler2D uNightLightMap;
          uniform vec4 uNightLightBounds;
          uniform float uNightLightIntensity;
          varying vec3 vDnlWorld;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          if (uNightLightIntensity > 0.001) {
            vec3 dnlLight = vec3(1.0, 0.72, 0.38) * ${warmAmbient.toFixed(3)};
            vec2 dnlUv = vec2(
              (vDnlWorld.x - uNightLightBounds.x) * uNightLightBounds.z,
              (vDnlWorld.z - uNightLightBounds.y) * uNightLightBounds.w
            );
            if (dnlUv.x >= 0.0 && dnlUv.x <= 1.0 && dnlUv.y >= 0.0 && dnlUv.y <= 1.0) {
              vec3 dnlPool = texture2D(uNightLightMap, dnlUv).rgb;
              dnlLight +=
                dnlPool.r * vec3(1.0, 0.78, 0.46) * ${rScale.toFixed(3)} +
                dnlPool.g * vec3(1.0, 0.68, 0.34) * ${gScale.toFixed(3)} +
                dnlPool.b * vec3(0.86, 0.92, 1.0) * ${bScale.toFixed(3)};
            }
            totalEmissiveRadiance += dnlLight * (diffuseColor.rgb + ${baseLift.toFixed(3)}) * uNightLightIntensity;
          }`
        );
    };
  }

  public update(nightMix: number, elapsedSec?: number, cameraPos?: THREE.Vector3): void {
    if (elapsedSec !== undefined) {
      this.waterUniforms.uTime.value = elapsedSec;
    } else {
      this.waterUniforms.uTime.value += 0.016;
    }
    this.waterUniforms.uNightMix.value = nightMix;

    const active = nightMix > 0.16;
    if (this.streetBulbMat) {
      this.streetBulbMat.emissiveIntensity = active
        ? THREE.MathUtils.lerp(0.2, 4.6, nightMix)
        : 0.0;
    }
    if (this.bollardGlowMat) {
      this.bollardGlowMat.emissiveIntensity = active
        ? THREE.MathUtils.lerp(0.25, 3.8, nightMix)
        : 0.06;
    }
    if (this.facilityGlowMat) {
      this.facilityGlowMat.emissiveIntensity = active
        ? THREE.MathUtils.lerp(0.35, 3.1, nightMix)
        : 0.14;
    }
    if (this.munjuSignMat) {
      this.munjuSignMat.emissiveIntensity = active
        ? THREE.MathUtils.lerp(0.25, 1.35, nightMix)
        : 0.12;
    }

    // Per-chunk distance + shadow culling aligned with horizon blur radius (massive GPU/shadow savings!)
    if (cameraPos && this.lodChunks.length > 0) {
      for (let i = 0; i < this.lodChunks.length; i++) {
        const c = this.lodChunks[i];
        const dist = c.box.distanceToPoint(cameraPos);
        const vis = dist < c.maxVisibleDist;
        c.object.visible = vis;
        if (vis && c.maxShadowDist > 0) {
          c.object.castShadow = dist < c.maxShadowDist;
        }
      }
    }
  }

  // ============================================================================
  // 1. ARCHITECTURAL GRANITE COURTYARD & ENTRY PLAZAS (화강석 판석 광장)
  // ============================================================================
  private buildDanjiPlazas(plazas: DanjiSubZoneRecord[]): void {
    if (!plazas.length) return;

    const pos: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const curbBuf = createBuf();
    const cCentral = new THREE.Color('#b6aa96'); // Warm sandstone-beige designer plaza base
    const cEntry = new THREE.Color('#bfb7a8'); // Warm flamed granite lobby entry plaza
    const cSunken = new THREE.Color('#a0988b'); // Refined warm slate-granite sunken deck
    const cCoping = new THREE.Color('#b0aba2'); // Crisp chamfered granite coping

    for (const p of plazas) {
      if (!p.rings.length) continue;

      const { pts, tris } = triangulateTerrainConformingPolygon(p.rings, 10.0, 12.0);
      if (!tris.length) continue;

      const tint =
        p.style === 'entry_plaza'
          ? cEntry
          : p.style === 'sunken_plaza'
          ? cSunken
          : cCentral;
      // Seated cleanly above base danji (+0.20m) and below raised vehicle roads (+0.34m)
      const yOff = p.style === 'entry_plaza' ? 0.255 : 0.24;

      const samplePlazaY = (wx: number, wz: number) => this.terrain.getHeightAt(wx, wz) + yOff;
      const pushPlazaVert = (wx: number, wz: number): number => {
        const wy = samplePlazaY(wx, wz);
        pos.push(wx, wy, wz);
        const vShift = ((Math.sin(wx * 0.08 + wz * 0.06) + 1) * 0.5 - 0.5) * 0.03;
        col.push(
          THREE.MathUtils.clamp(tint.r + vShift, 0, 1),
          THREE.MathUtils.clamp(tint.g + vShift, 0, 1),
          THREE.MathUtils.clamp(tint.b + vShift, 0, 1)
        );
        return vOff++;
      };

      const baseV = vOff;
      for (let i = 0; i < pts.length; i++) {
        pushPlazaVert(pts[i][0], pts[i][1]);
      }

      const emitPlazaTri = (ia: number, ib: number, ic: number, depth: number): void => {
        const ax = pos[ia * 3], ay = pos[ia * 3 + 1], az = pos[ia * 3 + 2];
        const bx = pos[ib * 3], by = pos[ib * 3 + 1], bz = pos[ib * 3 + 2];
        const cx = pos[ic * 3], cy = pos[ic * 3 + 1], cz = pos[ic * 3 + 2];
        const lab = (ax - bx) * (ax - bx) + (az - bz) * (az - bz);
        const lbc = (bx - cx) * (bx - cx) + (bz - cz) * (bz - cz);
        const lca = (cx - ax) * (cx - ax) + (cz - az) * (cz - az);
        const maxL2 = Math.max(lab, lbc, lca);
        const centX = (ax + bx + cx) / 3, centZ = (az + bz + cz) / 3;
        const centY = (ay + by + cy) / 3;
        const centTerr = this.terrain.getHeightAt(centX, centZ);
        if (depth < 4 && (maxL2 > 144.0 || centY < centTerr + 0.14)) {
          if (lab >= lbc && lab >= lca) {
            const m = pushPlazaVert((ax + bx) * 0.5, (az + bz) * 0.5);
            emitPlazaTri(ia, m, ic, depth + 1);
            emitPlazaTri(m, ib, ic, depth + 1);
          } else if (lbc >= lab && lbc >= lca) {
            const m = pushPlazaVert((bx + cx) * 0.5, (bz + cz) * 0.5);
            emitPlazaTri(ia, ib, m, depth + 1);
            emitPlazaTri(ia, m, ic, depth + 1);
          } else {
            const m = pushPlazaVert((cx + ax) * 0.5, (cz + az) * 0.5);
            emitPlazaTri(ia, ib, m, depth + 1);
            emitPlazaTri(m, ib, ic, depth + 1);
          }
          return;
        }
        // Final micro-clearance lift if a tiny ridge still sits inside a small triangle
        const need = centTerr + 0.16 - centY;
        if (need > 0) {
          pos[ia * 3 + 1] += need;
          pos[ib * 3 + 1] += need;
          pos[ic * 3 + 1] += need;
        }
        idx.push(ia, ib, ic);
      };

      for (let i = 0; i < tris.length; i += 3) {
        emitPlazaTri(baseV + tris[i], baseV + tris[i + 1], baseV + tris[i + 2], 0);
      }

      // Subtle granite coping edge along central & sunken plaza borders
      if (p.style !== 'entry_plaza' && p.rings[0].length >= 3) {
        this.appendPerimeterCurb(p.rings[0], 0.22, p.curbHeight ?? 0.22, cCoping, curbBuf, 0.20);
      }
    }

    if (idx.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
      geom.setIndex(idx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.84,
        metalness: 0.03,
        polygonOffset: true,
        polygonOffsetFactor: -2.5,
        polygonOffsetUnits: -2.5,
      });

      // Procedural Korean Multi-Tone Designer Plaza Tiles (warm sandstone + clay-taupe + dark slate frame bands!)
      mat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vPlazaWorld;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvPlazaWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec3 vPlazaWorld;
            float pHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float dCam = length(cameraPosition - vPlazaWorld);
            float fade = 1.0 - smoothstep(550.0, 1650.0, dCam);
            // Multi-tone Korean designer plaza tile palette (calibrated in linear space!)
            vec3 tileSand = vec3(0.36, 0.31, 0.24);     // Warm cream-sandstone (#d4c9b6)
            vec3 tileGranite = vec3(0.25, 0.235, 0.21); // Soft warm granite (#b8b3aa)
            vec3 tileClay = vec3(0.28, 0.165, 0.11);    // Warm terracotta-clay accent (#a8765c)
            vec3 tileSlate = vec3(0.095, 0.10, 0.11);   // Charcoal granite divider band (#5e6268)

            // Running-bond modular designer tiles (0.8m x 0.4m)
            vec2 tileCoord = vec2(vPlazaWorld.x / 0.8, vPlazaWorld.z / 0.4);
            float rowId = floor(tileCoord.y);
            tileCoord.x += mod(rowId, 2.0) * 0.5;
            vec2 cellId = floor(tileCoord);
            vec2 cellUv = fract(tileCoord);
            float rnd = pHash(cellId);

            // Base warm multi-tone tile mix
            vec3 cTile = rnd < 0.52 ? tileSand : (rnd < 0.82 ? tileGranite : tileClay);
            cTile += (pHash(cellId + 19.3) - 0.5) * 0.035;

            // Architectural 3.6m x 3.6m geometric dark-granite grid + diagonal inner accent motif
            vec2 blkUv = fract(vPlazaWorld.xz / 3.6);
            float frameBand = max(
              1.0 - smoothstep(0.0, 0.065, min(blkUv.x, 1.0 - blkUv.x)),
              1.0 - smoothstep(0.0, 0.065, min(blkUv.y, 1.0 - blkUv.y))
            );
            float innerDiamond = 1.0 - smoothstep(0.28, 0.34, abs(blkUv.x - 0.5) + abs(blkUv.y - 0.5));
            cTile = mix(cTile, tileSand * 1.08, innerDiamond * 0.45);
            cTile = mix(cTile, tileSlate, frameBand * 0.82);

            if (fade > 0.01) {
              float groutX = 1.0 - smoothstep(0.0, 0.045, min(cellUv.x, 1.0 - cellUv.x));
              float groutY = 1.0 - smoothstep(0.0, 0.065, min(cellUv.y, 1.0 - cellUv.y));
              float grout = max(groutX, groutY);
              cTile = mix(cTile, cTile * 0.58, grout * 0.72 * fade);
            }
            // Subtle macro blend at far distance so plaza stays warm & structured
            diffuseColor.rgb = clamp(mix(mix(tileSand, tileGranite, 0.45), cTile, 0.35 + 0.65 * fade), 0.0, 1.0);`
          );
      };

      this.attachNightLightField(mat, 'plaza', 0.36, 0.50, 0.18, 0.08, 0.28);
      const mesh = new THREE.Mesh(geom, mat);
      mesh.receiveShadow = true;
      mesh.name = 'DanjiGranitePlazas';
      this.group.add(mesh);
    }

    if (curbBuf.idx.length > 0) {
      const cMesh = this.finalizeBuf(
        curbBuf,
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.76, metalness: 0.04 }),
        'DanjiPlazaCoping',
        true
      );
      this.group.add(cMesh);
    }
  }

  // ============================================================================
  // 2. EMERGENCY FIRE-LANE BOULEVARDS & `소방차 전용구역` MARKINGS
  // ============================================================================
  private buildFireLanes(fireLanes: FireLaneRecord[]): void {
    if (!fireLanes.length) return;

    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const allPads: Array<{ x: number; z: number; yaw: number }> = [];

    for (const fl of fireLanes) {
      if (fl.pads) {
        for (const pad of fl.pads) allPads.push(pad);
      }
      if (fl.pts.length < 2) continue;

      const halfW = fl.width * 0.5;
      const resampled = this.resamplePolyline(fl.pts, 6.0);
      const startV = vOff;
      let along = 0;

      for (let i = 0; i < resampled.length; i++) {
        const [px, pz] = resampled[i];
        if (i > 0) along += Math.hypot(px - resampled[i - 1][0], pz - resampled[i - 1][1]);
        const [nx, nz] = this.polylineNormalAt(resampled, i);
        const hL = this.terrain.getHeightAt(px - nx * halfW, pz - nz * halfW);
        const hC = this.terrain.getHeightAt(px, pz);
        const hR = this.terrain.getHeightAt(px + nx * halfW, pz + nz * halfW);
        const yTop = Math.max(hL, hC, hR) + 0.23;
        pos.push(px - nx * halfW, yTop, pz - nz * halfW, px + nx * halfW, yTop, pz + nz * halfW);
        uv.push(-1, along, 1, along);
        vOff += 2;
      }

      for (let i = 0; i < resampled.length - 1; i++) {
        const a = startV + i * 2;
        const t1a = a, t1b = a + 1, t1c = a + 2;
        const t2a = a + 1, t2b = a + 3, t2c = a + 2;
        const c1x = (pos[t1a*3] + pos[t1b*3] + pos[t1c*3]) / 3;
        const c1z = (pos[t1a*3+2] + pos[t1b*3+2] + pos[t1c*3+2]) / 3;
        const n1 = this.terrain.getHeightAt(c1x, c1z) + 0.18 - (pos[t1a*3+1] + pos[t1b*3+1] + pos[t1c*3+1]) / 3;
        if (n1 > 0) { pos[t1a*3+1] += n1; pos[t1b*3+1] += n1; pos[t1c*3+1] += n1; }
        const c2x = (pos[t2a*3] + pos[t2b*3] + pos[t2c*3]) / 3;
        const c2z = (pos[t2a*3+2] + pos[t2b*3+2] + pos[t2c*3+2]) / 3;
        const n2 = this.terrain.getHeightAt(c2x, c2z) + 0.18 - (pos[t2a*3+1] + pos[t2b*3+1] + pos[t2c*3+1]) / 3;
        if (n2 > 0) { pos[t2a*3+1] += n2; pos[t2b*3+1] += n2; pos[t2c*3+1] += n2; }
        idx.push(t1a, t1b, t1c, t2a, t2b, t2c);
      }
    }

    if (idx.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      geom.setIndex(idx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.86,
        metalness: 0.03,
        polygonOffset: true,
        polygonOffsetFactor: -3,
        polygonOffsetUnits: -3,
      });

      // Korean Eco-Grass Paver Fire Lanes (`잔디블록 / 패턴 투수블록 소방차 동선`) with granite curbs!
      mat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec2 vFireUv;\nvarying vec3 vFireWorld;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvFireUv = uv;\nvFireWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec2 vFireUv;
            varying vec3 vFireWorld;
            float flHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float absU = abs(vFireUv.x);
            // Korean eco-grass paver grid (잔디블록) + warm architectural granite border curbs (linear space)
            vec3 paverBlock = vec3(0.21, 0.20, 0.185);  // Warm light-grey concrete eco-block
            vec3 grassCell  = vec3(0.085, 0.165, 0.052); // Lush turf inside concrete paver grid!
            vec3 curbTone   = vec3(0.31, 0.295, 0.265); // Natural granite curb strip
            float curb = smoothstep(0.84, 0.88, absU);
            float fade = 1.0 - smoothstep(550.0, 1650.0, length(cameraPosition - vFireWorld));

            // 0.36m concrete grid cells with grass centers
            vec2 gpUv = fract(vec2(vFireUv.x * 8.0, vFireUv.y * 2.8));
            float isGrassHole = step(0.22, gpUv.x) * step(gpUv.x, 0.78) * step(0.22, gpUv.y) * step(gpUv.y, 0.78);
            // Smooth blended eco-grass-paver tone at far distance, crisp honeycomb grid up close
            vec3 ecoBlend = mix(paverBlock, grassCell, 0.42);
            vec3 ecoGrid = mix(paverBlock, grassCell, isGrassHole * 0.82);
            vec3 col = mix(mix(ecoBlend, ecoGrid, fade), curbTone, curb);
            if (fade > 0.01) {
              float grain = (flHash(floor(vFireWorld.xz * 9.0)) - 0.5) * 0.025;
              col += grain * fade;
            }
            diffuseColor.rgb = clamp(col, 0.0, 1.0);`
          );
      };

      this.attachNightLightField(mat, 'fireLane', 0.38, 0.34, 0.20, 0.07, 0.16);
      const mesh = new THREE.Mesh(geom, mat);
      mesh.receiveShadow = true;
      mesh.name = 'DanjiFireLanes';
      this.group.add(mesh);
    }

    // Statutory Korean `소방차 전용구역` (6m × 12m) Yellow/Red Pavement Markings partitioned into 4×4 LOD chunks!
    if (allPads.length > 0) {
      const tex = this.createFireZoneMarkingTexture();
      const padGeom = new THREE.PlaneGeometry(12.0, 5.8);
      padGeom.rotateX(-Math.PI / 2);

      const padMat = new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        roughness: 0.78,
        metalness: 0.02,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -4,
        polygonOffsetUnits: -4,
      });

      const dummy = new THREE.Object3D();
      this.buildChunkedInstancedMesh(
        allPads,
        (p) => [p.x, p.z],
        padGeom,
        padMat,
        'FireTruckDedicatedZones',
         4800,
         0,
         6.5,
        false,
        (inst, p, idxInChunk, box) => {
          const cy = Math.cos(-p.yaw);
          const sy = Math.sin(-p.yaw);
          const hC = this.terrain.getHeightAt(p.x, p.z);
          const h1 = this.terrain.getHeightAt(p.x + 5.8 * cy - 2.7 * sy, p.z + 5.8 * sy + 2.7 * cy);
          const h2 = this.terrain.getHeightAt(p.x - 5.8 * cy - 2.7 * sy, p.z - 5.8 * sy + 2.7 * cy);
          const h3 = this.terrain.getHeightAt(p.x + 5.8 * cy + 2.7 * sy, p.z + 5.8 * sy - 2.7 * cy);
          const h4 = this.terrain.getHeightAt(p.x - 5.8 * cy + 2.7 * sy, p.z - 5.8 * sy - 2.7 * cy);
          const y = Math.max(hC, h1, h2, h3, h4) + 0.265;
          dummy.position.set(p.x, y, p.z);
          dummy.rotation.set(0, -p.yaw, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          inst.setMatrixAt(idxInChunk, dummy.matrix);
          box.expandByPoint(dummy.position);
        }
      );
    }
  }

  private createFireZoneMarkingTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 512, 256);

    // Rich dark brushed concrete backing inside the fire zone rectangle
    ctx.fillStyle = 'rgba(38, 41, 46, 0.92)';
    ctx.fillRect(10, 10, 492, 236);

    // Crisp Korean Statutory Red outer border + Highway Yellow inner frame
    ctx.strokeStyle = '#b8261e';
    ctx.lineWidth = 14;
    ctx.strokeRect(16, 16, 480, 224);

    ctx.strokeStyle = '#e5b414';
    ctx.lineWidth = 7;
    ctx.strokeRect(32, 32, 448, 192);

    // Diagonal corner hazard bars
    ctx.strokeStyle = 'rgba(232, 184, 24, 0.92)';
    ctx.lineWidth = 6;
    for (const [x0, y0, x1, y1] of [
      [34, 66, 66, 34],
      [446, 34, 478, 66],
      [34, 190, 66, 222],
      [446, 222, 478, 190],
    ]) {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    // Statutory Yellow Triangle (`△`) + Crisp Korean Text `소방차 전용구역`
    ctx.strokeStyle = '#e8b818';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(256, 52);
    ctx.lineTo(298, 118);
    ctx.lineTo(214, 118);
    ctx.closePath();
    ctx.stroke();

    ctx.fillStyle = '#e8b818';
    ctx.font = '800 42px "Pretendard", "Noto Sans KR", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('소방차 전용구역', 256, 174);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  // ============================================================================
  // 3. KOREAN DESIGNER INTERLOCKING TILE WALKWAYS (디자인 보도블럭 · 점토블럭 산책로)
  // ============================================================================
  private buildDanjiWalkways(walkways: DanjiWalkwayRecord[]): void {
    if (!walkways.length) return;

    const pos: number[] = [];
    const uv: number[] = [];
    const col: number[] = [];
    const styleAttr: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const cProm = new THREE.Color('#c9bda8'); // Warm sandstone-beige designer block promenade
    const cTrail = new THREE.Color('#9e6c52'); // Warm terracotta clay-brick garden stroll trail
    const cEntry = new THREE.Color('#beb6a8'); // Patterned flamed granite lobby entry apron

    for (const w of walkways) {
      if (w.pts.length < 2) continue;
      const halfW = w.width * 0.5;
      const yLift = w.style === 'promenade' ? 0.27 : w.style === 'entry' ? 0.28 : 0.25;
      const tint = w.style === 'promenade' ? cProm : w.style === 'entry' ? cEntry : cTrail;
      const sVal = w.style === 'promenade' ? 0.0 : w.style === 'trail' ? 1.0 : 2.0;
      const resampled = this.resamplePolyline(w.pts, 6.0);

      const startV = vOff;
      let along = 0;
      for (let i = 0; i < resampled.length; i++) {
        const [px, pz] = resampled[i];
        if (i > 0) along += Math.hypot(px - resampled[i - 1][0], pz - resampled[i - 1][1]);
        const [nx, nz] = this.polylineNormalAt(resampled, i);
        const hL = this.terrain.getHeightAt(px - nx * halfW, pz - nz * halfW);
        const hC = this.terrain.getHeightAt(px, pz);
        const hR = this.terrain.getHeightAt(px + nx * halfW, pz + nz * halfW);
        const yTop = Math.max(hL, hC, hR) + yLift;
        pos.push(px - nx * halfW, yTop, pz - nz * halfW, px + nx * halfW, yTop, pz + nz * halfW);
        uv.push(-1, along, 1, along);
        col.push(tint.r, tint.g, tint.b, tint.r, tint.g, tint.b);
        styleAttr.push(sVal, sVal);
        vOff += 2;
      }

      for (let i = 0; i < resampled.length - 1; i++) {
        const a = startV + i * 2;
        const t1a = a, t1b = a + 1, t1c = a + 2;
        const t2a = a + 1, t2b = a + 3, t2c = a + 2;
        const c1x = (pos[t1a*3] + pos[t1b*3] + pos[t1c*3]) / 3;
        const c1z = (pos[t1a*3+2] + pos[t1b*3+2] + pos[t1c*3+2]) / 3;
        const n1 = this.terrain.getHeightAt(c1x, c1z) + 0.18 - (pos[t1a*3+1] + pos[t1b*3+1] + pos[t1c*3+1]) / 3;
        if (n1 > 0) { pos[t1a*3+1] += n1; pos[t1b*3+1] += n1; pos[t1c*3+1] += n1; }
        const c2x = (pos[t2a*3] + pos[t2b*3] + pos[t2c*3]) / 3;
        const c2z = (pos[t2a*3+2] + pos[t2b*3+2] + pos[t2c*3+2]) / 3;
        const n2 = this.terrain.getHeightAt(c2x, c2z) + 0.18 - (pos[t2a*3+1] + pos[t2b*3+1] + pos[t2c*3+1]) / 3;
        if (n2 > 0) { pos[t2a*3+1] += n2; pos[t2b*3+1] += n2; pos[t2c*3+1] += n2; }
        idx.push(t1a, t1b, t1c, t2a, t2b, t2c);
      }
    }

    if (!idx.length) return;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geom.setAttribute('aWalkStyle', new THREE.Float32BufferAttribute(styleAttr, 1));
    geom.setIndex(idx);
    geom.computeVertexNormals();
    geom.computeBoundingSphere();

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.84,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -3.5,
      polygonOffsetUnits: -3.5,
    });

    // Procedural Korean Designer Interlocking Tiles (`디자인 보도블럭` / Herringbone Clay Brick / Granite Entry Carpet)!
    mat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          '#include <common>\nattribute float aWalkStyle;\nvarying vec2 vWalkUv;\nvarying vec3 vWalkWorld;\nvarying float vWalkStyle;'
        )
        .replace(
          '#include <worldpos_vertex>',
          '#include <worldpos_vertex>\nvWalkUv = uv;\nvWalkWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWalkStyle = aWalkStyle;'
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec2 vWalkUv;
          varying vec3 vWalkWorld;
          varying float vWalkStyle;
          float wHash(vec2 p) {
            return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          float absU = abs(vWalkUv.x);
          float along = vWalkUv.y;
          float fade = 1.0 - smoothstep(550.0, 1650.0, length(cameraPosition - vWalkWorld));

          // Calibrated linear Korean designer paver palette
          vec3 sandTile   = vec3(0.37, 0.32, 0.245); // Warm sandstone-beige (#d4c9b6)
          vec3 graniteMid = vec3(0.25, 0.24, 0.22);  // Warm light granite (#b8b3aa)
          vec3 clayBrick  = vec3(0.28, 0.155, 0.098);// Terracotta clay brick (#a8765c)
          vec3 clayDark   = vec3(0.19, 0.105, 0.068);// Deep toasted clay brick
          vec3 slateStrip = vec3(0.095, 0.10, 0.11); // Dark charcoal granite accent strip
          vec3 curbStone  = vec3(0.34, 0.33, 0.305); // Natural cut granite border curb

          float curbOuter = smoothstep(0.84, 0.88, absU);
          float accentEdge = smoothstep(0.70, 0.73, absU) * (1.0 - curbOuter);

          vec3 tileCol = diffuseColor.rgb;
          float grout = 0.0;

          if (vWalkStyle < 0.5) {
            // STYLE 0: Main Promenade — 3-Tone Geometric Designer Interlocking Blocks!
            vec2 tc = vec2(vWalkUv.x * 4.5, along * 2.4);
            float rId = floor(tc.y);
            tc.x += mod(rId, 2.0) * 0.5;
            vec2 cId = floor(tc);
            vec2 cUv = fract(tc);
            float h = wHash(cId);
            tileCol = h < 0.55 ? sandTile : (h < 0.82 ? graniteMid : clayBrick);
            tileCol += (wHash(cId + 7.1) - 0.5) * 0.035;
            // Rhythmic dark-granite architectural cross-band every 3.2m
            float crossBand = step(0.88, fract(along / 3.2));
            tileCol = mix(tileCol, slateStrip, max(accentEdge * 0.85, crossBand * 0.78));
            grout = max(step(0.90, cUv.x), step(0.90, cUv.y));
          } else if (vWalkStyle < 1.5) {
            // STYLE 1: Garden Stroll Trail — Warm Herringbone / Stretcher Clay-Brick Pavers!
            vec2 tc = vec2(vWalkUv.x * 5.0, along * 3.4);
            float rId = floor(tc.y);
            tc.x += mod(rId, 2.0) * 0.5;
            vec2 cId = floor(tc);
            vec2 cUv = fract(tc);
            float h = wHash(cId);
            tileCol = h < 0.55 ? clayBrick : (h < 0.82 ? clayDark : sandTile * 0.82);
            tileCol += (wHash(cId + 13.7) - 0.5) * 0.03;
            // Warm sandstone edge trim inside granite curb
            tileCol = mix(tileCol, sandTile, accentEdge * 0.75);
            grout = max(step(0.89, cUv.x), step(0.89, cUv.y));
          } else {
            // STYLE 2: Tower Lobby Entry Carpet — Alternating Cream Granite & Charcoal Inlay!
            vec2 tc = vec2(vWalkUv.x * 3.0, along * 2.0);
            vec2 cId = floor(tc);
            vec2 cUv = fract(tc);
            float checker = mod(cId.x + cId.y, 2.0);
            tileCol = mix(sandTile, graniteMid, checker * 0.65);
            tileCol = mix(tileCol, slateStrip, accentEdge * 0.88);
            grout = max(step(0.91, cUv.x), step(0.91, cUv.y));
          }

          tileCol = mix(tileCol, curbStone, curbOuter * 0.92);
          // Crisp dark mortar joints up close
          tileCol *= (1.0 - grout * 0.34 * (1.0 - curbOuter) * fade);
          diffuseColor.rgb = clamp(tileCol, 0.0, 1.0);`
        );
    };

    this.attachNightLightField(mat, 'walkway', 0.40, 0.46, 0.20, 0.08, 0.30);
    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    mesh.name = 'DanjiWalkways';
    this.group.add(mesh);
  }

  // ============================================================================
  // 4. RAISED GRANITE-CURBED PLANTING ISLANDS, MOUNDING & LAYERED 3D SHRUBS
  //    (화강석 경계석 조경 화단 마운딩 · 관목 · 철쭉 · 억새 · 조경석)
  // ============================================================================
  private buildPlantingBeds(beds: DanjiSubZoneRecord[]): void {
    if (!beds.length) return;

    const numCells = this.gridN * this.gridN;
    const curbBufs: MeshBuf[] = Array.from({ length: numCells }, () => createBuf());
    const soilChunks: Array<{ pos: number[]; col: number[]; idx: number[]; vOff: number }> = Array.from(
      { length: numCells },
      () => ({ pos: [], col: [], idx: [], vOff: 0 })
    );

    const cCurb = new THREE.Color('#aca79e'); // Crisp natural flamed granite curbstone (`화강석 경계석`)
    const cMulch = new THREE.Color('#3d5e2f'); // Shaded lush green lawn edge bordering granite curb
    const cMoss = new THREE.Color('#51823b'); // Vibrant sunlit sculpted Korean Zoysia lawn mound (`마운딩 잔디`)
    const cRockSoil = new THREE.Color('#4a5c38'); // Alpine moss & stone garden mound

    const shrubPlacements: Array<{ x: number; y: number; z: number; sx: number; sy: number; sz: number; yaw: number; color: THREE.Color }> = [];
    const grassPlacements: Array<{ x: number; y: number; z: number; s: number; yaw: number; color: THREE.Color }> = [];
    const rockPlacements: Array<{ x: number; y: number; z: number; sx: number; sy: number; sz: number; yaw: number; color: THREE.Color }> = [];

    // Lush sunlit layered Korean botanical shrub palette for Dongtan 2 garden mounds
    const shrubPalette = [
      new THREE.Color('#2c5928'), // Rich Korean boxwood (회양목)
      new THREE.Color('#386b2e'), // Fresh euonymus (사철나무)
      new THREE.Color('#477c35'), // Bright spring spirea (조팝나무)
      new THREE.Color('#244a23'), // Deep evergreen yew (주목)
      new THREE.Color('#56873b'), // Sunlit lime-olive privet (황금사철)
      new THREE.Color('#3e6930'), // Forest-green holly (호랑가시)
      new THREE.Color('#6f432b'), // Warm bronze-autumn nandina (남천)
    ];
    const azaleaPalette = [
      new THREE.Color('#963554'), // Korean royal azalea (영산홍) clustered inside green hedges
      new THREE.Color('#ad4465'),
    ];
    const grassPalette = [
      new THREE.Color('#586c36'), // Sunlit sage silvergrass (억새)
      new THREE.Color('#747842'), // Warm golden-sage sedge (사초)
      new THREE.Color('#445c2d'), // Deep fountain grass
    ];
    const rockPalette = [
      new THREE.Color('#63605a'),
      new THREE.Color('#75716a'),
      new THREE.Color('#53504b'),
    ];

    const MAX_SHRUBS = 76000;
    const MAX_GRASS = 26000;
    const MAX_ROCKS = 14000;

    // Sort Hero & major named complexes first AND enforce strict per-bed caps so ALL 9,058+ beds get lush coverage!
    const orderedBeds = [...beds].sort((a, b) => {
      const aHero = a.complexName?.includes('푸르지오') ? 2 : a.complexName ? 1 : 0;
      const bHero = b.complexName?.includes('푸르지오') ? 2 : b.complexName ? 1 : 0;
      return bHero - aHero;
    });

    let bedSeed = 17;
    for (const bed of orderedBeds) {
      bedSeed++;
      if (!bed.rings.length || bed.rings[0].length < 3) continue;
      const outer = bed.rings[0];
      const cellIdx = this.getCellIndex(outer[0][0], outer[0][1]);
      const curbBuf = curbBufs[cellIdx];
      const sc = soilChunks[cellIdx];
      const soilPos = sc.pos;
      const soilCol = sc.col;
      const soilIdx = sc.idx;
      const curbH = bed.curbHeight ?? (bed.style === 'perimeter_bed' ? 0.24 : 0.30);
      const moundPeak =
        bed.style === 'rock_garden'
          ? 0.72
          : bed.style === 'mound_bed'
          ? 0.58
          : 0.32;

      // A. Crisp 3D Granite Curbstone Wall (`화강석 경계석`) around outer border seated on +0.20m danji base
      const bedBaseLift = 0.20;
      this.appendPerimeterCurb(outer, 0.24, curbH, cCurb, curbBuf, bedBaseLift);

      // B. Terrain-Conforming Mounded Earth & Groundcover Surface (interior 10m Steiner Delaunay grid!)
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      let signedArea2 = 0;
      for (let i = 0; i < outer.length; i++) {
        const [px, pz] = outer[i];
        const [qx, qz] = outer[(i + 1) % outer.length];
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
        signedArea2 += px * qz - qx * pz;
      }
      const bedArea = Math.abs(signedArea2) * 0.5;
      const spanX = maxX - minX;
      const spanZ = maxZ - minZ;

      const edgeCol = bed.style === 'rock_garden' ? cRockSoil : cMulch;
      const peakCol = bed.style === 'rock_garden' ? cMoss.clone().lerp(cRockSoil, 0.45) : cMoss;
      const moundRadius = Math.max(2.0, Math.min(spanX, spanZ) * 0.35);

      const { pts: bedPts, tris: bedTris } = triangulateTerrainConformingPolygon(bed.rings, 10.0, 12.0);
      if (bedTris.length > 0) {
        const pushBedVert = (wx: number, wz: number): number => {
          const edgeD = minDistToPolygonRings(wx, wz, bed.rings);
          const moundFactor = Math.min(1.0, edgeD / moundRadius);
          const wy =
            this.terrain.getHeightAt(wx, wz) +
            bedBaseLift +
            curbH -
            0.04 +
            moundPeak * moundFactor * 0.85;
          soilPos.push(wx, wy, wz);
          const blend = Math.min(1.0, moundFactor * 0.9 + 0.1 * (0.5 + 0.5 * Math.sin(wx * 0.25 + wz * 0.2)));
          const mc = edgeCol.clone().lerp(peakCol, blend);
          soilCol.push(mc.r, mc.g, mc.b);
          return sc.vOff++;
        };

        const baseV = sc.vOff;
        for (let i = 0; i < bedPts.length; i++) {
          pushBedVert(bedPts[i][0], bedPts[i][1]);
        }

        const minBedClear = bedBaseLift + curbH - 0.14;
        const emitBedTri = (ia: number, ib: number, ic: number, depth: number): void => {
          const ax = soilPos[ia * 3], ay = soilPos[ia * 3 + 1], az = soilPos[ia * 3 + 2];
          const bx = soilPos[ib * 3], by = soilPos[ib * 3 + 1], bz = soilPos[ib * 3 + 2];
          const cx = soilPos[ic * 3], cy = soilPos[ic * 3 + 1], cz = soilPos[ic * 3 + 2];
          const lab = (ax - bx) * (ax - bx) + (az - bz) * (az - bz);
          const lbc = (bx - cx) * (bx - cx) + (bz - cz) * (bz - cz);
          const lca = (cx - ax) * (cx - ax) + (cz - az) * (cz - az);
          const maxL2 = Math.max(lab, lbc, lca);
          const centX = (ax + bx + cx) / 3, centZ = (az + bz + cz) / 3;
          const centY = (ay + by + cy) / 3;
          const centTerr = this.terrain.getHeightAt(centX, centZ);
          if (depth < 4 && (maxL2 > 144.0 || centY < centTerr + minBedClear)) {
            if (lab >= lbc && lab >= lca) {
              const m = pushBedVert((ax + bx) * 0.5, (az + bz) * 0.5);
              emitBedTri(ia, m, ic, depth + 1);
              emitBedTri(m, ib, ic, depth + 1);
            } else if (lbc >= lab && lbc >= lca) {
              const m = pushBedVert((bx + cx) * 0.5, (bz + cz) * 0.5);
              emitBedTri(ia, ib, m, depth + 1);
              emitBedTri(ia, m, ic, depth + 1);
            } else {
              const m = pushBedVert((cx + ax) * 0.5, (cz + az) * 0.5);
              emitBedTri(ia, ib, m, depth + 1);
              emitBedTri(m, ib, ic, depth + 1);
            }
            return;
          }
          const need = centTerr + Math.max(0.18, minBedClear - 0.04) - centY;
          if (need > 0) {
            soilPos[ia * 3 + 1] += need;
            soilPos[ib * 3 + 1] += need;
            soilPos[ic * 3 + 1] += need;
          }
          soilIdx.push(ia, ib, ic);
        };

        for (let i = 0; i < bedTris.length; i += 3) {
          emitBedTri(baseV + bedTris[i], baseV + bedTris[i + 1], baseV + bedTris[i + 2], 0);
        }
      }

      // C. Populate Dense Clustered Korean Shrub Hedges, Ornamental Grasses & Garden Rocks inside EVERY bed!
      if (spanX < 1.2 || spanZ < 1.2) continue;

      const isHeroBed = Boolean(bed.complexName?.includes('동탄역 푸르지오'));
      const rootA = Math.sqrt(Math.max(20, bedArea));
      const bedShrubCap = isHeroBed
        ? Math.max(8, Math.min(18, Math.round(rootA * 0.95)))
        : Math.max(4, Math.min(11, Math.round(rootA * 0.60)));
      const bedGrassCap = isHeroBed
        ? Math.max(2, Math.min(6, Math.round(rootA * 0.30)))
        : Math.max(1, Math.min(3, Math.round(rootA * 0.20)));
      const bedRockCap = bed.style === 'rock_garden' ? 6 : isHeroBed ? 3 : 2;

      const boxArea = spanX * spanZ;
      const fillRatio = Math.max(0.25, Math.min(1.0, bedArea / Math.max(1, boxArea)));
      // Grid of organic cluster anchors (each shrub anchor spawns 2-3 tight overlapping hedge bushes!)
      const desiredAnchors = (bedShrubCap * 0.55) / (fillRatio * 0.72);
      const step = Math.max(2.0, Math.sqrt(boxArea / Math.max(4, desiredAnchors)));
      const maxCols = Math.max(2, Math.min(10, Math.round(spanX / step)));
      const maxRows = Math.max(2, Math.min(10, Math.round(spanZ / step)));
      let bedShrubs = 0;
      let bedGrasses = 0;
      let bedRocks = 0;
      const sizeBoost = bedArea > 350 ? 1.24 : bedArea > 120 ? 1.12 : 1.0;

      for (let gx = 0; gx < maxCols; gx++) {
        for (let gz = 0; gz < maxRows; gz++) {
          const hKey = bedSeed * 731 + gx * 37 + gz * 97;
          const jx = (hash1(hKey) - 0.5) * (spanX / maxCols) * 0.62;
          const jz = (hash1(hKey + 13) - 0.5) * (spanZ / maxRows) * 0.62;
          const wx = minX + (gx + 0.5) * (spanX / maxCols) + jx;
          const wz = minZ + (gz + 0.5) * (spanZ / maxRows) + jz;

          if (!pointInPolygonRings(wx, wz, bed.rings)) continue;
          const edgeD = minDistToRing(wx, wz, outer);
          if (edgeD < 0.45) continue;

          const moundFactor = Math.min(1.0, edgeD / moundRadius);
          const groundY =
            this.terrain.getHeightAt(wx, wz) +
            bedBaseLift +
            curbH -
            0.04 +
            moundPeak * moundFactor * 0.82;
          const roll = hash1(hKey + 29);

          const rockChance = bed.style === 'rock_garden' ? 0.34 : 0.11;
          if (roll < rockChance && bedRocks < bedRockCap && rockPlacements.length < MAX_ROCKS) {
            bedRocks++;
            const rs = (0.48 + hash1(hKey + 41) * 0.65) * sizeBoost;
            rockPlacements.push({
              x: wx,
              y: groundY - 0.08,
              z: wz,
              sx: rs * (1.1 + hash1(hKey + 53) * 0.5),
              sy: rs * (0.65 + hash1(hKey + 59) * 0.45),
              sz: rs * (0.95 + hash1(hKey + 61) * 0.45),
              yaw: hash1(hKey + 67) * Math.PI * 2,
              color: rockPalette[Math.floor(hash1(hKey + 71) * rockPalette.length)],
            });
          } else if (roll < rockChance + 0.22 && bedGrasses < bedGrassCap && grassPlacements.length < MAX_GRASS) {
            bedGrasses++;
            grassPlacements.push({
              x: wx,
              y: groundY - 0.04,
              z: wz,
              s: (0.82 + hash1(hKey + 79) * 0.55) * sizeBoost,
              yaw: hash1(hKey + 83) * Math.PI * 2,
              color: grassPalette[Math.floor(hash1(hKey + 89) * grassPalette.length)],
            });
          } else if (bedShrubs < bedShrubCap && shrubPlacements.length < MAX_SHRUBS) {
            // Spawn a dense natural Korean shrub cluster (2–3 closely grouped overlapping bushes!)
            const clusterN = edgeD < 2.4 ? 3 : 2;
            const baseColIdx = Math.floor(hash1(hKey + 131) * (shrubPalette.length - 1));
            for (let ci = 0; ci < clusterN; ci++) {
              if (bedShrubs >= bedShrubCap || shrubPlacements.length >= MAX_SHRUBS) break;
              const ang = hash1(hKey + ci * 31 + 5) * Math.PI * 2;
              const rad = ci === 0 ? 0 : (0.58 + hash1(hKey + ci * 43) * 0.52) * sizeBoost;
              const sxPos = wx + Math.cos(ang) * rad;
              const szPos = wz + Math.sin(ang) * rad;
              if (ci > 0 && !pointInPolygonRings(sxPos, szPos, bed.rings)) continue;

              bedShrubs++;
              // Only nest subtle deep royal azalea inside a multi-bush green cluster (never a solo pink blob!)
              const isAzalea = ci === 2 && hash1(hKey + 97) < 0.14;
              const colChoice = isAzalea
                ? azaleaPalette[Math.floor(hash1(hKey + 137) * azaleaPalette.length)]
                : shrubPalette[(baseColIdx + ci) % shrubPalette.length];
              const sc = (ci === 0 ? 0.88 + hash1(hKey + 101) * 0.52 : 0.62 + hash1(hKey + ci * 29) * 0.44) * sizeBoost;
              shrubPlacements.push({
                x: sxPos,
                y: groundY - 0.07,
                z: szPos,
                sx: sc * (1.12 + hash1(hKey + ci * 17 + 107) * 0.35),
                sy: sc * (0.68 + hash1(hKey + ci * 19 + 109) * 0.32),
                sz: sc * (1.05 + hash1(hKey + ci * 23 + 113) * 0.35),
                yaw: hash1(hKey + ci * 41 + 127) * Math.PI * 2,
                color: colChoice,
              });
            }
          }
        }
      }
    }

    // 4×4 spatial LOD chunks for granite curbs (visible < 2200m, shadow < 420m) & garden mounds (visible < 2200m)
    const curbMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.04,
    });
    // Crisp 1.0m Korean cut-granite curbstone block joints (`화강석 경계석`)
    curbMat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vCurbWorld;')
        .replace(
          '#include <worldpos_vertex>',
          '#include <worldpos_vertex>\nvCurbWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vCurbWorld;
          float cHash(vec2 p) {
            return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          float fade = 1.0 - smoothstep(320.0, 1050.0, length(cameraPosition - vCurbWorld));
          if (fade > 0.01) {
            float joint = step(0.94, fract((vCurbWorld.x + vCurbWorld.z) * 1.0));
            float speck = (cHash(floor((vCurbWorld.xz + vCurbWorld.y) * 18.0)) - 0.5) * 0.06;
            diffuseColor.rgb = clamp(diffuseColor.rgb * (1.0 - joint * 0.28 * fade) + speck * fade, 0.0, 1.0);
          }`
        );
    };

    const sMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.96,
      metalness: 0.0,
    });
    // Lush sunlit sculpted Korean lawn mound & dappled botanical groundcover shader (linear space!)
    sMat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vBedWorld;')
        .replace(
          '#include <worldpos_vertex>',
          '#include <worldpos_vertex>\nvBedWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vBedWorld;
          float bHash(vec2 p) {
            return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          float fade = 1.0 - smoothstep(550.0, 1650.0, length(cameraPosition - vBedWorld));
          // Natural sunlit Korean Zoysia lawn variation + subtle shaded mulch pockets (calibrated linear space!)
          float macro = sin(vBedWorld.x * 0.22 + cos(vBedWorld.z * 0.18)) * 0.5 + 0.5;
          float mid = sin(vBedWorld.x * 0.65 - vBedWorld.z * 0.58) * 0.5 + 0.5;
          vec3 sunGrass  = vec3(0.115, 0.225, 0.062); // Sunlit warm Korean lawn (#5c8c42)
          vec3 deepGrass = vec3(0.062, 0.138, 0.042); // Shaded rich emerald lawn (#3f6b32)
          vec3 mulchSoil = vec3(0.065, 0.045, 0.028); // Subtle bark mulch pocket under shrubs
          vec3 lawnCol = mix(deepGrass, sunGrass, clamp(macro * 0.65 + mid * 0.35, 0.0, 1.0));
          lawnCol = mix(lawnCol, mulchSoil, smoothstep(0.78, 0.95, macro * mid) * 0.28);
          // Preserve smooth curb-edge-to-mound-peak vertex gradient
          lawnCol = mix(lawnCol, diffuseColor.rgb, 0.28);
          if (fade > 0.01) {
            float g1 = bHash(floor(vBedWorld.xz * 10.0)) - 0.5;
            float g2 = bHash(floor(vBedWorld.xz * 3.0)) - 0.5;
            lawnCol += (g1 * 0.028 + g2 * 0.022) * fade;
          }
          diffuseColor.rgb = clamp(lawnCol, 0.0, 1.0);`
        );
    };

    this.attachNightLightField(curbMat, 'bedCurb', 0.30, 0.38, 0.14, 0.05, 0.14);
    this.attachNightLightField(sMat, 'bedMound', 0.26, 0.34, 0.12, 0.05, 0.12);
    for (let ci = 0; ci < numCells; ci++) {
      if (curbBufs[ci].idx.length > 0) {
        const cMesh = this.finalizeBuf(curbBufs[ci], curbMat, `DanjiPlantingCurbs_c${ci}`, true);
        cMesh.geometry.computeBoundingBox();
        this.registerLodChunk(cMesh, cMesh.geometry.boundingBox!.clone(), 4800, 1400);
      }
      const sc = soilChunks[ci];
      if (sc.idx.length > 0) {
        const sGeom = new THREE.BufferGeometry();
        sGeom.setAttribute('position', new THREE.Float32BufferAttribute(sc.pos, 3));
        sGeom.setAttribute('color', new THREE.Float32BufferAttribute(sc.col, 3));
        sGeom.setIndex(sc.idx);
        sGeom.computeVertexNormals();
        sGeom.computeBoundingBox();
        sGeom.computeBoundingSphere();

        const sMesh = new THREE.Mesh(sGeom, sMat);
        sMesh.receiveShadow = true;
        sMesh.name = `DanjiPlantingMounds_c${ci}`;
        this.registerLodChunk(sMesh, sGeom.boundingBox!.clone(), 4800, 0);
      }
    }

    const dummy = new THREE.Object3D();

    // Multi-lobed crisp botanical shrub 4×4 LOD InstancedMesh chunks (visible < 1050m, shadow < 420m)!
    if (shrubPlacements.length > 0) {
      const shrubGeom = this.createMultiLobeShrubGeometry();
      const shrubMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.92,
        metalness: 0.0,
        flatShading: true,
      });
      shrubMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vShrubWorld;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvShrubWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec3 vShrubWorld;
            float sHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float fade = 1.0 - smoothstep(320.0, 1050.0, length(cameraPosition - vShrubWorld));
            if (fade > 0.01) {
              float leaf = (sHash(floor((vShrubWorld.xz + vShrubWorld.y * 1.3) * 16.0)) - 0.5) * 0.34;
              diffuseColor.rgb = clamp(diffuseColor.rgb * (1.0 + leaf * fade), 0.0, 1.0);
            }`
          );
      };
      this.buildChunkedInstancedMesh(
        shrubPlacements,
        (s) => [s.x, s.z],
        shrubGeom,
        shrubMat,
        'DanjiLayeredShrubs',
         2800,
         1000,
        2.0,
        true,
        (inst, s, idxInChunk, box) => {
          dummy.position.set(s.x, s.y, s.z);
          dummy.rotation.set(0, s.yaw, 0);
          dummy.scale.set(s.sx, s.sy, s.sz);
          dummy.updateMatrix();
          inst.setMatrixAt(idxInChunk, dummy.matrix);
          inst.setColorAt(idxInChunk, s.color);
          box.expandByPoint(dummy.position);
        }
      );
    }

    // Ornamental fountain/silvergrass tufts 4×4 LOD InstancedMesh chunks (visible < 1050m)
    if (grassPlacements.length > 0) {
      const grassGeom = this.createOrnamentalGrassGeometry();
      const grassMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.88,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
      this.buildChunkedInstancedMesh(
        grassPlacements,
        (g) => [g.x, g.z],
        grassGeom,
        grassMat,
        'DanjiOrnamentalGrasses',
        2800,
        0,
        1.5,
        true,
        (inst, g, idxInChunk, box) => {
          dummy.position.set(g.x, g.y, g.z);
          dummy.rotation.set(0, g.yaw, 0);
          dummy.scale.set(g.s, g.s, g.s);
          dummy.updateMatrix();
          inst.setMatrixAt(idxInChunk, dummy.matrix);
          inst.setColorAt(idxInChunk, g.color);
          box.expandByPoint(dummy.position);
        }
      );
    }

    // Sculpted angular landscape garden boulders 4×4 LOD InstancedMesh chunks (visible < 1050m, shadow < 420m)
    if (rockPlacements.length > 0) {
      const rockGeom = this.createFacetedBoulderGeometry();
      const rockMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.86,
        metalness: 0.05,
        flatShading: true,
      });
      this.buildChunkedInstancedMesh(
        rockPlacements,
        (r) => [r.x, r.z],
        rockGeom,
        rockMat,
        'DanjiGardenBoulders',
         2800,
         1000,
        1.8,
        true,
        (inst, r, idxInChunk, box) => {
          dummy.position.set(r.x, r.y, r.z);
          dummy.rotation.set(0, r.yaw, 0);
          dummy.scale.set(r.sx, r.sy, r.sz);
          dummy.updateMatrix();
          inst.setMatrixAt(idxInChunk, dummy.matrix);
          inst.setColorAt(idxInChunk, r.color);
          box.expandByPoint(dummy.position);
        }
      );
    }
  }

  /** Builds an organic 8-subclump craggy layered botanical shrub with deep inner AO (NO smooth gumdrops!) */
  private createMultiLobeShrubGeometry(): THREE.BufferGeometry {
    const lobes: Array<{ ox: number; oy: number; oz: number; rx: number; ry: number; rz: number }> = [
      { ox: 0.0, oy: 0.42, oz: 0.0, rx: 0.62, ry: 0.52, rz: 0.58 },
      { ox: 0.46, oy: 0.34, oz: 0.24, rx: 0.46, ry: 0.40, rz: 0.44 },
      { ox: -0.48, oy: 0.36, oz: 0.28, rx: 0.45, ry: 0.42, rz: 0.42 },
      { ox: 0.26, oy: 0.32, oz: -0.45, rx: 0.46, ry: 0.38, rz: 0.44 },
      { ox: -0.36, oy: 0.30, oz: -0.38, rx: 0.44, ry: 0.38, rz: 0.42 },
      { ox: 0.14, oy: 0.64, oz: 0.12, rx: 0.38, ry: 0.32, rz: 0.36 },
      { ox: -0.22, oy: 0.58, oz: -0.14, rx: 0.36, ry: 0.30, rz: 0.35 },
      { ox: 0.52, oy: 0.22, oz: -0.22, rx: 0.35, ry: 0.28, rz: 0.35 },
    ];

    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const baseSphere = new THREE.IcosahedronGeometry(1, 0);
    const bPos = baseSphere.attributes.position as THREE.BufferAttribute;

    for (let li = 0; li < lobes.length; li++) {
      const l = lobes[li];
      for (let i = 0; i < bPos.count; i++) {
        const vx = bPos.getX(i);
        const vy = bPos.getY(i);
        const vz = bPos.getZ(i);
        // Craggy leafy silhouette displacement
        const n = 0.78 + 0.42 * hash1(li * 137 + i * 29 + Math.round(vx * 7 + vy * 11 + vz * 13));
        const px = l.ox + vx * l.rx * n;
        const py = Math.max(0.0, l.oy + vy * l.ry * n);
        const pz = l.oz + vz * l.rz * n;
        pos.push(px, py, pz);

        const nx = px;
        const ny = py + 0.35;
        const nz = pz;
        const nl = Math.hypot(nx, ny, nz) || 1;
        norm.push(nx / nl, ny / nl, nz / nl);

        // Strong foliage ambient occlusion: deep dark core near soil, crisp sunlit tips
        const ao = THREE.MathUtils.clamp(0.42 + py * 0.72 + (li >= 5 ? 0.08 : 0.0), 0.38, 1.08);
        col.push(ao, ao, ao);
      }

      if (baseSphere.index) {
        const arr = baseSphere.index.array;
        for (let i = 0; i < arr.length; i++) idx.push(vOff + arr[i]);
      } else {
        for (let i = 0; i < bPos.count; i++) idx.push(vOff + i);
      }
      vOff += bPos.count;
    }

    baseSphere.dispose();
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geom.setIndex(idx);
    geom.computeBoundingSphere();
    return geom;
  }

  /** Builds arching radial ornamental silvergrass/sedge blade clusters (억새 · 수크령) */
  private createOrnamentalGrassGeometry(): THREE.BufferGeometry {
    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const bladeCount = 10;
    for (let b = 0; b < bladeCount; b++) {
      const ang = (b / bladeCount) * Math.PI * 2 + hash1(b * 31) * 0.35;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const tx = -sa, tz = ca;
      const h = 0.65 + hash1(b * 17) * 0.42;
      const lean = 0.28 + hash1(b * 23) * 0.35;
      const w0 = 0.055;
      const w1 = 0.038;

      const x0 = ca * 0.06, z0 = sa * 0.06;
      const x1 = ca * (0.06 + lean * 0.45), y1 = h * 0.55, z1 = sa * (0.06 + lean * 0.45);
      const x2 = ca * (0.06 + lean), y2 = h, z2 = sa * (0.06 + lean);

      pos.push(
        x0 - tx * w0, 0, z0 - tz * w0,
        x0 + tx * w0, 0, z0 + tz * w0,
        x1 - tx * w1, y1, z1 - tz * w1,
        x1 + tx * w1, y1, z1 + tz * w1,
        x2, y2, z2
      );
      for (let k = 0; k < 5; k++) {
        norm.push(ca * 0.3, 0.95, sa * 0.3);
        const shade = k < 2 ? 0.62 : k < 4 ? 0.92 : 1.12;
        col.push(shade, shade, shade);
      }
      idx.push(vOff, vOff + 1, vOff + 2, vOff + 1, vOff + 3, vOff + 2, vOff + 2, vOff + 3, vOff + 4);
      vOff += 5;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geom.setIndex(idx);
    geom.computeBoundingSphere();
    return geom;
  }

  /** Builds a natural craggy faceted Korean granite/basalt garden boulder */
  private createFacetedBoulderGeometry(): THREE.BufferGeometry {
    const geom = new THREE.DodecahedronGeometry(0.65, 1);
    const pos = geom.attributes.position as THREE.BufferAttribute;
    const cols: number[] = [];
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const key = Math.round(vx * 20) * 73 + Math.round(vy * 20) * 151 + Math.round(vz * 20) * 283;
      const disp = 0.78 + 0.42 * hash1(key);
      const nx = vx * disp;
      const ny = Math.max(-0.15, (vy + 0.28) * disp);
      const nz = vz * disp;
      pos.setXYZ(i, nx, ny, nz);
      const shade = THREE.MathUtils.clamp(0.74 + ny * 0.36, 0.68, 1.08);
      cols.push(shade, shade, shade);
    }
    geom.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    geom.computeVertexNormals();
    geom.computeBoundingSphere();
    return geom;
  }

  // ============================================================================
  // 5. DANJI ECOLOGICAL STREAMS (단지 실개천 · 호안 자연석 · 아치 목교 · 징검다리)
  // ============================================================================
  private buildDanjiStreams(streams: DanjiStreamRecord[]): void {
    if (!streams.length) return;

    const stoneBuf = createBuf();
    const waterPos: number[] = [];
    const waterCol: number[] = [];
    const waterIdx: number[] = [];
    let wOff = 0;

    const cCobble = new THREE.Color('#6f6c65');
    const cCoping = new THREE.Color('#b6b1a7');
    const cWood = new THREE.Color('#865c3b');
    const cSteel = new THREE.Color('#32373e');
    const cStepStone = new THREE.Color('#c3beb4');
    const cWater = new THREE.Color('#2d6470');

    for (const st of streams) {
      if (st.pts.length < 2) continue;
      const resampled = this.resamplePolyline(st.pts, 4.0);
      const halfW = Math.max(0.75, st.width * 0.5);

      const startW = wOff;
      let along = 0;
      let totalLen = 0;
      for (let i = 1; i < resampled.length; i++) {
        totalLen += Math.hypot(resampled[i][0] - resampled[i - 1][0], resampled[i][1] - resampled[i - 1][1]);
      }

      for (let i = 0; i < resampled.length; i++) {
        const [px, pz] = resampled[i];
        if (i > 0) along += Math.hypot(px - resampled[i - 1][0], pz - resampled[i - 1][1]);
        const [nx, nz] = this.polylineNormalAt(resampled, i);
        const hL = this.terrain.getHeightAt(px - nx * halfW, pz - nz * halfW);
        const hC = this.terrain.getHeightAt(px, pz);
        const hR = this.terrain.getHeightAt(px + nx * halfW, pz + nz * halfW);
        const gy = Math.max(hL, hC, hR);

        // Shimmering turquoise-slate shallow water ribbon cleanly above +0.20m danji base
        const wy = gy + 0.27;
        waterPos.push(px - nx * halfW, wy, pz - nz * halfW, px + nx * halfW, wy, pz + nz * halfW);
        waterCol.push(cWater.r, cWater.g, cWater.b, cWater.r, cWater.g, cWater.b);
        wOff += 2;

        // Low stone coping banks & river cobble edges on both sides
        if (i < resampled.length - 1) {
          const [qx, qz] = resampled[i + 1];
          const [nx2, nz2] = this.polylineNormalAt(resampled, i + 1);
          for (const side of [-1, 1]) {
            const ax = px + nx * (halfW + 0.16) * side;
            const az = pz + nz * (halfW + 0.16) * side;
            const bx = qx + nx2 * (halfW + 0.16) * side;
            const bz = qz + nz2 * (halfW + 0.16) * side;
            this.appendCurbSegment(ax, az, bx, bz, 0.26, 0.28, cCoping, stoneBuf, 0.20);
          }
          // Cobble streambed apron directly under water
          const mx = (px + qx) * 0.5;
          const mz = (pz + qz) * 0.5;
          const segLen = Math.hypot(qx - px, qz - pz);
          const segYaw = Math.atan2(qz - pz, qx - px);
          const frame: LocalFrame = {
            cx: mx,
            cy: Math.max(gy, this.terrain.getHeightAt(mx, mz)),
            cz: mz,
            cosY: Math.cos(segYaw),
            sinY: Math.sin(segYaw),
          };
          this.pushBox(frame, 0, 0.18, 0, segLen + 0.2, 0.12, halfW * 2.15, cCobble, stoneBuf, false);
        }

        // Miniature arched wooden footbridge near midpoint of longer streams
        if (totalLen >= 16 && i > 0 && Math.abs(along - totalLen * 0.5) < 2.6) {
          const prev = resampled[i - 1];
          const streamYaw = Math.atan2(pz - prev[1], px - prev[0]);
          const bFrame: LocalFrame = {
            cx: px,
            cy: gy,
            cz: pz,
            cosY: Math.cos(streamYaw),
            sinY: Math.sin(streamYaw),
          };
          const span = halfW * 2 + 1.4;
          // Arched 3-segment wooden deck crossing local Z (perpendicular to stream)
          this.pushTiltedBox(bFrame, 0, 0.34, -span * 0.33, 2.2, 0.12, span * 0.36, -0.14, 0, cWood, stoneBuf, true);
          this.pushBox(bFrame, 0, 0.44, 0, 2.2, 0.12, span * 0.36, cWood, stoneBuf, true);
          this.pushTiltedBox(bFrame, 0, 0.34, span * 0.33, 2.2, 0.12, span * 0.36, 0.14, 0, cWood, stoneBuf, true);
          // Dark-steel bridge handrail posts & top rails
          for (const sideX of [-1.0, 1.0]) {
            for (const pZ of [-span * 0.42, 0, span * 0.42]) {
              const pY = pZ === 0 ? 0.92 : 0.80;
              this.pushBox(bFrame, sideX, pY, pZ, 0.08, 0.88, 0.08, cSteel, stoneBuf, false);
            }
            this.pushBox(bFrame, sideX, 1.24, 0, 0.09, 0.08, span * 0.88, cWood, stoneBuf, true);
          }
          along += 999; // Place one bridge per stream
        } else if (i % 4 === 2) {
          // Natural granite stepping stone (`징검다리`)
          const prev = resampled[Math.max(0, i - 1)];
          const yaw = Math.atan2(pz - prev[1], px - prev[0]);
          const sFrame: LocalFrame = {
            cx: px,
            cy: gy,
            cz: pz,
            cosY: Math.cos(yaw),
            sinY: Math.sin(yaw),
          };
          this.pushBox(sFrame, 0, 0.24, -halfW * 0.36, 0.62, 0.14, 0.54, cStepStone, stoneBuf, false);
          this.pushBox(sFrame, 0.35, 0.24, halfW * 0.32, 0.62, 0.14, 0.54, cStepStone, stoneBuf, false);
        }
      }

      for (let i = 0; i < resampled.length - 1; i++) {
        const a = startW + i * 2;
        waterIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }

    if (stoneBuf.idx.length > 0) {
      this.group.add(
        this.finalizeBuf(
          stoneBuf,
          new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.82, metalness: 0.08 }),
          'DanjiStreamBanksAndBridges',
          true
        )
      );
    }

    if (waterIdx.length > 0) {
      const wGeom = new THREE.BufferGeometry();
      wGeom.setAttribute('position', new THREE.Float32BufferAttribute(waterPos, 3));
      wGeom.setAttribute('color', new THREE.Float32BufferAttribute(waterCol, 3));
      wGeom.setIndex(waterIdx);
      wGeom.computeVertexNormals();
      wGeom.computeBoundingSphere();

      const wMesh = new THREE.Mesh(wGeom, this.createDanjiWaterMaterial());
      wMesh.receiveShadow = true;
      wMesh.name = 'DanjiEcologicalStreams';
      this.group.add(wMesh);
    }
  }

  // ============================================================================
  // 6. HIGH-DETAIL MULTI-PART 3D KOREAN DANJI FACILITIES (11 ARCHITECTURAL TYPES)
  //    Partitioned into 4×4 spatial LOD chunks:
  //    - Micro-facilities (`bike_shelter`, `recycling_station`): visible < 1050m, shadow < 420m
  //    - Major facilities (`munju`, `teahouse`, `playground`, etc.): visible < 2200m, shadow < 520m
  // ============================================================================
  private buildDanjiFacilities(facilities: DanjiFacilityRecord[]): void {
    if (!facilities.length) return;

    const numCells = this.gridN * this.gridN;
    const makeCellBufs = (): Record<BufTarget, MeshBuf> => ({
      solid: createBuf(),
      metal: createBuf(),
      glass: createBuf(),
      water: createBuf(),
      glow: createBuf(),
    });
    const majorChunks: Array<Record<BufTarget, MeshBuf>> = Array.from({ length: numCells }, makeCellBufs);
    const microChunks: Array<Record<BufTarget, MeshBuf>> = Array.from({ length: numCells }, makeCellBufs);
    let activeBufs: Record<BufTarget, MeshBuf> = majorChunks[0];

    const signEntries: Array<{
      x: number;
      y: number;
      z: number;
      yaw: number;
      span: number;
      label: string;
      accent: string;
      isHero: boolean;
    }> = [];

    const tmpColor = new THREE.Color();
    const resolveCol = (c: string | THREE.Color): THREE.Color =>
      typeof c === 'string' ? tmpColor.set(c) : c;

    const pBox = (
      fr: LocalFrame,
      lx: number,
      ly: number,
      lz: number,
      sx: number,
      sy: number,
      sz: number,
      c: string | THREE.Color,
      t: BufTarget = 'solid',
      incBot = false
    ) => this.pushBox(fr, lx, ly, lz, sx, sy, sz, resolveCol(c), activeBufs[t], incBot);

    const pTilt = (
      fr: LocalFrame,
      lx: number,
      ly: number,
      lz: number,
      sx: number,
      sy: number,
      sz: number,
      pitchX: number,
      rollZ: number,
      c: string | THREE.Color,
      t: BufTarget = 'solid',
      incBot = true
    ) => this.pushTiltedBox(fr, lx, ly, lz, sx, sy, sz, pitchX, rollZ, resolveCol(c), activeBufs[t], incBot);

    const pCyl = (
      fr: LocalFrame,
      lx: number,
      ly: number,
      lz: number,
      rTop: number,
      rBot: number,
      h: number,
      segs: number,
      c: string | THREE.Color,
      t: BufTarget = 'solid'
    ) => this.pushCylinder(fr, lx, ly, lz, rTop, rBot, h, segs, resolveCol(c), activeBufs[t]);

    const pRoof = (
      fr: LocalFrame,
      lx: number,
      ly: number,
      lz: number,
      sx: number,
      sy: number,
      sz: number,
      c: string | THREE.Color,
      t: BufTarget = 'solid'
    ) => this.pushPyramidRoof(fr, lx, ly, lz, sx, sy, sz, resolveCol(c), activeBufs[t]);

    const pRock = (
      fr: LocalFrame,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      seed: number,
      c: string | THREE.Color
    ) => this.pushBoulder(fr, lx, ly, lz, rx, ry, rz, seed, resolveCol(c), activeBufs.solid);

    for (let fi = 0; fi < facilities.length; fi++) {
      const f = facilities[fi];
      const cellIdx = this.getCellIndex(f.x, f.z);
      activeBufs =
        f.kind === 'bike_shelter' || f.kind === 'recycling_station'
          ? microChunks[cellIdx]
          : majorChunks[cellIdx];
      const effYaw = f.kind === 'parking_ramp' ? f.yaw - Math.PI * 0.5 : f.yaw;
      const cosY = Math.cos(effYaw);
      const sinY = Math.sin(effYaw);

      // Grounding helper: sample center + 4 corners so no facility sinks under bumps or floats on hills!
      const hC = this.terrain.getHeightAt(f.x, f.z);
      const hw = f.w * 0.45;
      const hd = f.d * 0.45;
      const cornerHs = [
        this.terrain.getHeightAt(f.x + hw * cosY - hd * sinY, f.z + hw * sinY + hd * cosY),
        this.terrain.getHeightAt(f.x - hw * cosY - hd * sinY, f.z - hw * sinY + hd * cosY),
        this.terrain.getHeightAt(f.x + hw * cosY + hd * sinY, f.z + hw * sinY - hd * cosY),
        this.terrain.getHeightAt(f.x - hw * cosY + hd * sinY, f.z - hw * sinY - hd * cosY),
      ];
      const minCorner = Math.min(hC, ...cornerHs);
      const maxCorner = Math.max(hC, ...cornerHs);
      const avgCorner = (cornerHs[0] + cornerHs[1] + cornerHs[2] + cornerHs[3]) * 0.25;
      const gy = Math.max(hC + 0.14, Math.min(hC + 0.65, Math.max(avgCorner + 0.16, maxCorner - 0.06)));
      const skirtH = Math.max(0.65, gy - minCorner + 0.55);

      const fr: LocalFrame = { cx: f.x, cy: gy, cz: f.z, cosY, sinY };
      const brand = getBrandPalette(f.brandId);

      // ----------------------------------------------------------------------
      // 1. MONUMENTAL BRAND MUNJU GATE (단지 주출입구 문주 · 경비실 · 차단기 · 보행문주)
      // ----------------------------------------------------------------------
      if (f.kind === 'munju') {
        const span = Math.max(14.0, f.w);
        // Dark brushed asphalt/granite driveway pad + yellow/black speed bump
        pBox(fr, 0, -skirtH * 0.5 + 0.14, 0, span + 2.5, skirtH, 8.6, '#363a40');
        pBox(fr, 0, 0.16, 2.8, span * 0.72, 0.08, 0.48, '#e5b81a'); // Speed bump
        pBox(fr, 0, 0.155, -2.5, span * 0.72, 0.05, 0.25, '#e8ebef'); // Stop line

        // Twin monumental stepped granite main piers + vertical brand fin + recessed LED light slit
        const isPrugio = f.brandId === 'prugio';
        const munjuTrimCol = isPrugio ? '#a88a5d' : brand.accentColor; // Champagne-gold Prugio BI accent
        const munjuBandCol = isPrugio ? '#395f60' : brand.accentColor; // Official Prugio S 7020-B50G British green!
        for (const side of [-1, 1]) {
          const px = side * span * 0.43;
          pBox(fr, px, -skirtH * 0.5 + 0.45, 0, 2.5, skirtH + 0.85, 2.2, '#4f4d49'); // Basalt plinth base
          pBox(fr, px, 3.35, 0, 2.15, 5.9, 1.85, brand.podiumColor); // Main ashlar granite pier
          pBox(fr, px - side * 1.12, 3.45, 0, 0.16, 5.6, 1.95, munjuTrimCol, 'metal'); // Inner brand metal fin
          pBox(fr, px + side * 1.12, 3.55, 0, 0.14, 5.2, 0.45, '#ffe6b3', 'glow'); // Vertical architectural light slot
          pBox(fr, px, 6.45, 0, 2.4, 0.32, 2.1, '#aba59b'); // Granite pier capital

          // Flanking pedestrian side gateway (`보행자 출입구`)
          const pedX = side * (span * 0.5 + 2.15);
          pBox(fr, pedX + side * 1.1, 1.85, 0, 0.65, 3.8, 1.15, brand.podiumColor);
          pBox(fr, pedX, 3.85, 0, 2.9, 0.34, 1.45, '#34383e', 'metal', true);
          pBox(fr, pedX, 3.66, 0, 2.3, 0.06, 0.24, '#ffe6b3', 'glow', true);
        }

        // Sculpted angled cantilevered architectural canopy beam (multi-layer roof!)
        pBox(fr, 0, 6.55, 0, span + 3.2, 1.15, 2.85, '#32363d', 'metal', true); // Structural dark fascia
        pBox(fr, 0, 6.55, 0, span + 1.8, 0.82, 2.95, munjuBandCol, 'solid', false); // Brand fascia band
        pTilt(fr, 0, 7.32, 0, span + 4.4, 0.36, 3.2, 0, 0.018, '#b0aaa0', 'solid', true); // Cantilevered architectural wing roof
        pBox(fr, 0, 5.92, 0, span * 0.84, 0.10, 0.42, '#ffdfa3', 'glow', true); // Continuous warm underside LED strip

        // Central island modern glass security guardhouse (`경비실`)
        pBox(fr, 0, 0.24, 0, 2.4, 0.48, 4.4, '#6e6a63'); // Raised granite island curb
        pBox(fr, 0, 0.85, 0, 1.9, 0.78, 3.1, '#585550'); // Lower wall dado
        pBox(fr, 0, 1.98, 0, 1.84, 1.48, 2.96, '#273c4d', 'glass'); // Wrap-around glazing
        pBox(fr, 0, 1.98, 0, 1.45, 1.25, 2.55, '#ffe3ad', 'glow'); // Warm lit interior core
        // Guardhouse mullions & cantilevered roof overhang
        for (const mz of [-1.46, 0, 1.46]) {
          pBox(fr, -0.92, 1.98, mz, 0.09, 1.52, 0.09, '#2b3036', 'metal');
          pBox(fr, 0.92, 1.98, mz, 0.09, 1.52, 0.09, '#2b3036', 'metal');
        }
        pBox(fr, 0, 2.88, 0, 2.45, 0.26, 3.7, '#30353c', 'metal', true);

        // Automated vehicle barrier gates (`차단기`) + LPR camera posts (`차량번호인식기`)
        for (const [bSign, zOff] of [[-1, 0.9], [1, -0.9]] as const) {
          const pedX = bSign * 1.45;
          pBox(fr, pedX, 0.62, zOff, 0.36, 1.05, 0.36, '#eab308', 'metal'); // Barrier housing
          pBox(fr, bSign * (1.45 + 1.8), 1.02, zOff, 3.5, 0.09, 0.09, '#dc2626', 'metal', true); // Red barrier bar
          pBox(fr, bSign * (1.45 + 1.1), 1.02, zOff, 0.65, 0.095, 0.095, '#f8fafc', 'solid', true); // White stripe 1
          pBox(fr, bSign * (1.45 + 2.4), 1.02, zOff, 0.65, 0.095, 0.095, '#f8fafc', 'solid', true); // White stripe 2
          // LPR Camera post
          pCyl(fr, bSign * (span * 0.34), 0.15, zOff * 1.5, 0.06, 0.08, 1.65, 6, '#394048', 'metal');
          pBox(fr, bSign * (span * 0.34), 1.85, zOff * 1.5, 0.28, 0.22, 0.34, '#242930', 'metal');
        }

        if (f.label) {
          signEntries.push({
            x: f.x,
            y: gy + 6.55,
            z: f.z,
            yaw: f.yaw,
            span,
            label: f.label,
            accent: brand.accentColor,
            isHero: f.label.includes('동탄역 푸르지오') || f.label.includes('롯데캐슬') || f.label.includes('더샵'),
          });
        }

      // ----------------------------------------------------------------------
      // 2. UNDERGROUND PARKING RAMP & CURVED RIBBED GLASS CANOPY (지하주차장 램프)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'parking_ramp') {
        // Align local +Z along dataset's inward ramp heading `f.yaw` (so mouth faces Munju gate & ramp descends inward!)
        const rampYaw = f.yaw - Math.PI * 0.5;
        const rFr: LocalFrame = {
          cx: f.x,
          cy: gy,
          cz: f.z,
          cosY: Math.cos(rampYaw),
          sinY: Math.sin(rampYaw),
        };
        const rw = Math.max(6.8, f.w);
        const rd = Math.max(12.5, f.d);

        // Grounding skirt & entry apron
        pBox(rFr, 0, -skirtH * 0.5 + 0.14, 0, rw + 1.8, skirtH, rd + 1.2, '#7c7871');
        // Sloped concrete ramp floor descending toward subterranean portal (+Z = deeper end)
        pTilt(rFr, 0, 0.12, -rd * 0.08, rw - 0.1, 0.14, rd * 0.82, 0.08, 0, '#464a50', 'solid', false);
        // Painted white center lane divider + entry arrows on ramp
        pTilt(rFr, 0, 0.21, -rd * 0.2, 0.14, 0.04, rd * 0.5, 0.08, 0, '#e2e8f0', 'solid', false);
        // Deep dark recessed subterranean tunnel void at back of ramp!
        pBox(rFr, 0, 1.15, rd * 0.42, rw - 0.15, 2.35, 1.6, '#0d1015', 'solid', false);

        // Stepped Granite Retaining Sidewalls (`화강석 옹벽`) + light stone coping cap
        for (const side of [-1, 1]) {
          const wx = side * (rw * 0.5 + 0.32);
          pBox(rFr, wx, 0.82, 0, 0.55, 1.65, rd, '#8e8981');
          pBox(rFr, wx, 1.72, 0, 0.68, 0.18, rd + 0.2, '#c8c3ba');
          // Low exterior planter box flanking retaining wall
          pBox(rFr, wx + side * 0.62, 0.35, 0, 0.72, 0.68, rd * 0.85, '#3b5c34');
        }
        // Back retaining headwall above subterranean mouth
        pBox(rFr, 0, 1.65, rd * 0.48, rw + 1.3, 2.6, 0.65, '#86817a');
        pBox(rFr, 0, 3.02, rd * 0.48, rw + 1.5, 0.22, 0.82, '#c8c3ba');

        // TRUE CURVED RIBBED STEEL-AND-GLASS ARCH CANOPY!
        const ribCount = 6;
        const archSegs = 5;
        const archHalfW = rw * 0.5 + 0.45;
        const springY = 2.65;
        const archRise = 1.25;

        for (let ri = 0; ri < ribCount; ri++) {
          const rz = -rd * 0.42 + (ri / (ribCount - 1)) * (rd * 0.86);
          // Vertical steel arch stanchions anchored on retaining walls
          pBox(rFr, -rw * 0.5 - 0.18, 2.15, rz, 0.18, 1.15, 0.18, '#343940', 'metal');
          pBox(rFr, rw * 0.5 + 0.18, 2.15, rz, 0.18, 1.15, 0.18, '#343940', 'metal');

          // Curved arch steel rib segments
          for (let ai = 0; ai < archSegs; ai++) {
            const t0 = ai / archSegs;
            const t1 = (ai + 1) / archSegs;
            const x0 = -archHalfW + t0 * archHalfW * 2;
            const x1 = -archHalfW + t1 * archHalfW * 2;
            const y0 = springY + Math.sin(t0 * Math.PI) * archRise;
            const y1 = springY + Math.sin(t1 * Math.PI) * archRise;
            const mx = (x0 + x1) * 0.5;
            const my = (y0 + y1) * 0.5;
            const segW = Math.hypot(x1 - x0, y1 - y0) + 0.06;
            const roll = Math.atan2(y1 - y0, x1 - x0);
            pTilt(rFr, mx, my, rz, segW, 0.14, 0.18, 0, roll, '#343940', 'metal', true);
          }
        }

        // Curved translucent blue-grey glass/polycarbonate roof panels spanning between ribs!
        const glassLen = rd * 0.90;
        for (let ai = 0; ai < archSegs; ai++) {
          const t0 = ai / archSegs;
          const t1 = (ai + 1) / archSegs;
          const x0 = -archHalfW + t0 * archHalfW * 2;
          const x1 = -archHalfW + t1 * archHalfW * 2;
          const y0 = springY + Math.sin(t0 * Math.PI) * archRise + 0.09;
          const y1 = springY + Math.sin(t1 * Math.PI) * archRise + 0.09;
          const mx = (x0 + x1) * 0.5;
          const my = (y0 + y1) * 0.5;
          const segW = Math.hypot(x1 - x0, y1 - y0) + 0.05;
          const roll = Math.atan2(y1 - y0, x1 - x0);
          pTilt(rFr, mx, my, 0.05, segW, 0.07, glassLen, 0, roll, '#9dc2d6', 'glass', true);
        }

        // Longitudinal ridge purlin + warm interior LED strip
        pBox(rFr, 0, springY + archRise - 0.12, 0.05, 0.22, 0.12, glassLen * 0.92, '#ffe0a6', 'glow', true);

        // Overhead Yellow/Black Striped `2.3m` Height Clearance Bar (`높이제한 2.3m`) at ramp mouth!
        const barZ = -rd * 0.47;
        pBox(rFr, -rw * 0.48, 1.65, barZ, 0.18, 2.45, 0.18, '#eab308', 'metal');
        pBox(rFr, rw * 0.48, 1.65, barZ, 0.18, 2.45, 0.18, '#eab308', 'metal');
        const stripes = 7;
        const sw = (rw - 0.2) / stripes;
        for (let si = 0; si < stripes; si++) {
          const sxPos = -(rw - 0.2) * 0.5 + (si + 0.5) * sw;
          pBox(
            rFr,
            sxPos,
            2.42,
            barZ,
            sw + 0.02,
            0.28,
            0.22,
            si % 2 === 0 ? '#facc15' : '#1f2328',
            'solid',
            true
          );
        }

      // ----------------------------------------------------------------------
      // 3. CENTRAL GRANITE COURTYARD PLAZA, PERGOLA & DRY FOUNTAIN (중앙 광장)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'central_plaza') {
        const pw = Math.max(10.0, f.w);
        const pd = Math.max(10.0, f.d);

        // Grounded 3-tier designer-tile stepped courtyard plinth (warm sandstone + terracotta clay inlay + cream granite!)
        pBox(fr, 0, -skirtH * 0.5 + 0.18, 0, pw, skirtH, pd, '#aba08e');
        pBox(fr, 0, 0.21, 0, pw * 0.80, 0.08, pd * 0.80, '#8f654d'); // Terracotta-clay designer frame band
        pBox(fr, 0, 0.235, 0, pw * 0.72, 0.08, pd * 0.72, '#bfb4a1'); // Warm sandstone inner plaza
        pBox(fr, 0, 0.245, 0, pw * 0.50, 0.08, pd * 0.50, '#5a5d62'); // Charcoal granite accent ring
        pBox(fr, 0, 0.255, 0, pw * 0.44, 0.08, pd * 0.44, '#c7bca8'); // Center sandstone star medallion

        // Compact central circular dry floor-fountain (`바닥분수`) kept clear of pond & teahouse
        pCyl(fr, 0, 0.22, 0, 1.45, 1.55, 0.18, 12, '#7d7972', 'solid');
        pCyl(fr, 0, 0.32, 0, 1.12, 1.12, 0.07, 12, '#2d5c68', 'water');
        pCyl(fr, 0, 0.35, 0, 0.58, 0.64, 0.05, 12, '#ffe0a3', 'glow');

        // Outer corner granite-and-cedar seating benches (`벤치형 앉음벽`)
        for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
          const bx = sx * pw * 0.41;
          const bz = sz * pd * 0.41;
          pBox(fr, bx, 0.38, bz, 2.8, 0.42, 0.76, '#b7b1a6');
          pBox(fr, bx, 0.62, bz, 2.9, 0.09, 0.80, '#8a5d3b');
          pBox(fr, bx, 0.84, bz + sz * 0.33, 2.8, 0.34, 0.10, '#785032');
        }

        // Modern shade pergola (`파고라`) on North-West quadrant (clear of pond at SW & teahouse at NE!)
        const pgX = -pw * 0.28, pgZ = -pd * 0.28;
        const pgW = Math.min(4.4, pw * 0.26), pgD = Math.min(3.4, pd * 0.22);
        for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
          pBox(fr, pgX + px * pgW * 0.44, 1.55, pgZ + pz * pgD * 0.44, 0.16, 2.8, 0.16, '#2f343b', 'metal');
        }
        pBox(fr, pgX, 2.98, pgZ, pgW + 0.4, 0.18, pgD + 0.4, '#2f343b', 'metal', true);
        for (let li = -3; li <= 3; li++) {
          pBox(fr, pgX + (li / 3) * (pgW * 0.44), 3.04, pgZ, 0.12, 0.14, pgD + 0.15, '#92633e', 'solid', true);
        }

      // ----------------------------------------------------------------------
      // 4. SEOKGASAN ROCKERY WATERFALL & REFLECTING POND (석가산 · 생태연못 · 수변데크)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'pond') {
        const pw = Math.max(6.5, f.w);
        const pd = Math.max(5.0, f.d);

        // Natural granite stepped basin coping rim + recessed pond bed
        pBox(fr, 0, -skirtH * 0.5 + 0.26, 0, pw + 1.1, skirtH + 0.14, pd + 1.1, '#7a7770');
        pBox(fr, 0, 0.34, 0, pw + 1.25, 0.14, pd + 1.25, '#c2bdb4'); // Light coping lip
        pBox(fr, 0, 0.24, 0, pw - 0.1, 0.12, pd - 0.1, '#263a40'); // Deep basin floor
        // Shimmering animated reflecting pond water surface
        pBox(fr, 0, 0.33, 0, pw - 0.05, 0.08, pd - 0.05, '#2b616e', 'water');

        // Warm cedar waterside viewing deck (`수변 목재데크`) with glass rail posts
        const deckZ = pd * 0.5 + 1.35;
        pBox(fr, 0, -skirtH * 0.5 + 0.28, deckZ, pw * 0.92, skirtH + 0.12, 2.35, '#594230');
        pBox(fr, 0, 0.38, deckZ, pw * 0.95, 0.12, 2.45, '#8c603f');
        for (let di = -2; di <= 2; di++) {
          const dx = (di / 2) * (pw * 0.42);
          pBox(fr, dx, 0.85, pd * 0.5 + 0.28, 0.08, 0.95, 0.08, '#32373e', 'metal');
        }
        pBox(fr, 0, 1.30, pd * 0.5 + 0.28, pw * 0.88, 0.07, 0.09, '#946744', 'solid', true);
        pBox(fr, 0, 0.84, pd * 0.5 + 0.28, pw * 0.84, 0.72, 0.04, '#95b9cc', 'glass');

        // Granite stepping stones (`징검다리`) winding across water
        for (let si = -2; si <= 2; si++) {
          pBox(fr, si * (pw * 0.16), 0.37, Math.sin(si * 1.1) * pd * 0.14, 0.82, 0.14, 0.72, '#c4bfb6');
        }

        // MONUMENTAL MULTI-TIERED SEOKGASAN ROCKERY & WATERFALL (`석가산 폭포`)!
        const rockBaseX = pw * 0.26;
        const rockBaseZ = -pd * 0.24;
        const rockSpecs: Array<[number, number, number, number, number, number, string]> = [
          [0.0, 1.45, 0.0, 1.55, 1.65, 1.35, '#595651'], // Central peak crag
          [-1.15, 0.95, 0.25, 1.25, 1.15, 1.10, '#66635c'],
          [1.05, 1.05, -0.15, 1.20, 1.25, 1.05, '#54514c'],
          [-0.45, 2.45, -0.12, 1.05, 1.18, 0.92, '#625f59'], // Upper peak
          [0.55, 2.05, 0.18, 0.95, 1.02, 0.88, '#6e6a62'],
          [-1.75, 0.55, 0.55, 0.95, 0.75, 0.85, '#726e66'],
          [1.62, 0.62, 0.48, 0.90, 0.78, 0.85, '#68645d'],
          [0.15, 0.68, 0.92, 0.98, 0.65, 0.78, '#5c5953'],
          [-0.85, 0.52, -0.78, 0.95, 0.72, 0.82, '#69655e'],
          [0.72, 0.58, -0.82, 0.88, 0.75, 0.80, '#5a5752'],
        ];
        for (let ri = 0; ri < rockSpecs.length; ri++) {
          const [ox, oy, oz, rx, ry, rz, rcol] = rockSpecs[ri];
          pRock(fr, rockBaseX + ox, oy, rockBaseZ + oz, rx, ry, rz, fi * 29 + ri * 13, rcol);
        }
        // Cascading whitewater waterfall chute + frothy splash pool dropping into pond!
        pTilt(fr, rockBaseX - 0.18, 1.25, rockBaseZ + 0.82, 0.78, 1.95, 0.16, -0.35, 0, '#ccebf5', 'water', false);
        pCyl(fr, rockBaseX - 0.18, 0.35, rockBaseZ + 1.32, 0.95, 1.05, 0.08, 10, '#e3f4fa', 'water');
        // Small shrub accent cushions nestled in rockery ledges
        pRock(fr, rockBaseX - 0.85, 1.75, rockBaseZ + 0.1, 0.58, 0.36, 0.52, fi * 19 + 3, '#315732');
        pRock(fr, rockBaseX + 0.85, 1.55, rockBaseZ + 0.25, 0.52, 0.34, 0.48, fi * 19 + 7, '#3d6639');

      // ----------------------------------------------------------------------
      // 5. MODERN GLASS-AND-TIMBER TEA-HOUSE CAFE PAVILION (티하우스 카페)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'teahouse') {
        const tw = Math.max(7.2, f.w);
        const td = Math.max(5.0, f.d);

        // Wide raised cedar wood terrace deck + granite perimeter steps
        pBox(fr, 0, -skirtH * 0.5 + 0.24, 0, tw + 2.6, skirtH + 0.14, td + 2.4, '#b8b2a7');
        pBox(fr, 0, 0.34, 0, tw + 2.2, 0.14, td + 2.0, '#885c3b');

        // Sleek dark-charcoal steel H-columns
        const px = tw * 0.45, pz = td * 0.44;
        for (const [cxOff, czOff] of [[-px, -pz], [px, -pz], [-px, pz], [px, pz], [0, -pz]] as const) {
          pBox(fr, cxOff, 1.98, czOff, 0.20, 3.25, 0.20, '#2b3036', 'metal');
        }

        // Floor-to-ceiling frameless architectural glass enclosure + vertical dark mullions
        pBox(fr, 0, 1.95, -pz, tw * 0.88, 3.05, 0.08, '#2b4252', 'glass'); // Back glass wall
        pBox(fr, -px, 1.95, 0, 0.08, 3.05, td * 0.86, '#2b4252', 'glass'); // Left glass wall
        pBox(fr, px, 1.95, 0, 0.08, 3.05, td * 0.86, '#2b4252', 'glass'); // Right glass wall
        pBox(fr, -tw * 0.26, 1.95, pz, tw * 0.34, 3.05, 0.08, '#2b4252', 'glass'); // Front left glazing
        pBox(fr, tw * 0.26, 1.95, pz, tw * 0.34, 3.05, 0.08, '#2b4252', 'glass'); // Front right glazing
        // Slim mullions
        for (const mx of [-tw * 0.22, tw * 0.22]) {
          pBox(fr, mx, 1.95, -pz, 0.07, 3.08, 0.10, '#2b3036', 'metal');
        }

        // Cantilevered architectural flat roof + warm cedar wood ceiling soffit + glowing cove!
        pBox(fr, 0, 3.68, 0, tw + 2.0, 0.34, td + 1.8, '#2c3138', 'metal', true);
        pBox(fr, 0, 3.48, 0, tw + 1.5, 0.09, td + 1.3, '#9a6b43', 'solid', true); // Cedar soffit
        pBox(fr, 0, 3.88, 0, tw + 1.6, 0.14, td + 1.4, '#474c54', 'solid', false);
        pBox(fr, 0, 3.38, 0, tw * 0.62, 0.12, td * 0.52, '#ffdfa3', 'glow', true); // Warm pendant/cove glow

        // Interior counter bar, warm backlit shelf & timber communal table
        pBox(fr, 0, 0.92, -td * 0.28, tw * 0.52, 0.98, 0.72, '#69472e');
        pBox(fr, 0, 1.92, -td * 0.38, tw * 0.44, 0.88, 0.14, '#ffe1a8', 'glow');
        pBox(fr, 0, 0.76, 0.35, 2.5, 0.72, 1.05, '#91633f');

        // Outdoor patio umbrella + cafe table on side deck
        const ux = tw * 0.5 + 0.55;
        pCyl(fr, ux, 0.38, 0.4, 0.05, 0.06, 2.45, 6, '#393e46', 'metal');
        pRoof(fr, ux, 2.65, 0.4, 2.3, 0.42, 2.3, '#cdc7bc', 'solid');
        pCyl(fr, ux, 0.42, 0.4, 0.52, 0.52, 0.08, 8, '#8a5d3b', 'solid');

      // ----------------------------------------------------------------------
      // 6. SUNKEN COMMUNITY PLAZA (선큰 커뮤니티 광장 · 계단 스탠드 · 유리난간)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'sunken_plaza') {
        const sw = Math.max(10.0, f.w);
        const sd = Math.max(8.5, f.d);

        // Grounded sunken granite courtyard floor (North edge opens cleanly to paired `community_center`!)
        pBox(fr, 0, -skirtH * 0.5 + 0.18, 0, sw + 1.2, skirtH, sd + 1.2, '#8b857c');
        pBox(fr, 0, 0.22, sd * 0.08, sw * 0.80, 0.08, sd * 0.72, '#9e988e');

        // Elevated outer overlook granite promenade framing West & East edges (+1.25m) with frameless glass balustrades
        const wallH = 1.25;
        for (const side of [-1, 1]) {
          pBox(fr, side * (sw * 0.5 - 0.52), wallH * 0.5 + 0.15, sd * 0.12, 1.25, wallH, sd * 0.74, '#6e6a62');
          pBox(fr, side * (sw * 0.5 - 0.52), wallH + 0.20, sd * 0.12, 1.38, 0.14, sd * 0.78, '#a39e95');
          // Frameless glass safety balustrade (`유리난간`) along inner overlook rim
          pBox(fr, side * (sw * 0.5 - 1.08), wallH + 0.68, sd * 0.12, 0.06, 0.88, sd * 0.70, '#9bc0d4', 'glass');
          pBox(fr, side * (sw * 0.5 - 1.08), wallH + 1.14, sd * 0.12, 0.08, 0.06, sd * 0.72, '#343940', 'metal', true);
          // Warm recessed step-wall LED linear accent
          pBox(fr, side * (sw * 0.5 - 1.16), 0.52, sd * 0.12, 0.06, 0.08, sd * 0.62, '#ffe0a3', 'glow');
        }

        // Wide stepped granite amphitheater stairs + cedar timber seating ledges on South side (+Z)
        const steps = 5;
        for (let si = 0; si < steps; si++) {
          const stepH = (si + 1) * (wallH / steps);
          const stepZ = sd * 0.16 + si * (sd * 0.075);
          pBox(fr, 0, stepH * 0.5 + 0.16, stepZ, sw - 2.4, stepH, sd * 0.08, '#c5bfb4');
          if (si % 2 === 1) {
            pBox(fr, 0, stepH + 0.19, stepZ, sw - 3.0, 0.07, sd * 0.062, '#8f623e'); // Cedar bench seat
          }
        }

        // Central circular planter & sculptural light ring in the sunken courtyard
        pCyl(fr, 0, 0.22, sd * 0.02, 1.30, 1.40, 0.34, 10, '#858078', 'solid');
        pCyl(fr, 0, 0.55, sd * 0.02, 1.10, 1.20, 0.12, 10, '#365e36', 'solid');
        pCyl(fr, 0, 0.36, sd * 0.02, 1.43, 1.43, 0.06, 10, '#ffe0a3', 'glow');

      // ----------------------------------------------------------------------
      // 7. RESIDENT COMMUNITY CENTER PAVILION (커뮤니티센터 · 어린이집 · 경로당)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'community_center') {
        const cw = Math.max(10.0, f.w);
        const cd = Math.max(7.5, f.d);
        const ch = 6.0;

        // Granite plinth + main 2-story refined Korean pavilion mass
        pBox(fr, 0, -skirtH * 0.5 + 0.22, 0, cw + 1.4, skirtH + 0.1, cd + 1.4, '#69655e');
        pBox(fr, 0, ch * 0.5 + 0.2, 0, cw, ch, cd, '#b0a99e'); // Warm architectural limestone wall
        pBox(fr, 0, 1.35, 0, cw + 0.16, 2.25, cd + 0.16, brand.podiumColor); // 1F granite base

        // Double-height glazed front & side curtain walls with warm backlit interior!
        pBox(fr, 0, 3.1, cd * 0.5 + 0.05, cw * 0.78, 4.4, 0.10, '#1c303f', 'glass');
        pBox(fr, 0, 3.0, cd * 0.5 - 0.15, cw * 0.72, 3.9, 0.16, '#ffe0a6', 'glow');
        for (let mi = -3; mi <= 3; mi++) {
          pBox(fr, (mi / 3) * (cw * 0.38), 3.1, cd * 0.5 + 0.09, 0.11, 4.5, 0.12, '#2d3238', 'metal');
        }

        // Architectural vertical cedar wood privacy louvers (`목재 루버`) on upper facade corners
        for (const side of [-1, 1]) {
          for (let li = 0; li < 5; li++) {
            pBox(
              fr,
              side * (cw * 0.42 + li * 0.16 - 0.32),
              4.35,
              cd * 0.5 + 0.18,
              0.08,
              2.6,
              0.24,
              '#8a5d3b'
            );
          }
        }

        // Projecting brand entrance canopy + glowing soffit
        pBox(fr, 0, 3.25, cd * 0.5 + 1.1, cw * 0.52, 0.32, 2.2, brand.accentColor, 'metal', true);
        pBox(fr, 0, 3.06, cd * 0.5 + 1.1, cw * 0.42, 0.08, 0.35, '#ffe1a6', 'glow', true);

        // Rooftop green garden parapet + skylight monitor
        pBox(fr, 0, ch + 0.42, 0, cw + 0.3, 0.46, cd + 0.3, '#343940', 'metal', true);
        pBox(fr, 0, ch + 0.48, 0, cw * 0.82, 0.25, cd * 0.80, '#3a6137'); // Green roof planting
        pBox(fr, 0, ch + 0.92, 0, cw * 0.36, 0.65, cd * 0.32, '#8bb5cc', 'glass', true); // Skylight monitor

      // ----------------------------------------------------------------------
      // 8. THEMED CHILDREN'S PLAYGROUND (어린이 놀이터 · EPDM · 조합놀이대 · 그네 · 그늘막)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'playground') {
        const pw = Math.max(10.0, f.w);
        const pd = Math.max(8.5, f.d);

        // Grounded granite perimeter curb + multi-zone colorful EPDM rubber safety surfacing!
        pBox(fr, 0, -skirtH * 0.5 + 0.16, 0, pw + 0.55, skirtH + 0.04, pd + 0.55, '#969188');
        pBox(fr, 0, 0.20, 0, pw, 0.12, pd, '#3d7b9c'); // Sky-blue EPDM outer zone
        pBox(fr, -pw * 0.08, 0.225, 0.1, pw * 0.68, 0.12, pd * 0.68, '#b55e3a'); // Terracotta play zone
        pBox(fr, pw * 0.28, 0.23, -pd * 0.18, pw * 0.26, 0.12, pd * 0.34, '#c9983a'); // Warm ochre swing zone

        // Multi-Tower Themed Play Structure (`조합놀이대`) with PITCHED ROOFS!
        const t1x = -pw * 0.18;
        // Main tall tower posts + elevated deck + safety railing panels + hipped roof
        for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
          pBox(fr, t1x + px * 1.05, 1.75, pz * 1.05, 0.16, 3.1, 0.16, '#8a5d3b');
        }
        pBox(fr, t1x, 1.55, 0, 2.25, 0.18, 2.25, '#a8764d', 'solid', true); // Deck
        pBox(fr, t1x, 2.05, -1.06, 2.1, 0.85, 0.10, '#e3b859'); // Back panel
        pBox(fr, t1x - 1.06, 2.05, 0, 0.10, 0.85, 2.1, '#2a7a5c'); // Side panel
        pRoof(fr, t1x, 3.25, 0, 2.95, 1.15, 2.95, '#1f7a5c', 'solid'); // True 3D pitched roof!

        // Secondary lower tower + pitched roof
        const t2x = pw * 0.10, t2z = -0.5;
        for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
          pBox(fr, t2x + px * 0.85, 1.38, t2z + pz * 0.85, 0.14, 2.4, 0.14, '#8a5d3b');
        }
        pBox(fr, t2x, 1.25, t2z, 1.85, 0.16, 1.85, '#a8764d', 'solid', true);
        pRoof(fr, t2x, 2.55, t2z, 2.45, 0.92, 2.45, '#d9532f', 'solid');

        // Elevated suspension bridge connecting the two towers
        const brX = (t1x + t2x) * 0.5;
        const brSpan = Math.max(1.4, t2x - t1x - 1.5);
        pBox(fr, brX, 1.38, -0.25, brSpan, 0.16, 1.05, '#7c5334', 'solid', true);
        pBox(fr, brX, 1.88, -0.75, brSpan, 0.08, 0.08, '#f59f00', 'metal', true);
        pBox(fr, brX, 1.88, 0.25, brSpan, 0.08, 0.08, '#f59f00', 'metal', true);

        // True SLOPED YELLOW SLIDE (`미끄럼틀`) descending cleanly to rubber pad!
        pTilt(fr, t1x, 0.92, 2.05, 0.86, 0.14, 2.45, 0.54, 0, '#f59f00', 'solid', true);
        pTilt(fr, t1x - 0.42, 1.05, 2.05, 0.08, 0.28, 2.45, 0.54, 0, '#e88b00', 'solid', true);
        pTilt(fr, t1x + 0.42, 1.05, 2.05, 0.08, 0.28, 2.45, 0.54, 0, '#e88b00', 'solid', true);
        // Secondary coral-red toddler slide
        pTilt(fr, t2x, 0.78, t2z + 1.65, 0.72, 0.12, 1.85, 0.52, 0, '#e0533c', 'solid', true);

        // A-Frame Swing Set (`그네`) on ochre EPDM pad
        const swX = pw * 0.30, swZ = -pd * 0.18;
        for (const sEnd of [-1.25, 1.25]) {
          pTilt(fr, swX + sEnd, 1.28, swZ - 0.45, 0.10, 2.35, 0.10, 0.24, 0, '#364152', 'metal');
          pTilt(fr, swX + sEnd, 1.28, swZ + 0.45, 0.10, 2.35, 0.10, -0.24, 0, '#364152', 'metal');
        }
        pBox(fr, swX, 2.35, swZ, 2.75, 0.12, 0.12, '#e0533c', 'metal', true); // Top bar
        for (const seatOff of [-0.52, 0.52]) {
          pBox(fr, swX + seatOff, 0.65, swZ, 0.46, 0.08, 0.24, '#1f2937', 'solid', true); // Swing seat
          pBox(fr, swX + seatOff - 0.18, 1.50, swZ, 0.03, 1.68, 0.03, '#94a3b8', 'metal');
          pBox(fr, swX + seatOff + 0.18, 1.50, swZ, 0.03, 1.68, 0.03, '#94a3b8', 'metal');
        }

        // Architectural Tensile Shade Sail (`그늘막`) over Parent Cedar Bench!
        const shX = 0, shZ = -pd * 0.39;
        pBox(fr, shX, 0.42, shZ, 3.2, 0.36, 0.68, '#b8b2a8');
        pBox(fr, shX, 0.64, shZ, 3.3, 0.08, 0.72, '#8a5d3b');
        pTilt(fr, shX - 1.65, 1.55, shZ - 0.2, 0.10, 2.75, 0.10, 0, 0.08, '#3b424d', 'metal');
        pTilt(fr, shX + 1.65, 1.55, shZ - 0.2, 0.10, 2.75, 0.10, 0, -0.08, '#3b424d', 'metal');
        pTilt(fr, shX, 2.75, shZ + 0.15, 3.9, 0.06, 2.4, -0.14, 0, '#d2cdc4', 'solid', true);

      // ----------------------------------------------------------------------
      // 9. RESIDENT SPORTS COURT & OUTDOOR FITNESS ZONE (주민운동시설 · 야외운동기구)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'sports_court') {
        const cw = Math.max(11.0, f.w);
        const cd = Math.max(6.4, f.d);

        // Grounded two-tone acrylic urethane court (deep emerald apron + cobalt inner court)
        pBox(fr, 0, -skirtH * 0.5 + 0.16, 0, cw + 2.2, skirtH + 0.04, cd + 2.2, '#2e6e59');
        pBox(fr, 0, 0.205, 0, cw * 0.88, 0.08, cd * 0.84, '#2c608a');

        // Full crisp white boundary & service lines
        const lw = cw * 0.88, ld = cd * 0.84;
        pBox(fr, 0, 0.255, -ld * 0.5, lw, 0.02, 0.12, '#f8fafc');
        pBox(fr, 0, 0.255, ld * 0.5, lw, 0.02, 0.12, '#f8fafc');
        pBox(fr, -lw * 0.5, 0.255, 0, 0.12, 0.02, ld, '#f8fafc');
        pBox(fr, lw * 0.5, 0.255, 0, 0.12, 0.02, ld, '#f8fafc');
        pBox(fr, -lw * 0.22, 0.255, 0, 0.10, 0.02, ld, '#f8fafc');
        pBox(fr, lw * 0.22, 0.255, 0, 0.10, 0.02, ld, '#f8fafc');

        // Badminton/Volleyball net posts + translucent center net
        pCyl(fr, 0, 0.22, -ld * 0.52, 0.05, 0.06, 1.65, 6, '#334155', 'metal');
        pCyl(fr, 0, 0.22, ld * 0.52, 0.05, 0.06, 1.65, 6, '#334155', 'metal');
        pBox(fr, 0, 1.35, 0, 0.05, 0.78, ld, '#e2e8f0', 'glass');
        pBox(fr, 0, 1.76, 0, 0.07, 0.07, ld + 0.1, '#f8fafc', 'solid', true);

        // Endline dark-steel mesh backstop fences (`height 2.9m`)
        for (const endX of [-(cw * 0.5 + 0.9), cw * 0.5 + 0.9]) {
          for (let pi = -2; pi <= 2; pi++) {
            pCyl(fr, endX, 0.18, (pi / 2) * (cd * 0.48), 0.06, 0.07, 2.85, 6, '#2e3842', 'metal');
          }
          pBox(fr, endX, 2.98, 0, 0.08, 0.08, cd + 0.4, '#2e3842', 'metal', true);
          pBox(fr, endX, 1.55, 0, 0.04, 2.65, cd + 0.2, '#475569', 'glass');
        }

        // Korean Outdoor Fitness Machines (`야외 운동기구` — Navy & Yellow!) along North apron
        const fitZ = -(cd * 0.5 + 0.65);
        for (let mi = -1; mi <= 1; mi++) {
          const mx = mi * 2.2;
          pCyl(fr, mx, 0.20, fitZ, 0.08, 0.10, 1.75, 6, '#1e4a7a', 'metal'); // Main navy post
          pBox(fr, mx, 1.45, fitZ + 0.35, 0.95, 0.10, 0.12, '#eab308', 'metal', true); // Yellow handlebars
          pBox(fr, mx, 0.42, fitZ + 0.28, 0.68, 0.12, 0.42, '#eab308', 'metal', true); // Foot/seat plates
        }

      // ----------------------------------------------------------------------
      // 10. COVERED BICYCLE SHELTER (자전거 보관소)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'bike_shelter') {
        const bw = Math.max(4.6, f.w);
        const bd = Math.max(2.2, f.d);

        // Concrete paver pad with granite curb
        pBox(fr, 0, -skirtH * 0.5 + 0.14, 0, bw + 0.6, skirtH, bd + 0.6, '#b7b2a8');

        // Curved dark-steel arch canopy frame + translucent polycarbonate curved roof
        const posts = 4;
        for (let pi = 0; pi < posts; pi++) {
          const px = -bw * 0.46 + (pi / (posts - 1)) * (bw * 0.92);
          pBox(fr, px, 1.15, -bd * 0.42, 0.09, 2.15, 0.09, '#343940', 'metal');
          pTilt(fr, px, 2.22, -bd * 0.12, 0.09, 0.09, bd * 0.65, -0.22, 0, '#343940', 'metal', true);
          pTilt(fr, px, 2.24, bd * 0.30, 0.09, 0.09, bd * 0.45, 0.18, 0, '#343940', 'metal', true);
        }
        pTilt(fr, 0, 2.30, -bd * 0.10, bw + 0.35, 0.06, bd * 0.68, -0.22, 0, '#a8cadb', 'glass', true);
        pTilt(fr, 0, 2.31, bd * 0.30, bw + 0.35, 0.06, bd * 0.48, 0.18, 0, '#a8cadb', 'glass', true);

        // Stainless steel inverted-U bike racks (`거치대`) + stylized parked bicycles!
        const rackCount = Math.max(4, Math.floor(bw / 0.85));
        for (let ri = 0; ri < rackCount; ri++) {
          const rx = -bw * 0.40 + (ri / Math.max(1, rackCount - 1)) * (bw * 0.80);
          pBox(fr, rx, 0.42, -0.25, 0.05, 0.56, 0.05, '#cbd5e1', 'metal');
          pBox(fr, rx, 0.42, 0.25, 0.05, 0.56, 0.05, '#cbd5e1', 'metal');
          pBox(fr, rx, 0.69, 0, 0.05, 0.05, 0.55, '#cbd5e1', 'metal', true);

          // Every second rack holds a stylized parked bicycle
          if (ri % 2 === 0) {
            const bikeCol = ri % 4 === 0 ? '#dc2626' : '#2563eb';
            pCyl(fr, rx + 0.16, 0.18, -0.45, 0.26, 0.26, 0.06, 8, '#1e293b', 'solid'); // Wheel 1
            pCyl(fr, rx + 0.16, 0.18, 0.45, 0.26, 0.26, 0.06, 8, '#1e293b', 'solid'); // Wheel 2
            pBox(fr, rx + 0.16, 0.68, 0, 0.06, 0.08, 0.92, bikeCol, 'metal', true); // Frame
            pBox(fr, rx + 0.16, 0.92, -0.35, 0.46, 0.05, 0.05, '#334155', 'metal', true); // Handlebars
          }
        }

      // ----------------------------------------------------------------------
      // 11. CLEAN-HOUSE RECYCLING PAVILION (클린하우스 분리수거장 · 목재 루버)
      // ----------------------------------------------------------------------
      } else if (f.kind === 'recycling_station') {
        const rw = Math.max(5.5, f.w);
        const rd = Math.max(2.8, f.d);

        // Clean paved apron
        pBox(fr, 0, -skirtH * 0.5 + 0.14, 0, rw + 0.7, skirtH, rd + 0.7, '#aba69e');

        // Dark galvalume structural frame posts
        for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
          pBox(fr, px * rw * 0.48, 1.38, pz * rd * 0.46, 0.14, 2.55, 0.14, '#363b42', 'metal');
        }

        // Architectural vertical wood-grain privacy louver screens wrapping back & sides!
        const backLouvers = Math.max(8, Math.floor(rw * 2.2));
        for (let li = 0; li < backLouvers; li++) {
          const lx = -rw * 0.46 + (li / (backLouvers - 1)) * (rw * 0.92);
          pBox(fr, lx, 1.28, -rd * 0.46, 0.09, 2.25, 0.07, '#7c5a3e');
        }
        const sideLouvers = 5;
        for (const side of [-1, 1]) {
          for (let li = 0; li < sideLouvers; li++) {
            const lz = -rd * 0.40 + (li / (sideLouvers - 1)) * (rd * 0.80);
            pBox(fr, side * rw * 0.48, 1.28, lz, 0.07, 2.25, 0.09, '#7c5a3e');
          }
        }

        // Sloped dark aluminum fascia + translucent polycarbonate skylight roof + warm interior LED!
        pTilt(fr, 0, 2.68, 0, rw + 0.55, 0.18, rd + 0.55, -0.09, 0, '#363b42', 'metal', true);
        pTilt(fr, 0, 2.74, 0, rw + 0.15, 0.06, rd + 0.15, -0.09, 0, '#c6d8e3', 'glass', true);
        pBox(fr, 0, 2.48, 0, rw * 0.65, 0.08, 0.16, '#ffe5b0', 'glow', true);

        // Color-coded Korean recycling bins neatly aligned inside!
        const binColors = ['#2b6cb0', '#2f855a', '#d69e2e', '#dd6b20', '#4a5568'];
        const binSpan = rw * 0.82;
        for (let bi = 0; bi < binColors.length; bi++) {
          const bx = -binSpan * 0.5 + ((bi + 0.5) / binColors.length) * binSpan;
          pBox(fr, bx, 0.64, -rd * 0.12, 0.68, 0.92, 0.64, binColors[bi]);
          pBox(fr, bx, 1.14, -rd * 0.12, 0.72, 0.08, 0.68, '#2d3748');
        }
      }
    }

    // Finalize 4×4 spatial LOD chunks sharing single compiled PBR materials!
    const solidMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.06,
    });
    // Subtle architectural micro-grain on stone, cedar, and concrete surfaces
    solidMat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vArchWorld;')
        .replace(
          '#include <worldpos_vertex>',
          '#include <worldpos_vertex>\nvArchWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vArchWorld;
          float aHash(vec2 p) {
            return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          float fade = 1.0 - smoothstep(320.0, 1050.0, length(cameraPosition - vArchWorld));
          if (fade > 0.01) {
            float g = (aHash(floor((vArchWorld.xz + vArchWorld.y * 0.7) * 14.0)) - 0.5) * 0.055;
            diffuseColor.rgb = clamp(diffuseColor.rgb + g * fade, 0.0, 1.0);
          }`
        );
    };

    this.attachNightLightField(solidMat, 'facSolid', 0.30, 0.42, 0.14, 0.06, 0.10);
    const metalMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.34,
      metalness: 0.72,
    });

    const glassMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.12,
      metalness: 0.50,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
    });

    const waterMat = this.createDanjiWaterMaterial();

    this.facilityGlowMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      emissive: new THREE.Color(0xffcf80),
      emissiveIntensity: 0.16,
      roughness: 0.25,
    });

    const emitChunkSet = (
      chunks: Array<Record<BufTarget, MeshBuf>>,
      prefix: string,
      maxVis: number,
      maxShadow: number
    ) => {
      for (let ci = 0; ci < chunks.length; ci++) {
        const b = chunks[ci];
        if (b.solid.idx.length > 0) {
          const m = this.finalizeBuf(b.solid, solidMat, `${prefix}_Solid_c${ci}`, true);
          m.geometry.computeBoundingBox();
          this.registerLodChunk(m, m.geometry.boundingBox!.clone(), maxVis, maxShadow);
        }
        if (b.metal.idx.length > 0) {
          const m = this.finalizeBuf(b.metal, metalMat, `${prefix}_Metal_c${ci}`, true);
          m.geometry.computeBoundingBox();
          this.registerLodChunk(m, m.geometry.boundingBox!.clone(), maxVis, maxShadow);
        }
        if (b.glass.idx.length > 0) {
          const m = this.finalizeBuf(b.glass, glassMat, `${prefix}_Glass_c${ci}`, false);
          m.geometry.computeBoundingBox();
          this.registerLodChunk(m, m.geometry.boundingBox!.clone(), maxVis, 0);
        }
        if (b.water.idx.length > 0) {
          const m = this.finalizeBuf(b.water, waterMat, `${prefix}_Water_c${ci}`, false);
          m.geometry.computeBoundingBox();
          this.registerLodChunk(m, m.geometry.boundingBox!.clone(), maxVis, 0);
        }
        if (b.glow.idx.length > 0) {
          const m = this.finalizeBuf(b.glow, this.facilityGlowMat, `${prefix}_Glow_c${ci}`, false);
          m.geometry.computeBoundingBox();
          this.registerLodChunk(m, m.geometry.boundingBox!.clone(), maxVis, 0);
        }
      }
    };

    emitChunkSet(majorChunks, 'DanjiMajorFac', 4800, 1400);
    emitChunkSet(microChunks, 'DanjiMicroFac', 2600, 1000);

    // Build ALL backlit complex Munju signs in a SINGLE 2048x2048 CanvasTexture Atlas (1 draw call!)
    if (signEntries.length > 0) {
      this.buildMunjuSignAtlas(signEntries);
    }
  }

  private buildMunjuSignAtlas(
    entries: Array<{
      x: number;
      y: number;
      z: number;
      yaw: number;
      span: number;
      label: string;
      accent: string;
      isHero: boolean;
    }>
  ): void {
    // Prioritize Hero & major named complexes first
    entries.sort((a, b) => Number(b.isHero) - Number(a.isHero));
    const cols = 4;
    const rows = 40;
    const maxSigns = Math.min(entries.length, cols * rows);
    const cellW = 512;
    const cellH = 51;

    const canvas = document.createElement('canvas');
    canvas.width = cols * cellW; // 2048
    canvas.height = rows * cellH; // 2040
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#1f242b';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const pos: number[] = [];
    const norm: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    for (let i = 0; i < maxSigns; i++) {
      const e = entries[i];
      const col = i % cols;
      const row = Math.floor(i / cols);
      const px = col * cellW;
      const py = row * cellH;

      // Sleek architectural dark-metal/brand nameplate fascia with subtle gold/brand accent bar
      ctx.fillStyle = '#242930';
      ctx.fillRect(px + 2, py + 2, cellW - 4, cellH - 4);
      ctx.fillStyle = e.accent;
      ctx.fillRect(px + 2, py + 2, 16, cellH - 4);
      ctx.fillRect(px + cellW - 18, py + 2, 16, cellH - 4);
      ctx.strokeStyle = 'rgba(232, 224, 206, 0.55)';
      ctx.lineWidth = 2;
      ctx.strokeRect(px + 4, py + 4, cellW - 8, cellH - 8);

      ctx.fillStyle = '#f8f4ea';
      ctx.font = '700 26px "Pretendard", "Noto Sans KR", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(e.label.slice(0, 17), px + cellW * 0.5, py + cellH * 0.52);

      const u0 = (px + 2) / canvas.width;
      const u1 = (px + cellW - 2) / canvas.width;
      // Flip V for CanvasTexture (flipY = true)
      const vTop = 1.0 - (py + 2) / canvas.height;
      const vBot = 1.0 - (py + cellH - 2) / canvas.height;

      const cosY = Math.cos(e.yaw);
      const sinY = Math.sin(e.yaw);
      const halfW = Math.min(4.8, e.span * 0.34);
      const halfH = 0.44;

      // Emit BOTH front (+1.49) and back (-1.49) illuminated signboards on the canopy fascia!
      for (const faceZ of [1.49, -1.49]) {
        const flipX = faceZ < 0 ? -1 : 1;
        const corners: [number, number, number][] = [
          [-halfW * flipX, -halfH, faceZ],
          [halfW * flipX, -halfH, faceZ],
          [halfW * flipX, halfH, faceZ],
          [-halfW * flipX, halfH, faceZ],
        ];
        const wnX = -faceZ * sinY / Math.abs(faceZ);
        const wnZ = faceZ * cosY / Math.abs(faceZ);

        for (const [lx, ly, lz] of corners) {
          pos.push(
            e.x + lx * cosY - lz * sinY,
            e.y + ly,
            e.z + lx * sinY + lz * cosY
          );
          norm.push(wnX, 0, wnZ);
        }
        uv.push(u0, vBot, u1, vBot, u1, vTop, u0, vTop);
        idx.push(vOff, vOff + 1, vOff + 2, vOff, vOff + 2, vOff + 3);
        vOff += 4;
      }
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geom.setIndex(idx);
    geom.computeBoundingSphere();

    this.munjuSignMat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive: new THREE.Color(0xfff1d6),
      emissiveMap: tex,
      emissiveIntensity: 0.15,
      roughness: 0.38,
      metalness: 0.15,
    });

    const mesh = new THREE.Mesh(geom, this.munjuSignMat);
    mesh.name = 'DanjiMunjuSignAtlas';
    this.group.add(mesh);
  }

  // ============================================================================
  // 7. UPGRADED STREETLAMPS & WARM 3000K COURTYARD BOLLARDS (4×4 LOD CHUNKS)
  // ============================================================================
  private buildLamps(lamps: LampPlacementRecord[]): void {
    if (!lamps.length) return;
    const streetLamps = lamps.filter((l) => l.kind === 0);
    const bollards = lamps.filter((l) => l.kind === 1);
    const dummy = new THREE.Object3D();

    if (streetLamps.length > 0) {
      const poleGeom = this.mergeSimpleGeoms([
        { g: new THREE.CylinderGeometry(0.075, 0.135, 8.0, 8), ty: 4.0, tz: 0 },
        { g: new THREE.CylinderGeometry(0.18, 0.21, 0.45, 8), ty: 0.22, tz: 0 },
        { g: new THREE.BoxGeometry(0.12, 0.12, 1.45), ty: 7.98, tz: 0.68 },
        { g: new THREE.BoxGeometry(0.42, 0.14, 0.92), ty: 7.98, tz: 1.38 },
      ]);
      const bulbGeom = new THREE.BoxGeometry(0.32, 0.06, 0.74);
      bulbGeom.translate(0, 7.89, 1.38);

      const poleMat = new THREE.MeshStandardMaterial({ color: 0x454c56, metalness: 0.68, roughness: 0.38 });
      this.streetBulbMat = new THREE.MeshStandardMaterial({
        color: 0xfff5dd,
        emissive: new THREE.Color(0xffd27d),
        emissiveIntensity: 0.0,
      });

      const applyStreet = (inst: THREE.InstancedMesh, l: LampPlacementRecord, idxInChunk: number, box: THREE.Box3) => {
        const y = this.terrain.getHeightAt(l.x, l.z);
        dummy.position.set(l.x, y + 0.16, l.z);
        dummy.rotation.set(0, l.yaw, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        inst.setMatrixAt(idxInChunk, dummy.matrix);
        box.expandByPoint(dummy.position);
      };
      this.buildChunkedInstancedMesh(streetLamps, (l) => [l.x, l.z], poleGeom, poleMat, 'BoulevardStreetLampPoles', 4800, 0, 8.5, false, applyStreet);
      this.buildChunkedInstancedMesh(streetLamps, (l) => [l.x, l.z], bulbGeom, this.streetBulbMat, 'BoulevardStreetLampBulbs', 4800, 0, 8.5, false, applyStreet);
    }

    // Courtyard Bollard Garden Lamps (`잔디등`, 0.9m) + Tall Sleek Pedestrian Walkway Lamps (3.6m on every 4th)
    if (bollards.length > 0) {
      const lowBollards: LampPlacementRecord[] = [];
      const tallWalkLamps: LampPlacementRecord[] = [];
      for (let i = 0; i < bollards.length; i++) {
        if (i % 4 === 0) tallWalkLamps.push(bollards[i]);
        else lowBollards.push(bollards[i]);
      }

      this.bollardGlowMat = new THREE.MeshStandardMaterial({
        color: 0xffe8be,
        emissive: new THREE.Color(0xffbd63),
        emissiveIntensity: 0.08,
      });
      const bronzeMat = new THREE.MeshStandardMaterial({
        color: 0x302e2c,
        metalness: 0.62,
        roughness: 0.42,
      });

      const applyBollard = (inst: THREE.InstancedMesh, l: LampPlacementRecord, idxInChunk: number, box: THREE.Box3) => {
        const y = this.terrain.getHeightAt(l.x, l.z);
        dummy.position.set(l.x, y + 0.22, l.z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        inst.setMatrixAt(idxInChunk, dummy.matrix);
        box.expandByPoint(dummy.position);
      };

      if (lowBollards.length > 0) {
        const postGeom = this.mergeSimpleGeoms([
          { g: new THREE.CylinderGeometry(0.08, 0.095, 0.68, 8), ty: 0.34, tz: 0 },
          { g: new THREE.CylinderGeometry(0.115, 0.115, 0.06, 8), ty: 0.94, tz: 0 },
        ]);
        const headGeom = new THREE.CylinderGeometry(0.075, 0.075, 0.24, 8);
        headGeom.translate(0, 0.80, 0);

        this.buildChunkedInstancedMesh(lowBollards, (l) => [l.x, l.z], postGeom, bronzeMat, 'DanjiBollardPosts', 4800, 0, 1.5, false, applyBollard);
        this.buildChunkedInstancedMesh(lowBollards, (l) => [l.x, l.z], headGeom, this.bollardGlowMat, 'DanjiBollardLanterns', 4800, 0, 1.5, false, applyBollard);
      }

      if (tallWalkLamps.length > 0) {
        const tallPostGeom = this.mergeSimpleGeoms([
          { g: new THREE.CylinderGeometry(0.055, 0.085, 3.35, 8), ty: 1.675, tz: 0 },
          { g: new THREE.CylinderGeometry(0.28, 0.18, 0.10, 8), ty: 3.68, tz: 0 },
        ]);
        const tallHeadGeom = new THREE.CylinderGeometry(0.16, 0.12, 0.28, 8);
        tallHeadGeom.translate(0, 3.49, 0);

        this.buildChunkedInstancedMesh(tallWalkLamps, (l) => [l.x, l.z], tallPostGeom, bronzeMat, 'DanjiWalkwayLampPosts', 4800, 0, 4.0, false, applyBollard);
        this.buildChunkedInstancedMesh(tallWalkLamps, (l) => [l.x, l.z], tallHeadGeom, this.bollardGlowMat, 'DanjiWalkwayLampLanterns', 4800, 0, 4.0, false, applyBollard);
      }
    }
  }

  private buildChunkedInstancedMesh<T>(
    items: T[],
    getXZ: (item: T) => [number, number],
    geom: THREE.BufferGeometry,
    mat: THREE.Material,
    namePrefix: string,
    maxVisibleDist: number,
    maxShadowDist: number,
    padRadius: number,
    hasInstanceColor: boolean,
    applyItem: (inst: THREE.InstancedMesh, item: T, idxInChunk: number, box: THREE.Box3) => void
  ): void {
    const numCells = this.gridN * this.gridN;
    const buckets: T[][] = Array.from({ length: numCells }, () => []);
    for (let i = 0; i < items.length; i++) {
      const [x, z] = getXZ(items[i]);
      buckets[this.getCellIndex(x, z)].push(items[i]);
    }

    for (let ci = 0; ci < numCells; ci++) {
      const list = buckets[ci];
      if (!list.length) continue;
      const inst = new THREE.InstancedMesh(geom, mat, list.length);
      const box = new THREE.Box3();
      for (let i = 0; i < list.length; i++) {
        applyItem(inst, list[i], i, box);
      }
      box.expandByScalar(padRadius);
      inst.instanceMatrix.needsUpdate = true;
      if (hasInstanceColor && inst.instanceColor) {
        inst.instanceColor.needsUpdate = true;
      }
      inst.boundingBox = box.clone();
      inst.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
      inst.castShadow = maxShadowDist > 0;
      inst.receiveShadow = true;
      inst.name = `${namePrefix}_c${ci}`;
      this.registerLodChunk(inst, box, maxVisibleDist, maxShadowDist);
    }
  }

  // ============================================================================
  // GEOMETRY & SHADER UTILITIES
  // ============================================================================
  private createDanjiWaterMaterial(): THREE.MeshStandardMaterial {
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.12,
      metalness: 0.58,
      transparent: true,
      opacity: 0.88,
    });
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTime = this.waterUniforms.uTime;
      shader.uniforms.uNightMix = this.waterUniforms.uNightMix;
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vDWaterWorld;')
        .replace(
          '#include <worldpos_vertex>',
          '#include <worldpos_vertex>\nvDWaterWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uTime;
          uniform float uNightMix;
          varying vec3 vDWaterWorld;`
        )
        .replace(
          '#include <normal_fragment_maps>',
          `#include <normal_fragment_maps>
          vec2 wp = vDWaterWorld.xz;
          float w1 = sin(wp.x * 1.6 + uTime * 2.1) * cos(wp.y * 1.4 - uTime * 1.7);
          float w2 = sin((wp.x - wp.y) * 2.4 + uTime * 2.6);
          vec3 nPert = normal + vec3((w1 + w2 * 0.5) * 0.06, 0.0, (w2 - w1 * 0.5) * 0.06);
          normal = nPert / max(length(nPert), 1e-4);`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          vec3 toCam = cameraPosition - vDWaterWorld;
          vec3 vd = toCam / max(length(toCam), 1e-4);
          float oneMinusV = clamp(1.0 - clamp(vd.y, 0.0, 1.0), 0.0, 1.0);
          float fr = oneMinusV * oneMinusV * oneMinusV;
          vec3 skyC = mix(vec3(0.45, 0.68, 0.82), vec3(0.10, 0.15, 0.25), uNightMix);
          diffuseColor.rgb = mix(diffuseColor.rgb, skyC, clamp(fr * 0.65, 0.0, 0.72));`
        );
    };
    return mat;
  }

  private finalizeBuf(
    buf: MeshBuf,
    mat: THREE.Material,
    name: string,
    castShadow: boolean
  ): THREE.Mesh {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(buf.pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(buf.norm, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(buf.col, 3));
    geom.setIndex(buf.idx);
    geom.computeBoundingSphere();

    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    mesh.name = name;
    return mesh;
  }

  private mergeSimpleGeoms(
    parts: Array<{ g: THREE.BufferGeometry; ty: number; tz: number }>
  ): THREE.BufferGeometry {
    const pos: number[] = [];
    const norm: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    for (const part of parts) {
      part.g.translate(0, part.ty, part.tz);
      const p = part.g.attributes.position as THREE.BufferAttribute;
      const n = part.g.attributes.normal as THREE.BufferAttribute;
      for (let i = 0; i < p.count; i++) {
        pos.push(p.getX(i), p.getY(i), p.getZ(i));
        norm.push(n.getX(i), n.getY(i), n.getZ(i));
      }
      if (part.g.index) {
        const arr = part.g.index.array;
        for (let i = 0; i < arr.length; i++) idx.push(vOff + arr[i]);
      } else {
        for (let i = 0; i < p.count; i++) idx.push(vOff + i);
      }
      vOff += p.count;
      part.g.dispose();
    }

    const out = new THREE.BufferGeometry();
    out.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    out.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    out.setIndex(idx);
    out.computeBoundingSphere();
    return out;
  }

  private resamplePolyline(pts: [number, number][], maxStep: number): [number, number][] {
    const out: [number, number][] = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      const [x0, z0] = pts[i - 1];
      const [x1, z1] = pts[i];
      const len = Math.hypot(x1 - x0, z1 - z0);
      const steps = Math.max(1, Math.ceil(len / maxStep));
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        out.push([x0 + (x1 - x0) * t, z0 + (z1 - z0) * t]);
      }
    }
    return out;
  }

  private polylineNormalAt(pts: [number, number][], i: number): [number, number] {
    let tx = 0, tz = 0;
    const [px, pz] = pts[i];
    if (i < pts.length - 1) {
      const dx = pts[i + 1][0] - px, dz = pts[i + 1][1] - pz;
      const l = Math.hypot(dx, dz) || 1;
      tx += dx / l;
      tz += dz / l;
    }
    if (i > 0) {
      const dx = px - pts[i - 1][0], dz = pz - pts[i - 1][1];
      const l = Math.hypot(dx, dz) || 1;
      tx += dx / l;
      tz += dz / l;
    }
    const tl = Math.hypot(tx, tz) || 1;
    return [-tz / tl, tx / tl];
  }

  private appendPerimeterCurb(
    ring: [number, number][],
    width: number,
    height: number,
    c: THREE.Color,
    buf: MeshBuf,
    baseLift = 0
  ): void {
    for (let i = 0; i < ring.length; i++) {
      const a = ring[i];
      const b = ring[(i + 1) % ring.length];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (len < 0.35) continue;
      const steps = Math.max(1, Math.min(10, Math.ceil(len / 6.0)));
      for (let s = 0; s < steps; s++) {
        const t0 = s / steps;
        const t1 = (s + 1) / steps;
        this.appendCurbSegment(
          a[0] + (b[0] - a[0]) * t0,
          a[1] + (b[1] - a[1]) * t0,
          a[0] + (b[0] - a[0]) * t1,
          a[1] + (b[1] - a[1]) * t1,
          width,
          height,
          c,
          buf,
          baseLift
        );
      }
    }
  }

  private appendCurbSegment(
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    width: number,
    height: number,
    c: THREE.Color,
    buf: MeshBuf,
    baseLift = 0
  ): void {
    const dx = x1 - x0, dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.08) return;
    const nx = -dz / len, nz = dx / len;
    const halfW = width * 0.5;

    const h0 = this.terrain.getHeightAt(x0, z0);
    const h1 = this.terrain.getHeightAt(x1, z1);
    const y0Bot = h0 - 0.35;
    const y1Bot = h1 - 0.35;
    const y0Top = h0 + baseLift + height;
    const y1Top = h1 + baseLift + height;

    const axL = x0 - nx * halfW, azL = z0 - nz * halfW;
    const axR = x0 + nx * halfW, azR = z0 + nz * halfW;
    const bxL = x1 - nx * halfW, bzL = z1 - nz * halfW;
    const bxR = x1 + nx * halfW, bzR = z1 + nz * halfW;

    const pushQuad = (
      p0: [number, number, number],
      p1: [number, number, number],
      p2: [number, number, number],
      p3: [number, number, number],
      nrm: [number, number, number],
      shade: number
    ) => {
      const b = buf.vOff;
      buf.pos.push(...p0, ...p1, ...p2, ...p3);
      for (let k = 0; k < 4; k++) {
        buf.norm.push(nrm[0], nrm[1], nrm[2]);
        buf.col.push(
          Math.min(1, c.r * shade),
          Math.min(1, c.g * shade),
          Math.min(1, c.b * shade)
        );
      }
      buf.idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
      buf.vOff += 4;
    };

    // Top face (bright granite coping highlight)
    pushQuad([axL, y0Top, azL], [bxL, y1Top, bzL], [bxR, y1Top, bzR], [axR, y0Top, azR], [0, 1, 0], 1.07);
    // Right face
    pushQuad([axR, y0Bot, azR], [axR, y0Top, azR], [bxR, y1Top, bzR], [bxR, y1Bot, bzR], [nx, 0, nz], 0.94);
    // Left face
    pushQuad([bxL, y1Bot, bzL], [bxL, y1Top, bzL], [axL, y0Top, azL], [axL, y0Bot, azL], [-nx, 0, -nz], 0.88);
  }

  private pushBox(
    fr: LocalFrame,
    lx: number,
    ly: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    c: THREE.Color,
    buf: MeshBuf,
    includeBottom = false
  ): void {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const toW = (px: number, py: number, pz: number): [number, number, number] => {
      const rx = lx + px;
      const rz = lz + pz;
      return [fr.cx + rx * fr.cosY - rz * fr.sinY, fr.cy + ly + py, fr.cz + rx * fr.sinY + rz * fr.cosY];
    };
    const rotN = (nx: number, ny: number, nz: number): [number, number, number] => [
      nx * fr.cosY - nz * fr.sinY,
      ny,
      nx * fr.sinY + nz * fr.cosY,
    ];

    const faces: Array<{ corners: [number, number, number][]; n: [number, number, number]; shade: number }> = [
      { corners: [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]], n: [0, 1, 0], shade: 1.05 },
      { corners: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], n: [0, 0, 1], shade: 0.98 },
      { corners: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]], n: [0, 0, -1], shade: 0.93 },
      { corners: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]], n: [1, 0, 0], shade: 0.91 },
      { corners: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]], n: [-1, 0, 0], shade: 0.89 },
    ];
    if (includeBottom) {
      faces.push({
        corners: [[-hx, -hy, hz], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz]],
        n: [0, -1, 0],
        shade: 0.78,
      });
    }

    for (const f of faces) {
      const wn = rotN(f.n[0], f.n[1], f.n[2]);
      const baseV = buf.vOff;
      for (const cr of f.corners) {
        const wp = toW(cr[0], cr[1], cr[2]);
        buf.pos.push(wp[0], wp[1], wp[2]);
        buf.norm.push(wn[0], wn[1], wn[2]);
        buf.col.push(
          Math.min(1, c.r * f.shade),
          Math.min(1, c.g * f.shade),
          Math.min(1, c.b * f.shade)
        );
      }
      buf.idx.push(baseV, baseV + 1, baseV + 2, baseV, baseV + 2, baseV + 3);
      buf.vOff += 4;
    }
  }

  private pushTiltedBox(
    fr: LocalFrame,
    lx: number,
    ly: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    pitchX: number,
    rollZ: number,
    c: THREE.Color,
    buf: MeshBuf,
    includeBottom = true
  ): void {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const cP = Math.cos(pitchX), sP = Math.sin(pitchX);
    const cR = Math.cos(rollZ), sR = Math.sin(rollZ);

    const rotLocal = (x: number, y: number, z: number): [number, number, number] => {
      // Roll Z then Pitch X
      const x1 = x * cR - y * sR;
      const y1 = x * sR + y * cR;
      const y2 = y1 * cP - z * sP;
      const z2 = y1 * sP + z * cP;
      return [x1, y2, z2];
    };

    const toW = (px: number, py: number, pz: number): [number, number, number] => {
      const [tx, ty, tz] = rotLocal(px, py, pz);
      const rx = lx + tx;
      const rz = lz + tz;
      return [fr.cx + rx * fr.cosY - rz * fr.sinY, fr.cy + ly + ty, fr.cz + rx * fr.sinY + rz * fr.cosY];
    };

    const rotN = (nx: number, ny: number, nz: number): [number, number, number] => {
      const [tx, ty, tz] = rotLocal(nx, ny, nz);
      return [tx * fr.cosY - tz * fr.sinY, ty, tx * fr.sinY + tz * fr.cosY];
    };

    const faces: Array<{ corners: [number, number, number][]; n: [number, number, number]; shade: number }> = [
      { corners: [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]], n: [0, 1, 0], shade: 1.05 },
      { corners: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], n: [0, 0, 1], shade: 0.98 },
      { corners: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]], n: [0, 0, -1], shade: 0.93 },
      { corners: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]], n: [1, 0, 0], shade: 0.91 },
      { corners: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]], n: [-1, 0, 0], shade: 0.89 },
    ];
    if (includeBottom) {
      faces.push({
        corners: [[-hx, -hy, hz], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz]],
        n: [0, -1, 0],
        shade: 0.80,
      });
    }

    for (const f of faces) {
      const wn = rotN(f.n[0], f.n[1], f.n[2]);
      const baseV = buf.vOff;
      for (const cr of f.corners) {
        const wp = toW(cr[0], cr[1], cr[2]);
        buf.pos.push(wp[0], wp[1], wp[2]);
        buf.norm.push(wn[0], wn[1], wn[2]);
        buf.col.push(
          Math.min(1, c.r * f.shade),
          Math.min(1, c.g * f.shade),
          Math.min(1, c.b * f.shade)
        );
      }
      buf.idx.push(baseV, baseV + 1, baseV + 2, baseV, baseV + 2, baseV + 3);
      buf.vOff += 4;
    }
  }

  private pushPyramidRoof(
    fr: LocalFrame,
    lx: number,
    ly: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    c: THREE.Color,
    buf: MeshBuf
  ): void {
    const hx = sx * 0.5, hz = sz * 0.5;
    const toW = (px: number, py: number, pz: number): [number, number, number] => {
      const rx = lx + px;
      const rz = lz + pz;
      return [fr.cx + rx * fr.cosY - rz * fr.sinY, fr.cy + ly + py, fr.cz + rx * fr.sinY + rz * fr.cosY];
    };
    const apex = toW(0, sy, 0);
    const ring: [number, number, number][] = [
      toW(-hx, 0, hz),
      toW(hx, 0, hz),
      toW(hx, 0, -hz),
      toW(-hx, 0, -hz),
    ];

    for (let i = 0; i < 4; i++) {
      const a = ring[i];
      const b = ring[(i + 1) % 4];
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = apex[0] - a[0], vy = apex[1] - a[1], vz = apex[2] - a[2];
      let nx = uy * vz - uz * vy;
      let ny = uz * vx - ux * vz;
      let nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const shade = i % 2 === 0 ? 1.04 : 0.94;
      const baseV = buf.vOff;
      buf.pos.push(...a, ...b, ...apex);
      for (let k = 0; k < 3; k++) {
        buf.norm.push(nx, ny, nz);
        buf.col.push(Math.min(1, c.r * shade), Math.min(1, c.g * shade), Math.min(1, c.b * shade));
      }
      buf.idx.push(baseV, baseV + 1, baseV + 2);
      buf.vOff += 3;
    }
  }

  private pushCylinder(
    fr: LocalFrame,
    lx: number,
    ly: number,
    lz: number,
    rTop: number,
    rBot: number,
    h: number,
    segs: number,
    c: THREE.Color,
    buf: MeshBuf
  ): void {
    const toW = (px: number, py: number, pz: number): [number, number, number] => {
      const rx = lx + px;
      const rz = lz + pz;
      return [fr.cx + rx * fr.cosY - rz * fr.sinY, fr.cy + ly + py, fr.cz + rx * fr.sinY + rz * fr.cosY];
    };

    const topCenter = toW(0, h, 0);
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);

      const b0 = toW(c0 * rBot, 0, s0 * rBot);
      const b1 = toW(c1 * rBot, 0, s1 * rBot);
      const t1 = toW(c1 * rTop, h, s1 * rTop);
      const t0 = toW(c0 * rTop, h, s0 * rTop);

      const nmX = (c0 + c1) * 0.5;
      const nmZ = (s0 + s1) * 0.5;
      const wnX = nmX * fr.cosY - nmZ * fr.sinY;
      const wnZ = nmX * fr.sinY + nmZ * fr.cosY;
      const sideV = buf.vOff;
      buf.pos.push(...b0, ...t0, ...t1, ...b1);
      for (let k = 0; k < 4; k++) {
        buf.norm.push(wnX, 0, wnZ);
        buf.col.push(c.r * 0.94, c.g * 0.94, c.b * 0.94);
      }
      buf.idx.push(sideV, sideV + 1, sideV + 2, sideV, sideV + 2, sideV + 3);
      buf.vOff += 4;

      // Top cap triangle
      const capV = buf.vOff;
      buf.pos.push(...topCenter, ...t1, ...t0);
      for (let k = 0; k < 3; k++) {
        buf.norm.push(0, 1, 0);
        buf.col.push(Math.min(1, c.r * 1.05), Math.min(1, c.g * 1.05), Math.min(1, c.b * 1.05));
      }
      buf.idx.push(capV, capV + 1, capV + 2);
      buf.vOff += 3;
    }
  }

  /** Emits an irregular craggy faceted basalt/granite boulder for Seokgasan rockeries */
  private pushBoulder(
    fr: LocalFrame,
    lx: number,
    ly: number,
    lz: number,
    rx: number,
    ry: number,
    rz: number,
    seed: number,
    c: THREE.Color,
    buf: MeshBuf
  ): void {
    const toW = (px: number, py: number, pz: number): [number, number, number] => {
      const tx = lx + px;
      const tz = lz + pz;
      return [fr.cx + tx * fr.cosY - tz * fr.sinY, fr.cy + ly + py, fr.cz + tx * fr.sinY + tz * fr.cosY];
    };

    const ringN = 6;
    const midRing: [number, number, number][] = [];
    const lowRing: [number, number, number][] = [];
    for (let i = 0; i < ringN; i++) {
      const a = (i / ringN) * Math.PI * 2 + hash1(seed + i * 7) * 0.35;
      const rMid = 0.78 + hash1(seed + i * 13) * 0.42;
      const rLow = 0.92 + hash1(seed + i * 19) * 0.30;
      const yMid = (hash1(seed + i * 23) - 0.35) * 0.35 * ry;
      midRing.push(toW(Math.cos(a) * rx * rMid, yMid, Math.sin(a) * rz * rMid));
      lowRing.push(toW(Math.cos(a) * rx * rLow, -ry * 0.65, Math.sin(a) * rz * rLow));
    }
    const peak = toW((hash1(seed + 91) - 0.5) * rx * 0.35, ry * 0.85, (hash1(seed + 97) - 0.5) * rz * 0.35);

    const emitTri = (a: [number, number, number], b: [number, number, number], d: [number, number, number], shade: number) => {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
      let nx = uy * vz - uz * vy;
      let ny = uz * vx - ux * vz;
      let nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const baseV = buf.vOff;
      buf.pos.push(...a, ...b, ...d);
      for (let k = 0; k < 3; k++) {
        buf.norm.push(nx, ny, nz);
        buf.col.push(Math.min(1, c.r * shade), Math.min(1, c.g * shade), Math.min(1, c.b * shade));
      }
      buf.idx.push(baseV, baseV + 1, baseV + 2);
      buf.vOff += 3;
    };

    for (let i = 0; i < ringN; i++) {
      const j = (i + 1) % ringN;
      // Top crag facet
      emitTri(midRing[j], midRing[i], peak, 1.06 - (i % 2) * 0.08);
      // Lower skirt facets
      emitTri(lowRing[j], lowRing[i], midRing[i], 0.88 - (i % 2) * 0.06);
      emitTri(lowRing[j], midRing[i], midRing[j], 0.92 - (i % 2) * 0.06);
    }
  }

  // ============================================================================
  // 8. C-BLOCK JUSANGBOKHAP ROOFTOP RESIDENTIAL SKY-GARDENS
  //    (주상복합 상가 옥상 주거 조경정원: 디자인 타일 데크 · 화강석 화단 · 잔디 ·
  //     조경수 · 파고라 · 우드데크 · 어린이 놀이터 · 거울연못 · 유리난간 · 볼라드등)
  // ============================================================================
  public rooftopSkyGardenStats = {
    podiumsLandscaped: 0,
    rooftopTrees: 0,
    rooftopShrubs: 0,
    rooftopPergolas: 0,
    rooftopPlaygrounds: 0,
    rooftopPools: 0,
    rooftopBollards: 0,
  };

  private buildPodiumRooftopSkyGardens(buildings: BuildingRecord[]): void {
    if (!buildings.length) return;

    interface PolyMeta {
      b: BuildingRecord;
      ring: [number, number][];
      area: number;
      minX: number;
      maxX: number;
      minZ: number;
      maxZ: number;
      topY: number;
    }

    const cleanRing = (raw: [number, number][]): [number, number][] => {
      if (raw.length < 3) return [];
      const out: [number, number][] = raw.slice();
      while (out.length > 3) {
        const first = out[0];
        const last = out[out.length - 1];
        if (Math.hypot(first[0] - last[0], first[1] - last[1]) < 0.05) out.pop();
        else break;
      }
      return out.length >= 3 ? out : [];
    };

    const getMeta = (b: BuildingRecord): PolyMeta | null => {
      const ring = cleanRing(b.footprint);
      if (ring.length < 3) return null;
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      let area2 = 0;
      for (let i = 0; i < ring.length; i++) {
        const [x0, z0] = ring[i];
        const [x1, z1] = ring[(i + 1) % ring.length];
        if (x0 < minX) minX = x0;
        if (x0 > maxX) maxX = x0;
        if (z0 < minZ) minZ = z0;
        if (z0 > maxZ) maxZ = z0;
        area2 += x0 * z1 - x1 * z0;
      }
      return {
        b,
        ring,
        area: Math.abs(area2) * 0.5,
        minX,
        maxX,
        minZ,
        maxZ,
        topY: b.baseY + b.height,
      };
    };

    const bboxDist = (a: PolyMeta, b: PolyMeta): number => {
      const dx = Math.max(0, a.minX - b.maxX, b.minX - a.maxX);
      const dz = Math.max(0, a.minZ - b.maxZ, b.minZ - a.maxZ);
      return Math.hypot(dx, dz);
    };

    const allMeta: PolyMeta[] = [];
    const highAptTowers: PolyMeta[] = [];
    for (let i = 0; i < buildings.length; i++) {
      const meta = getMeta(buildings[i]);
      if (!meta) continue;
      allMeta.push(meta);
      if (meta.b.kind === 'apartment' && meta.b.floors >= 15) {
        highAptTowers.push(meta);
      }
    }

    // Auto-detect ALL C-block mixed-use commercial podiums (skip landmarks already hand-crafted & parking garages)
    const podiums: PolyMeta[] = [];
    for (const m of allMeta) {
      const b = m.b;
      if (b.kind !== 'sangga' && b.kind !== 'office' && b.kind !== 'public') continue;
      if (b.floors > 7 || m.area < 650) continue;
      const fullName = `${b.complexName ?? ''} ${b.name ?? ''}`;
      if (
        b.id === 1453 ||
        b.id === 1454 ||
        b.id === 3007 ||
        fullName.includes('롯데백화점') ||
        fullName.includes('프런트캐슬') ||
        fullName.includes('리베라') ||
        fullName.includes('주차타워') ||
        fullName.includes('주차장') ||
        fullName.includes('주유소')
      ) {
        continue;
      }
      const hasAdjHighApt = highAptTowers.some((apt) => bboxDist(m, apt) <= 18.0);
      if (hasAdjHighApt) podiums.push(m);
    }

    if (!podiums.length) return;

    const isPtInsideOrNear = (x: number, z: number, meta: PolyMeta, pad: number): boolean => {
      if (x < meta.minX - pad || x > meta.maxX + pad || z < meta.minZ - pad || z > meta.maxZ + pad) {
        return false;
      }
      return pointInRing(x, z, meta.ring) || minDistToRing(x, z, meta.ring) < pad;
    };

    const isBoxClearOfTowers = (
      cx: number,
      cz: number,
      hw: number,
      hd: number,
      cosY: number,
      sinY: number,
      taller: PolyMeta[],
      setback: number
    ): boolean => {
      const samples: [number, number][] = [
        [0, 0],
        [-hw, -hd],
        [hw, -hd],
        [hw, hd],
        [-hw, hd],
        [0, -hd],
        [0, hd],
        [-hw, 0],
        [hw, 0],
      ];
      for (const [lx, lz] of samples) {
        const wx = cx + lx * cosY - lz * sinY;
        const wz = cz + lx * sinY + lz * cosY;
        for (let ti = 0; ti < taller.length; ti++) {
          if (isPtInsideOrNear(wx, wz, taller[ti], setback)) return false;
        }
      }
      // Also guard against a tiny tower shaft wholly inside a large planter box
      for (let ti = 0; ti < taller.length; ti++) {
        const tm = taller[ti];
        for (let vi = 0; vi < tm.ring.length; vi++) {
          const [vx, vz] = tm.ring[vi];
          const dx = vx - cx;
          const dz = vz - cz;
          const lx = dx * cosY + dz * sinY;
          const lz = -dx * sinY + dz * cosY;
          if (Math.abs(lx) <= hw + setback && Math.abs(lz) <= hd + setback) return false;
        }
      }
      return true;
    };

    const isBoxInsideRing = (
      cx: number,
      cz: number,
      hw: number,
      hd: number,
      cosY: number,
      sinY: number,
      ring: [number, number][],
      margin: number
    ): boolean => {
      const corners: [number, number][] = [
        [-hw, -hd],
        [hw, -hd],
        [hw, hd],
        [-hw, hd],
        [0, 0],
      ];
      for (const [lx, lz] of corners) {
        const wx = cx + lx * cosY - lz * sinY;
        const wz = cz + lx * sinY + lz * cosY;
        if (!pointInRing(wx, wz, ring)) return false;
        if (minDistToRing(wx, wz, ring) < margin) return false;
      }
      return true;
    };

    const deckPos: number[] = [];
    const deckCol: number[] = [];
    const deckIdx: number[] = [];
    let deckVOff = 0;

    const solidBuf = createBuf();
    const metalBuf = createBuf();
    const glassBuf = createBuf();
    const waterBuf = createBuf();
    const glowBuf = createBuf();
    const lawnBuf = createBuf();

    const tmpC = new THREE.Color();
    const colOf = (hex: string): THREE.Color => tmpC.set(hex);

    const roofShrubs: Array<{ x: number; y: number; z: number; sx: number; sy: number; sz: number; yaw: number; color: THREE.Color }> = [];
    const roofBoulders: Array<{ x: number; y: number; z: number; sx: number; sy: number; sz: number; yaw: number; color: THREE.Color }> = [];
    const roofTrees: Array<{ x: number; y: number; z: number; scale: number; yaw: number; species: number; tint: THREE.Color }> = [];
    const roofBollards: Array<{ x: number; y: number; z: number }> = [];

    const shrubColors = [
      new THREE.Color('#2c5928'),
      new THREE.Color('#386b2e'),
      new THREE.Color('#477c35'),
      new THREE.Color('#244a23'),
      new THREE.Color('#56873b'),
      new THREE.Color('#963554'), // Subtle royal azalea (영산홍)
    ];
    const rockColors = [
      new THREE.Color('#63605a'),
      new THREE.Color('#75716a'),
      new THREE.Color('#55524d'),
    ];
    const treeTints: Record<number, THREE.Color[]> = {
      0: [new THREE.Color('#34682b'), new THREE.Color('#427532')], // Zelkova (느티나무)
      1: [new THREE.Color('#234c2a'), new THREE.Color('#1d4124')], // Korean Red Pine (소나무)
      2: [new THREE.Color('#cf93a6'), new THREE.Color('#c28296')], // Cherry Blossom (왕벚나무)
      3: [new THREE.Color('#9c3b23'), new THREE.Color('#b44c26')], // Japanese Maple (단풍나무)
    };

    const cDeckBase = new THREE.Color('#b8ac98');
    const cGraniteCurb = '#a8a298';
    const cLawnA = new THREE.Color('#447533');
    const cLawnB = new THREE.Color('#54883e');
    const cCedar = '#8c5f3d';
    const cSteel = '#2f343c';
    const cGlassRail = '#9bc0d4';
    const cPoolCoping = '#5c6066';
    const cWater = '#2b6673';
    const cWarmGlow = '#ffdfa0';

    let pSeed = 101;
    for (const pod of podiums) {
      pSeed += 37;
      const roofY = pod.topY;
      const ring = pod.ring;

      // Gather ALL taller buildings overlapping or within 3.0m of this podium
      const taller = allMeta.filter(
        (other) =>
          other.b.id !== pod.b.id &&
          other.topY > roofY + 2.0 &&
          bboxDist(pod, other) <= 3.2
      );

      // Compute primary orientation (tx, tz) from longest podium edge
      let bestLen = 0;
      let oTx = 1;
      let oTz = 0;
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % ring.length];
        const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (l > bestLen) {
          bestLen = l;
          oTx = (b[0] - a[0]) / l;
          oTz = (b[1] - a[1]) / l;
        }
      }
      const oYaw = Math.atan2(oTz, oTx);
      const cosY = Math.cos(oYaw);
      const sinY = Math.sin(oYaw);
      const fr: LocalFrame = { cx: pod.b.cx, cy: roofY, cz: pod.b.cz, cosY, sinY };

      // 1. Designer Granite & Travertine Rooftop Deck Surface (at roofY + 0.08m, polygonOffset=-2)
      const flatCoords: number[] = [];
      for (let i = 0; i < ring.length; i++) flatCoords.push(ring[i][0], ring[i][1]);
      const tris = earcut(flatCoords, undefined, 2);
      if (!tris.length) continue;

      const baseV = deckVOff;
      for (let i = 0; i < ring.length; i++) {
        deckPos.push(ring[i][0], roofY + 0.08, ring[i][1]);
        deckCol.push(cDeckBase.r, cDeckBase.g, cDeckBase.b);
      }
      for (let i = 0; i < tris.length; i += 3) {
        const ia = tris[i], ib = tris[i + 1], ic = tris[i + 2];
        const ax = ring[ia][0], az = ring[ia][1];
        const bx = ring[ib][0], bz = ring[ib][1];
        const cx = ring[ic][0], cz = ring[ic][1];
        if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
          deckIdx.push(baseV + ia, baseV + ib, baseV + ic);
        } else {
          deckIdx.push(baseV + ia, baseV + ic, baseV + ib);
        }
      }
      deckVOff += ring.length;

      // 2. Tempered-Glass Rooftop Safety Balustrade (1.25m tall, inset 1.15m from outer parapet edge)
      // Compute polygon winding to determine inward normal
      let signedA = 0;
      for (let i = 0; i < ring.length; i++) {
        const [x0, z0] = ring[i];
        const [x1, z1] = ring[(i + 1) % ring.length];
        signedA += x0 * z1 - x1 * z0;
      }
      const inSign = signedA < 0 ? 1 : -1;

      for (let i = 0; i < ring.length; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % ring.length];
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (len < 4.5) continue;
        const etx = (b[0] - a[0]) / len;
        const etz = (b[1] - a[1]) / len;
        const inNx = -etz * inSign;
        const inNz = etx * inSign;
        const eYaw = Math.atan2(etz, etx);
        const eFr: LocalFrame = {
          cx: (a[0] + b[0]) * 0.5 + inNx * 0.95,
          cy: roofY,
          cz: (a[1] + b[1]) * 0.5 + inNz * 0.95,
          cosY: Math.cos(eYaw),
          sinY: Math.sin(eYaw),
        };
        const subSegs = Math.max(1, Math.ceil(len / 5.0));
        const subLen = len / subSegs;
        for (let si = 0; si < subSegs; si++) {
          const lx = -len * 0.5 + (si + 0.5) * subLen;
          const wx = eFr.cx + lx * eFr.cosY;
          const wz = eFr.cz + lx * eFr.sinY;
          if (!pointInRing(wx, wz, ring)) continue;
          if (!isBoxClearOfTowers(wx, wz, 0.3, 0.3, eFr.cosY, eFr.sinY, taller, 2.2)) continue;
          // Glass panel + slim dark steel top rail + vertical stanchion
          this.pushBox(eFr, lx, 0.72, 0, Math.max(0.8, subLen - 0.14), 1.08, 0.06, colOf(cGlassRail), glassBuf, false);
          this.pushBox(eFr, lx, 1.28, 0, subLen, 0.06, 0.09, colOf(cSteel), metalBuf, true);
          this.pushBox(eFr, lx - subLen * 0.5, 0.66, 0, 0.08, 1.24, 0.08, colOf(cSteel), metalBuf, false);
        }
      }

      // 3. Project podium bounds into oriented local coordinates for clean modular sky-garden layout!
      let lMinX = Infinity, lMaxX = -Infinity, lMinZ = Infinity, lMaxZ = -Infinity;
      for (const [rx, rz] of ring) {
        const dx = rx - pod.b.cx;
        const dz = rz - pod.b.cz;
        const lx = dx * cosY + dz * sinY;
        const lz = -dx * sinY + dz * cosY;
        if (lx < lMinX) lMinX = lx;
        if (lx > lMaxX) lMaxX = lx;
        if (lz < lMinZ) lMinZ = lz;
        if (lz > lMaxZ) lMaxZ = lz;
      }

      const toWorld = (lx: number, lz: number): [number, number] => [
        pod.b.cx + lx * cosY - lz * sinY,
        pod.b.cz + lx * sinY + lz * cosY,
      ];

      // Reserve slots cleanly in local podium coordinates so amenities never collide with each other or tower shafts!
      const usedBoxes: Array<{ lx: number; lz: number; hw: number; hd: number }> = [];
      const tryClaim = (lx: number, lz: number, hw: number, hd: number, edgeMargin = 1.65, towerSetback = 2.65): boolean => {
        const [wx, wz] = toWorld(lx, lz);
        if (!isBoxInsideRing(wx, wz, hw, hd, cosY, sinY, ring, edgeMargin)) return false;
        if (!isBoxClearOfTowers(wx, wz, hw, hd, cosY, sinY, taller, towerSetback)) return false;
        for (const u of usedBoxes) {
          if (Math.abs(lx - u.lx) < hw + u.hw + 1.4 && Math.abs(lz - u.lz) < hd + u.hd + 1.4) {
            return false;
          }
        }
        usedBoxes.push({ lx, lz, hw, hd });
        return true;
      };

      let podHasContent = false;
      const isMega = pod.area >= 6000;
      const isMedium = pod.area >= 2000;

      // 4. Mega-Podium Signature Features: Mirror-Water Reflecting Pool & Kids' Pocket Playground!
      if (isMega) {
        let poolPlaced = false;
        let pgPlaced = false;
        const stepX = 14;
        const stepZ = 14;
        for (let lx = lMinX + 12; lx <= lMaxX - 12 && (!poolPlaced || !pgPlaced); lx += stepX) {
          for (let lz = lMinZ + 12; lz <= lMaxZ - 12 && (!poolPlaced || !pgPlaced); lz += stepZ) {
            const cDist = Math.hypot(lx - (lMinX + lMaxX) * 0.5, lz - (lMinZ + lMaxZ) * 0.5);
            if (!poolPlaced && cDist < Math.max(lMaxX - lMinX, lMaxZ - lMinZ) * 0.36 && tryClaim(lx, lz, 6.2, 3.6, 2.2, 3.2)) {
              poolPlaced = true;
              podHasContent = true;
              this.rooftopSkyGardenStats.rooftopPools++;
              // Basalt coping rim + recessed mirror water + granite stepping stones + warm rim light
              this.pushBox(fr, lx, 0.24, lz, 12.2, 0.34, 7.0, colOf(cPoolCoping), solidBuf, false);
              this.pushBox(fr, lx, 0.38, lz, 10.9, 0.14, 5.7, colOf(cWater), waterBuf, false);
              this.pushBox(fr, lx, 0.42, lz, 11.1, 0.06, 0.14, colOf(cWarmGlow), glowBuf, false);
              for (const sx of [-3.2, -1.6, 0, 1.6, 3.2]) {
                this.pushBox(fr, lx + sx, 0.40, lz, 0.95, 0.14, 0.78, colOf('#c2bdb3'), solidBuf, false);
              }
            } else if (!pgPlaced && tryClaim(lx, lz, 5.8, 4.6, 2.0, 3.0)) {
              pgPlaced = true;
              podHasContent = true;
              this.rooftopSkyGardenStats.rooftopPlaygrounds++;
              // Granite border + colorful EPDM rubber safety surfacing
              this.pushBox(fr, lx, 0.16, lz, 11.4, 0.20, 9.0, colOf(cGraniteCurb), solidBuf, false);
              this.pushBox(fr, lx, 0.21, lz, 10.8, 0.14, 8.4, colOf('#4382a3'), solidBuf, false);
              this.pushBox(fr, lx - 0.8, 0.24, lz, 7.2, 0.12, 5.8, colOf('#be6640'), solidBuf, false);
              // Mini playhouse tower + pitched roof + yellow slide + parent shade bench
              for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
                this.pushBox(fr, lx - 1.2 + px * 0.85, 1.35, lz - 0.4 + pz * 0.85, 0.14, 2.2, 0.14, colOf('#8a5d3b'), solidBuf);
              }
              this.pushBox(fr, lx - 1.2, 1.28, lz - 0.4, 1.9, 0.16, 1.9, colOf('#a8764d'), solidBuf, true);
              this.pushPyramidRoof(fr, lx - 1.2, 2.48, lz - 0.4, 2.5, 0.92, 2.5, colOf('#1f7a5c'), solidBuf);
              this.pushTiltedBox(fr, lx - 1.2, 0.86, lz + 1.55, 0.72, 0.12, 2.1, 0.52, 0, colOf('#f0a208'), solidBuf, true);
              // Parent cedar bench
              this.pushBox(fr, lx + 3.2, 0.42, lz - 1.8, 0.75, 0.36, 2.8, colOf(cGraniteCurb), solidBuf);
              this.pushBox(fr, lx + 3.2, 0.64, lz - 1.8, 0.80, 0.08, 2.9, colOf(cCedar), solidBuf);
            }
          }
        }
      }

      // 5. Timber Sun-Decks & Modern Steel-and-Cedar Pergola Pavilions (podium >= 2,000 m²)
      if (isMedium) {
        const maxPergolas = isMega ? 3 : 1;
        let pPlaced = 0;
        const pStep = isMega ? 24 : 16;
        for (let lx = lMinX + 9; lx <= lMaxX - 9 && pPlaced < maxPergolas; lx += pStep) {
          for (let lz = lMinZ + 9; lz <= lMaxZ - 9 && pPlaced < maxPergolas; lz += pStep) {
            if (!tryClaim(lx, lz, 4.2, 3.2, 2.0, 2.8)) continue;
            pPlaced++;
            podHasContent = true;
            this.rooftopSkyGardenStats.rooftopPergolas++;
            // Raised warm cedar deck
            this.pushBox(fr, lx, 0.18, lz, 8.2, 0.24, 6.2, colOf(cCedar), solidBuf, false);
            // 4 sleek charcoal steel columns + perimeter fascia
            for (const [px, pz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
              this.pushBox(fr, lx + px * 2.75, 1.65, lz + pz * 1.95, 0.18, 2.8, 0.18, colOf(cSteel), metalBuf);
            }
            this.pushBox(fr, lx, 3.10, lz, 6.1, 0.20, 4.5, colOf(cSteel), metalBuf, true);
            // Slatted cedar overhead louvers + warm cove LED
            for (let li = -3; li <= 3; li++) {
              this.pushBox(fr, lx + li * 0.80, 3.16, lz, 0.14, 0.14, 4.1, colOf('#9a6b43'), solidBuf, true);
            }
            this.pushBox(fr, lx, 2.96, lz, 3.6, 0.08, 0.24, colOf(cWarmGlow), glowBuf, true);
            // Wooden benches beneath pergola
            this.pushBox(fr, lx, 0.56, lz - 1.2, 3.0, 0.44, 0.65, colOf('#7c5334'), solidBuf);
            this.pushBox(fr, lx, 0.56, lz + 1.2, 3.0, 0.44, 0.65, colOf('#7c5334'), solidBuf);
          }
        }
      }

      // 6. Raised Granite-Curbed Lawn & Shrub Planters + Ornamental Rooftop Trees + Bollards!
      const cellW = pod.area >= 4500 ? 11.5 : 9.2;
      const cellD = pod.area >= 4500 ? 8.6 : 7.2;
      let cellIdx = 0;

      for (let lx = lMinX + cellW * 0.6; lx <= lMaxX - cellW * 0.6; lx += cellW + 3.2) {
        for (let lz = lMinZ + cellD * 0.6; lz <= lMaxZ - cellD * 0.6; lz += cellD + 3.2) {
          cellIdx++;
          const hw = cellW * 0.46;
          const hd = cellD * 0.46;
          if (!tryClaim(lx, lz, hw, hd, 1.65, 2.65)) {
            // Try a smaller pocket planter inside narrow terraces!
            if (!tryClaim(lx, lz, 2.6, 2.2, 1.6, 2.65)) continue;
            podHasContent = true;
            const [wx, wz] = toWorld(lx, lz);
            this.pushBox(fr, lx, 0.27, lz, 5.1, 0.40, 4.3, colOf(cGraniteCurb), solidBuf, false);
            this.pushBox(fr, lx, 0.44, lz, 4.5, 0.14, 3.7, cLawnA, lawnBuf, false);
            roofShrubs.push({
              x: wx,
              y: roofY + 0.46,
              z: wz,
              sx: 1.05,
              sy: 0.72,
              sz: 0.95,
              yaw: hash1(pSeed + cellIdx * 17) * Math.PI * 2,
              color: shrubColors[cellIdx % shrubColors.length],
            });
            continue;
          }

          podHasContent = true;
          const hKey = pSeed * 59 + cellIdx * 31;
          const pw = hw * 2;
          const pd = hd * 2;

          // Raised granite curbstone wall (`화강석 경계석`) + crisp sunlit emerald lawn bed
          this.pushBox(fr, lx, 0.28, lz, pw, 0.42, pd, colOf(cGraniteCurb), solidBuf, false);
          this.pushBox(fr, lx, 0.46, lz, pw - 0.56, 0.14, pd - 0.56, cellIdx % 2 === 0 ? cLawnA : cLawnB, lawnBuf, false);

          // Ornamental landscape boulders nestled near lawn corners
          if (hash1(hKey + 7) < 0.65) {
            const [rx, rz] = toWorld(lx + (hash1(hKey + 11) - 0.5) * (pw - 2.6), lz + (hash1(hKey + 13) - 0.5) * (pd - 2.4));
            roofBoulders.push({
              x: rx,
              y: roofY + 0.44,
              z: rz,
              sx: 0.65 + hash1(hKey + 17) * 0.45,
              sy: 0.42 + hash1(hKey + 19) * 0.30,
              sz: 0.58 + hash1(hKey + 23) * 0.40,
              yaw: hash1(hKey + 29) * Math.PI * 2,
              color: rockColors[cellIdx % rockColors.length],
            });
          }

          // Layered evergreen & azalea shrub cluster inside planter
          const shrubN = isMega ? 4 : 3;
          for (let si = 0; si < shrubN; si++) {
            const offX = (hash1(hKey + si * 41 + 3) - 0.5) * (pw - 2.2);
            const offZ = (hash1(hKey + si * 43 + 5) - 0.5) * (pd - 2.2);
            const [sx, sz] = toWorld(lx + offX, lz + offZ);
            const sc = 0.72 + hash1(hKey + si * 47) * 0.45;
            roofShrubs.push({
              x: sx,
              y: roofY + 0.46,
              z: sz,
              sx: sc * 1.15,
              sy: sc * 0.72,
              sz: sc * 1.05,
              yaw: hash1(hKey + si * 53) * Math.PI * 2,
              color: shrubColors[(cellIdx + si) % shrubColors.length],
            });
          }

          // Realistic multi-branch rooftop ornamental tree (0.55–0.80× roof-garden height: 3.5–6.5m)
          const tOffX = (hash1(hKey + 61) - 0.5) * Math.min(2.4, pw * 0.32);
          const tOffZ = (hash1(hKey + 67) - 0.5) * Math.min(1.8, pd * 0.32);
          const [tx, tz] = toWorld(lx + tOffX, lz + tOffZ);
          if (isBoxClearOfTowers(tx, tz, 1.4, 1.4, cosY, sinY, taller, 2.65)) {
            const sp = (cellIdx + pSeed) % 4; // 0=zelkova, 1=pine, 2=cherry, 3=maple
            const tints = treeTints[sp];
            roofTrees.push({
              x: tx,
              y: roofY + 0.46,
              z: tz,
              scale: 0.58 + hash1(hKey + 71) * 0.22,
              yaw: hash1(hKey + 73) * Math.PI * 2,
              species: sp,
              tint: tints[cellIdx % tints.length],
            });
          }

          // Warm 3000K garden bollard lamp along the promenade edge of every 2nd planter
          if (cellIdx % 2 === 0) {
            const [bx, bz] = toWorld(lx + hw + 0.55, lz - hd * 0.35);
            if (pointInRing(bx, bz, ring) && isBoxClearOfTowers(bx, bz, 0.25, 0.25, cosY, sinY, taller, 2.0)) {
              roofBollards.push({ x: bx, y: roofY + 0.10, z: bz });
            }
          }
        }
      }

      if (podHasContent) {
        this.rooftopSkyGardenStats.podiumsLandscaped++;
      }
    }

    // --- Finalize Batched Rooftop Sky-Garden Meshes (minimal draw calls!) ---
    if (deckIdx.length > 0) {
      const dGeom = new THREE.BufferGeometry();
      dGeom.setAttribute('position', new THREE.Float32BufferAttribute(deckPos, 3));
      dGeom.setAttribute('color', new THREE.Float32BufferAttribute(deckCol, 3));
      dGeom.setIndex(deckIdx);
      dGeom.computeVertexNormals();
      dGeom.computeBoundingSphere();

      const dMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.82,
        metalness: 0.03,
        polygonOffset: true,
        polygonOffsetFactor: -3,
        polygonOffsetUnits: -3,
      });
      // Modular warm travertine/sandstone rooftop designer tile + charcoal accent grid!
      dMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vRoofDeckWorld;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvRoofDeckWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec3 vRoofDeckWorld;
            float rdHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float fade = 1.0 - smoothstep(550.0, 1650.0, length(cameraPosition - vRoofDeckWorld));
            vec3 tileSand = vec3(0.36, 0.31, 0.24);
            vec3 tileStone = vec3(0.26, 0.245, 0.22);
            vec3 tileSlate = vec3(0.10, 0.105, 0.115);
            vec2 tc = vec2(vRoofDeckWorld.x / 0.85, vRoofDeckWorld.z / 0.45);
            tc.x += mod(floor(tc.y), 2.0) * 0.5;
            vec2 cid = floor(tc);
            vec2 cuv = fract(tc);
            vec3 col = rdHash(cid) < 0.60 ? tileSand : tileStone;
            col += (rdHash(cid + 13.1) - 0.5) * 0.03;
            vec2 blk = fract(vRoofDeckWorld.xz / 4.2);
            float band = max(1.0 - smoothstep(0.0, 0.055, min(blk.x, 1.0 - blk.x)), 1.0 - smoothstep(0.0, 0.055, min(blk.y, 1.0 - blk.y)));
            col = mix(col, tileSlate, band * 0.78);
            if (fade > 0.01) {
              float grout = max(1.0 - smoothstep(0.0, 0.05, min(cuv.x, 1.0 - cuv.x)), 1.0 - smoothstep(0.0, 0.07, min(cuv.y, 1.0 - cuv.y)));
              col = mix(col, col * 0.60, grout * 0.68 * fade);
            }
            diffuseColor.rgb = clamp(mix(tileSand * 0.92, col, 0.35 + 0.65 * fade), 0.0, 1.0);`
          );
      };
      this.attachNightLightField(dMat, 'roofDeck', 0.34, 0.52, 0.16, 0.08, 0.32);
      const dMesh = new THREE.Mesh(dGeom, dMat);
      dMesh.receiveShadow = true;
      dMesh.name = 'PodiumRooftopDesignerDecks';
      this.group.add(dMesh);
    }

    if (lawnBuf.idx.length > 0) {
      const lMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.95,
        metalness: 0.0,
      });
      lMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vRLawnW;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvRLawnW = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec3 vRLawnW;
            float rlHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }`
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float fade = 1.0 - smoothstep(320.0, 1050.0, length(cameraPosition - vRLawnW));
            float m = sin(vRLawnW.x * 0.35 + cos(vRLawnW.z * 0.30)) * 0.5 + 0.5;
            vec3 turf = mix(vec3(0.065, 0.145, 0.042), vec3(0.118, 0.232, 0.062), m);
            if (fade > 0.01) turf += (rlHash(floor(vRLawnW.xz * 10.0)) - 0.5) * 0.028 * fade;
            diffuseColor.rgb = clamp(mix(diffuseColor.rgb, turf, 0.72), 0.0, 1.0);`
          );
      };
      this.attachNightLightField(lMat, 'roofLawn', 0.30, 0.46, 0.16, 0.06, 0.30);
      this.group.add(this.finalizeBuf(lawnBuf, lMat, 'PodiumRooftopLawns', false));
    }

    if (solidBuf.idx.length > 0) {
      this.group.add(
        this.finalizeBuf(
          solidBuf,
          new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.78, metalness: 0.05 }),
          'PodiumRooftopStructures',
          true
        )
      );
    }
    if (metalBuf.idx.length > 0) {
      this.group.add(
        this.finalizeBuf(
          metalBuf,
          new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.34, metalness: 0.72 }),
          'PodiumRooftopMetal',
          true
        )
      );
    }
    if (glassBuf.idx.length > 0) {
      this.group.add(
        this.finalizeBuf(
          glassBuf,
          new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.12,
            metalness: 0.45,
            transparent: true,
            opacity: 0.56,
            side: THREE.DoubleSide,
          }),
          'PodiumRooftopGlassRails',
          false
        )
      );
    }
    if (waterBuf.idx.length > 0) {
      this.group.add(
        this.finalizeBuf(waterBuf, this.createDanjiWaterMaterial(), 'PodiumRooftopPools', false)
      );
    }
    if (glowBuf.idx.length > 0) {
      if (!this.facilityGlowMat) {
        this.facilityGlowMat = new THREE.MeshStandardMaterial({
          vertexColors: true,
          emissive: new THREE.Color(0xffcf80),
          emissiveIntensity: 0.16,
          roughness: 0.25,
        });
      }
      this.group.add(this.finalizeBuf(glowBuf, this.facilityGlowMat, 'PodiumRooftopWarmGlow', false));
    }

    const dummy = new THREE.Object3D();

    if (roofShrubs.length > 0) {
      this.rooftopSkyGardenStats.rooftopShrubs = roofShrubs.length;
      const shrubGeom = this.createMultiLobeShrubGeometry();
      const shrubMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.92,
        metalness: 0.0,
        flatShading: true,
      });
      const inst = new THREE.InstancedMesh(shrubGeom, shrubMat, roofShrubs.length);
      for (let i = 0; i < roofShrubs.length; i++) {
        const s = roofShrubs[i];
        dummy.position.set(s.x, s.y, s.z);
        dummy.rotation.set(0, s.yaw, 0);
        dummy.scale.set(s.sx, s.sy, s.sz);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
        inst.setColorAt(i, s.color);
      }
      inst.instanceMatrix.needsUpdate = true;
      inst.instanceColor!.needsUpdate = true;
      inst.castShadow = true;
      inst.receiveShadow = true;
      inst.name = 'PodiumRooftopShrubs';
      this.group.add(inst);
    }

    if (roofBoulders.length > 0) {
      const rockGeom = this.createFacetedBoulderGeometry();
      const rockMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.86,
        metalness: 0.04,
        flatShading: true,
      });
      const inst = new THREE.InstancedMesh(rockGeom, rockMat, roofBoulders.length);
      for (let i = 0; i < roofBoulders.length; i++) {
        const r = roofBoulders[i];
        dummy.position.set(r.x, r.y, r.z);
        dummy.rotation.set(0, r.yaw, 0);
        dummy.scale.set(r.sx, r.sy, r.sz);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
        inst.setColorAt(i, r.color);
      }
      inst.instanceMatrix.needsUpdate = true;
      inst.instanceColor!.needsUpdate = true;
      inst.receiveShadow = true;
      inst.name = 'PodiumRooftopBoulders';
      this.group.add(inst);
    }

    if (roofTrees.length > 0) {
      this.rooftopSkyGardenStats.rooftopTrees = roofTrees.length;
      const { trunkGeom, canopyGeom } = this.createRooftopTreeGeometries();
      const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4f3a2a, roughness: 0.94, metalness: 0.0 });
      const canopyMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.88,
        metalness: 0.0,
        flatShading: true,
      });
      const tInst = new THREE.InstancedMesh(trunkGeom, trunkMat, roofTrees.length);
      const cInst = new THREE.InstancedMesh(canopyGeom, canopyMat, roofTrees.length);
      for (let i = 0; i < roofTrees.length; i++) {
        const t = roofTrees[i];
        dummy.position.set(t.x, t.y, t.z);
        dummy.rotation.set(0, t.yaw, 0);
        // Sculpted pines slightly wider & lower; zelkova/cherry/maple taller & fuller
        const sy = t.species === 1 ? t.scale * 0.92 : t.scale * 1.06;
        const sxz = t.species === 1 ? t.scale * 1.08 : t.scale * 1.0;
        dummy.scale.set(sxz, sy, sxz);
        dummy.updateMatrix();
        tInst.setMatrixAt(i, dummy.matrix);
        cInst.setMatrixAt(i, dummy.matrix);
        cInst.setColorAt(i, t.tint);
      }
      tInst.instanceMatrix.needsUpdate = true;
      cInst.instanceMatrix.needsUpdate = true;
      cInst.instanceColor!.needsUpdate = true;
      tInst.castShadow = true;
      cInst.castShadow = true;
      cInst.receiveShadow = true;
      tInst.name = 'PodiumRooftopTreeTrunks';
      cInst.name = 'PodiumRooftopTreeCanopies';
      this.group.add(tInst, cInst);
    }

    if (roofBollards.length > 0) {
      this.rooftopSkyGardenStats.rooftopBollards = roofBollards.length;
      if (!this.bollardGlowMat) {
        this.bollardGlowMat = new THREE.MeshStandardMaterial({
          color: 0xffe8be,
          emissive: new THREE.Color(0xffbd63),
          emissiveIntensity: 0.08,
        });
      }
      const postGeom = this.mergeSimpleGeoms([
        { g: new THREE.CylinderGeometry(0.075, 0.09, 0.65, 6), ty: 0.325, tz: 0 },
        { g: new THREE.CylinderGeometry(0.11, 0.11, 0.05, 6), ty: 0.90, tz: 0 },
      ]);
      const headGeom = new THREE.CylinderGeometry(0.07, 0.07, 0.22, 6);
      headGeom.translate(0, 0.76, 0);
      const bronzeMat = new THREE.MeshStandardMaterial({ color: 0x302e2c, metalness: 0.62, roughness: 0.42 });

      const pInst = new THREE.InstancedMesh(postGeom, bronzeMat, roofBollards.length);
      const hInst = new THREE.InstancedMesh(headGeom, this.bollardGlowMat, roofBollards.length);
      for (let i = 0; i < roofBollards.length; i++) {
        const b = roofBollards[i];
        dummy.position.set(b.x, b.y, b.z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        pInst.setMatrixAt(i, dummy.matrix);
        hInst.setMatrixAt(i, dummy.matrix);
      }
      pInst.instanceMatrix.needsUpdate = true;
      hInst.instanceMatrix.needsUpdate = true;
      pInst.name = 'PodiumRooftopBollardPosts';
      hInst.name = 'PodiumRooftopBollardLanterns';
      this.group.add(pInst, hInst);
    }
  }

  /** Multi-forked woody trunk + dense layered organic foliage crown for rooftop sky-gardens (~7.2m at scale=1.0 -> 4.2–5.8m at 0.58–0.80×!) */
  private createRooftopTreeGeometries(): {
    trunkGeom: THREE.BufferGeometry;
    canopyGeom: THREE.BufferGeometry;
  } {
    const trunkParts: Array<{ g: THREE.BufferGeometry; ty: number; tz: number }> = [];
    const mainTrunk = new THREE.CylinderGeometry(0.14, 0.26, 3.0, 6);
    trunkParts.push({ g: mainTrunk, ty: 1.45, tz: 0 });
    const branchSpecs: Array<[number, number, number, number, number]> = [
      [0.42, 0.15, 0.48, 2.8, 0.12],
      [-0.38, -0.25, -0.52, 2.75, -0.18],
      [0.18, -0.45, 0.36, 3.1, -0.28],
      [-0.22, 0.38, -0.35, 3.05, 0.30],
    ];
    for (const [rx, rz, ox, oy, oz] of branchSpecs) {
      const br = new THREE.CylinderGeometry(0.06, 0.12, 2.1, 5);
      br.rotateZ(rz);
      br.rotateX(rx);
      br.translate(ox, 0, 0);
      trunkParts.push({ g: br, ty: oy, tz: oz });
    }
    const trunkGeom = this.mergeSimpleGeoms(trunkParts);

    // 14 overlapping irregular leaf-cluster rosettes with radial canopy normals & deep inner AO
    const clusters: Array<[number, number, number, number, number, number]> = [
      [0.0, 5.2, 0.0, 1.55, 1.05, 1.48],
      [1.35, 4.45, 0.45, 1.15, 0.85, 1.12],
      [-1.30, 4.35, 0.55, 1.18, 0.88, 1.10],
      [0.55, 4.40, -1.25, 1.12, 0.84, 1.15],
      [-0.65, 4.30, -1.20, 1.10, 0.82, 1.08],
      [0.95, 5.55, 0.55, 1.02, 0.78, 0.98],
      [-0.90, 5.50, -0.45, 1.05, 0.80, 1.02],
      [0.25, 5.95, 0.15, 0.95, 0.74, 0.92],
      [-0.35, 3.85, 0.85, 0.96, 0.72, 0.95],
      [0.85, 3.80, -0.65, 0.95, 0.70, 0.92],
      [-1.15, 3.95, -0.35, 0.88, 0.68, 0.90],
      [0.10, 4.25, 1.38, 1.05, 0.78, 0.98],
      [1.45, 4.10, -0.25, 0.92, 0.70, 0.88],
      [-0.20, 5.15, 1.05, 0.95, 0.74, 0.92],
    ];
    const base = new THREE.IcosahedronGeometry(1, 0);
    const bPos = base.attributes.position as THREE.BufferAttribute;
    const pos: number[] = [];
    const norm: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    for (let ci = 0; ci < clusters.length; ci++) {
      const [ox, oy, oz, rx, ry, rz] = clusters[ci];
      for (let i = 0; i < bPos.count; i++) {
        const vx = bPos.getX(i), vy = bPos.getY(i), vz = bPos.getZ(i);
        const n = 0.80 + 0.36 * hash1(ci * 97 + i * 29);
        const px = ox + vx * rx * n;
        const py = oy + vy * ry * n;
        const pz = oz + vz * rz * n;
        pos.push(px, py, pz);
        const nx = px, ny = py - 3.6, nz = pz;
        const nl = Math.hypot(nx, ny, nz) || 1;
        norm.push(nx / nl, ny / nl, nz / nl);
        const ao = THREE.MathUtils.clamp(0.45 + (py - 3.2) * 0.24, 0.42, 1.12);
        col.push(ao, ao, ao);
      }
      if (base.index) {
        const arr = base.index.array;
        for (let i = 0; i < arr.length; i++) idx.push(vOff + arr[i]);
      } else {
        for (let i = 0; i < bPos.count; i++) idx.push(vOff + i);
      }
      vOff += bPos.count;
    }
    base.dispose();

    const canopyGeom = new THREE.BufferGeometry();
    canopyGeom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    canopyGeom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    canopyGeom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    canopyGeom.setIndex(idx);
    canopyGeom.computeBoundingSphere();
    return { trunkGeom, canopyGeom };
  }
}
