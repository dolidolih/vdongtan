import * as THREE from 'three';
import tramSpecJson from '../../docs/dongtan_tram_and_station_exits_spec.json';
import r22FixJson from '../../docs/r22_official_tram_route_fix.json';
import type { BuildingRecord, TunnelRecord } from '../types/world';
import type { TerrainSystem } from './TerrainSampler';
import type { RoadAndWaterBuilder } from './RoadAndWaterBuilder';

type StationLayoutKind = 'island' | 'side' | 'staggered_side';

interface RawTramLine {
  lineNumber: number;
  nameKo: string;
  nameEn: string;
  colorHex: string;
  accentHex: string;
  routeDescriptionKo: string;
  worldLengthM: number;
  tramCountRecommended: number;
  pts: [number, number][];
}

interface RawTramStation {
  code: string;
  line: number;
  nameKo: string;
  nameEn: string;
  x: number;
  z: number;
  yaw: number;
  chainageM: number;
  platformType: StationLayoutKind;
  isTransfer: boolean;
  notes?: string;
}

interface BasicDesignStationEntry {
  code: string;
  line: number;
  nameKo: string;
  layout: StationLayoutKind;
  suggestedShift?: { x: number; z: number; reason?: string };
}

interface ResolvedStation {
  raw: RawTramStation;
  layout: StationLayoutKind;
  splineIdx: number;
  chainageM: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
}

interface SampledSpline {
  line: RawTramLine;
  pts: THREE.Vector3[];
  cum: number[];
  totalLen: number;
  inTunnel: boolean[];
  stationChainages: number[];
  islandChainages: number[];
}

interface TramInstance {
  splineIdx: number;
  dir: 1 | -1;
  dist: number;
  speed: number;
  dwellTimer: number;
  lastStationIdx: number;
  tramIdx: number;
}

interface TramBatchPack {
  cabShell: THREE.InstancedMesh;
  cabAccent: THREE.InstancedMesh;
  cabStripe: THREE.InstancedMesh;
  cabGlass: THREE.InstancedMesh;
  midShell: THREE.InstancedMesh;
  midAccent: THREE.InstancedMesh;
  midStripe: THREE.InstancedMesh;
  midGlass: THREE.InstancedMesh;
  bellows: THREE.InstancedMesh;
  headlights: THREE.InstancedMesh;
  taillights: THREE.InstancedMesh;
}

const MODULE_LENGTHS = [8.2, 5.8, 7.0, 5.8, 8.2] as const;
const ARTIC_GAP = 0.65;
const TRAM_WIDTH = 2.65;
const TRACK_HALF_SPACING = 1.7; // Normal double-track half-spacing (3.4m center-to-center)
const ISLAND_HALF_SPACING = 2.95; // Splayed half-spacing at island (섬식) stations -> 3.0m platform + 0.125m gap!
const ISLAND_FLAT_HALF_M = 19.5; // ±19.5m flat zone covering 38m platform
const ISLAND_SPLAY_TRANS_M = 30.0; // ±30m smoothstep splay transition
const RAIL_HALF_GAUGE = 0.7175; // 1.435m standard gauge

const MODULE_OFFSETS: number[] = (() => {
  const gap = ARTIC_GAP;
  const tpHalf = MODULE_LENGTHS[2] * 0.5;
  const f1Center = -(tpHalf + gap + MODULE_LENGTHS[1] * 0.5);
  const mc1Center = f1Center - (MODULE_LENGTHS[1] * 0.5 + gap + MODULE_LENGTHS[0] * 0.5);
  const f2Center = tpHalf + gap + MODULE_LENGTHS[3] * 0.5;
  const mc2Center = f2Center + (MODULE_LENGTHS[3] * 0.5 + gap + MODULE_LENGTHS[4] * 0.5);
  return [mc1Center, f1Center, 0, f2Center, mc2Center];
})();

const BELLOWS_OFFSETS: number[] = [
  (MODULE_OFFSETS[0] + MODULE_LENGTHS[0] * 0.5 + MODULE_OFFSETS[1] - MODULE_LENGTHS[1] * 0.5) * 0.5,
  (MODULE_OFFSETS[1] + MODULE_LENGTHS[1] * 0.5 + MODULE_OFFSETS[2] - MODULE_LENGTHS[2] * 0.5) * 0.5,
  (MODULE_OFFSETS[2] + MODULE_LENGTHS[2] * 0.5 + MODULE_OFFSETS[3] - MODULE_LENGTHS[3] * 0.5) * 0.5,
  (MODULE_OFFSETS[3] + MODULE_LENGTHS[3] * 0.5 + MODULE_OFFSETS[4] - MODULE_LENGTHS[4] * 0.5) * 0.5,
];

/** Exact splayed track half-spacing shared identically by rails, grass-trackbed & live animated tram modules! */
function getTrackHalfSpacing(sp: SampledSpline, dist: number): number {
  let maxSp = TRACK_HALF_SPACING;
  for (let i = 0; i < sp.islandChainages.length; i++) {
    const ad = Math.abs(dist - sp.islandChainages[i]);
    if (ad <= ISLAND_FLAT_HALF_M) {
      return ISLAND_HALF_SPACING;
    }
    if (ad < ISLAND_FLAT_HALF_M + ISLAND_SPLAY_TRANS_M) {
      const t = 1.0 - (ad - ISLAND_FLAT_HALF_M) / ISLAND_SPLAY_TRANS_M;
      const w = t * t * (3.0 - 2.0 * t);
      const val = TRACK_HALF_SPACING + (ISLAND_HALF_SPACING - TRACK_HALF_SPACING) * w;
      if (val > maxSp) maxSp = val;
    }
  }
  return maxSp;
}

class TrackMeshBuilder {
  private readonly pos: number[] = [];
  private readonly norm: number[] = [];
  private readonly col: number[] = [];
  private readonly idx: number[] = [];
  private vertCount = 0;

  public addRibbonQuad(
    ax0: number, ay0: number, az0: number,
    ax1: number, ay1: number, az1: number,
    bx1: number, by1: number, bz1: number,
    bx0: number, by0: number, bz0: number,
    color: THREE.Color
  ): void {
    const ux = ax1 - ax0, uy = ay1 - ay0, uz = az1 - az0;
    const vx = bx0 - ax0, vy = by0 - ay0, vz = bz0 - az0;
    let nx = vy * uz - vz * uy;
    let ny = vz * ux - vx * uz;
    let nz = vx * uy - vy * ux;
    if (ny < 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    const base = this.vertCount;
    this.pos.push(ax0, ay0, az0, ax1, ay1, az1, bx1, by1, bz1, bx0, by0, bz0);
    for (let i = 0; i < 4; i++) {
      this.norm.push(nx, ny, nz);
      this.col.push(color.r, color.g, color.b);
    }
    this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    this.vertCount += 4;
  }

  public addSegmentPrism(
    x0: number, z0: number, yBot0: number, yTop0: number, nx0: number, nz0: number,
    x1: number, z1: number, yBot1: number, yTop1: number, nx1: number, nz1: number,
    halfThick: number,
    color: THREE.Color
  ): void {
    const aLx = x0 - nx0 * halfThick, aLz = z0 - nz0 * halfThick;
    const aRx = x0 + nx0 * halfThick, aRz = z0 + nz0 * halfThick;
    const bLx = x1 - nx1 * halfThick, bLz = z1 - nz1 * halfThick;
    const bRx = x1 + nx1 * halfThick, bRz = z1 + nz1 * halfThick;
    const shade = color.clone().multiplyScalar(0.86);
    const bot = color.clone().multiplyScalar(0.76);
    this.addRibbonQuad(aLx, yTop0, aLz, aRx, yTop0, aRz, bRx, yTop1, bRz, bLx, yTop1, bLz, color);
    this.addRibbonQuad(aRx, yBot0, aRz, aLx, yBot0, aLz, bLx, yBot1, bLz, bRx, yBot1, bRz, bot);
    this.addRibbonQuad(aRx, yBot0, aRz, bRx, yBot1, bRz, bRx, yTop1, bRz, aRx, yTop0, aRz, shade);
    this.addRibbonQuad(bLx, yBot1, bLz, aLx, yBot0, aLz, aLx, yTop0, aLz, bLx, yTop1, bLz, shade);
  }

  public addYawBox(
    cx: number, cy: number, cz: number,
    w: number, h: number, d: number,
    tx: number, tz: number,
    color: THREE.Color
  ): void {
    const nx = -tz, nz = tx;
    const hw = w * 0.5, hd = d * 0.5;
    this.addSegmentPrism(
      cx - tx * hd, cz - tz * hd, cy - h * 0.5, cy + h * 0.5, nx, nz,
      cx + tx * hd, cz + tz * hd, cy - h * 0.5, cy + h * 0.5, nx, nz,
      hw, color
    );
  }

  public get isEmpty(): boolean {
    return this.idx.length === 0;
  }

  public toGeometry(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.norm, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.setIndex(this.idx);
    g.computeBoundingSphere();
    return g;
  }
}

class BatchedBoxBuilder {
  private readonly pos: number[] = [];
  private readonly norm: number[] = [];
  private readonly col: number[] = [];
  private readonly uv: number[] = [];
  private readonly idx: number[] = [];
  private vertCount = 0;

  private static readonly BASE_BOX = new THREE.BoxGeometry(1, 1, 1);
  private static readonly TMP_V = new THREE.Vector3();
  private static readonly TMP_N = new THREE.Vector3();
  private static readonly TMP_NM = new THREE.Matrix3();

  public addBox(
    w: number,
    h: number,
    d: number,
    matrix: THREE.Matrix4,
    color: THREE.Color,
    u0 = 0,
    v0 = 0,
    u1 = 1,
    v1 = 1
  ): void {
    const srcPos = BatchedBoxBuilder.BASE_BOX.attributes.position as THREE.BufferAttribute;
    const srcNorm = BatchedBoxBuilder.BASE_BOX.attributes.normal as THREE.BufferAttribute;
    const srcUv = BatchedBoxBuilder.BASE_BOX.attributes.uv as THREE.BufferAttribute;
    const srcIdx = BatchedBoxBuilder.BASE_BOX.index!;

    const nm = BatchedBoxBuilder.TMP_NM.getNormalMatrix(matrix);
    const v = BatchedBoxBuilder.TMP_V;
    const n = BatchedBoxBuilder.TMP_N;
    const base = this.vertCount;
    const du = u1 - u0;
    const dv = v1 - v0;

    for (let i = 0; i < srcPos.count; i++) {
      v.set(srcPos.getX(i) * w, srcPos.getY(i) * h, srcPos.getZ(i) * d).applyMatrix4(matrix);
      n.set(srcNorm.getX(i), srcNorm.getY(i), srcNorm.getZ(i)).applyMatrix3(nm).normalize();
      this.pos.push(v.x, v.y, v.z);
      this.norm.push(n.x, n.y, n.z);
      this.col.push(color.r, color.g, color.b);
      this.uv.push(u0 + srcUv.getX(i) * du, v0 + srcUv.getY(i) * dv);
    }
    for (let i = 0; i < srcIdx.count; i++) {
      this.idx.push(base + srcIdx.getX(i));
    }
    this.vertCount += srcPos.count;
  }

  public addLocalBox(
    w: number,
    h: number,
    d: number,
    lx: number,
    ly: number,
    lz: number,
    rx: number,
    color: THREE.Color,
    parentMatrix?: THREE.Matrix4,
    u0 = 0,
    v0 = 0,
    u1 = 1,
    v1 = 1
  ): void {
    const m = new THREE.Matrix4();
    if (rx !== 0) {
      m.makeRotationX(rx);
      m.setPosition(lx, ly, lz);
    } else {
      m.makeTranslation(lx, ly, lz);
    }
    if (parentMatrix) {
      m.premultiply(parentMatrix);
    }
    this.addBox(w, h, d, m, color, u0, v0, u1, v1);
  }

  public get isEmpty(): boolean {
    return this.idx.length === 0;
  }

  public toGeometry(withUv = false): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.norm, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    if (withUv) {
      g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    }
    g.setIndex(this.idx);
    g.computeBoundingSphere();
    return g;
  }
}

function drawStationSignOnContext(
  ctx: CanvasRenderingContext2D,
  ox: number,
  oy: number,
  code: string,
  nameKo: string,
  lineColor: string,
  isTransfer: boolean
): void {
  ctx.save();
  ctx.translate(ox, oy);
  ctx.fillStyle = '#18202c';
  ctx.fillRect(0, 0, 512, 128);
  ctx.fillStyle = lineColor;
  ctx.fillRect(0, 0, 512, 18);
  ctx.fillRect(0, 110, 512, 18);

  ctx.fillStyle = lineColor;
  ctx.beginPath();
  ctx.roundRect(22, 34, 96, 60, 16);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 34px "Noto Sans KR", "Apple SD Gothic Neo", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(code, 70, 65);

  ctx.textAlign = 'left';
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 38px "Noto Sans KR", "Apple SD Gothic Neo", sans-serif';
  ctx.fillText(nameKo, 134, 66);

  if (isTransfer) {
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.roundRect(416, 40, 74, 46, 10);
    ctx.fill();
    ctx.fillStyle = '#111827';
    ctx.font = 'bold 24px "Noto Sans KR", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('환승', 453, 64);
  }
  ctx.restore();
}

function makeStationSignAtlas(
  stations: ResolvedStation[],
  lineByNum: Map<number, RawTramLine>
): { tex: THREE.CanvasTexture; cols: number; rows: number } {
  const cols = 4;
  const rows = Math.max(1, Math.ceil(stations.length / cols));
  const canvas = document.createElement('canvas');
  canvas.width = cols * 512;
  canvas.height = rows * 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#18202c';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let i = 0; i < stations.length; i++) {
    const st = stations[i].raw;
    const lineColor = lineByNum.get(st.line)?.colorHex ?? (st.line === 1 ? '#0E5CA8' : '#00A39A');
    const col = i % cols;
    const row = Math.floor(i / cols);
    drawStationSignOnContext(ctx, col * 512, row * 128, st.code, st.nameKo, lineColor, st.isTransfer);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return { tex, cols, rows };
}

export class DongtanTramSystem {
  public readonly group = new THREE.Group();

  private readonly splines: SampledSpline[] = [];
  private readonly trams: TramInstance[] = [];
  private tramBatches: TramBatchPack | null = null;
  private readonly stationPickMeshes: THREE.Mesh[] = [];
  private readonly stationPickMeta = new Map<THREE.Object3D, BuildingRecord>();
  private readonly nightEmissiveMats: Array<{ mat: THREE.MeshStandardMaterial; day: number; night: number }> = [];
  private readonly headlightMat: THREE.MeshStandardMaterial;
  private readonly taillightMat: THREE.MeshStandardMaterial;
  private readonly cruiseSpeed: number;
  private readonly dwellSec: number;
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpTan = new THREE.Vector3();
  private readonly tmpNext = new THREE.Vector3();
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpScale = new THREE.Vector3(1, 1, 1);

  constructor(
    private readonly terrain: TerrainSystem,
    private readonly roadsAndWater?: RoadAndWaterBuilder,
    private readonly tunnels: TunnelRecord[] = []
  ) {
    this.group.name = 'DongtanTramSystem';

    const spec = (tramSpecJson as any).tram;
    const rawLinesBase = ((spec?.lines ?? []) as RawTramLine[]).map((l) => ({ ...l, pts: [...l.pts] }));
    const rawStationsBase = [...((spec?.stations ?? []) as RawTramStation[])];

    // Round 22 Official Route Fix: 동탄순환대로 → 치동중·한미약품 사거리 우회전 → 동탄기흥로 → 동탄역로(상부공원) → 동탄대로(107 동탄역)!
    const r22Lines = ((r22FixJson as any)?.lines ?? []) as Array<{
      lineNumber: number;
      nameKo?: string;
      colorHex?: string;
      accentHex?: string;
      worldLengthM?: number;
      pts: [number, number][];
    }>;
    for (const r22Line of r22Lines) {
      const target = rawLinesBase.find((l) => l.lineNumber === r22Line.lineNumber);
      if (target && r22Line.pts && r22Line.pts.length >= 2) {
        target.pts = r22Line.pts.map((p) => [p[0], p[1]]);
        if (r22Line.nameKo) target.nameKo = r22Line.nameKo;
        if (r22Line.colorHex) target.colorHex = r22Line.colorHex;
        if (r22Line.accentHex) target.accentHex = r22Line.accentHex;
        if (r22Line.worldLengthM) target.worldLengthM = r22Line.worldLengthM;
        target.tramCountRecommended = r22Line.lineNumber === 1 ? 10 : 8;
      }
    }

    const r22Stations = ((r22FixJson as any)?.stations ?? []) as Array<
      RawTramStation & { layout?: StationLayoutKind }
    >;
    const bdMap = new Map<string, BasicDesignStationEntry>();
    for (const st of r22Stations) {
      bdMap.set(st.code, {
        code: st.code,
        line: st.line,
        nameKo: st.nameKo,
        layout: (st.layout ?? st.platformType ?? 'staggered_side') as StationLayoutKind,
      });
    }

    const mergedStations: RawTramStation[] =
      r22Stations.length > 0
        ? r22Stations.map((s) => ({
            ...s,
            platformType: (s.layout ?? s.platformType ?? 'staggered_side') as StationLayoutKind,
          }))
        : rawStationsBase;

    const vSpec = spec?.vehicleSpec;
    this.cruiseSpeed = vSpec?.cruiseSpeedMps ?? 11.5;
    this.dwellSec = vSpec?.stationDwellSec ?? 6.5;

    this.headlightMat = new THREE.MeshStandardMaterial({
      color: 0xfff8e1,
      emissive: new THREE.Color('#fff4cc'),
      emissiveIntensity: 1.4,
      roughness: 0.15,
    });
    this.taillightMat = new THREE.MeshStandardMaterial({
      color: 0xff2b2b,
      emissive: new THREE.Color('#ff1e1e'),
      emissiveIntensity: 1.5,
      roughness: 0.15,
    });

    // 1. Sample tracks strictly onto flanking road/bridge elevations (NEVER deepened -5m/-7m riverbeds!)
    for (const line of rawLinesBase) {
      const sp = this.buildSampledSpline(line);
      if (sp) this.splines.push(sp);
    }

    // 2. Snap ALL 22 stations onto their post-guard spline (100% parallel tangent & exact railhead Y!)
    const resolvedStations = this.resolveStationsOnSplines(mergedStations, bdMap);

    // 3. Build double-track twin steel rails (with smooth ±30m track splays at island stations!), grass-track beds & concrete stream bridges
    this.buildTrackGeometry();

    // 4. Build all 22 official 동탄트램 기본설계 stations (12 island, 1 side, 9 staggered_side)
    this.buildStations(resolvedStations, rawLinesBase);

    // 5. Spawn 18 live animated 5-module articulated catenary-free Hyundai Rotem trams (10 Line 1 + 8 Line 2)
    this.spawnTrams();
  }

  private sampleTunnelFloor(x: number, z: number): number | null {
    for (let i = 0; i < this.tunnels.length; i++) {
      const t = this.tunnels[i];
      if (t.pts.length < 2) continue;
      // Dongtan Tram ONLY travels THROUGH 동탄숲 생태터널 — every other tunnel runs UNDERNEATH the surface tram!
      const label = `${t.name ?? ''} ${t.portalLabel ?? ''}`;
      if (!label.includes('동탄숲')) continue;
      for (let k = 0; k < t.pts.length - 1; k++) {
        const [ax, az] = t.pts[k];
        const [bx, bz] = t.pts[k + 1];
        const vx = bx - ax, vz = bz - az;
        const lSq = vx * vx + vz * vz;
        const u = lSq > 1e-4 ? Math.max(0, Math.min(1, ((x - ax) * vx + (z - az) * vz) / lSq)) : 0;
        const d = Math.hypot(x - (ax + vx * u), z - (az + vz * u));
        if (d <= t.width * 0.5 + 10.0) {
          return t.floorY;
        }
      }
    }
    return null;
  }

  private sampleTrackHeight(x: number, z: number): { y: number; inTunnel: boolean; matchedRoad: boolean } {
    const tY = this.sampleTunnelFloor(x, z);
    if (tY !== null) {
      return { y: tY + 0.08, inTunnel: true, matchedRoad: true };
    }
    const roadY = this.roadsAndWater?.getRoadElevationAt(x, z, 28.0);
    if (roadY !== null && roadY !== undefined) {
      return { y: roadY + 0.04, inTunnel: false, matchedRoad: true };
    }
    return { y: this.terrain.getHeightAt(x, z) + 0.48, inTunnel: false, matchedRoad: false };
  }

  private buildSampledSpline(line: RawTramLine): SampledSpline | null {
    if (!line.pts || line.pts.length < 2) return null;

    const raw2d: [number, number][] = [line.pts[0]];
    for (let i = 1; i < line.pts.length; i++) {
      const [x0, z0] = line.pts[i - 1];
      const [x1, z1] = line.pts[i];
      const segL = Math.hypot(x1 - x0, z1 - z0);
      if (segL < 0.5) continue;
      const steps = Math.max(1, Math.ceil(segL / 6.0));
      for (let s = 1; s <= steps; s++) {
        const u = s / steps;
        raw2d.push([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u]);
      }
    }
    if (raw2d.length < 2) return null;

    const pts: THREE.Vector3[] = [];
    const inTunnel: boolean[] = [];
    const matchedRoad: boolean[] = [];
    const cum: number[] = [0];
    let total = 0;

    for (let i = 0; i < raw2d.length; i++) {
      const [x, z] = raw2d[i];
      const h = this.sampleTrackHeight(x, z);
      const v = new THREE.Vector3(x, h.y, z);
      if (i > 0) {
        total += Math.hypot(x - pts[i - 1].x, z - pts[i - 1].z);
        cum.push(total);
      }
      pts.push(v);
      inTunnel.push(h.inTunnel);
      matchedRoad.push(h.matchedRoad);
    }

    const n = pts.length;
    // Hard Stream-Crossing Bridge-Chord Guard (0.00m river swoop!)
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 1; i < n - 1; i++) {
        if (inTunnel[i]) continue;
        let lIdx = i - 1;
        while (lIdx > 0 && !matchedRoad[lIdx] && cum[i] - cum[lIdx] < 90) lIdx--;
        let rIdx = i + 1;
        while (rIdx < n - 1 && !matchedRoad[rIdx] && cum[rIdx] - cum[i] < 90) rIdx++;
        if (matchedRoad[lIdx] && matchedRoad[rIdx] && !inTunnel[lIdx] && !inTunnel[rIdx]) {
          const span = Math.max(0.01, cum[rIdx] - cum[lIdx]);
          const chordY = THREE.MathUtils.lerp(pts[lIdx].y, pts[rIdx].y, (cum[i] - cum[lIdx]) / span);
          if (pts[i].y < chordY - 0.65) pts[i].y = chordY;
        }
      }
    }

    // Remove any remaining narrow downward V-dips (<120m wide)
    for (let pass = 0; pass < 2; pass++) {
      let i = 1;
      while (i < n - 1) {
        if (inTunnel[i]) { i++; continue; }
        const localMaxL = Math.max(pts[Math.max(0, i - 1)].y, pts[Math.max(0, i - 3)].y, pts[Math.max(0, i - 6)].y);
        if (pts[i].y < localMaxL - 1.2) {
          let j = i;
          while (j < n - 1 && !inTunnel[j] && pts[j].y < localMaxL - 0.4 && cum[j] - cum[i - 1] < 130) j++;
          if (j < n && cum[j] - cum[i - 1] < 130) {
            const y0 = pts[i - 1].y, y1 = pts[j].y;
            const span = Math.max(0.01, cum[j] - cum[i - 1]);
            for (let k = i; k < j; k++) {
              const lin = THREE.MathUtils.lerp(y0, y1, (cum[k] - cum[i - 1]) / span);
              if (pts[k].y < lin) pts[k].y = lin;
            }
          }
          i = j + 1;
        } else {
          i++;
        }
      }
    }

    // Gentle vertical smoothing keeping tunnel portals crisp
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 1; i < n - 1; i++) {
        if (inTunnel[i]) continue;
        const avg = (pts[i - 1].y + pts[i + 1].y) * 0.5;
        if (inTunnel[i - 1] || inTunnel[i + 1] || Math.abs(pts[i].y - avg) > 3.5) {
          pts[i].y = avg;
        } else {
          pts[i].y = pts[i - 1].y * 0.22 + pts[i].y * 0.56 + pts[i + 1].y * 0.22;
        }
      }
    }

    // Non-tunnel surface guard (Round 22: fake z=-1030 경부고속도로 skybridge removed!)
    for (let i = 0; i < n; i++) {
      if (inTunnel[i]) continue;
      const tH = this.terrain.getHeightAt(pts[i].x, pts[i].z);
      if (pts[i].y < tH + 0.36) pts[i].y = tH + 0.36;
    }

    return { line, pts, cum, totalLen: total, inTunnel, stationChainages: [], islandChainages: [] };
  }

  private resolveStationsOnSplines(
    stations: RawTramStation[],
    bdMap: Map<string, BasicDesignStationEntry>
  ): ResolvedStation[] {
    const resolved: ResolvedStation[] = [];
    for (const raw of stations) {
      const sIdx = this.splines.findIndex((s) => s.line.lineNumber === raw.line);
      if (sIdx < 0) continue;
      const sp = this.splines[sIdx];

      // Find exact closest point along spline polyline (ignores stale JSON st.yaw completely!)
      let bestD = Infinity;
      let bestC = raw.chainageM;
      for (let i = 0; i < sp.pts.length - 1; i++) {
        const a = sp.pts[i];
        const b = sp.pts[i + 1];
        const vx = b.x - a.x, vz = b.z - a.z;
        const lSq = vx * vx + vz * vz;
        const u = lSq > 1e-6 ? THREE.MathUtils.clamp(((raw.x - a.x) * vx + (raw.z - a.z) * vz) / lSq, 0, 1) : 0;
        const px = a.x + vx * u, pz = a.z + vz * u;
        const d = Math.hypot(px - raw.x, pz - raw.z);
        if (d < bestD) {
          bestD = d;
          bestC = sp.cum[i] + (sp.cum[i + 1] - sp.cum[i]) * u;
        }
      }

      this.sampleSplineAt(sp, bestC, this.tmpPos, this.tmpTan);
      const tl = Math.hypot(this.tmpTan.x, this.tmpTan.z) || 1;
      const tx = this.tmpTan.x / tl;
      const tz = this.tmpTan.z / tl;
      const layout: StationLayoutKind = bdMap.get(raw.code)?.layout ?? raw.platformType ?? 'staggered_side';

      sp.stationChainages.push(bestC);
      if (layout === 'island') {
        sp.islandChainages.push(bestC);
      }

      resolved.push({
        raw,
        layout,
        splineIdx: sIdx,
        chainageM: bestC,
        x: this.tmpPos.x,
        y: this.tmpPos.y,
        z: this.tmpPos.z,
        tx,
        tz,
      });
    }

    for (const sp of this.splines) {
      sp.stationChainages.sort((a, b) => a - b);
      sp.islandChainages.sort((a, b) => a - b);
    }
    return resolved;
  }

  private sampleSplineAt(sp: SampledSpline, dist: number, outPos: THREE.Vector3, outTan: THREE.Vector3): void {
    const d = THREE.MathUtils.clamp(dist, 0, sp.totalLen);
    let lo = 0;
    let hi = sp.cum.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (sp.cum[mid] <= d) lo = mid;
      else hi = mid;
    }
    const segL = Math.max(0.001, sp.cum[hi] - sp.cum[lo]);
    const u = THREE.MathUtils.clamp((d - sp.cum[lo]) / segL, 0, 1);
    const p0 = sp.pts[lo];
    const p1 = sp.pts[hi];
    outPos.lerpVectors(p0, p1, u);
    outTan.subVectors(p1, p0).normalize();
  }

  private buildTrackGeometry(): void {
    const grassTrackBuilder = new TrackMeshBuilder();
    const curbBuilder = new TrackMeshBuilder();
    const railBuilder = new TrackMeshBuilder();
    const bridgeConcreteBuilder = new TrackMeshBuilder();
    const bridgeSteelBuilder = new TrackMeshBuilder();

    const grassCol = new THREE.Color('#456639');
    const sleeperCol = new THREE.Color('#6a6c70');
    const curbCol = new THREE.Color('#9fa2a6');
    const railSteel = new THREE.Color('#cfd6df');
    const girderCol = new THREE.Color('#7f7e78');
    const parapetCol = new THREE.Color('#8e8c86');
    const steelRailCol = new THREE.Color('#4a525c');

    for (const sp of this.splines) {
      const n = sp.pts.length;
      const norms: [number, number][] = [];
      const tans: [number, number][] = [];
      const halfSpacings: number[] = [];
      for (let i = 0; i < n; i++) {
        let tx = 0, tz = 0;
        if (i < n - 1) {
          const dx = sp.pts[i + 1].x - sp.pts[i].x;
          const dz = sp.pts[i + 1].z - sp.pts[i].z;
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        if (i > 0) {
          const dx = sp.pts[i].x - sp.pts[i - 1].x;
          const dz = sp.pts[i].z - sp.pts[i - 1].z;
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        const tl = Math.hypot(tx, tz) || 1;
        tans.push([tx / tl, tz / tl]);
        norms.push([-tz / tl, tx / tl]);
        halfSpacings.push(getTrackHalfSpacing(sp, sp.cum[i]));
      }

      let pierAccum = 11.0;
      for (let i = 0; i < n - 1; i++) {
        if (sp.inTunnel[i] && sp.inTunnel[i + 1]) continue;
        const p0 = sp.pts[i];
        const p1 = sp.pts[i + 1];
        const [nx0, nz0] = norms[i];
        const [nx1, nz1] = norms[i + 1];
        const [tx0, tz0] = tans[i];
        const hs0 = halfSpacings[i];
        const hs1 = halfSpacings[i + 1];
        const segLen = Math.hypot(p1.x - p0.x, p1.z - p0.z);

        const bedHalfW0 = hs0 + RAIL_HALF_GAUGE + 0.72;
        const bedHalfW1 = hs1 + RAIL_HALF_GAUGE + 0.72;
        const avgBedHalfW = (bedHalfW0 + bedHalfW1) * 0.5;
        const midX = (p0.x + p1.x) * 0.5;
        const midY = (p0.y + p1.y) * 0.5;
        const midZ = (p0.z + p1.z) * 0.5;
        const inCrossStreet = Boolean(
          this.roadsAndWater?.isAtGradeCrossStreet(midX, midZ, tx0, tz0, midY, 3.0)
        );

        if (inCrossStreet) {
          // Flush embedded streetcar rails (노면 매립 궤도) across intersecting car lanes — ZERO raised grass bed, curbs, or bridge walls!
          const flushCol = new THREE.Color('#2c3036');
          for (const trackSide of [-1, 1]) {
            const tcOff0 = trackSide * hs0;
            const tcOff1 = trackSide * hs1;
            curbBuilder.addSegmentPrism(
              p0.x + nx0 * tcOff0, p0.z + nz0 * tcOff0, p0.y - 0.04, p0.y + 0.015, nx0, nz0,
              p1.x + nx1 * tcOff1, p1.z + nz1 * tcOff1, p1.y - 0.04, p1.y + 0.015, nx1, nz1,
              RAIL_HALF_GAUGE + 0.16, flushCol
            );
            for (const rSide of [-1, 1]) {
              const rOff0 = tcOff0 + rSide * RAIL_HALF_GAUGE;
              const rOff1 = tcOff1 + rSide * RAIL_HALF_GAUGE;
              railBuilder.addSegmentPrism(
                p0.x + nx0 * rOff0, p0.z + nz0 * rOff0, p0.y + 0.01, p0.y + 0.055, nx0, nz0,
                p1.x + nx1 * rOff1, p1.z + nz1 * rOff1, p1.y + 0.01, p1.y + 0.055, nx1, nz1,
                0.045, railSteel
              );
            }
          }
          continue;
        }

        grassTrackBuilder.addSegmentPrism(
          p0.x, p0.z, p0.y - 0.14, p0.y + 0.02, nx0, nz0,
          p1.x, p1.z, p1.y - 0.14, p1.y + 0.02, nx1, nz1,
          avgBedHalfW, grassCol
        );
        for (const side of [-1, 1]) {
          const cOff0 = side * (bedHalfW0 + 0.12);
          const cOff1 = side * (bedHalfW1 + 0.12);
          curbBuilder.addSegmentPrism(
            p0.x + nx0 * cOff0, p0.z + nz0 * cOff0, p0.y - 0.16, p0.y + 0.09, nx0, nz0,
            p1.x + nx1 * cOff1, p1.z + nz1 * cOff1, p1.y - 0.16, p1.y + 0.09, nx1, nz1,
            0.13, curbCol
          );
        }

        // Twin gleaming standard-gauge rails per direction following exact splay curve (zero clipping at island stations!)
        for (const trackSide of [-1, 1]) {
          const tcOff0 = trackSide * hs0;
          const tcOff1 = trackSide * hs1;
          curbBuilder.addSegmentPrism(
            p0.x + nx0 * tcOff0, p0.z + nz0 * tcOff0, p0.y - 0.02, p0.y + 0.045, nx0, nz0,
            p1.x + nx1 * tcOff1, p1.z + nz1 * tcOff1, p1.y - 0.02, p1.y + 0.045, nx1, nz1,
            RAIL_HALF_GAUGE + 0.18, sleeperCol
          );
          for (const rSide of [-1, 1]) {
            const rOff0 = tcOff0 + rSide * RAIL_HALF_GAUGE;
            const rOff1 = tcOff1 + rSide * RAIL_HALF_GAUGE;
            railBuilder.addSegmentPrism(
              p0.x + nx0 * rOff0, p0.z + nz0 * rOff0, p0.y + 0.04, p0.y + 0.115, nx0, nz0,
              p1.x + nx1 * rOff1, p1.z + nz1 * rOff1, p1.y + 0.04, p1.y + 0.115, nx1, nz1,
              0.045, railSteel
            );
          }
        }

        // Dedicated Concrete Tram Bridge Deck + Low Parapets + Tall Grounded Piers across streams
        const terr0 = this.terrain.getHeightAt(p0.x, p0.z);
        const terr1 = this.terrain.getHeightAt(p1.x, p1.z);
        const clearance = Math.max(p0.y - terr0, p1.y - terr1);
        if (clearance > 0.55) {
          const deckThick = 0.85;
          const bHalfW = avgBedHalfW + 0.38;
          bridgeConcreteBuilder.addSegmentPrism(
            p0.x, p0.z, p0.y - 0.12 - deckThick, p0.y - 0.12, nx0, nz0,
            p1.x, p1.z, p1.y - 0.12 - deckThick, p1.y - 0.12, nx1, nz1,
            bHalfW, girderCol
          );
          if (clearance > 0.95) {
            for (const side of [-1, 1]) {
              const pOff = side * (bHalfW - 0.14);
              bridgeConcreteBuilder.addSegmentPrism(
                p0.x + nx0 * pOff, p0.z + nz0 * pOff, p0.y - 0.12, p0.y + 0.52, nx0, nz0,
                p1.x + nx1 * pOff, p1.z + nz1 * pOff, p1.y - 0.12, p1.y + 0.52, nx1, nz1,
                0.18, parapetCol
              );
              bridgeSteelBuilder.addSegmentPrism(
                p0.x + nx0 * pOff, p0.z + nz0 * pOff, p0.y + 0.92, p0.y + 1.00, nx0, nz0,
                p1.x + nx1 * pOff, p1.z + nz1 * pOff, p1.y + 0.92, p1.y + 1.00, nx1, nz1,
                0.05, steelRailCol
              );
            }
          }
          if (clearance > 2.0) {
            pierAccum += segLen;
            if (pierAccum >= 22.0) {
              pierAccum = 0;
              const midX = (p0.x + p1.x) * 0.5;
              const midZ = (p0.z + p1.z) * 0.5;
              const girderBot = (p0.y + p1.y) * 0.5 - 0.12 - deckThick;
              const bedBot = this.terrain.getHeightAt(midX, midZ) - 3.5;
              const capH = 0.85;
              bridgeConcreteBuilder.addYawBox(midX, girderBot - capH * 0.5, midZ, bHalfW * 1.85, capH, 1.65, tx0, tz0, girderCol);
              for (const off of [-1.8, 1.8]) {
                const cx = midX + nx0 * off;
                const cz = midZ + nz0 * off;
                const cBot = Math.min(bedBot, this.terrain.getHeightAt(cx, cz) - 3.5);
                const cH = Math.max(0.8, girderBot - capH - cBot);
                bridgeConcreteBuilder.addYawBox(cx, cBot + cH * 0.5, cz, 1.05, cH, 1.25, tx0, tz0, girderCol);
              }
            }
          }
        }
      }
    }

    if (!grassTrackBuilder.isEmpty) {
      const m = new THREE.Mesh(
        grassTrackBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.92,
          metalness: 0.0,
          polygonOffset: true,
          polygonOffsetFactor: -4,
          polygonOffsetUnits: -4,
        })
      );
      m.receiveShadow = true;
      m.name = 'DongtanTramGrassTrackbeds';
      this.group.add(m);
    }
    if (!curbBuilder.isEmpty) {
      const m = new THREE.Mesh(
        curbBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.80,
          metalness: 0.06,
          polygonOffset: true,
          polygonOffsetFactor: -5,
          polygonOffsetUnits: -5,
        })
      );
      m.receiveShadow = true;
      m.name = 'DongtanTramCurbsAndPlinths';
      this.group.add(m);
    }
    if (!railBuilder.isEmpty) {
      const m = new THREE.Mesh(
        railBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.25, metalness: 0.88 })
      );
      m.receiveShadow = true;
      m.name = 'DongtanTramSteelRails';
      this.group.add(m);
    }
    if (!bridgeConcreteBuilder.isEmpty) {
      const m = new THREE.Mesh(
        bridgeConcreteBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.86, metalness: 0.04 })
      );
      m.castShadow = true;
      m.receiveShadow = true;
      m.name = 'DongtanTramConcreteBridges';
      this.group.add(m);
    }
    if (!bridgeSteelBuilder.isEmpty) {
      const m = new THREE.Mesh(
        bridgeSteelBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.65 })
      );
      m.castShadow = false;
      m.name = 'DongtanTramBridgeGuardrails';
      this.group.add(m);
    }
  }

  private buildStations(stations: ResolvedStation[], rawLines: RawTramLine[]): void {
    const lineByNum = new Map<number, RawTramLine>();
    for (const l of rawLines) lineByNum.set(l.lineNumber, l);

    const platformCol = new THREE.Color(0xb8bdc4);
    const rampCol = new THREE.Color(0xa4a9b0);
    const crosswalkWhiteCol = new THREE.Color(0xeef2f6);
    const tactileCol = new THREE.Color(0xeab308);
    const steelCol = new THREE.Color(0x333c48);
    const fenceCol = new THREE.Color(0x262f3b);
    const canopyCol = new THREE.Color(0xe6ecf2);
    const benchCol = new THREE.Color(0x9b6b43);
    const whiteCol = new THREE.Color(0xffffff);

    const shadowBuilder = new BatchedBoxBuilder();
    const detailBuilder = new BatchedBoxBuilder();
    const crosswalkBuilder = new BatchedBoxBuilder();
    const glassBuilder = new BatchedBoxBuilder();
    const ledBuilder = new BatchedBoxBuilder();
    const bisBuilder = new BatchedBoxBuilder();
    const signBuilder = new BatchedBoxBuilder();

    const { tex: signAtlasTex, cols: atlasCols, rows: atlasRows } = makeStationSignAtlas(stations, lineByNum);
    const padU = 0.5 / (atlasCols * 512);
    const padV = 0.5 / (atlasRows * 128);

    const hitMat = new THREE.MeshBasicMaterial({ visible: false });
    const stationMat = new THREE.Matrix4();
    const platMat4 = new THREE.Matrix4();
    const platLocalMat = new THREE.Matrix4();
    const yawQuat = new THREE.Quaternion();
    const unitScale = new THREE.Vector3(1, 1, 1);
    const tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');

    for (let stIdx = 0; stIdx < stations.length; stIdx++) {
      const rs = stations[stIdx];
      const st = rs.raw;
      const lineInfo = lineByNum.get(st.line);
      const lineColorHex = lineInfo?.colorHex ?? (st.line === 1 ? '#0E5CA8' : '#00A39A');
      const lineAccentCol = new THREE.Color(lineColorHex);

      // Keep empty/hitbox station group so station names, transforms & raycast picking remain 100% intact!
      const sg = new THREE.Group();
      sg.name = `TramStation_${st.code}_${st.nameKo}`;
      sg.userData = { layout: rs.layout, splineIdx: rs.splineIdx, chainageM: rs.chainageM };
      sg.position.set(rs.x, rs.y, rs.z);
      const yaw = Math.atan2(rs.tx, rs.tz);
      sg.rotation.y = yaw;

      tmpEuler.set(0, yaw, 0);
      yawQuat.setFromEuler(tmpEuler);
      stationMat.compose(sg.position, yawQuat, unitScale);

      const platLen = 38.0;
      const canopyLen = 30.0;
      const rampLen = 4.0;
      const platH = 0.35; // Exact 100% low-floor Hyundai Rotem boarding height

      const col = stIdx % atlasCols;
      const row = Math.floor(stIdx / atlasCols);
      const u0 = col / atlasCols + padU;
      const u1 = (col + 1) / atlasCols - padU;
      const v0 = 1 - (row + 1) / atlasRows + padV;
      const v1 = 1 - row / atlasRows - padV;

      // Platform placements matching official 동탄도시철도 기본설계!
      const configs: Array<{ xOff: number; zOff: number; platW: number; boardingEdges: (-1 | 1)[]; outerEdge: -1 | 1 | null }> =
        rs.layout === 'island'
          ? [{ xOff: 0, zOff: 0, platW: 3.0, boardingEdges: [-1, 1], outerEdge: null }]
          : rs.layout === 'side'
            ? [
                { xOff: -4.35, zOff: 0, platW: 2.4, boardingEdges: [1], outerEdge: -1 },
                { xOff: 4.35, zOff: 0, platW: 2.4, boardingEdges: [-1], outerEdge: 1 },
              ]
            : [
                { xOff: -4.35, zOff: -23.0, platW: 2.4, boardingEdges: [1], outerEdge: -1 },
                { xOff: 4.35, zOff: 23.0, platW: 2.4, boardingEdges: [-1], outerEdge: 1 },
              ];

      for (const cfg of configs) {
        platLocalMat.makeTranslation(cfg.xOff, 0, cfg.zOff);
        platMat4.multiplyMatrices(stationMat, platLocalMat);

        // Raised 0.35m low-floor concrete boarding deck (shadow caster)
        shadowBuilder.addLocalBox(cfg.platW, platH + 0.04, platLen, 0, platH * 0.5, 0, 0, platformCol, platMat4);

        // 4m barrier-free sloped end access ramps (경사로) + zebra median crosswalk stripes!
        for (const endDir of [-1, 1]) {
          detailBuilder.addLocalBox(
            cfg.platW,
            platH,
            rampLen,
            0,
            platH * 0.25,
            endDir * (platLen * 0.5 + rampLen * 0.5 - 0.1),
            endDir * Math.atan2(platH, rampLen),
            rampCol,
            platMat4
          );

          const cwZ = endDir * (platLen * 0.5 + rampLen + 1.3);
          for (let s = -1; s <= 1; s++) {
            crosswalkBuilder.addLocalBox(0.45, 0.03, 1.8, s * 0.85, 0.04, cwZ, 0, crosswalkWhiteCol, platMat4);
          }
        }

        // Yellow tactile warning strip (점자블록) ONLY along track-facing boarding edges!
        for (const edge of cfg.boardingEdges) {
          detailBuilder.addLocalBox(0.20, 0.025, platLen - 0.8, edge * (cfg.platW * 0.5 - 0.22), platH + 0.025, 0, 0, tactileCol, platMat4);
        }

        // Outer road-facing safety fence (방호울타리) & tempered glass windbreak
        if (cfg.outerEdge !== null) {
          const fX = cfg.outerEdge * (cfg.platW * 0.5 - 0.10);
          detailBuilder.addLocalBox(0.08, 0.08, platLen - 0.4, fX, platH + 1.05, 0, 0, fenceCol, platMat4);
          detailBuilder.addLocalBox(0.06, 0.06, platLen - 0.4, fX, platH + 0.56, 0, 0, fenceCol, platMat4);
          for (let z = -platLen * 0.5 + 1.0; z <= platLen * 0.5 - 0.8; z += 3.0) {
            detailBuilder.addLocalBox(0.08, 1.08, 0.08, fX, platH + 0.54, z, 0, fenceCol, platMat4);
          }
          glassBuilder.addLocalBox(0.06, 2.05, canopyLen - 4.0, cfg.outerEdge * (cfg.platW * 0.5 - 0.18), platH + 1.10, 0, 0, whiteCol, platMat4);
        } else {
          for (const zWin of [-6.5, 6.5]) {
            glassBuilder.addLocalBox(0.06, 2.05, 5.4, 0, platH + 1.10, zWin, 0, whiteCol, platMat4);
          }
        }

        // Cantilevered steel canopy posts (no shadow casting on thin posts)
        const postX = cfg.outerEdge !== null ? cfg.outerEdge * (cfg.platW * 0.5 - 0.28) : 0;
        for (let z = -canopyLen * 0.5 + 2.0; z <= canopyLen * 0.5 - 1.5; z += 6.0) {
          detailBuilder.addLocalBox(0.16, 3.25, 0.16, postX, platH + 1.62, z, 0, steelCol, platMat4);
        }

        // Modern gull-wing architectural canopy roof (shadow caster) + line-color fascia + warm LED soffit
        shadowBuilder.addLocalBox(cfg.platW + 0.5, 0.18, canopyLen, 0, platH + 3.28, 0, 0, canopyCol, platMat4);
        detailBuilder.addLocalBox(cfg.platW + 0.56, 0.15, canopyLen + 0.08, 0, platH + 3.38, 0, 0, lineAccentCol, platMat4);
        ledBuilder.addLocalBox(0.28, 0.05, canopyLen - 1.5, 0, platH + 3.17, 0, 0, whiteCol, platMat4);

        // Warm wooden passenger benches (no shadow casting on small street furniture)
        for (const zB of [-6.5, 6.5]) {
          detailBuilder.addLocalBox(0.50, 0.44, 3.4, cfg.outerEdge !== null ? cfg.outerEdge * 0.45 : 0, platH + 0.22, zB, 0, benchCol, platMat4);
        }

        // Digital BIS arrival info totem
        detailBuilder.addLocalBox(0.40, 2.30, 0.24, postX, platH + 1.15, -13.0, 0, steelCol, platMat4);
        bisBuilder.addLocalBox(0.30, 0.72, 0.28, postX, platH + 1.62, -13.0, 0, whiteCol, platMat4);

        // Double-sided station nameplate packed into the single 4×5 texture atlas!
        const signX = cfg.outerEdge !== null ? cfg.outerEdge * (cfg.platW * 0.5 + 0.12) : cfg.platW * 0.5 - 0.08;
        signBuilder.addLocalBox(0.14, 0.72, 3.6, signX, platH + 2.86, 0, 0, whiteCol, platMat4, u0, v0, u1, v1);
        if (cfg.outerEdge === null) {
          signBuilder.addLocalBox(0.14, 0.72, 3.6, -signX, platH + 2.86, 0, 0, whiteCol, platMat4, u0, v0, u1, v1);
        }
      }

      const hitW = rs.layout === 'island' ? 3.8 : 11.4;
      const hitL = rs.layout === 'staggered_side' ? 86.0 : platLen + rampLen * 2;
      const hitbox = new THREE.Mesh(new THREE.BoxGeometry(hitW, 4.4, hitL), hitMat);
      hitbox.position.set(0, 2.2, 0);
      sg.add(hitbox);
      this.stationPickMeshes.push(hitbox);
      this.stationPickMeta.set(hitbox, {
        id: 90000 + (parseInt(st.code, 10) || 0),
        cx: rs.x,
        cz: rs.z,
        baseY: rs.y,
        height: 4.0,
        floors: 1,
        kind: 'public',
        brandId: 'dongtan_tram',
        name: `동탄트램 ${st.line}호선 ${st.nameKo} (${st.code})`,
        dongLabel: rs.layout === 'island' ? '섬식 정류장' : rs.layout === 'side' ? '상대식 정류장' : '엇갈림 상대식 정류장',
        district: st.isTransfer ? '환승 정거장' : '동탄도시철도',
        isHero: st.isTransfer,
        footprint: [],
      });

      this.group.add(sg);
    }

    // Emit just 7 merged station meshes across ALL 20 stations!
    if (!shadowBuilder.isEmpty) {
      const m = new THREE.Mesh(
        shadowBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0.15 })
      );
      m.castShadow = true;
      m.receiveShadow = true;
      m.name = 'TramStations_ShadowCasters';
      this.group.add(m);
    }
    if (!detailBuilder.isEmpty) {
      const m = new THREE.Mesh(
        detailBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.64, metalness: 0.25 })
      );
      m.castShadow = false;
      m.receiveShadow = true;
      m.name = 'TramStations_Details';
      this.group.add(m);
    }
    if (!crosswalkBuilder.isEmpty) {
      const m = new THREE.Mesh(
        crosswalkBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.80,
          polygonOffset: true,
          polygonOffsetFactor: -6,
          polygonOffsetUnits: -6,
        })
      );
      m.receiveShadow = true;
      m.name = 'TramStations_Crosswalks';
      this.group.add(m);
    }
    if (!glassBuilder.isEmpty) {
      const m = new THREE.Mesh(
        glassBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          color: 0x8cc0da,
          transparent: true,
          opacity: 0.42,
          roughness: 0.08,
          metalness: 0.45,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      m.name = 'TramStations_Glass';
      this.group.add(m);
    }
    if (!ledBuilder.isEmpty) {
      const ledMat = new THREE.MeshStandardMaterial({
        color: 0xfff8e7,
        emissive: new THREE.Color('#fff2cc'),
        emissiveIntensity: 0.6,
        roughness: 0.2,
      });
      this.nightEmissiveMats.push({ mat: ledMat, day: 0.5, night: 2.8 });
      const m = new THREE.Mesh(ledBuilder.toGeometry(), ledMat);
      m.name = 'TramStations_LED';
      this.group.add(m);
    }
    if (!bisBuilder.isEmpty) {
      const bisMat = new THREE.MeshStandardMaterial({
        color: 0x60a5fa,
        emissive: new THREE.Color('#3b82f6'),
        emissiveIntensity: 1.0,
        roughness: 0.2,
      });
      this.nightEmissiveMats.push({ mat: bisMat, day: 0.9, night: 2.2 });
      const m = new THREE.Mesh(bisBuilder.toGeometry(), bisMat);
      m.name = 'TramStations_BIS';
      this.group.add(m);
    }
    if (!signBuilder.isEmpty) {
      const signMat = new THREE.MeshStandardMaterial({
        map: signAtlasTex,
        emissiveMap: signAtlasTex,
        emissive: new THREE.Color('#ffffff'),
        emissiveIntensity: 0.45,
        roughness: 0.35,
      });
      this.nightEmissiveMats.push({ mat: signMat, day: 0.35, night: 1.2 });
      const m = new THREE.Mesh(signBuilder.toGeometry(true), signMat);
      m.name = 'TramStations_Signboards';
      this.group.add(m);
    }
  }

  private buildTramBatchPack(totalTrams: number): TramBatchPack {
    const bodyWhiteCol = new THREE.Color(0xf4f6f9);
    const roofShroudCol = new THREE.Color(0xd8dee6);
    const bogieCol = new THREE.Color(0x1a1f27);
    const whiteCol = new THREE.Color(0xffffff);

    // Cab template (facing +Z, length = MODULE_LENGTHS[4] = 8.2m; rear cab reuses rotated 180° around Y!)
    const cabLen = MODULE_LENGTHS[4];
    const cabShellB = new BatchedBoxBuilder();
    cabShellB.addLocalBox(TRAM_WIDTH, 1.05, cabLen, 0, 0.72, 0, 0, bodyWhiteCol);
    cabShellB.addLocalBox(TRAM_WIDTH - 0.04, 0.56, cabLen, 0, 2.94, 0, 0, bodyWhiteCol);
    cabShellB.addLocalBox(TRAM_WIDTH - 0.42, 0.36, cabLen - 0.65, 0, 3.36, 0, 0, roofShroudCol);
    cabShellB.addLocalBox(TRAM_WIDTH - 0.22, 0.28, cabLen * 0.68, 0, 0.24, 0, 0, bogieCol);

    const cabAccentB = new BatchedBoxBuilder();
    cabAccentB.addLocalBox(TRAM_WIDTH + 0.04, 0.38, cabLen + 0.02, 0, 0.98, 0, 0, whiteCol);
    cabAccentB.addLocalBox(TRAM_WIDTH - 0.08, 0.72, 0.48, 0, 0.64, cabLen * 0.5 + 0.08, 0, whiteCol);

    const cabStripeB = new BatchedBoxBuilder();
    cabStripeB.addLocalBox(TRAM_WIDTH + 0.05, 0.10, cabLen + 0.02, 0, 1.24, 0, 0, whiteCol);

    const cabGlassB = new BatchedBoxBuilder();
    cabGlassB.addLocalBox(TRAM_WIDTH + 0.02, 1.38, cabLen - 0.65, 0, 1.98, -0.25, 0, whiteCol);
    cabGlassB.addLocalBox(TRAM_WIDTH - 0.16, 1.48, 0.52, 0, 1.94, cabLen * 0.5 - 0.06, -0.18, whiteCol);

    // Mid module template (unit length = 7.0m, Z-scaled per module by mLen / 7.0!)
    const midUnit = MODULE_LENGTHS[2];
    const midShellB = new BatchedBoxBuilder();
    midShellB.addLocalBox(TRAM_WIDTH, 1.05, midUnit, 0, 0.72, 0, 0, bodyWhiteCol);
    midShellB.addLocalBox(TRAM_WIDTH - 0.04, 0.56, midUnit, 0, 2.94, 0, 0, bodyWhiteCol);
    midShellB.addLocalBox(TRAM_WIDTH - 0.42, 0.36, midUnit - 0.65, 0, 3.36, 0, 0, roofShroudCol);
    midShellB.addLocalBox(TRAM_WIDTH - 0.22, 0.28, midUnit * 0.68, 0, 0.24, 0, 0, bogieCol);

    const midAccentB = new BatchedBoxBuilder();
    midAccentB.addLocalBox(TRAM_WIDTH + 0.04, 0.38, midUnit + 0.02, 0, 0.98, 0, 0, whiteCol);

    const midStripeB = new BatchedBoxBuilder();
    midStripeB.addLocalBox(TRAM_WIDTH + 0.05, 0.10, midUnit + 0.02, 0, 1.24, 0, 0, whiteCol);

    const midGlassB = new BatchedBoxBuilder();
    midGlassB.addLocalBox(TRAM_WIDTH + 0.02, 1.38, midUnit - 0.18, 0, 1.98, 0, 0, whiteCol);

    const shellMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.28, metalness: 0.24 });
    const accentMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.28, metalness: 0.28 });
    const stripeMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.30, metalness: 0.20 });
    const glassBandMat = new THREE.MeshStandardMaterial({ color: 0x16202c, roughness: 0.08, metalness: 0.80 });
    const bellowsMat = new THREE.MeshStandardMaterial({ color: 0x262b33, roughness: 0.88, metalness: 0.08 });

    const makeInst = (
      name: string,
      geom: THREE.BufferGeometry,
      mat: THREE.Material,
      count: number,
      castShadow: boolean,
      receiveShadow: boolean
    ): THREE.InstancedMesh => {
      const inst = new THREE.InstancedMesh(geom, mat, count);
      inst.name = name;
      inst.castShadow = castShadow;
      inst.receiveShadow = receiveShadow;
      inst.frustumCulled = false;
      this.group.add(inst);
      return inst;
    };

    const lightBarGeom = new THREE.BoxGeometry(TRAM_WIDTH - 0.52, 0.16, 0.12);
    const bellowsGeom = new THREE.BoxGeometry(TRAM_WIDTH - 0.24, 2.52, ARTIC_GAP + 0.16);

    return {
      cabShell: makeInst('TramCabs_Shell', cabShellB.toGeometry(), shellMat, totalTrams * 2, true, true),
      cabAccent: makeInst('TramCabs_Accent', cabAccentB.toGeometry(), accentMat, totalTrams * 2, false, false),
      cabStripe: makeInst('TramCabs_Stripe', cabStripeB.toGeometry(), stripeMat, totalTrams * 2, false, false),
      cabGlass: makeInst('TramCabs_Glass', cabGlassB.toGeometry(), glassBandMat, totalTrams * 2, false, false),
      midShell: makeInst('TramMids_Shell', midShellB.toGeometry(), shellMat, totalTrams * 3, true, true),
      midAccent: makeInst('TramMids_Accent', midAccentB.toGeometry(), accentMat, totalTrams * 3, false, false),
      midStripe: makeInst('TramMids_Stripe', midStripeB.toGeometry(), stripeMat, totalTrams * 3, false, false),
      midGlass: makeInst('TramMids_Glass', midGlassB.toGeometry(), glassBandMat, totalTrams * 3, false, false),
      bellows: makeInst('TramBellows', bellowsGeom, bellowsMat, totalTrams * 4, false, false),
      headlights: makeInst('TramHeadlights', lightBarGeom, this.headlightMat, totalTrams, false, false),
      taillights: makeInst('TramTaillights', lightBarGeom, this.taillightMat, totalTrams, false, false),
    };
  }

  private spawnTrams(): void {
    let totalTrams = 0;
    for (let sIdx = 0; sIdx < this.splines.length; sIdx++) {
      totalTrams += this.splines[sIdx].line.tramCountRecommended || 8;
    }
    if (totalTrams <= 0) return;

    const batch = this.buildTramBatchPack(totalTrams);
    this.tramBatches = batch;

    let tramIdx = 0;
    for (let sIdx = 0; sIdx < this.splines.length; sIdx++) {
      const sp = this.splines[sIdx];
      const count = sp.line.tramCountRecommended || 8;
      const half = Math.max(1, Math.floor(count / 2));
      const accentCol = new THREE.Color(sp.line.colorHex);
      const stripeCol = new THREE.Color(sp.line.accentHex);

      for (let i = 0; i < count; i++) {
        const dir: 1 | -1 = i < half ? 1 : -1;
        const idxInDir = i < half ? i : i - half;
        const perDir = i < half ? half : count - half;
        const frac = (idxInDir + 0.25) / perDir;
        const dist = 35 + frac * Math.max(100, sp.totalLen - 70);

        // Assign per-instance line colors (Line 1 blue vs Line 2 teal)
        for (let c = 0; c < 2; c++) {
          batch.cabAccent.setColorAt(tramIdx * 2 + c, accentCol);
          batch.cabStripe.setColorAt(tramIdx * 2 + c, stripeCol);
        }
        for (let m = 0; m < 3; m++) {
          batch.midAccent.setColorAt(tramIdx * 3 + m, accentCol);
          batch.midStripe.setColorAt(tramIdx * 3 + m, stripeCol);
        }

        const tram: TramInstance = {
          splineIdx: sIdx,
          dir,
          dist,
          speed: this.cruiseSpeed,
          dwellTimer: 0,
          lastStationIdx: -1,
          tramIdx,
        };
        this.trams.push(tram);
        this.positionTram(tram);
        tramIdx++;
      }
    }

    if (batch.cabAccent.instanceColor) batch.cabAccent.instanceColor.needsUpdate = true;
    if (batch.cabStripe.instanceColor) batch.cabStripe.instanceColor.needsUpdate = true;
    if (batch.midAccent.instanceColor) batch.midAccent.instanceColor.needsUpdate = true;
    if (batch.midStripe.instanceColor) batch.midStripe.instanceColor.needsUpdate = true;
    this.flushTramMatrices();
  }

  private flushTramMatrices(): void {
    const b = this.tramBatches;
    if (!b) return;
    b.cabShell.instanceMatrix.needsUpdate = true;
    b.cabAccent.instanceMatrix.needsUpdate = true;
    b.cabStripe.instanceMatrix.needsUpdate = true;
    b.cabGlass.instanceMatrix.needsUpdate = true;
    b.midShell.instanceMatrix.needsUpdate = true;
    b.midAccent.instanceMatrix.needsUpdate = true;
    b.midStripe.instanceMatrix.needsUpdate = true;
    b.midGlass.instanceMatrix.needsUpdate = true;
    b.bellows.instanceMatrix.needsUpdate = true;
    b.headlights.instanceMatrix.needsUpdate = true;
    b.taillights.instanceMatrix.needsUpdate = true;
  }

  private positionTram(tram: TramInstance): void {
    const batch = this.tramBatches;
    if (!batch) return;
    const sp = this.splines[tram.splineIdx];
    const ti = tram.tramIdx;
    const cabLightZ = MODULE_LENGTHS[4] * 0.5 + 0.32;

    for (let m = 0; m < 5; m++) {
      const d = tram.dist + tram.dir * MODULE_OFFSETS[m];
      this.sampleSplineAt(sp, d, this.tmpPos, this.tmpTan);
      const nx = -this.tmpTan.z;
      const nz = this.tmpTan.x;
      const trackOff = tram.dir * getTrackHalfSpacing(sp, d);
      const px = this.tmpPos.x + nx * trackOff;
      const py = this.tmpPos.y + 0.12;
      const pz = this.tmpPos.z + nz * trackOff;

      if (m === 0 || m === 4) {
        // Front cab (m=4) faces +dir; rear cab (m=0) faces -dir (180° flipped nose!)
        const fDir = m === 4 ? tram.dir : -tram.dir;
        const yaw = Math.atan2(this.tmpTan.x * fDir, this.tmpTan.z * fDir);
        const pitch = -Math.asin(THREE.MathUtils.clamp(this.tmpTan.y * fDir, -0.25, 0.25));
        this.tmpEuler.set(pitch, yaw, 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(1, 1, 1);
        this.tmpNext.set(px, py, pz);
        this.tmpMat.compose(this.tmpNext, this.tmpQuat, this.tmpScale);

        const cabSlot = ti * 2 + (m === 4 ? 1 : 0);
        batch.cabShell.setMatrixAt(cabSlot, this.tmpMat);
        batch.cabAccent.setMatrixAt(cabSlot, this.tmpMat);
        batch.cabStripe.setMatrixAt(cabSlot, this.tmpMat);
        batch.cabGlass.setMatrixAt(cabSlot, this.tmpMat);

        // Place headlight on front cab nose, taillight on rear cab nose
        this.tmpNext.set(0, 0.92, cabLightZ).applyMatrix4(this.tmpMat);
        this.tmpMat.compose(this.tmpNext, this.tmpQuat, this.tmpScale);
        if (m === 4) {
          batch.headlights.setMatrixAt(ti, this.tmpMat);
        } else {
          batch.taillights.setMatrixAt(ti, this.tmpMat);
        }
      } else {
        const fDir = tram.dir;
        const yaw = Math.atan2(this.tmpTan.x * fDir, this.tmpTan.z * fDir);
        const pitch = -Math.asin(THREE.MathUtils.clamp(this.tmpTan.y * fDir, -0.25, 0.25));
        this.tmpEuler.set(pitch, yaw, 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(1, 1, MODULE_LENGTHS[m] / MODULE_LENGTHS[2]);
        this.tmpNext.set(px, py, pz);
        this.tmpMat.compose(this.tmpNext, this.tmpQuat, this.tmpScale);

        const midSlot = ti * 3 + (m - 1);
        batch.midShell.setMatrixAt(midSlot, this.tmpMat);
        batch.midAccent.setMatrixAt(midSlot, this.tmpMat);
        batch.midStripe.setMatrixAt(midSlot, this.tmpMat);
        batch.midGlass.setMatrixAt(midSlot, this.tmpMat);
      }
    }

    this.tmpScale.set(1, 1, 1);
    for (let b = 0; b < 4; b++) {
      const d = tram.dist + tram.dir * BELLOWS_OFFSETS[b];
      this.sampleSplineAt(sp, d, this.tmpPos, this.tmpTan);
      const nx = -this.tmpTan.z;
      const nz = this.tmpTan.x;
      const trackOff = tram.dir * getTrackHalfSpacing(sp, d);
      const fDir = tram.dir;
      const yaw = Math.atan2(this.tmpTan.x * fDir, this.tmpTan.z * fDir);
      this.tmpEuler.set(0, yaw, 0, 'YXZ');
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpNext.set(this.tmpPos.x + nx * trackOff, this.tmpPos.y + 1.56, this.tmpPos.z + nz * trackOff);
      this.tmpMat.compose(this.tmpNext, this.tmpQuat, this.tmpScale);
      batch.bellows.setMatrixAt(ti * 4 + b, this.tmpMat);
    }
  }

  public update(dt: number, nightFactor: number): void {
    const safeDt = Math.min(0.1, Math.max(0, dt));

    for (const item of this.nightEmissiveMats) {
      item.mat.emissiveIntensity = THREE.MathUtils.lerp(item.day, item.night, nightFactor);
    }
    this.headlightMat.emissiveIntensity = THREE.MathUtils.lerp(1.3, 4.2, nightFactor);
    this.taillightMat.emissiveIntensity = THREE.MathUtils.lerp(1.2, 3.4, nightFactor);

    let movedAny = false;
    for (const tram of this.trams) {
      const sp = this.splines[tram.splineIdx];
      if (tram.dwellTimer > 0) {
        tram.dwellTimer -= safeDt;
        continue;
      }

      let targetSpeed = this.cruiseSpeed;
      for (let s = 0; s < sp.stationChainages.length; s++) {
        const sc = sp.stationChainages[s];
        const ahead = (sc - tram.dist) * tram.dir;
        if (ahead >= 0 && ahead < 42.0 && s !== tram.lastStationIdx) {
          if (ahead < 2.2) {
            tram.dwellTimer = this.dwellSec;
            tram.lastStationIdx = s;
            targetSpeed = 0;
            break;
          }
          targetSpeed = Math.max(2.6, (ahead / 42.0) * this.cruiseSpeed);
        }
      }

      tram.speed = THREE.MathUtils.lerp(tram.speed, targetSpeed, Math.min(1, safeDt * 3.2));
      tram.dist += tram.dir * tram.speed * safeDt;

      const minD = 24.0;
      const maxD = Math.max(minD + 10, sp.totalLen - 24.0);
      if (tram.dist >= maxD) {
        tram.dist = maxD;
        tram.dir = -1;
        tram.lastStationIdx = -1;
        tram.dwellTimer = 3.0;
      } else if (tram.dist <= minD) {
        tram.dist = minD;
        tram.dir = 1;
        tram.lastStationIdx = -1;
        tram.dwellTimer = 3.0;
      }

      this.positionTram(tram);
      movedAny = true;
    }

    if (movedAny) {
      this.flushTramMatrices();
    }
  }

  public pickStation(raycaster: THREE.Raycaster): BuildingRecord | null {
    const hits = raycaster.intersectObjects(this.stationPickMeshes, false);
    if (!hits.length) return null;
    return this.stationPickMeta.get(hits[0].object) ?? null;
  }
}
