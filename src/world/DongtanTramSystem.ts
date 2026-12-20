import * as THREE from 'three';
import tramSpecJson from '../../docs/dongtan_tram_and_station_exits_spec.json';
import type { BuildingRecord, TunnelRecord } from '../types/world';
import type { TerrainSystem } from './TerrainSampler';
import type { RoadAndWaterBuilder } from './RoadAndWaterBuilder';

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
  platformType: 'island' | 'side';
  isTransfer: boolean;
  notes?: string;
}

interface SampledSpline {
  line: RawTramLine;
  pts: THREE.Vector3[];
  cum: number[];
  totalLen: number;
  inTunnel: boolean[];
  stationChainages: number[];
}

interface TramInstance {
  splineIdx: number;
  /** Direction: +1 = forward along spline, -1 = reverse */
  dir: 1 | -1;
  /** Distance (m) along spline of tram center (TP module) */
  dist: number;
  speed: number;
  dwellTimer: number;
  lastStationIdx: number;
  trackOffset: number;
  /** 5 articulated Hyundai Rotem modules [MC1, F1, TP, F2, MC2] + 4 bellows joints */
  modules: THREE.Group[];
  bellows: THREE.Mesh[];
  headlightMeshes: THREE.Mesh[];
  taillightMeshes: THREE.Mesh[];
}

const MODULE_LENGTHS = [8.2, 5.8, 7.0, 5.8, 8.2] as const;
const ARTIC_GAP = 0.65;
const TRAM_WIDTH = 2.65;
const TRAM_HEIGHT = 3.55;
const TRACK_HALF_SPACING = 1.7; // 3.4m center-to-center between opposing double tracks
const RAIL_HALF_GAUGE = 0.7175; // 1.435m standard gauge

/** Signed offsets of each module center from the tram's center (TP module = 0) */
const MODULE_OFFSETS: number[] = (() => {
  const gap = ARTIC_GAP;
  const tpHalf = MODULE_LENGTHS[2] * 0.5;
  const f1Center = -(tpHalf + gap + MODULE_LENGTHS[1] * 0.5);
  const mc1Center = f1Center - (MODULE_LENGTHS[1] * 0.5 + gap + MODULE_LENGTHS[0] * 0.5);
  const f2Center = tpHalf + gap + MODULE_LENGTHS[3] * 0.5;
  const mc2Center = f2Center + (MODULE_LENGTHS[3] * 0.5 + gap + MODULE_LENGTHS[4] * 0.5);
  return [mc1Center, f1Center, 0, f2Center, mc2Center];
})();

/** Midpoint offsets between consecutive modules for dark rubber articulated bellows */
const BELLOWS_OFFSETS: number[] = [
  (MODULE_OFFSETS[0] + MODULE_LENGTHS[0] * 0.5 + MODULE_OFFSETS[1] - MODULE_LENGTHS[1] * 0.5) * 0.5,
  (MODULE_OFFSETS[1] + MODULE_LENGTHS[1] * 0.5 + MODULE_OFFSETS[2] - MODULE_LENGTHS[2] * 0.5) * 0.5,
  (MODULE_OFFSETS[2] + MODULE_LENGTHS[2] * 0.5 + MODULE_OFFSETS[3] - MODULE_LENGTHS[3] * 0.5) * 0.5,
  (MODULE_OFFSETS[3] + MODULE_LENGTHS[3] * 0.5 + MODULE_OFFSETS[4] - MODULE_LENGTHS[4] * 0.5) * 0.5,
];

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
    this.addRibbonQuad(aLx, yTop0, aLz, aRx, yTop0, aRz, bRx, yTop1, bRz, bLx, yTop1, bLz, color);
    this.addRibbonQuad(aRx, yBot0, aRz, bRx, yBot1, bRz, bRx, yTop1, bRz, aRx, yTop0, aRz, shade);
    this.addRibbonQuad(bLx, yBot1, bLz, aLx, yBot0, aLz, aLx, yTop0, aLz, bLx, yTop1, bLz, shade);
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

function makeStationSignTexture(code: string, nameKo: string, lineColor: string, isTransfer: boolean): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;

  // Dark brushed slate backing with crisp line-color band
  ctx.fillStyle = '#18202c';
  ctx.fillRect(0, 0, 512, 128);
  ctx.fillStyle = lineColor;
  ctx.fillRect(0, 0, 512, 18);
  ctx.fillRect(0, 110, 512, 18);

  // Station code pill
  ctx.fillStyle = lineColor;
  ctx.beginPath();
  ctx.roundRect(22, 34, 96, 60, 16);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 34px "Noto Sans KR", "Apple SD Gothic Neo", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(code, 70, 65);

  // Station Korean name
  ctx.textAlign = 'left';
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 42px "Noto Sans KR", "Apple SD Gothic Neo", sans-serif';
  ctx.fillText(nameKo, 138, 66);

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

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export class DongtanTramSystem {
  public readonly group = new THREE.Group();

  private readonly splines: SampledSpline[] = [];
  private readonly trams: TramInstance[] = [];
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

  constructor(
    private readonly terrain: TerrainSystem,
    private readonly roadsAndWater?: RoadAndWaterBuilder,
    private readonly tunnels: TunnelRecord[] = []
  ) {
    this.group.name = 'DongtanTramSystem';

    const spec = (tramSpecJson as any).tram;
    const rawLines = (spec?.lines ?? []) as RawTramLine[];
    const rawStations = (spec?.stations ?? []) as RawTramStation[];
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

    // 1. Sample tracks cleanly onto post-construction contour DEM / rendered road & bridge decks / tunnels
    for (const line of rawLines) {
      const sp = this.buildSampledSpline(line, rawStations);
      if (sp) this.splines.push(sp);
    }

    // 2. Build double-track twin steel rails, manicured grass-track beds (잔디궤도) & granite curbs
    this.buildTrackGeometry();

    // 3. Build all 21 official Dongtan 2 Tram Stations (정류장) with Korean nameplates & evening LEDs
    this.buildStations(rawStations, rawLines);

    // 4. Spawn 16 live animated 5-module articulated catenary-free Hyundai Rotem trams (8 per line)
    this.spawnTrams();
  }

  private sampleTunnelFloor(x: number, z: number): number | null {
    for (let i = 0; i < this.tunnels.length; i++) {
      const t = this.tunnels[i];
      if (t.pts.length < 2) continue;
      if (t.tunnelType === 'soundproof_arch') continue;
      for (let k = 0; k < t.pts.length - 1; k++) {
        const [ax, az] = t.pts[k];
        const [bx, bz] = t.pts[k + 1];
        const vx = bx - ax, vz = bz - az;
        const lSq = vx * vx + vz * vz;
        const u = lSq > 1e-4 ? Math.max(0, Math.min(1, ((x - ax) * vx + (z - az) * vz) / lSq)) : 0;
        const d = Math.hypot(x - (ax + vx * u), z - (az + vz * u));
        if (d <= t.width * 0.5 + 16.0) {
          return t.floorY;
        }
      }
    }
    return null;
  }

  private sampleTrackHeight(x: number, z: number): { y: number; inTunnel: boolean } {
    const tY = this.sampleTunnelFloor(x, z);
    if (tY !== null) {
      return { y: tY + 0.08, inTunnel: true };
    }
    const brY = this.roadsAndWater?.getRoadElevationAt(x, z, 11.0);
    if (brY !== null && brY !== undefined) {
      return { y: brY + 0.06, inTunnel: false };
    }
    return { y: this.terrain.getHeightAt(x, z) + 0.30, inTunnel: false };
  }

  private buildSampledSpline(line: RawTramLine, allStations: RawTramStation[]): SampledSpline | null {
    if (!line.pts || line.pts.length < 2) return null;

    // Resample polyline smoothly at ~6.0m intervals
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
    }

    // Clamp & gently smooth vertical transitions (especially into/out of 동탄숲 생태터널!)
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 1; i < pts.length - 1; i++) {
        if (inTunnel[i]) continue;
        // Clamp any spurious 1-point ridge jump near tunnel portals
        const avg = (pts[i - 1].y + pts[i + 1].y) * 0.5;
        if (inTunnel[i - 1] || inTunnel[i + 1] || Math.abs(pts[i].y - avg) > 3.5) {
          pts[i].y = avg;
        } else {
          pts[i].y = pts[i - 1].y * 0.22 + pts[i].y * 0.56 + pts[i + 1].y * 0.22;
        }
      }
    }

    // Map station chainages onto this spline
    const stationChainages: number[] = [];
    for (const st of allStations) {
      if (st.line !== line.lineNumber) continue;
      let bestD = Infinity;
      let bestC = st.chainageM;
      for (let i = 0; i < pts.length; i++) {
        const d = Math.hypot(pts[i].x - st.x, pts[i].z - st.z);
        if (d < bestD) {
          bestD = d;
          bestC = cum[i];
        }
      }
      stationChainages.push(bestC);
    }
    stationChainages.sort((a, b) => a - b);

    return { line, pts, cum, totalLen: total, inTunnel, stationChainages };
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

    const grassCol = new THREE.Color('#3b6a30');
    const sleeperCol = new THREE.Color('#6a6c70');
    const curbCol = new THREE.Color('#9fa2a6');
    const railSteel = new THREE.Color('#cfd6df');

    for (const sp of this.splines) {
      const n = sp.pts.length;
      const norms: [number, number][] = [];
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
        norms.push([-tz / tl, tx / tl]);
      }

      for (let i = 0; i < n - 1; i++) {
        if (sp.inTunnel[i] && sp.inTunnel[i + 1]) continue;
        const p0 = sp.pts[i];
        const p1 = sp.pts[i + 1];
        const [nx0, nz0] = norms[i];
        const [nx1, nz1] = norms[i + 1];

        // Manicured grass-track median bed (잔디궤도, 6.2m wide) + sleek granite curbs
        const bedHalfW = TRACK_HALF_SPACING + RAIL_HALF_GAUGE + 0.72;
        grassTrackBuilder.addSegmentPrism(
          p0.x, p0.z, p0.y - 0.14, p0.y + 0.02, nx0, nz0,
          p1.x, p1.z, p1.y - 0.14, p1.y + 0.02, nx1, nz1,
          bedHalfW, grassCol
        );
        for (const side of [-1, 1]) {
          const cOff = side * (bedHalfW + 0.12);
          curbBuilder.addSegmentPrism(
            p0.x + nx0 * cOff, p0.z + nz0 * cOff, p0.y - 0.16, p0.y + 0.09, nx0, nz0,
            p1.x + nx1 * cOff, p1.z + nz1 * cOff, p1.y - 0.16, p1.y + 0.09, nx1, nz1,
            0.13, curbCol
          );
        }

        // Subtle concrete rail plinth strip + twin gleaming steel standard-gauge rails per direction (4 rails total!)
        for (const trackSide of [-1, 1]) {
          const tcOff = trackSide * TRACK_HALF_SPACING;
          curbBuilder.addSegmentPrism(
            p0.x + nx0 * tcOff, p0.z + nz0 * tcOff, p0.y - 0.02, p0.y + 0.045, nx0, nz0,
            p1.x + nx1 * tcOff, p1.z + nz1 * tcOff, p1.y - 0.02, p1.y + 0.045, nx1, nz1,
            RAIL_HALF_GAUGE + 0.18, sleeperCol
          );
          for (const rSide of [-1, 1]) {
            const rOff = tcOff + rSide * RAIL_HALF_GAUGE;
            railBuilder.addSegmentPrism(
              p0.x + nx0 * rOff, p0.z + nz0 * rOff, p0.y + 0.04, p0.y + 0.115, nx0, nz0,
              p1.x + nx1 * rOff, p1.z + nz1 * rOff, p1.y + 0.04, p1.y + 0.115, nx1, nz1,
              0.045, railSteel
            );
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
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.25,
          metalness: 0.88,
        })
      );
      m.receiveShadow = true;
      m.name = 'DongtanTramSteelRails';
      this.group.add(m);
    }
  }

  private buildStations(rawStations: RawTramStation[], rawLines: RawTramLine[]): void {
    const lineByNum = new Map<number, RawTramLine>();
    for (const l of rawLines) lineByNum.set(l.lineNumber, l);

    const platformMat = new THREE.MeshStandardMaterial({ color: 0xb8bdc4, roughness: 0.78, metalness: 0.05 });
    const tactileMat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.72, metalness: 0.02 });
    const steelMat = new THREE.MeshStandardMaterial({ color: 0x333c48, roughness: 0.40, metalness: 0.65 });
    const canopyMat = new THREE.MeshStandardMaterial({ color: 0xe6ecf2, roughness: 0.35, metalness: 0.45 });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x8cc0da,
      transparent: true,
      opacity: 0.40,
      roughness: 0.08,
      metalness: 0.45,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const benchMat = new THREE.MeshStandardMaterial({ color: 0x9b6b43, roughness: 0.75 });
    const ledMat = new THREE.MeshStandardMaterial({
      color: 0xfff8e7,
      emissive: new THREE.Color('#fff2cc'),
      emissiveIntensity: 0.6,
      roughness: 0.2,
    });
    this.nightEmissiveMats.push({ mat: ledMat, day: 0.5, night: 2.8 });

    const bisMat = new THREE.MeshStandardMaterial({
      color: 0x60a5fa,
      emissive: new THREE.Color('#3b82f6'),
      emissiveIntensity: 1.0,
      roughness: 0.2,
    });
    this.nightEmissiveMats.push({ mat: bisMat, day: 0.9, night: 2.2 });

    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    for (const st of rawStations) {
      const lineInfo = lineByNum.get(st.line);
      const lineColorHex = lineInfo?.colorHex ?? (st.line === 1 ? '#0E5CA8' : '#00A39A');
      const lineAccentMat = new THREE.MeshStandardMaterial({ color: lineColorHex, roughness: 0.42, metalness: 0.35 });

      const h = this.sampleTrackHeight(st.x, st.z);
      const sg = new THREE.Group();
      sg.name = `TramStation_${st.code}_${st.nameKo}`;
      sg.position.set(st.x, h.y, st.z);
      // Orient station along track heading yaw (spec yaw = atan2(dz, dx))
      sg.rotation.y = Math.PI * 0.5 - st.yaw;

      const platLen = 38.0;
      const platW = st.platformType === 'island' ? 3.2 : 2.6;
      const offsets = st.platformType === 'island' ? [0] : [-3.9, 3.9];

      for (const xOff of offsets) {
        // Raised low-floor concrete boarding platform (0.35m above railhead, flush with tram floor!)
        const plat = new THREE.Mesh(new THREE.BoxGeometry(platW, 0.38, platLen), platformMat);
        plat.position.set(xOff, 0.19, 0);
        plat.castShadow = true;
        plat.receiveShadow = true;
        sg.add(plat);

        // Tactile yellow safety warning strips along boarding edges
        for (const edge of [-1, 1]) {
          const strip = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.02, platLen - 0.6), tactileMat);
          strip.position.set(xOff + edge * (platW * 0.5 - 0.25), 0.39, 0);
          sg.add(strip);
        }

        // Sleek cantilevered steel canopy posts (every 7.5m)
        const canopyLen = 28.0;
        for (let z = -canopyLen * 0.5 + 2.0; z <= canopyLen * 0.5 - 1.5; z += 6.0) {
          const post = new THREE.Mesh(new THREE.BoxGeometry(0.16, 3.25, 0.16), steelMat);
          post.position.set(xOff, 1.98, z);
          post.castShadow = true;
          sg.add(post);
        }

        // Modern gull-wing architectural canopy roof + warm LED soffit strip
        const roof = new THREE.Mesh(new THREE.BoxGeometry(platW + 0.8, 0.18, canopyLen), canopyMat);
        roof.position.set(xOff, 3.65, 0);
        roof.castShadow = true;
        roof.receiveShadow = true;
        sg.add(roof);

        const roofBand = new THREE.Mesh(new THREE.BoxGeometry(platW + 0.86, 0.16, canopyLen + 0.1), lineAccentMat);
        roofBand.position.set(xOff, 3.74, 0);
        sg.add(roofBand);

        const ledStrip = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.05, canopyLen - 1.5), ledMat);
        ledStrip.position.set(xOff, 3.54, 0);
        sg.add(ledStrip);

        // Transparent windbreak glass screens & wooden benches
        for (const zWin of [-6.0, 6.0]) {
          const glass = new THREE.Mesh(new THREE.BoxGeometry(0.06, 2.05, 5.2), glassMat);
          glass.position.set(xOff, 1.48, zWin);
          sg.add(glass);
          const bench = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.44, 3.4), benchMat);
          bench.position.set(xOff, 0.60, zWin);
          bench.castShadow = true;
          sg.add(bench);
        }

        // Glowing digital BIS arrival totem
        const totem = new THREE.Mesh(new THREE.BoxGeometry(0.42, 2.35, 0.24), steelMat);
        totem.position.set(xOff, 1.55, -13.0);
        sg.add(totem);
        const screen = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.72, 0.28), bisMat);
        screen.position.set(xOff, 2.02, -13.0);
        sg.add(screen);
      }

      // Crisp double-sided illuminated Korean station nameplate overhead fascia
      const signTex = makeStationSignTexture(st.code, st.nameKo, lineColorHex, st.isTransfer);
      const signMat = new THREE.MeshStandardMaterial({
        map: signTex,
        emissiveMap: signTex,
        emissive: new THREE.Color('#ffffff'),
        emissiveIntensity: 0.45,
        roughness: 0.35,
      });
      this.nightEmissiveMats.push({ mat: signMat, day: 0.35, night: 1.2 });

      const signX = st.platformType === 'island' ? 0 : 3.9;
      const signBoard = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.78, 3.6), signMat);
      signBoard.position.set(signX + (st.platformType === 'island' ? 1.55 : 0), 3.18, 0);
      sg.add(signBoard);
      if (st.platformType === 'island') {
        const signBoard2 = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.78, 3.6), signMat);
        signBoard2.position.set(-1.55, 3.18, 0);
        sg.add(signBoard2);
      }

      // Raycast pick hitbox for HUD inspector
      const hitbox = new THREE.Mesh(new THREE.BoxGeometry(st.platformType === 'island' ? 5.0 : 11.0, 4.4, platLen), hitMat);
      hitbox.position.set(0, 2.2, 0);
      sg.add(hitbox);
      this.stationPickMeshes.push(hitbox);
      this.stationPickMeta.set(hitbox, {
        id: 90000 + parseInt(st.code, 10) || 90000,
        cx: st.x,
        cz: st.z,
        baseY: h.y,
        height: 4.0,
        floors: 1,
        kind: 'public',
        brandId: 'dongtan_tram',
        name: `동탄트램 ${st.line}호선 ${st.nameKo} (${st.code})`,
        dongLabel: `${st.line}호선 정류장`,
        district: st.isTransfer ? '환승 정거장' : '동탄도시철도',
        isHero: st.isTransfer,
        footprint: [],
      });

      this.group.add(sg);
    }
  }

  private createArticulatedTram(line: RawTramLine): {
    modules: THREE.Group[];
    bellows: THREE.Mesh[];
    headlightMeshes: THREE.Mesh[];
    taillightMeshes: THREE.Mesh[];
  } {
    const bodyWhiteMat = new THREE.MeshStandardMaterial({ color: 0xf4f6f9, roughness: 0.24, metalness: 0.22 });
    const accentMat = new THREE.MeshStandardMaterial({ color: line.colorHex, roughness: 0.28, metalness: 0.28 });
    const stripeMat = new THREE.MeshStandardMaterial({ color: line.accentHex, roughness: 0.30, metalness: 0.20 });
    const glassBandMat = new THREE.MeshStandardMaterial({ color: 0x16202c, roughness: 0.08, metalness: 0.80 });
    const roofShroudMat = new THREE.MeshStandardMaterial({ color: 0xd8dee6, roughness: 0.42, metalness: 0.32 });
    const bellowsMat = new THREE.MeshStandardMaterial({ color: 0x262b33, roughness: 0.88, metalness: 0.08 });
    const bogieMat = new THREE.MeshStandardMaterial({ color: 0x1a1f27, roughness: 0.72, metalness: 0.35 });

    const modules: THREE.Group[] = [];
    const headlightMeshes: THREE.Mesh[] = [];
    const taillightMeshes: THREE.Mesh[] = [];

    for (let m = 0; m < 5; m++) {
      const mLen = MODULE_LENGTHS[m];
      const mg = new THREE.Group();
      const isFrontCab = m === 4; // +Z nose
      const isRearCab = m === 0; // -Z nose

      // Lower chassis skirt + bogie fairings (low-floor 0.35m entry!)
      const lower = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH, 1.05, mLen), bodyWhiteMat);
      lower.position.y = 0.72;
      lower.castShadow = true;
      lower.receiveShadow = true;
      mg.add(lower);

      // Bold line-color ribbon stripe along both flanks (Blue #0E5CA8 Line 1 / Teal #00A39A Line 2)
      const ribbon = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH + 0.04, 0.38, mLen + 0.02), accentMat);
      ribbon.position.y = 0.98;
      mg.add(ribbon);

      const accentLine = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH + 0.05, 0.10, mLen + 0.02), stripeMat);
      accentLine.position.y = 1.24;
      mg.add(accentLine);

      // Wrap-around dark panoramic low-floor glass window band
      const winLen = isFrontCab || isRearCab ? mLen - 0.65 : mLen - 0.18;
      const winZ = isFrontCab ? -0.25 : isRearCab ? 0.25 : 0;
      const win = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH + 0.02, 1.38, winLen), glassBandMat);
      win.position.set(0, 1.98, winZ);
      mg.add(win);

      // White upper window lintel & roof arch
      const upper = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.04, 0.56, mLen), bodyWhiteMat);
      upper.position.y = 2.94;
      upper.castShadow = true;
      mg.add(upper);

      // Sculpted catenary-free rooftop battery/supercapacitor shroud (ZERO pantograph/overhead wires!)
      const shroud = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.42, 0.36, mLen - 0.65), roofShroudMat);
      shroud.position.y = 3.36;
      mg.add(shroud);

      // Bogie undercarriage skirt recess
      const bogie = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.22, 0.28, mLen * 0.68), bogieMat);
      bogie.position.y = 0.24;
      mg.add(bogie);

      // Aerodynamic sloped front & rear Hyundai Rotem driver cabs with glowing LED headlights/taillights
      if (isFrontCab || isRearCab) {
        const sDir = isFrontCab ? 1 : -1;
        const noseGlass = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.16, 1.48, 0.52), glassBandMat);
        noseGlass.position.set(0, 1.94, sDir * (mLen * 0.5 - 0.06));
        noseGlass.rotation.x = sDir * -0.18;
        mg.add(noseGlass);

        const bumper = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.08, 0.72, 0.48), accentMat);
        bumper.position.set(0, 0.64, sDir * (mLen * 0.5 + 0.08));
        mg.add(bumper);

        // Twin LED headlight/taillight bars
        const lightBar = new THREE.Mesh(
          new THREE.BoxGeometry(TRAM_WIDTH - 0.52, 0.16, 0.12),
          isFrontCab ? this.headlightMat : this.taillightMat
        );
        lightBar.position.set(0, 0.92, sDir * (mLen * 0.5 + 0.32));
        mg.add(lightBar);
        if (isFrontCab) headlightMeshes.push(lightBar);
        else taillightMeshes.push(lightBar);
      }

      this.group.add(mg);
      modules.push(mg);
    }

    const bellows: THREE.Mesh[] = [];
    for (let b = 0; b < 4; b++) {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(TRAM_WIDTH - 0.24, 2.52, ARTIC_GAP + 0.16), bellowsMat);
      mesh.castShadow = true;
      this.group.add(mesh);
      bellows.push(mesh);
    }

    return { modules, bellows, headlightMeshes, taillightMeshes };
  }

  private spawnTrams(): void {
    for (let sIdx = 0; sIdx < this.splines.length; sIdx++) {
      const sp = this.splines[sIdx];
      const count = sp.line.tramCountRecommended || 8;
      const half = Math.max(1, Math.floor(count / 2));

      for (let i = 0; i < count; i++) {
        const dir: 1 | -1 = i < half ? 1 : -1;
        const idxInDir = i < half ? i : i - half;
        const perDir = i < half ? half : count - half;
        const frac = (idxInDir + 0.25) / perDir;
        const dist = 35 + frac * Math.max(100, sp.totalLen - 70);
        const pack = this.createArticulatedTram(sp.line);

        const tram: TramInstance = {
          splineIdx: sIdx,
          dir,
          dist,
          speed: this.cruiseSpeed,
          dwellTimer: 0,
          lastStationIdx: -1,
          trackOffset: dir === 1 ? TRACK_HALF_SPACING : -TRACK_HALF_SPACING,
          ...pack,
        };
        this.trams.push(tram);
        this.positionTram(tram);
      }
    }
  }

  private positionTram(tram: TramInstance): void {
    const sp = this.splines[tram.splineIdx];
    for (let m = 0; m < 5; m++) {
      const d = tram.dist + tram.dir * MODULE_OFFSETS[m];
      this.sampleSplineAt(sp, d, this.tmpPos, this.tmpTan);
      const nx = -this.tmpTan.z;
      const nz = this.tmpTan.x;
      const mg = tram.modules[m];
      mg.position.set(
        this.tmpPos.x + nx * tram.trackOffset,
        this.tmpPos.y + 0.12,
        this.tmpPos.z + nz * tram.trackOffset
      );
      const fDir = tram.dir;
      const yaw = Math.atan2(this.tmpTan.x * fDir, this.tmpTan.z * fDir);
      const pitch = -Math.asin(THREE.MathUtils.clamp(this.tmpTan.y * fDir, -0.25, 0.25));
      mg.rotation.set(pitch, yaw, 0, 'YXZ');
    }

    for (let b = 0; b < 4; b++) {
      const d = tram.dist + tram.dir * BELLOWS_OFFSETS[b];
      this.sampleSplineAt(sp, d, this.tmpPos, this.tmpTan);
      this.sampleSplineAt(sp, d + tram.dir * 0.5, this.tmpNext, this.tmpTan);
      const nx = -this.tmpTan.z;
      const nz = this.tmpTan.x;
      const bm = tram.bellows[b];
      bm.position.set(
        this.tmpPos.x + nx * tram.trackOffset,
        this.tmpPos.y + 1.56,
        this.tmpPos.z + nz * tram.trackOffset
      );
      const fDir = tram.dir;
      bm.rotation.y = Math.atan2(this.tmpTan.x * fDir, this.tmpTan.z * fDir);
    }
  }

  public update(dt: number, nightFactor: number): void {
    const safeDt = Math.min(0.1, Math.max(0, dt));

    // Update station evening LED glow & tram headlights/taillights
    for (const item of this.nightEmissiveMats) {
      item.mat.emissiveIntensity = THREE.MathUtils.lerp(item.day, item.night, nightFactor);
    }
    this.headlightMat.emissiveIntensity = THREE.MathUtils.lerp(1.3, 4.2, nightFactor);
    this.taillightMat.emissiveIntensity = THREE.MathUtils.lerp(1.2, 3.4, nightFactor);

    for (const tram of this.trams) {
      const sp = this.splines[tram.splineIdx];
      if (tram.dwellTimer > 0) {
        tram.dwellTimer -= safeDt;
        continue;
      }

      // Gentle deceleration near upcoming station, smooth dwell pause (6.5s)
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

      // Turn around cleanly at line termini
      const minD = 24.0;
      const maxD = Math.max(minD + 10, sp.totalLen - 24.0);
      if (tram.dist >= maxD) {
        tram.dist = maxD;
        tram.dir = -1;
        tram.trackOffset = -TRACK_HALF_SPACING;
        tram.lastStationIdx = -1;
        tram.dwellTimer = 3.0;
      } else if (tram.dist <= minD) {
        tram.dist = minD;
        tram.dir = 1;
        tram.trackOffset = TRACK_HALF_SPACING;
        tram.lastStationIdx = -1;
        tram.dwellTimer = 3.0;
      }

      this.positionTram(tram);
    }
  }

  public pickStation(raycaster: THREE.Raycaster): BuildingRecord | null {
    const hits = raycaster.intersectObjects(this.stationPickMeshes, false);
    if (!hits.length) return null;
    return this.stationPickMeta.get(hits[0].object) ?? null;
  }
}
