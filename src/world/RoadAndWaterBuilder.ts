import * as THREE from 'three';
import earcut from 'earcut';
import type {
  BridgeRecord,
  BusStopRecord,
  CrosswalkRecord,
  InfrastructureData,
  PolygonZoneRecord,
  RoadMedianType,
  RoadSegmentRecord,
  TrafficSignalRecord,
  TunnelPortal,
  TunnelRecord,
  UnifiedMedianRecord,
} from '../types/world';
import { computeTunnelApproachLen, type TerrainSystem } from './TerrainSampler';

export interface TrafficSpline {
  pts: THREE.Vector3[];
  cumulativeLen: number[];
  totalLen: number;
  laneOffset: number;
  speedLimit: number;
}

interface PortalApproachZone {
  x: number;
  z: number;
  outX: number;
  outZ: number;
  halfW: number;
  approachLen: number;
  floorY: number;
  groundY: number;
  endRampY: number;
}

interface BridgeRoadSpan {
  sx: number;
  sz: number;
  ex: number;
  ez: number;
  startY: number;
  endY: number;
  layer: number;
  overRoad: boolean;
  isOneWay?: boolean;
  isFoot?: boolean;
  pairedInnerSide?: 1 | -1;
  innerExpand?: number[];
  medianType?: RoadMedianType;
  pts?: [number, number][];
  deckYs?: number[];
}

interface RoadLiftProfile {
  startLift: number;
  endLift: number;
  segLift: number;
}

interface GroundVehSeg {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  halfW: number;
  layer: number;
}

interface VehicleBridgeSeg {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  tx: number;
  tz: number;
  halfW: number;
  cls: RoadSegmentRecord['cls'];
}

interface BridgeApproachRamp {
  x: number;
  z: number;
  outX: number;
  outZ: number;
  halfW: number;
  targetY: number;
  rimY: number;
  rampLen: number;
  isFoot: boolean;
}

interface LodChunk {
  box: THREE.Box3;
  meshes: THREE.Object3D[];
  shadowMeshes: THREE.Object3D[];
  cullDist: number;
  shadowDist: number;
}

/** Lightweight vertex-colored BufferGeometry accumulator for batched 3D infrastructure meshes */
class ColorMeshBuilder {
  private readonly pos: number[] = [];
  private readonly norm: number[] = [];
  private readonly col: number[] = [];
  private readonly idx: number[] = [];
  private vOff = 0;

  public addQuad(
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    dx: number, dy: number, dz: number,
    color: THREE.Color,
    nx?: number, ny?: number, nz?: number,
    doubleSided = false
  ): void {
    let fnx = nx ?? 0;
    let fny = ny ?? 0;
    let fnz = nz ?? 0;
    if (nx === undefined || ny === undefined || nz === undefined) {
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = dx - ax, e2y = dy - ay, e2z = dz - az;
      fnx = e1y * e2z - e1z * e2y;
      fny = e1z * e2x - e1x * e2z;
      fnz = e1x * e2y - e1y * e2x;
      const l = Math.hypot(fnx, fny, fnz) || 1;
      fnx /= l; fny /= l; fnz /= l;
    }

    const v0 = this.vOff;
    this.pos.push(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz);
    for (let i = 0; i < 4; i++) {
      this.norm.push(fnx, fny, fnz);
      this.col.push(color.r, color.g, color.b);
    }
    this.idx.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3);
    this.vOff += 4;

    if (doubleSided) {
      const v1 = this.vOff;
      this.pos.push(dx, dy, dz, cx, cy, cz, bx, by, bz, ax, ay, az);
      for (let i = 0; i < 4; i++) {
        this.norm.push(-fnx, -fny, -fnz);
        this.col.push(color.r, color.g, color.b);
      }
      this.idx.push(v1, v1 + 1, v1 + 2, v1, v1 + 2, v1 + 3);
      this.vOff += 4;
    }
  }

  /** Adds a full 6-face oriented box given center, orthogonal basis vectors (right, up, fwd), and dimensions (w, h, d) */
  public addOrientedBox(
    cx: number, cy: number, cz: number,
    rx: number, ry: number, rz: number,
    ux: number, uy: number, uz: number,
    fx: number, fy: number, fz: number,
    w: number, h: number, d: number,
    color: THREE.Color
  ): void {
    const hw = w * 0.5;
    const hh = h * 0.5;
    const hd = d * 0.5;

    const pt = (sx: number, sy: number, sz: number): [number, number, number] => [
      cx + rx * (sx * hw) + ux * (sy * hh) + fx * (sz * hd),
      cy + ry * (sx * hw) + uy * (sy * hh) + fy * (sz * hd),
      cz + rz * (sx * hw) + uz * (sy * hh) + fz * (sz * hd),
    ];

    const p000 = pt(-1, -1, -1);
    const p100 = pt(1, -1, -1);
    const p110 = pt(1, 1, -1);
    const p010 = pt(-1, 1, -1);
    const p001 = pt(-1, -1, 1);
    const p101 = pt(1, -1, 1);
    const p111 = pt(1, 1, 1);
    const p011 = pt(-1, 1, 1);

    const topCol = color.clone().multiplyScalar(1.06);
    const sideCol = color.clone().multiplyScalar(0.95);
    const botCol = color.clone().multiplyScalar(0.80);

    // +Y (top)
    this.addQuad(...p011, ...p111, ...p110, ...p010, topCol, ux, uy, uz);
    // -Y (bottom)
    this.addQuad(...p000, ...p100, ...p101, ...p001, botCol, -ux, -uy, -uz);
    // +Z (front)
    this.addQuad(...p001, ...p101, ...p111, ...p011, color, fx, fy, fz);
    // -Z (back)
    this.addQuad(...p100, ...p000, ...p010, ...p110, sideCol, -fx, -fy, -fz);
    // +X (right)
    this.addQuad(...p101, ...p100, ...p110, ...p111, sideCol, rx, ry, rz);
    // -X (left)
    this.addQuad(...p000, ...p001, ...p011, ...p010, sideCol, -rx, -ry, -rz);
  }

  /** Adds a vertical/axis-aligned-Y box rotated around Y by fwd=(fx, 0, fz) */
  public addYawBox(
    cx: number, cy: number, cz: number,
    w: number, h: number, d: number,
    fx: number, fz: number,
    color: THREE.Color
  ): void {
    const fl = Math.hypot(fx, fz) || 1;
    const nfx = fx / fl;
    const nfz = fz / fl;
    // Right perpendicular to (0,1,0) x fwd = (nfz, 0, -nfx)
    const rx = nfz;
    const rz = -nfx;
    this.addOrientedBox(cx, cy, cz, rx, 0, rz, 0, 1, 0, nfx, 0, nfz, w, h, d, color);
  }

  /** Adds a closed 6-face prism connecting two cross-section endpoints (x0,z0)->(x1,z1) with varying bottom/top Y */
  public addSlopedWallSegment(
    x0: number, z0: number, yBot0: number, yTop0: number,
    x1: number, z1: number, yBot1: number, yTop1: number,
    nx: number, nz: number,
    halfThick: number,
    color: THREE.Color
  ): void {
    const aLx = x0 - nx * halfThick, aLz = z0 - nz * halfThick;
    const aRx = x0 + nx * halfThick, aRz = z0 + nz * halfThick;
    const bLx = x1 - nx * halfThick, bLz = z1 - nz * halfThick;
    const bRx = x1 + nx * halfThick, bRz = z1 + nz * halfThick;

    const topC = color.clone().multiplyScalar(1.07);
    const shadeC = color.clone().multiplyScalar(0.91);

    // Top cap (+Y up: (+n) x (+t) = +u)
    this.addQuad(aLx, yTop0, aLz, aRx, yTop0, aRz, bRx, yTop1, bRz, bLx, yTop1, bLz, topC, 0, 1, 0);
    // Right side (+n)
    this.addQuad(aRx, yBot0, aRz, bRx, yBot1, bRz, bRx, yTop1, bRz, aRx, yTop0, aRz, color, nx, 0, nz);
    // Left side (-n)
    this.addQuad(bLx, yBot1, bLz, aLx, yBot0, aLz, aLx, yTop0, aLz, bLx, yTop1, bLz, shadeC, -nx, 0, -nz);
    // End caps
    const dx = x1 - x0, dz = z1 - z0;
    const dl = Math.hypot(dx, dz) || 1;
    const tx = dx / dl, tz = dz / dl;
    this.addQuad(aLx, yBot0, aLz, aRx, yBot0, aRz, aRx, yTop0, aRz, aLx, yTop0, aLz, shadeC, -tx, 0, -tz);
    this.addQuad(bRx, yBot1, bRz, bLx, yBot1, bLz, bLx, yTop1, bLz, bRx, yTop1, bRz, shadeC, tx, 0, tz);
  }

  /**
   * Adds a mitered curved beam segment connecting two cross-sections with per-endpoint averaged normals
   * (nx0, nz0) and (nx1, nz1) so curved bridge girders, parapets & footbridges have seamless joints with zero overhangs!
   */
  public addMiteredBeamSegment(
    x0: number, z0: number, yBot0: number, yTop0: number, nx0: number, nz0: number,
    x1: number, z1: number, yBot1: number, yTop1: number, nx1: number, nz1: number,
    halfThick: number,
    color: THREE.Color,
    capStart = false,
    capEnd = false
  ): void {
    const aLx = x0 - nx0 * halfThick, aLz = z0 - nz0 * halfThick;
    const aRx = x0 + nx0 * halfThick, aRz = z0 + nz0 * halfThick;
    const bLx = x1 - nx1 * halfThick, bLz = z1 - nz1 * halfThick;
    const bRx = x1 + nx1 * halfThick, bRz = z1 + nz1 * halfThick;

    const topC = color.clone().multiplyScalar(1.07);
    const botC = color.clone().multiplyScalar(0.82);
    const shadeC = color.clone().multiplyScalar(0.91);

    const dx = x1 - x0, dz = z1 - z0;
    const dl = Math.hypot(dx, dz) || 1;
    const tx = dx / dl, tz = dz / dl;
    const snx = -tz, snz = tx;

    // Top cap (+Y)
    this.addQuad(aLx, yTop0, aLz, aRx, yTop0, aRz, bRx, yTop1, bRz, bLx, yTop1, bLz, topC, 0, 1, 0);
    // Bottom soffit (-Y)
    this.addQuad(aRx, yBot0, aRz, aLx, yBot0, aLz, bLx, yBot1, bLz, bRx, yBot1, bRz, botC, 0, -1, 0);
    // Right side (+n)
    this.addQuad(aRx, yBot0, aRz, bRx, yBot1, bRz, bRx, yTop1, bRz, aRx, yTop0, aRz, color, snx, 0, snz);
    // Left side (-n)
    this.addQuad(bLx, yBot1, bLz, aLx, yBot0, aLz, aLx, yTop0, aLz, bLx, yTop1, bLz, shadeC, -snx, 0, -snz);
    if (capStart) {
      this.addQuad(aLx, yBot0, aLz, aRx, yBot0, aRz, aRx, yTop0, aRz, aLx, yTop0, aLz, shadeC, -tx, 0, -tz);
    }
    if (capEnd) {
      this.addQuad(bRx, yBot1, bRz, bLx, yBot1, bLz, bLx, yTop1, bLz, bRx, yTop1, bRz, shadeC, tx, 0, tz);
    }
  }

  public get isEmpty(): boolean {
    return this.idx.length === 0;
  }

  public toGeometry(): THREE.BufferGeometry {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(this.norm, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    geom.setIndex(this.idx);
    geom.computeBoundingSphere();
    return geom;
  }
}

/** Merges simple local BufferGeometries with optional vertex colors (for instanced street infrastructure) */
function mergeLocalParts(
  parts: Array<{ geom: THREE.BufferGeometry; color?: THREE.ColorRepresentation }>,
  withColors = false
): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const tmpC = new THREE.Color();

  for (const part of parts) {
    const g = part.geom.index ? part.geom.toNonIndexed() : part.geom;
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    const pos = g.getAttribute('position') as THREE.BufferAttribute;
    const norm = g.getAttribute('normal') as THREE.BufferAttribute;
    tmpC.set(part.color ?? 0xffffff);

    for (let i = 0; i < pos.count; i++) {
      positions.push(pos.getX(i), pos.getY(i), pos.getZ(i));
      normals.push(norm.getX(i), norm.getY(i), norm.getZ(i));
      if (withColors) colors.push(tmpC.r, tmpC.g, tmpC.b);
    }
    if (g !== part.geom) g.dispose();
    part.geom.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  if (withColors) out.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  out.computeBoundingSphere();
  return out;
}

function localBox(w: number, h: number, d: number, x: number, y: number, z: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(x, y, z);
  return g;
}

function localCyl(
  rTop: number, rBot: number, h: number, segs: number,
  x: number, y: number, z: number,
  rotZ = 0
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBot, h, segs);
  if (rotZ) g.rotateZ(rotZ);
  g.translate(x, y, z);
  return g;
}

export class RoadAndWaterBuilder {
  public readonly group = new THREE.Group();
  public readonly trafficSplines: TrafficSpline[] = [];
  public maxBridgeEndpointStep = 0;

  private readonly portalApproachZones: PortalApproachZone[] = [];
  private readonly portalApproachByKey = new Map<string, PortalApproachZone>();
  private readonly tunnelBoxSegs: Array<{
    ax: number;
    az: number;
    bx: number;
    bz: number;
    tx: number;
    tz: number;
    len: number;
    halfW: number;
    roofY: number;
  }> = [];
  private readonly bridgeRoadSpans: BridgeRoadSpan[] = [];
  private readonly bridgeApproachRamps: BridgeApproachRamp[] = [];
  private readonly internalBridgeJoints: Array<{ x: number; z: number; isFoot: boolean }> = [];
  private readonly roadLiftProfiles = new Map<RoadSegmentRecord, RoadLiftProfile>();
  private readonly demotedLayer0Roads = new Set<RoadSegmentRecord>();
  private readonly groundVehGrid = new Map<string, GroundVehSeg[]>();
  private readonly vehicleBridgeGrid = new Map<string, VehicleBridgeSeg[]>();
  private readonly waterPointCells = new Map<string, Array<{ x: number; z: number; y: number }>>();
  private readonly lodChunks: LodChunk[] = [];
  private readonly portalSignTexCache = new Map<string, THREE.CanvasTexture>();

  private static readonly LAYER_LIFT_M = 6.8;
  private static readonly RAMP_SLOPE = 6.8 / 150.0;
  private surfaceRoadLookup?: (x: number, z: number, maxDist?: number) => number | null;
  private bridgeRoadLookup?: (x: number, z: number, maxDist?: number) => number | null;
  private readonly renderedVehSegGrid = new Map<
    string,
    Array<{ ax: number; az: number; ay: number; bx: number; bz: number; by: number; tx: number; tz: number; halfW: number }>
  >();
  private readonly nightLightDummyTex = (() => {
    const t = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, THREE.RGBAFormat);
    t.needsUpdate = true;
    return t;
  })();
  private readonly nightLightUniforms = {
    uNightLightMap: { value: this.nightLightDummyTex },
    uNightLightBounds: { value: new THREE.Vector4(0, 0, 0.0001, 0.0001) },
    uNightLightIntensity: { value: 0 },
  };
  private readonly compiledNightShaders: Array<Record<string, THREE.IUniform>> = [];

  /** Connects the shared baked urban streetlight field across roads, crosswalks, pads, sidewalks, zones & embankments. */
  public setNightLightField(uniforms: {
    uNightLightMap: { value: THREE.DataTexture };
    uNightLightBounds: { value: THREE.Vector4 };
    uNightLightIntensity: { value: number };
  }): void {
    this.nightLightUniforms.uNightLightMap = uniforms.uNightLightMap;
    this.nightLightUniforms.uNightLightBounds = uniforms.uNightLightBounds;
    this.nightLightUniforms.uNightLightIntensity = uniforms.uNightLightIntensity;
    for (const s of this.compiledNightShaders) {
      s.uNightLightMap = uniforms.uNightLightMap;
      s.uNightLightBounds = uniforms.uNightLightBounds;
      s.uNightLightIntensity = uniforms.uNightLightIntensity;
    }
  }

  private attachNightLightField(
    mat: THREE.MeshStandardMaterial,
    cacheTag: string,
    rScale: number,
    gScale: number,
    bScale: number,
    baseLift: number
  ): void {
    const prevCompile = mat.onBeforeCompile;
    mat.customProgramCacheKey = () => `rwb_nl_${cacheTag}`;
    mat.onBeforeCompile = (shader, renderer) => {
      if (prevCompile) prevCompile(shader, renderer);
      shader.uniforms.uNightLightMap = this.nightLightUniforms.uNightLightMap;
      shader.uniforms.uNightLightBounds = this.nightLightUniforms.uNightLightBounds;
      shader.uniforms.uNightLightIntensity = this.nightLightUniforms.uNightLightIntensity;
      this.compiledNightShaders.push(shader.uniforms);

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vNlWorld;`
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
          vec4 nlWp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            nlWp = instanceMatrix * nlWp;
          #endif
          vNlWorld = (modelMatrix * nlWp).xyz;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform sampler2D uNightLightMap;
          uniform vec4 uNightLightBounds;
          uniform float uNightLightIntensity;
          varying vec3 vNlWorld;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          if (uNightLightIntensity > 0.001) {
            vec2 nlUv = vec2(
              (vNlWorld.x - uNightLightBounds.x) * uNightLightBounds.z,
              (vNlWorld.z - uNightLightBounds.y) * uNightLightBounds.w
            );
            if (nlUv.x >= 0.0 && nlUv.x <= 1.0 && nlUv.y >= 0.0 && nlUv.y <= 1.0) {
              vec3 nlPool = texture2D(uNightLightMap, nlUv).rgb;
              vec3 nlLight =
                nlPool.r * vec3(1.0, 0.78, 0.46) * ${rScale.toFixed(3)} +
                nlPool.g * vec3(1.0, 0.68, 0.34) * ${gScale.toFixed(3)} +
                nlPool.b * vec3(0.86, 0.92, 1.0) * ${bScale.toFixed(3)};
              totalEmissiveRadiance += nlLight * (diffuseColor.rgb + ${baseLift.toFixed(3)}) * uNightLightIntensity;
            }
          }`
        );
    };
  }

  /** Returns exact rendered road or bridge asphalt height (m) near (x, z) for tram rails & station platforms */
  public getRoadElevationAt(x: number, z: number, maxDist = 28.0): number | null {
    const brY = this.bridgeRoadLookup ? this.bridgeRoadLookup(x, z, maxDist) : null;
    if (brY !== null) return brY;
    return this.surfaceRoadLookup ? this.surfaceRoadLookup(x, z, maxDist) : null;
  }

  /**
   * True when (x, z, y) traveling along (tx, tz) lies inside an AT-GRADE crossing vehicle road
   * (angle > 30°, |y1 - y2| < 2.2m) — used to suppress bridge parapets, guardrails, raised tram grass beds,
   * and tram bridge walls from ever slashing across intersecting traffic lanes!
   */
  public isAtGradeCrossStreet(
    x: number,
    z: number,
    tx: number,
    tz: number,
    y: number,
    margin = 3.0
  ): boolean {
    const CELL = 20;
    const rad = margin + 15.0;
    const minCx = Math.floor((x - rad) / CELL);
    const maxCx = Math.floor((x + rad) / CELL);
    const minCz = Math.floor((z - rad) / CELL);
    const maxCz = Math.floor((z + rad) / CELL);
    const tLen = Math.hypot(tx, tz) || 1;
    const utx = tx / tLen;
    const utz = tz / tLen;

    for (let cz = minCz; cz <= maxCz; cz++) {
      for (let cx = minCx; cx <= maxCx; cx++) {
        const arr = this.renderedVehSegGrid.get(`${cx}_${cz}`);
        if (!arr) continue;
        for (let i = 0; i < arr.length; i++) {
          const s = arr[i];
          // Crossing angle > 30° (cos 30° ≈ 0.866)
          if (Math.abs(utx * s.tx + utz * s.tz) >= 0.866) continue;
          const vx = s.bx - s.ax;
          const vz = s.bz - s.az;
          const lSq = vx * vx + vz * vz;
          const u = lSq > 1e-6 ? Math.max(0, Math.min(1, ((x - s.ax) * vx + (z - s.az) * vz) / lSq)) : 0;
          const px = s.ax + vx * u;
          const pz = s.az + vz * u;
          const py = s.ay + (s.by - s.ay) * u;
          // At-grade only (ignore grade-separated viaducts & underpasses!)
          if (Math.abs(py - y) >= 2.2) continue;
          if (Math.hypot(x - px, z - pz) <= s.halfW + margin) {
            return true;
          }
        }
      }
    }
    return false;
  }

  private static readonly LAYER_Y: Record<RoadSegmentRecord['cls'], number> = {
    footway: 0.24,
    residential: 0.36,
    tertiary: 0.40,
    secondary: 0.44,
    primary: 0.48,
    trunk: 0.51,
    motorway: 0.54,
  };
  private chevronTex?: THREE.CanvasTexture;
  private lcsArrowTex?: THREE.CanvasTexture;

  private waterUniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.3).normalize() },
    uNightMix: { value: 0 },
  };

  // Animated emissive materials updated each frame
  private signalPhaseARedMat?: THREE.MeshStandardMaterial;
  private signalPhaseAGreenMat?: THREE.MeshStandardMaterial;
  private signalPhaseBRedMat?: THREE.MeshStandardMaterial;
  private signalPhaseBGreenMat?: THREE.MeshStandardMaterial;
  private busBisMat?: THREE.MeshStandardMaterial;
  private tunnelLedMat?: THREE.MeshStandardMaterial;
  private tunnelBlueArchMat?: THREE.MeshStandardMaterial;

  private readonly crosswalkCells = new Map<string, CrosswalkRecord[]>();

  constructor(
    zones: PolygonZoneRecord[],
    roads: RoadSegmentRecord[],
    crosswalks: CrosswalkRecord[],
    private readonly terrain: TerrainSystem,
    tunnels: TunnelRecord[] = [],
    infrastructure?: InfrastructureData,
    _unifiedMedians: UnifiedMedianRecord[] = []
  ) {
    this.group.name = 'RoadsWaterAndLandZones';
    this.indexCrosswalks(crosswalks);

    // 1. Index water surfaces, vehicle bridge footprints, crossing-safe tunnel portal approaches, bridge approach ramps & multi-level viaduct graph!
    this.buildWaterSurfaceIndex(zones);
    this.buildVehicleBridgeIndex(roads);
    this.registerPortalApproachZones(tunnels, roads);
    this.prepareBridgeApproachRamps(roads);
    this.solveMultiLevelRoadGraph(roads);

    // 2. Build zones & roads (Pass 1: surface roads + smooth S-curve viaduct ramps, Pass 2: 0.00m stitched flush river bridges & multi-level viaducts)
    this.buildLandZones(zones);
    this.buildRoadsAndSoundBarriers(roads);

    // 3. Snap tunnel approach ramps to final stitched bridge abutments, then build tunnels, bridges/viaducts & waterways
    this.snapPortalApproachesToBridges();
    this.buildTunnels(tunnels, roads);
    this.buildBridges(infrastructure?.bridges ?? []);
    this.buildWaterAndEmbankments(zones);
    this.buildCrosswalks(crosswalks);
    this.buildTrafficSignals(infrastructure?.trafficSignals ?? []);
    this.buildBusShelters(infrastructure?.busStops ?? []);
  }

  private indexCrosswalks(crosswalks: CrosswalkRecord[]): void {
    const CELL = 24;
    for (const cw of crosswalks) {
      const key = `${Math.floor(cw.x / CELL)}_${Math.floor(cw.z / CELL)}`;
      let arr = this.crosswalkCells.get(key);
      if (!arr) {
        arr = [];
        this.crosswalkCells.set(key, arr);
      }
      arr.push(cw);
    }
  }

  private isNearCrosswalk(x: number, z: number, extraPad = 2.5): boolean {
    const CELL = 24;
    const cx = Math.floor(x / CELL);
    const cz = Math.floor(z / CELL);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const arr = this.crosswalkCells.get(`${cx + dx}_${cz + dz}`);
        if (!arr) continue;
        for (let i = 0; i < arr.length; i++) {
          const cw = arr[i];
          const rad = Math.max(cw.width, cw.length) * 0.55 + extraPad;
          if (Math.hypot(x - cw.x, z - cw.z) <= rad) return true;
        }
      }
    }
    return false;
  }

  public update(
    elapsedSec: number,
    sunDir: THREE.Vector3,
    nightMix: number,
    cameraPos?: THREE.Vector3
  ): void {
    this.waterUniforms.uTime.value = elapsedSec;
    this.waterUniforms.uSunDir.value.copy(sunDir);
    this.waterUniforms.uNightMix.value = nightMix;

    // Gentle realistic Korean traffic signal phase cycling (16s cycle)
    const phase = Math.floor(elapsedSec / 8.0) % 2;
    const activeGlow = THREE.MathUtils.lerp(1.4, 3.8, nightMix);
    const dimGlow = 0.08;

    if (this.signalPhaseARedMat && this.signalPhaseAGreenMat) {
      this.signalPhaseAGreenMat.emissiveIntensity = phase === 0 ? activeGlow : dimGlow;
      this.signalPhaseARedMat.emissiveIntensity = phase === 1 ? activeGlow : dimGlow;
    }
    if (this.signalPhaseBRedMat && this.signalPhaseBGreenMat) {
      this.signalPhaseBGreenMat.emissiveIntensity = phase === 1 ? activeGlow : dimGlow;
      this.signalPhaseBRedMat.emissiveIntensity = phase === 0 ? activeGlow : dimGlow;
    }
    if (this.busBisMat) {
      this.busBisMat.emissiveIntensity = THREE.MathUtils.lerp(0.65, 2.4, nightMix);
    }
    if (this.tunnelLedMat) {
      this.tunnelLedMat.emissiveIntensity = THREE.MathUtils.lerp(1.6, 2.8, nightMix);
    }
    if (this.tunnelBlueArchMat) {
      this.tunnelBlueArchMat.emissiveIntensity = THREE.MathUtils.lerp(1.4, 2.6, nightMix);
    }

    if (cameraPos) {
      this.updateLod(cameraPos);
    }
  }

  /** Culls fine street furniture beyond the distance-blur cutoff (~1,300m) and disables out-of-frustum shadows (> 450–650m) */
  public updateLod(cameraPos: THREE.Vector3): void {
    for (let i = 0; i < this.lodChunks.length; i++) {
      const c = this.lodChunks[i];
      const dist = c.box.distanceToPoint(cameraPos);
      const vis = dist <= c.cullDist;
      const shd = vis && dist <= c.shadowDist;
      for (let m = 0; m < c.meshes.length; m++) {
        c.meshes[m].visible = vis;
      }
      for (let s = 0; s < c.shadowMeshes.length; s++) {
        c.shadowMeshes[s].castShadow = shd;
      }
    }
  }

  private portalKey(p: TunnelPortal): string {
    return `${Math.round(p.x * 10)}_${Math.round(p.z * 10)}`;
  }

  private buildWaterSurfaceIndex(zones: PolygonZoneRecord[]): void {
    const CELL = 32;
    for (const z of zones) {
      if (z.kind !== 'water' || !z.rings.length) continue;
      let flatIdx = 0;
      const hasVertY = Array.isArray(z.waterVertexY);
      for (const ring of z.rings) {
        for (const [wx, wz] of ring) {
          const wy =
            hasVertY && flatIdx < z.waterVertexY!.length
              ? z.waterVertexY![flatIdx]
              : typeof z.waterY === 'number'
                ? z.waterY
                : this.terrain.getHeightAt(wx, wz) + 0.85;
          flatIdx++;
          const key = `${Math.floor(wx / CELL)}_${Math.floor(wz / CELL)}`;
          let arr = this.waterPointCells.get(key);
          if (!arr) {
            arr = [];
            this.waterPointCells.set(key, arr);
          }
          arr.push({ x: wx, z: wz, y: wy });
        }
      }
    }
  }

  private getNearbyWaterY(x: number, z: number, maxDist = 18.0): number | null {
    const CELL = 32;
    const cx = Math.floor(x / CELL);
    const cz = Math.floor(z / CELL);
    let bestSq = maxDist * maxDist;
    let bestY: number | null = null;
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const list = this.waterPointCells.get(`${cx + dx}_${cz + dz}`);
        if (!list) continue;
        for (let i = 0; i < list.length; i++) {
          const p = list[i];
          const dSq = (p.x - x) * (p.x - x) + (p.z - z) * (p.z - z);
          if (dSq < bestSq) {
            bestSq = dSq;
            bestY = p.y;
          }
        }
      }
    }
    return bestY;
  }

  /** Indexes all non-tunnel vehicle bridge footprints so riverside trails crossing under them NEVER become slicing footbridges! */
  private buildVehicleBridgeIndex(roads: RoadSegmentRecord[]): void {
    const CELL = 32;
    for (const r of roads) {
      if (!r.isBridge || r.isTunnel || r.cls === 'footway' || r.pts.length < 2) continue;
      const halfW = r.width * 0.5;
      for (let i = 0; i < r.pts.length - 1; i++) {
        const [ax, az] = r.pts[i];
        const [bx, bz] = r.pts[i + 1];
        const len = Math.hypot(bx - ax, bz - az);
        if (len < 0.5) continue;
        const seg: VehicleBridgeSeg = {
          ax,
          az,
          bx,
          bz,
          tx: (bx - ax) / len,
          tz: (bz - az) / len,
          halfW,
          cls: r.cls,
        };
        const pad = halfW + 4.0;
        const minCx = Math.floor((Math.min(ax, bx) - pad) / CELL);
        const maxCx = Math.floor((Math.max(ax, bx) + pad) / CELL);
        const minCz = Math.floor((Math.min(az, bz) - pad) / CELL);
        const maxCz = Math.floor((Math.max(az, bz) + pad) / CELL);
        for (let cz = minCz; cz <= maxCz; cz++) {
          for (let cx = minCx; cx <= maxCx; cx++) {
            const key = `${cx}_${cz}`;
            let arr = this.vehicleBridgeGrid.get(key);
            if (!arr) {
              arr = [];
              this.vehicleBridgeGrid.set(key, arr);
            }
            arr.push(seg);
          }
        }
      }
    }
  }

  /** True if point (x, z) lies horizontally beneath any vehicle bridge deck */
  private isPointUnderVehicleBridge(x: number, z: number, pad = 2.0): boolean {
    const CELL = 32;
    const cx = Math.floor(x / CELL);
    const cz = Math.floor(z / CELL);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const arr = this.vehicleBridgeGrid.get(`${cx + dx}_${cz + dz}`);
        if (!arr) continue;
        for (let i = 0; i < arr.length; i++) {
          const s = arr[i];
          const vx = s.bx - s.ax, vz = s.bz - s.az;
          const lenSq = vx * vx + vz * vz;
          const t = lenSq > 1e-4 ? Math.max(0, Math.min(1, ((x - s.ax) * vx + (z - s.az) * vz) / lenSq)) : 0;
          const px = s.ax + vx * t;
          const pz = s.az + vz * t;
          const rad = s.halfW + pad;
          if ((x - px) * (x - px) + (z - pz) * (z - pz) <= rad * rad) return true;
        }
      }
    }
    return false;
  }

  /**
   * True if a footway polyline crosses transversely THROUGH a vehicle bridge carriageway
   * (e.g. a riverside bike trail passing underneath a highway bridge that was mistakenly tagged isBridge=true!).
   * Parallel flanking pedestrian footbridges beside a road bridge are NOT flagged (|dot| >= 0.85).
   */
  private footwayCrossesVehicleBridge(pts: [number, number][]): boolean {
    const CELL = 32;
    for (let i = 0; i < pts.length - 1; i++) {
      const [fx0, fz0] = pts[i];
      const [fx1, fz1] = pts[i + 1];
      const fl = Math.hypot(fx1 - fx0, fz1 - fz0);
      if (fl < 0.5) continue;
      const ftx = (fx1 - fx0) / fl;
      const ftz = (fz1 - fz0) / fl;

      const steps = Math.max(2, Math.ceil(fl / 6.0));
      for (let k = 0; k <= steps; k++) {
        const u = k / steps;
        const x = fx0 + (fx1 - fx0) * u;
        const z = fz0 + (fz1 - fz0) * u;
        const cx = Math.floor(x / CELL);
        const cz = Math.floor(z / CELL);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const arr = this.vehicleBridgeGrid.get(`${cx + dx}_${cz + dz}`);
            if (!arr) continue;
            for (let j = 0; j < arr.length; j++) {
              const s = arr[j];
              const vx = s.bx - s.ax, vz = s.bz - s.az;
              const lenSq = vx * vx + vz * vz;
              const t =
                lenSq > 1e-4
                  ? Math.max(0, Math.min(1, ((x - s.ax) * vx + (z - s.az) * vz) / lenSq))
                  : 0;
              const px = s.ax + vx * t;
              const pz = s.az + vz * t;
              const dist = Math.hypot(x - px, z - pz);
              const align = Math.abs(ftx * s.tx + ftz * s.tz);
              // Transverse crossing through vehicle bridge OR overlapping directly inside a major highway bridge deck
              if ((dist < s.halfW + 0.6 && align < 0.82) || (dist < s.halfW * 0.55 && (s.cls === 'motorway' || s.cls === 'trunk' || s.cls === 'primary'))) {
                return true;
              }
            }
          }
        }
      }
    }
    return false;
  }

  /**
   * Computes collinear rim-to-rim approach chords for over-water bridges crossing deepened -5m..-7.5m stream canyons
   * (on a 22.5m DEM grid): connects the flat top canyon rim (22m outward on bank 0) straight across the bridge
   * to the opposite top canyon rim (22m outward on bank 1) so boulevards stay 100% laser-flat with ZERO ski-jump
   * plunge into the deep channel AND ZERO camel-back hump!
   */
  private prepareBridgeApproachRamps(roads: RoadSegmentRecord[]): void {
    for (const r of roads) {
      if (!r.isBridge || r.isTunnel || r.underBridge || r.pts.length < 2) continue;
      // Round 18+: authoritative pre-carve civil elevations (`ptYs`) already encode dead-straight rim-to-rim chords!
      if (r.ptYs && r.ptYs.length === r.pts.length) continue;
      // Elevated multi-level viaducts & pedestrian overpasses (layer >= 1 / overRoad) lift cleanly above lower roads!
      if ((r.layer ?? 0) >= 1 || r.overRoad) continue;
      const isFoot = r.cls === 'footway';
      if (isFoot && this.footwayCrossesVehicleBridge(r.pts)) continue;
      const baseOff = RoadAndWaterBuilder.LAYER_Y[r.cls];
      const minWaterClear = isFoot
        ? 0.95
        : r.cls === 'motorway' || r.cls === 'trunk'
          ? 1.55
          : 1.15;
      const minRampLen = isFoot ? 18.0 : 24.0;
      const maxRampLen = isFoot ? 36.0 : 58.0;
      const p0 = r.pts[0];
      const p1 = r.pts[1];
      const pLast = r.pts[r.pts.length - 1];
      const pPrev = r.pts[r.pts.length - 2];

      let bridgeLen = 0;
      for (let i = 1; i < r.pts.length; i++) {
        bridgeLen += Math.hypot(r.pts[i][0] - r.pts[i - 1][0], r.pts[i][1] - r.pts[i - 1][1]);
      }

      const d0x = p0[0] - p1[0], d0z = p0[1] - p1[1];
      const d0l = Math.hypot(d0x, d0z) || 1;
      const out0X = d0x / d0l, out0Z = d0z / d0l;
      const d1x = pLast[0] - pPrev[0], d1z = pLast[1] - pPrev[1];
      const d1l = Math.hypot(d1x, d1z) || 1;
      const out1X = d1x / d1l, out1Z = d1z / d1l;

      const yTerr0 = this.terrain.getHeightAt(p0[0], p0[1]) + baseOff;
      const yTerr1 = this.terrain.getHeightAt(pLast[0], pLast[1]) + baseOff;
      const wY0 = this.getNearbyWaterY(p0[0], p0[1], 14.0);
      const wY1 = this.getNearbyWaterY(pLast[0], pLast[1], 14.0);
      if (wY0 === null && wY1 === null) continue;

      // Dynamically locate the true upper canyon rim (stopping once slope levels onto the flat plateau!)
      const findUpperRim = (sx: number, sz: number, ox: number, oz: number, baseH: number): { dist: number; y: number } => {
        let bestDist = minRampLen;
        let bestY = this.terrain.getHeightAt(sx + ox * minRampLen, sz + oz * minRampLen) + baseOff;
        let prevY = bestY;
        const step = 6.0;
        for (let d = minRampLen + step; d <= maxRampLen; d += step) {
          const hy = this.terrain.getHeightAt(sx + ox * d, sz + oz * d) + baseOff;
          // Stop once we climbed past the canyon wall and the slope flattened (< 2.5%) or turned down
          if (hy - prevY < step * 0.025 && prevY > baseH + 1.0) {
            break;
          }
          if (hy > bestY) {
            bestY = hy;
            bestDist = d;
          }
          prevY = hy;
        }
        return { dist: bestDist, y: bestY };
      };

      const rim0 = findUpperRim(p0[0], p0[1], out0X, out0Z, yTerr0);
      const rim1 = findUpperRim(pLast[0], pLast[1], out1X, out1Z, yTerr1);
      const rim0Y = rim0.y;
      const rim1Y = rim1.y;
      const totalSpan = Math.max(1.0, rim0.dist + bridgeLen + rim1.dist);

      // Collinear straight-line elevation at p0 & pLast along the rim0 -> rim1 chord!
      const chord0Y = THREE.MathUtils.lerp(rim0Y, rim1Y, rim0.dist / totalSpan);
      const chord1Y = THREE.MathUtils.lerp(rim0Y, rim1Y, (rim0.dist + bridgeLen) / totalSpan);

      const endpoints = [
        { ep: p0, outX: out0X, outZ: out0Z, yTerr: yTerr0, wY: wY0, rimY: rim0Y, chordY: chord0Y, rampLen: rim0.dist },
        { ep: pLast, outX: out1X, outZ: out1Z, yTerr: yTerr1, wY: wY1, rimY: rim1Y, chordY: chord1Y, rampLen: rim1.dist },
      ];

      for (const e of endpoints) {
        const minW = e.wY !== null ? e.wY + minWaterClear : -1e9;
        // Bridge across deepened canyon trough using exact collinear rim-to-rim chord (0 hump, 0 ski-jump dip!)
        const inCanyon = e.rimY > e.yTerr + 0.55;
        const targetY = inCanyon
          ? Math.max(e.yTerr, minW, e.chordY)
          : e.wY !== null
            ? Math.min(minW, Math.max(e.wY + 0.90, Math.max(e.yTerr, e.rimY) + 0.08))
            : e.yTerr;
        if (targetY > e.yTerr + 0.04) {
          this.bridgeApproachRamps.push({
            x: e.ep[0],
            z: e.ep[1],
            outX: e.outX,
            outZ: e.outZ,
            halfW: r.width * 0.5,
            targetY,
            rimY: Math.max(e.rimY, e.yTerr),
            rampLen: e.rampLen,
            isFoot,
          });
        }
      }
    }
  }

  private sampleBridgeApproachRamp(x: number, z: number, baseY: number, isFoot: boolean): number {
    let bestY = baseY;
    for (let i = 0; i < this.bridgeApproachRamps.length; i++) {
      const a = this.bridgeApproachRamps[i];
      if (a.isFoot !== isFoot) continue;
      const dx = x - a.x;
      const dz = z - a.z;
      const along = dx * a.outX + dz * a.outZ;
      if (along < -2.0 || along > a.rampLen) continue;
      const across = Math.abs(-dx * a.outZ + dz * a.outX);
      if (across > a.halfW + 3.8) continue;
      const u = THREE.MathUtils.clamp(along / a.rampLen, 0, 1);
      // Straight rim-to-abutment chord with smooth parabolic exit fillet onto the upper flat plateau (zero kink!)
      let chordY = THREE.MathUtils.lerp(a.targetY, a.rimY, u);
      if (u > 0.78) {
        const f = (u - 0.78) / 0.22;
        const targetBlend = THREE.MathUtils.lerp(a.targetY, a.rimY, 1.0 - 0.22 * (1.0 - f * 0.5) * (1.0 - f));
        chordY = THREE.MathUtils.lerp(chordY, targetBlend, f);
      }
      if (chordY > bestY) bestY = chordY;
    }
    return bestY;
  }

  /**
   * Exact split-grade elevation profile for 동부대로 × 동탄순환대로 (docs/dongbu_sunhwan_interchange_spec.md):
   * - 동탄순환대로 (X∈[130..455], Z∈[-1056..-1020]): ramps smoothly UP to Y_deck=6.95m over 영천지하차도 (X∈[265..310]).
   * - North frontage slip ramps (측도, X∈[260..318], Z∈[-1240..-1044], isLink): ramp smoothly UP to Y=6.95m flush with 동탄순환대로!
   */
  private sampleDongbuSunhwanOverpassY(x: number, z: number, baseY: number, isLink: boolean): number {
    const DECK_Y = 6.95;
    if (!isLink && z >= -1056 && z <= -1020 && x >= 130 && x <= 455) {
      let w = 0;
      if (x >= 265 && x <= 310) {
        w = 1.0;
      } else if (x < 265) {
        const t = THREE.MathUtils.clamp((x - 130) / (265 - 130), 0, 1);
        w = t * t * (3 - 2 * t);
      } else {
        const t = THREE.MathUtils.clamp((455 - x) / (455 - 310), 0, 1);
        w = t * t * (3 - 2 * t);
      }
      return Math.max(baseY, THREE.MathUtils.lerp(baseY, DECK_Y, w));
    }
    if (isLink && x >= 260 && x <= 318 && z >= -1240 && z <= -1026) {
      const t = THREE.MathUtils.clamp((z - -1240) / (-1046 - -1240), 0, 1);
      const w = t * t * (3 - 2 * t);
      return Math.max(baseY, THREE.MathUtils.lerp(baseY, DECK_Y, w));
    }
    return baseY;
  }

  private isInternalBridgeJoint(x: number, z: number, isFoot: boolean): boolean {
    for (let i = 0; i < this.internalBridgeJoints.length; i++) {
      const j = this.internalBridgeJoints[i];
      if (j.isFoot !== isFoot) continue;
      const dx = x - j.x;
      const dz = z - j.z;
      if (dx * dx + dz * dz <= 9.0) return true;
    }
    return false;
  }

  private isNearAnyBridgeApproach(x: number, z: number): boolean {
    for (let i = 0; i < this.bridgeApproachRamps.length; i++) {
      const a = this.bridgeApproachRamps[i];
      const dx = x - a.x;
      const dz = z - a.z;
      const r = a.rampLen + 6.0;
      if (dx * dx + dz * dz < r * r) return true;
    }
    return false;
  }

  private isNearAnyBridgeSpan(x: number, z: number, pad = 22.0): boolean {
    for (let i = 0; i < this.bridgeRoadSpans.length; i++) {
      const s = this.bridgeRoadSpans[i];
      const vx = s.ex - s.sx;
      const vz = s.ez - s.sz;
      const lenSq = vx * vx + vz * vz;
      const t = lenSq > 1e-4 ? Math.max(0, Math.min(1, ((x - s.sx) * vx + (z - s.sz) * vz) / lenSq)) : 0;
      const cx = s.sx + vx * t;
      const cz = s.sz + vz * t;
      const dx = x - cx;
      const dz = z - cz;
      if (dx * dx + dz * dz < pad * pad) return true;
    }
    return false;
  }

  /**
   * Connected Road-Graph 3D Vertical Profile Solver for multi-level elevated highways, overpasses & IC/JC flyovers!
   * - Keeps layer<=0 flush river bridges at 0.0m lift (preserving #77 0.000m river-bridge stitching).
   * - Elevates layer>=1 viaducts/flyovers to layer * 6.8m (+6.8m tier 1, +13.6m tier 2, +20.0m tier 3).
   * - Propagates smooth S-curve ramp climbs outward along aligned connected layer=0 approach roads / IC links
   *   so EVERY ground-to-viaduct and tier1-to-tier2 transition has 0.000m vertical step!
   * - Also indexes all layer=0 ground vehicle segments so viaduct piers automatically straddle lower road lanes.
   */
  private solveMultiLevelRoadGraph(roads: RoadSegmentRecord[]): void {
    const GRID_CELL = 32;
    const addGroundSeg = (ax: number, az: number, bx: number, bz: number, halfW: number, layer: number) => {
      const seg: GroundVehSeg = { ax, az, bx, bz, halfW, layer };
      const minCx = Math.floor((Math.min(ax, bx) - halfW) / GRID_CELL);
      const maxCx = Math.floor((Math.max(ax, bx) + halfW) / GRID_CELL);
      const minCz = Math.floor((Math.min(az, bz) - halfW) / GRID_CELL);
      const maxCz = Math.floor((Math.max(az, bz) + halfW) / GRID_CELL);
      for (let cz = minCz; cz <= maxCz; cz++) {
        for (let cx = minCx; cx <= maxCx; cx++) {
          const key = `${cx}_${cz}`;
          let arr = this.groundVehGrid.get(key);
          if (!arr) {
            arr = [];
            this.groundVehGrid.set(key, arr);
          }
          arr.push(seg);
        }
      }
    };

    const NODE_SNAP = 3.0;
    const nodePos: Array<[number, number]> = [];
    const nodeLift: number[] = [];
    const nodeElevDirs: Array<Array<[number, number]>> = [];
    const nodeHash = new Map<string, number[]>();

    const getOrCreateNode = (x: number, z: number): number => {
      const cx = Math.floor(x / NODE_SNAP);
      const cz = Math.floor(z / NODE_SNAP);
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const list = nodeHash.get(`${cx + dx}_${cz + dz}`);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const id = list[i];
            if (Math.hypot(nodePos[id][0] - x, nodePos[id][1] - z) <= NODE_SNAP) {
              return id;
            }
          }
        }
      }
      const id = nodePos.length;
      nodePos.push([x, z]);
      nodeLift.push(0);
      nodeElevDirs.push([]);
      const key = `${cx}_${cz}`;
      let list = nodeHash.get(key);
      if (!list) {
        list = [];
        nodeHash.set(key, list);
      }
      list.push(id);
      return id;
    };

    interface GraphEdge {
      road: RoadSegmentRecord;
      u: number;
      v: number;
      len: number;
      effLayer: number;
      segLift: number;
      dirStart: [number, number];
      dirEnd: [number, number];
      canPropagate: boolean;
    }

    // Helper: true if polyline A crosses or overlaps a lower-layer non-tunnel polyline B transversely (> 22 deg)
    const segsCross2D = (
      ax: number, az: number, bx: number, bz: number,
      cx: number, cz: number, dx: number, dz: number
    ): boolean => {
      const abx = bx - ax, abz = bz - az;
      const cdx = dx - cx, cdz = dz - cz;
      const abl = Math.hypot(abx, abz), cdl = Math.hypot(cdx, cdz);
      if (abl < 0.5 || cdl < 0.5) return false;
      // Ignore parallel/nearly-collinear adjacent lanes (|dot| > 0.93)
      if (Math.abs((abx * cdx + abz * cdz) / (abl * cdl)) > 0.93) return false;
      const denom = abx * cdz - abz * cdx;
      if (Math.abs(denom) < 1e-6) return false;
      const t = ((cx - ax) * cdz - (cz - az) * cdx) / denom;
      const u = ((cx - ax) * abz - (cz - az) * abx) / denom;
      return t >= -0.05 && t <= 1.05 && u >= -0.05 && u <= 1.05;
    };

    const edges: GraphEdge[] = [];
    const nodeIsPortal: boolean[] = [];

    for (const r of roads) {
      if (r.isTunnel || r.cls === 'footway' || r.pts.length < 2) continue;
      const effLayer = Math.max(0, r.layer ?? (r.overRoad ? 1 : 0));
      const segLift = effLayer >= 1 ? Math.min(20.0, effLayer * RoadAndWaterBuilder.LAYER_LIFT_M) : 0;

      const p0 = r.pts[0];
      const p1 = r.pts[1];
      const pLast = r.pts[r.pts.length - 1];
      const pPrev = r.pts[r.pts.length - 2];

      const u = getOrCreateNode(p0[0], p0[1]);
      const v = getOrCreateNode(pLast[0], pLast[1]);
      while (nodeIsPortal.length < nodePos.length) nodeIsPortal.push(false);
      if (this.isNearAnyPortal(p0[0], p0[1], 24)) nodeIsPortal[u] = true;
      if (this.isNearAnyPortal(pLast[0], pLast[1], 24)) nodeIsPortal[v] = true;

      let len = 0;
      for (let i = 1; i < r.pts.length; i++) {
        len += Math.hypot(r.pts[i][0] - r.pts[i - 1][0], r.pts[i][1] - r.pts[i - 1][1]);
      }

      const d0x = p1[0] - p0[0], d0z = p1[1] - p0[1];
      const d0l = Math.hypot(d0x, d0z) || 1;
      const dirStart: [number, number] = [d0x / d0l, d0z / d0l];

      const d1x = pLast[0] - pPrev[0], d1z = pLast[1] - pPrev[1];
      const d1l = Math.hypot(d1x, d1z) || 1;
      const dirEnd: [number, number] = [d1x / d1l, d1z / d1l];

      const canPropagate =
        effLayer === 0 &&
        !r.isBridge &&
        (Boolean(r.isLink) ||
          r.cls === 'motorway' ||
          r.cls === 'trunk' ||
          r.cls === 'primary' ||
          r.cls === 'secondary' ||
          r.cls === 'tertiary');

      edges.push({ road: r, u, v, len, effLayer, segLift, dirStart, dirEnd, canPropagate });
    }

    // Mark any node touching a box-tunnel endpoint directly as portal-pinned (cannot be hoisted in mid-air!)
    for (const r of roads) {
      if (!r.isTunnel || r.pts.length < 2) continue;
      for (const ep of [r.pts[0], r.pts[r.pts.length - 1]]) {
        const cx = Math.floor(ep[0] / NODE_SNAP);
        const cz = Math.floor(ep[1] / NODE_SNAP);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const list = nodeHash.get(`${cx + dx}_${cz + dz}`);
            if (!list) continue;
            for (let i = 0; i < list.length; i++) {
              const id = list[i];
              if (Math.hypot(nodePos[id][0] - ep[0], nodePos[id][1] - ep[1]) <= NODE_SNAP + 2.0) {
                nodeIsPortal[id] = true;
              }
            }
          }
        }
      }
    }

    // Validate connected components of layer>=1 roads: demote false-relative elevated components that cross ZERO
    // non-tunnel lower roads (e.g. Dongbu-daero Z=-1483..-1067 beside Yeongcheon Underpass — verified at-grade in Street View!)
    const elevEdgeIndices: number[] = [];
    const nodeToElevEdges = new Map<number, number[]>();
    for (let i = 0; i < edges.length; i++) {
      if (edges[i].effLayer >= 1) {
        elevEdgeIndices.push(i);
        for (const nid of [edges[i].u, edges[i].v]) {
          let arr = nodeToElevEdges.get(nid);
          if (!arr) { arr = []; nodeToElevEdges.set(nid, arr); }
          arr.push(i);
        }
      }
    }

    const visitedElev = new Set<number>();
    for (const startIdx of elevEdgeIndices) {
      if (visitedElev.has(startIdx)) continue;
      const comp: number[] = [];
      const queue: number[] = [startIdx];
      visitedElev.add(startIdx);
      while (queue.length) {
        const cur = queue.pop()!;
        comp.push(cur);
        const ce = edges[cur];
        for (const nid of [ce.u, ce.v]) {
          const adj = nodeToElevEdges.get(nid);
          if (!adj) continue;
          for (const nxt of adj) {
            if (!visitedElev.has(nxt)) {
              visitedElev.add(nxt);
              queue.push(nxt);
            }
          }
        }
      }

      // Check bounding box of component and test whether ANY edge in component crosses a lower non-tunnel vehicle road
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      let maxCompLayer = 1;
      for (const ei of comp) {
        const er = edges[ei].road;
        if (edges[ei].effLayer > maxCompLayer) maxCompLayer = edges[ei].effLayer;
        for (const [px, pz] of er.pts) {
          if (px < minX) minX = px; if (px > maxX) maxX = px;
          if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;
        }
      }
      let crossesLowerRoad = false;
      let crossesLayer1 = false;
      for (let j = 0; j < edges.length && !(crossesLowerRoad && (maxCompLayer < 2 || crossesLayer1)); j++) {
        const oe = edges[j];
        if (oe.effLayer >= maxCompLayer) continue;
        // Quick AABB rejection
        let oMinX = Infinity, oMaxX = -Infinity, oMinZ = Infinity, oMaxZ = -Infinity;
        for (const [px, pz] of oe.road.pts) {
          if (px < oMinX) oMinX = px; if (px > oMaxX) oMaxX = px;
          if (pz < oMinZ) oMinZ = pz; if (pz > oMaxZ) oMaxZ = pz;
        }
        if (oMaxX < minX - 4 || oMinX > maxX + 4 || oMaxZ < minZ - 4 || oMinZ > maxZ + 4) continue;

        for (const ei of comp) {
          const ce = edges[ei];
          if (oe.effLayer >= ce.effLayer) continue;
          // Skip segments sharing an endpoint with ce
          if (oe.u === ce.u || oe.u === ce.v || oe.v === ce.u || oe.v === ce.v) continue;
          const aPts = ce.road.pts;
          const bPts = oe.road.pts;
          for (let a = 0; a < aPts.length - 1; a++) {
            for (let b = 0; b < bPts.length - 1; b++) {
              if (segsCross2D(aPts[a][0], aPts[a][1], aPts[a + 1][0], aPts[a + 1][1], bPts[b][0], bPts[b][1], bPts[b + 1][0], bPts[b + 1][1])) {
                crossesLowerRoad = true;
                if (oe.effLayer >= 1) crossesLayer1 = true;
                break;
              }
            }
            if (crossesLowerRoad && (ce.effLayer < 2 || crossesLayer1)) break;
          }
        }
      }

      if (!crossesLowerRoad) {
        // False relative layer>=1 (no lower surface road crosses underneath!) -> demote cleanly to at-grade layer=0!
        for (const ei of comp) {
          edges[ei].effLayer = 0;
          edges[ei].segLift = 0;
          edges[ei].canPropagate = true;
          this.demotedLayer0Roads.add(edges[ei].road);
        }
      } else if (maxCompLayer >= 2 && !crossesLayer1) {
        // Layer=2 that only crosses ground layer=0 roads -> cap to realistic single-tier layer=1 (+6.8m) instead of excessive +13.6m!
        for (const ei of comp) {
          if (edges[ei].effLayer >= 2) {
            edges[ei].effLayer = 1;
            edges[ei].segLift = RoadAndWaterBuilder.LAYER_LIFT_M;
          }
        }
      }
    }

    // Seed nodeLift ONLY on surviving elevated edges (never hoisting a portal-pinned node into mid-air!)
    for (let i = 0; i < edges.length; i++) {
      const e = edges[i];
      if (e.effLayer >= 1) {
        if (!nodeIsPortal[e.u] && e.segLift > nodeLift[e.u]) {
          nodeLift[e.u] = e.segLift;
          nodeElevDirs[e.u].push(e.dirStart);
        }
        if (!nodeIsPortal[e.v] && e.segLift > nodeLift[e.v]) {
          nodeLift[e.v] = e.segLift;
          nodeElevDirs[e.v].push(e.dirEnd);
        }
      }
    }

    const isAlignedWithNode = (nodeId: number, dir: [number, number], isLink?: boolean): boolean => {
      if (isLink) return true;
      const dirs = nodeElevDirs[nodeId];
      if (!dirs.length) return true;
      for (let i = 0; i < dirs.length; i++) {
        if (Math.abs(dirs[i][0] * dir[0] + dirs[i][1] * dir[1]) > 0.42) return true;
      }
      return false;
    };

    // Iterative Dijkstra-style civil slope relaxation (12 passes, 5.67% grade = 120m smooth ramp per tier, stopping cleanly at tunnel portals!)
    const slope = RoadAndWaterBuilder.RAMP_SLOPE;
    for (let iter = 0; iter < 12; iter++) {
      let changed = false;
      for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        if (!e.canPropagate) continue;

        if (nodeLift[e.u] > 0.15 && !nodeIsPortal[e.v] && isAlignedWithNode(e.u, e.dirStart, e.road.isLink)) {
          const prop = Math.max(0, nodeLift[e.u] - e.len * slope);
          if (prop > nodeLift[e.v] + 0.05) {
            nodeLift[e.v] = prop;
            nodeElevDirs[e.v].push(e.dirEnd);
            changed = true;
          }
        }
        if (nodeLift[e.v] > 0.15 && !nodeIsPortal[e.u] && isAlignedWithNode(e.v, e.dirEnd, e.road.isLink)) {
          const prop = Math.max(0, nodeLift[e.v] - e.len * slope);
          if (prop > nodeLift[e.u] + 0.05) {
            nodeLift[e.u] = prop;
            nodeElevDirs[e.u].push(e.dirStart);
            changed = true;
          }
        }
      }
      if (!changed) break;
    }

    // Hard Invariant: ZERO chopped-off mid-air viaduct endpoints! Verify every elevated endpoint connects to either
    // another elevated edge OR an aligned propagating approach road; otherwise ramp that endpoint smoothly to 0.0m!
    const nodeHasApproach = new Uint8Array(nodePos.length);
    for (let i = 0; i < edges.length; i++) {
      const e = edges[i];
      if (e.effLayer >= 1) {
        nodeHasApproach[e.u]++;
        nodeHasApproach[e.v]++;
      } else if (e.canPropagate) {
        if (nodeLift[e.u] > 0.15 && isAlignedWithNode(e.u, e.dirStart, e.road.isLink)) nodeHasApproach[e.u]++;
        if (nodeLift[e.v] > 0.15 && isAlignedWithNode(e.v, e.dirEnd, e.road.isLink)) nodeHasApproach[e.v]++;
      }
    }

    // Store final per-road lift profile and index lower-level carriageways for Portal Straddle Bent detection.
    // Round 31 Single Source of Truth: roads with authoritative `ptYs` from build_world.py NEVER get double-lifted by roadLiftProfiles!
    for (let i = 0; i < edges.length; i++) {
      const e = edges[i];
      const hasAuthPtYs = Boolean(e.road.ptYs && e.road.ptYs.length === e.road.pts.length);
      if (e.effLayer >= 1) {
        if (!hasAuthPtYs) {
          const sLift = nodeIsPortal[e.u] || nodeHasApproach[e.u] < 2 ? 0 : Math.max(e.segLift, nodeLift[e.u]);
          const eLift = nodeIsPortal[e.v] || nodeHasApproach[e.v] < 2 ? 0 : Math.max(e.segLift, nodeLift[e.v]);
          this.roadLiftProfiles.set(e.road, {
            startLift: sLift,
            endLift: eLift,
            segLift: e.segLift,
          });
        }
        // Register layer=1 elevated carriageways too so layer=2+ piers straddle over them cleanly!
        for (let k = 0; k < e.road.pts.length - 1; k++) {
          addGroundSeg(
            e.road.pts[k][0],
            e.road.pts[k][1],
            e.road.pts[k + 1][0],
            e.road.pts[k + 1][1],
            e.road.width * 0.5,
            e.effLayer
          );
        }
      } else {
        let sLift = 0;
        let eLift = 0;
        if (!hasAuthPtYs && e.canPropagate) {
          sLift = !nodeIsPortal[e.u] && isAlignedWithNode(e.u, e.dirStart, e.road.isLink) ? nodeLift[e.u] : 0;
          eLift = !nodeIsPortal[e.v] && isAlignedWithNode(e.v, e.dirEnd, e.road.isLink) ? nodeLift[e.v] : 0;
          if (sLift > 0.1 || eLift > 0.1) {
            this.roadLiftProfiles.set(e.road, {
              startLift: sLift,
              endLift: eLift,
              segLift: 0,
            });
          }
        }
        // Only register true ground-level segments (not climbing ramps!) as layer=0 carriageways
        if (sLift < 1.5 && eLift < 1.5) {
          for (let k = 0; k < e.road.pts.length - 1; k++) {
            addGroundSeg(
              e.road.pts[k][0],
              e.road.pts[k][1],
              e.road.pts[k + 1][0],
              e.road.pts[k + 1][1],
              e.road.width * 0.5,
              0
            );
          }
        }
      }
    }
  }

  /** True if (x, z) falls on a lower-level vehicle road carriageway (triggers portal straddle bent pier!) */
  private isPointOnLowerVehicleRoad(x: number, z: number, extraPad = 1.6, maxLowerLayer = 0): boolean {
    const GRID_CELL = 32;
    const cx = Math.floor(x / GRID_CELL);
    const cz = Math.floor(z / GRID_CELL);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const list = this.groundVehGrid.get(`${cx + dx}_${cz + dz}`);
        if (!list) continue;
        for (let i = 0; i < list.length; i++) {
          const s = list[i];
          if (s.layer > maxLowerLayer) continue;
          const vx = s.bx - s.ax, vz = s.bz - s.az;
          const lenSq = vx * vx + vz * vz;
          const t =
            lenSq > 1e-4 ? Math.max(0, Math.min(1, ((x - s.ax) * vx + (z - s.az) * vz) / lenSq)) : 0;
          const px = s.ax + vx * t;
          const pz = s.az + vz * t;
          const rad = s.halfW + extraPad;
          const dSq = (x - px) * (x - px) + (z - pz) * (z - pz);
          if (dSq <= rad * rad) return true;
        }
      }
    }
    return false;
  }

  private snapPortalApproachesToBridges(): void {
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const rawEndX = pz.x + pz.outX * pz.approachLen;
      const rawEndZ = pz.z + pz.outZ * pz.approachLen;
      const brEnd = this.findNearbyBridgeEndpoint(rawEndX, rawEndZ, 26.0);
      if (brEnd) {
        const expectedY = pz.groundY + 0.44;
        if (Math.abs(brEnd.deckY - expectedY) <= 1.2) {
          pz.endRampY = THREE.MathUtils.clamp(brEnd.deckY, pz.groundY - 0.5, pz.groundY + 0.9);
        }
      }
    }
  }

  private findNearbyBridgeEndpoint(
    x: number,
    z: number,
    maxDist = 16.0
  ): { x: number; z: number; deckY: number } | null {
    let bestD = maxDist;
    let best: { x: number; z: number; deckY: number } | null = null;
    for (let i = 0; i < this.bridgeRoadSpans.length; i++) {
      const s = this.bridgeRoadSpans[i];
      if (s.isFoot) continue;
      const d0 = Math.hypot(s.sx - x, s.sz - z);
      if (d0 < bestD) {
        bestD = d0;
        best = { x: s.sx, z: s.sz, deckY: s.startY };
      }
      const d1 = Math.hypot(s.ex - x, s.ez - z);
      if (d1 < bestD) {
        bestD = d1;
        best = { x: s.ex, z: s.ez, deckY: s.endY };
      }
    }
    return best;
  }

  private matchBridgeRoadSpan(
    sx: number,
    sz: number,
    ex: number,
    ez: number
  ): {
    startY: number;
    endY: number;
    layer: number;
    overRoad: boolean;
    isOneWay?: boolean;
    outerBarrierSide: number;
    pairedInnerSide?: 1 | -1;
    innerExpand?: number[];
    medianType?: RoadMedianType;
    pts?: [number, number][];
    deckYs?: number[];
  } | null {
    let bestErr = 14.0;
    let best: {
      startY: number;
      endY: number;
      layer: number;
      overRoad: boolean;
      isOneWay?: boolean;
      outerBarrierSide: number;
      pairedInnerSide?: 1 | -1;
      innerExpand?: number[];
      medianType?: RoadMedianType;
      pts?: [number, number][];
      deckYs?: number[];
    } | null = null;
    for (let i = 0; i < this.bridgeRoadSpans.length; i++) {
      const s = this.bridgeRoadSpans[i];
      const errFwd = Math.hypot(s.sx - sx, s.sz - sz) + Math.hypot(s.ex - ex, s.ez - ez);
      if (errFwd < bestErr) {
        bestErr = errFwd;
        best = {
          startY: s.startY,
          endY: s.endY,
          layer: s.layer,
          overRoad: s.overRoad,
          isOneWay: s.isOneWay,
          outerBarrierSide: s.pairedInnerSide !== undefined ? -s.pairedInnerSide : 1,
          pairedInnerSide: s.pairedInnerSide,
          innerExpand: s.innerExpand,
          medianType: s.medianType,
          pts: s.pts,
          deckYs: s.deckYs,
        };
      }
      const errRev = Math.hypot(s.sx - ex, s.sz - ez) + Math.hypot(s.ex - sx, s.ez - sz);
      if (errRev < bestErr) {
        bestErr = errRev;
        const revInner = s.pairedInnerSide !== undefined ? (-s.pairedInnerSide as 1 | -1) : undefined;
        best = {
          startY: s.endY,
          endY: s.startY,
          layer: s.layer,
          overRoad: s.overRoad,
          isOneWay: s.isOneWay,
          outerBarrierSide: revInner !== undefined ? -revInner : -1,
          pairedInnerSide: revInner,
          innerExpand: s.innerExpand ? [...s.innerExpand].reverse() : undefined,
          medianType: s.medianType,
          pts: s.pts ? [...s.pts].reverse() : undefined,
          deckYs: s.deckYs ? [...s.deckYs].reverse() : undefined,
        };
      }
    }
    return best;
  }

  private registerPortalApproachZones(tunnels: TunnelRecord[], roads: RoadSegmentRecord[]): void {
    for (const t of tunnels) {
      if (t.pts.length < 2) continue;
      // Above-grade semicircular polycarbonate soundproof tunnels sit on surface roads — no sunken approach cut!
      if (t.tunnelType === 'soundproof_arch') continue;
      // Keep portal approach halfW strictly equal to carriageway half-width so parallel surface frontage roads (측도) are NEVER dragged down or clipped!
      const halfW = t.width * 0.5;
      const clr = t.clearanceHeight || (t.cls === 'motorway' ? 6.5 : 5.4);
      const tLenTotal = t.pts.reduce((acc, p, idx) => (idx === 0 ? 0 : acc + Math.hypot(p[0] - t.pts[idx - 1][0], p[1] - t.pts[idx - 1][1])), 0);
      let accL = 0;
      for (let i = 0; i < t.pts.length - 1; i++) {
        const ax = t.pts[i][0], az = t.pts[i][1];
        const bx = t.pts[i + 1][0], bz = t.pts[i + 1][1];
        const segL = Math.hypot(bx - ax, bz - az);
        if (segL < 1.0) continue;
        const midFrac = tLenTotal > 0.1 ? (accL + segL * 0.5) / tLenTotal : 0.5;
        const fy = THREE.MathUtils.lerp(t.startPortal.floorY, t.endPortal.floorY, midFrac);
        this.tunnelBoxSegs.push({
          ax,
          az,
          bx,
          bz,
          tx: (bx - ax) / segL,
          tz: (bz - az) / segL,
          len: segL,
          halfW: halfW + 0.85,
          roofY: fy + clr + 1.0,
        });
        accL += segL;
      }

      for (const p of [t.startPortal, t.endPortal]) {
        const outX = -Math.cos(p.yaw);
        const outZ = -Math.sin(p.yaw);
        let approachLen = Math.max(36.0, computeTunnelApproachLen(p.groundY, p.floorY, p, roads));
        // Extend smooth civil grade (~5.5%, 85m) when a box underpass feeds straight into a soundproof arch (e.g. 영천지하차도 -> 동부대로 방음터널!)
        const feedsArch = tunnels.some(
          (other) =>
            other.tunnelType === 'soundproof_arch' &&
            (Math.hypot(other.startPortal.x - p.x, other.startPortal.z - p.z) < 28.0 ||
              Math.hypot(other.endPortal.x - p.x, other.endPortal.z - p.z) < 28.0)
        );
        if (feedsArch) {
          approachLen = Math.max(approachLen, 85.0);
        }
        const rawEndX = p.x + outX * approachLen;
        const rawEndZ = p.z + outZ * approachLen;

        // Keep exact 36.0m U-trough length aligned with build_world.py's -36.0m road trim (zero clipped surface roads or white holes!)
        const brEnd = this.findNearbyBridgeEndpoint(rawEndX, rawEndZ, 16.0);
        let endRampY: number;
        if (brEnd && Math.abs(brEnd.deckY - (p.groundY + 0.44)) <= 1.2) {
          endRampY = THREE.MathUtils.clamp(brEnd.deckY, p.groundY - 0.5, p.groundY + 0.9);
        } else {
          endRampY = this.terrain.getHeightAt(rawEndX, rawEndZ) + 0.34;
          // Never allow a tunnel portal approach ending near a stream (e.g. 동탄터널 North Portal at 치동천) to drag a river bridge underwater!
          const nearW = this.getNearbyWaterY(rawEndX, rawEndZ, 26.0);
          if (nearW !== null) {
            const minClear = t.cls === 'motorway' || t.cls === 'trunk' ? 2.25 : 1.80;
            endRampY = Math.max(endRampY, nearW + minClear);
          }
        }
        // Keep TerrainSampler & DongtanLandZones portal cutout lengths 100% locked to RoadAndWaterBuilder (zero white abutment holes!)
        this.terrain.syncPortalCutLength(p.x, p.z, approachLen);

        const zone: PortalApproachZone = {
          x: p.x,
          z: p.z,
          outX,
          outZ,
          halfW,
          approachLen,
          floorY: p.floorY,
          groundY: p.groundY,
          endRampY,
        };
        this.portalApproachZones.push(zone);
        this.portalApproachByKey.set(this.portalKey(p), zone);
      }
    }
  }

  /** If a surface road point lies strictly inside a tunnel's own approach carriageway (NOT a parallel frontage road 측도!), blend height down to portal.floorY */
  private sampleRoadHeightWithPortalRamp(x: number, z: number, surfaceY: number, isLink = false): number {
    let bestY = surfaceY;
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const dx = x - pz.x;
      const dz = z - pz.z;
      const along = dx * pz.outX + dz * pz.outZ;
      if (along < -5.0 || along > pz.approachLen + 4.0) continue;
      const across = Math.abs(-dx * pz.outZ + dz * pz.outX);
      // Parallel surface frontage roads (측도, isLink=true) sit beside the retaining wall — never drag them into the sunken tunnel pit!
      const lateralCap = isLink ? Math.max(1.2, pz.halfW - 1.6) : Math.max(1.8, pz.halfW - 0.15);
      if (across > lateralCap) continue;

      const t = THREE.MathUtils.clamp(along / pz.approachLen, 0, 1);
      const smoothT = t * t * (3 - 2 * t);
      const rampY = THREE.MathUtils.lerp(pz.floorY + 0.04, pz.endRampY, smoothT);
      if (rampY < bestY) bestY = rampY;
    }
    return bestY;
  }

  /** True if a surface road quad lies strictly inside and aligned with a tunnel's own approach ramp (never clips parallel frontage roads 측도!) */
  private isAlignedInPortalApproach(x: number, z: number, tx: number, tz: number, isLink = false): boolean {
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const dx = x - pz.x;
      const dz = z - pz.z;
      const along = dx * pz.outX + dz * pz.outZ;
      if (along < -2.0 || along > pz.approachLen - 0.5) continue;
      const across = Math.abs(-dx * pz.outZ + dz * pz.outX);
      const lateralCap = isLink ? Math.max(1.2, pz.halfW - 1.6) : Math.max(1.8, pz.halfW - 0.15);
      if (across > lateralCap) continue;
      const align = Math.abs(tx * pz.outX + tz * pz.outZ);
      if (align > 0.68) return true;
    }
    return false;
  }

  /** True if a surface road shard sits inside an open tunnel U-trough mouth below groundY - 0.8m (never clips true overpasses!) */
  private isDepressedInPortalApproach(x: number, z: number, y: number): boolean {
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const dx = x - pz.x;
      const dz = z - pz.z;
      const along = dx * pz.outX + dz * pz.outZ;
      if (along < -2.0 || along > pz.approachLen - 0.5) continue;
      const across = Math.abs(-dx * pz.outZ + dz * pz.outX);
      if (across > pz.halfW + 0.5) continue;
      if (y < pz.groundY - 0.8) return true;
    }
    return false;
  }

  /** True if a co-aligned non-tunnel road/parapet/guardrail sits inside any tunnel box 0..L below roofY + 0.5m (keeps true overpasses!) */
  private isAlignedInTunnelBox(x: number, z: number, tx: number, tz: number, y: number): boolean {
    for (let i = 0; i < this.tunnelBoxSegs.length; i++) {
      const tb = this.tunnelBoxSegs[i];
      const align = Math.abs(tx * tb.tx + tz * tb.tz);
      if (align <= 0.68) continue;
      const dx = x - tb.ax;
      const dz = z - tb.az;
      const along = dx * tb.tx + dz * tb.tz;
      if (along < -1.0 || along > tb.len + 1.0) continue;
      const across = Math.abs(-dx * tb.tz + dz * tb.tx);
      if (across > tb.halfW) continue;
      if (y < tb.roofY + 0.5) return true;
    }
    return false;
  }

  private isNearAnyPortal(x: number, z: number, radius = 85.0): boolean {
    const rSq = radius * radius;
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const dx = x - pz.x;
      const dz = z - pz.z;
      if (dx * dx + dz * dz < rSq) return true;
    }
    return false;
  }

  /** Builds crisp 3D vector ground surfaces for Danji blocks (architectural granite paving), Parks, Schools, Pitches, Plazas & Layered Golf Courses */
  private buildLandZones(zones: PolygonZoneRecord[]): void {
    interface ZoneLayerBuf {
      name: string;
      pos: number[];
      col: number[];
      kindAttr: number[];
      idx: number[];
      vOff: number;
      renderOrder: number;
      polyOffset: number;
    }
    const layers: Record<string, ZoneLayerBuf> = {
      base: { name: 'DongtanLandZones', pos: [], col: [], kindAttr: [], idx: [], vOff: 0, renderOrder: 0, polyOffset: -1 },
      golf_fairway: { name: 'RivieraCCFairways', pos: [], col: [], kindAttr: [], idx: [], vOff: 0, renderOrder: 1, polyOffset: -2 },
      golf_bunker: { name: 'RivieraCCBunkers', pos: [], col: [], kindAttr: [], idx: [], vOff: 0, renderOrder: 2, polyOffset: -4 },
      golf_green: { name: 'RivieraCCGreens', pos: [], col: [], kindAttr: [], idx: [], vOff: 0, renderOrder: 3, polyOffset: -6 },
    };

    const hedgeBuilder = new ColorMeshBuilder();
    const golfFlagBuilder = new ColorMeshBuilder();
    let golfGreenCount = 0;

    // Coordinated with @tree-assets (#144, #155) & @verifier (#169): layered golf yOff + renderOrder + polygonOffset guarantees ZERO fairway-over-green Z-occlusion!
    const ZONE_STYLE: Record<string, { color: string; yOff: number; surfaceKind: number; layerKey: string }> = {
      commercial: { color: '#686b70', yOff: 0.05, surfaceKind: 0, layerKey: 'base' },
      school: { color: '#8f755b', yOff: 0.06, surfaceKind: 2, layerKey: 'base' },
      park: { color: '#456f32', yOff: 0.015, surfaceKind: 1, layerKey: 'base' },
      danji: { color: '#ffffff', yOff: 0.20, surfaceKind: 3, layerKey: 'base' },
      pitch: { color: '#2d7a47', yOff: 0.11, surfaceKind: 1, layerKey: 'base' },
      parking: { color: '#3b3f46', yOff: 0.055, surfaceKind: 4, layerKey: 'base' },
      golf_fairway: { color: '#3e7d34', yOff: 0.10, surfaceKind: 5, layerKey: 'golf_fairway' },
      golf_bunker: { color: '#e6d6b0', yOff: 0.18, surfaceKind: 7, layerKey: 'golf_bunker' },
      golf_green: { color: '#4ea840', yOff: 0.26, surfaceKind: 6, layerKey: 'golf_green' },
    };

    const tmpC = new THREE.Color();
    const hedgeGreen = new THREE.Color('#234621');
    const graniteCurb = new THREE.Color('#9a958c');
    const flagPoleWhite = new THREE.Color('#f4f6f8');
    const flagRed = new THREE.Color('#dc2626');
    const flagYellow = new THREE.Color('#eab308');

    for (const z of zones) {
      if (z.kind === 'water' || !z.rings.length) continue;
      const spec = ZONE_STYLE[z.kind];
      if (!spec) continue;
      const buf = layers[spec.layerKey];
      const isGolf = spec.layerKey !== 'base';
      const isDanji = z.kind === 'danji';
      const maxEdgeStep = isGolf ? 7.5 : isDanji ? 12.0 : 24.0;

      const flatCoords: number[] = [];
      const holeIndices: number[] = [];

      for (let r = 0; r < z.rings.length; r++) {
        const ring = z.rings[r];
        if (r > 0) holeIndices.push(flatCoords.length / 2);
        for (let i = 0; i < ring.length; i++) {
          const p0 = ring[i];
          const p1 = ring[(i + 1) % ring.length];
          const d = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
          const steps = Math.max(1, Math.min(16, Math.ceil(d / maxEdgeStep)));
          for (let s = 0; s < steps; s++) {
            const t = s / steps;
            flatCoords.push(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t);
          }
        }
      }

      if (flatCoords.length < 6) continue;
      const tris = earcut(flatCoords, holeIndices, 2);
      if (!tris.length) continue;

      tmpC.set(spec.color);
      const pushZoneVert = (wx: number, wz: number): number => {
        const wy = this.terrain.getHeightAt(wx, wz) + spec.yOff;
        buf.pos.push(wx, wy, wz);
        buf.kindAttr.push(spec.surfaceKind);
        const jitter = ((Math.sin(wx * 0.07 + wz * 0.05) + 1) * 0.5 - 0.5) * 0.025;
        buf.col.push(
          THREE.MathUtils.clamp(tmpC.r + jitter, 0, 1),
          THREE.MathUtils.clamp(tmpC.g + jitter, 0, 1),
          THREE.MathUtils.clamp(tmpC.b + jitter, 0, 1)
        );
        return buf.vOff++;
      };

      if (isDanji) {
        // Recursive 14m midpoint subdivision for danji base polygons so huge complexes (e.g. 시범호반 635×202m) hug VWorld DEM with zero terrain pokes!
        const emitDanjiTri = (
          ax: number, az: number,
          bx: number, bz: number,
          cx: number, cz: number,
          depth: number
        ): void => {
          const dab = Math.hypot(bx - ax, bz - az);
          const dbc = Math.hypot(cx - bx, cz - bz);
          const dca = Math.hypot(ax - cx, az - cz);
          const maxL = Math.max(dab, dbc, dca);
          if (maxL > 14.0 && depth < 5) {
            if (dab >= dbc && dab >= dca) {
              const mx = (ax + bx) * 0.5, mz = (az + bz) * 0.5;
              emitDanjiTri(ax, az, mx, mz, cx, cz, depth + 1);
              emitDanjiTri(mx, mz, bx, bz, cx, cz, depth + 1);
            } else if (dbc >= dca) {
              const mx = (bx + cx) * 0.5, mz = (bz + cz) * 0.5;
              emitDanjiTri(ax, az, bx, bz, mx, mz, depth + 1);
              emitDanjiTri(ax, az, mx, mz, cx, cz, depth + 1);
            } else {
              const mx = (cx + ax) * 0.5, mz = (cz + az) * 0.5;
              emitDanjiTri(ax, az, bx, bz, mx, mz, depth + 1);
              emitDanjiTri(mx, mz, bx, bz, cx, cz, depth + 1);
            }
            return;
          }
          const ia = pushZoneVert(ax, az);
          const ib = pushZoneVert(bx, bz);
          const ic = pushZoneVert(cx, cz);
          if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
            buf.idx.push(ia, ib, ic);
          } else {
            buf.idx.push(ia, ic, ib);
          }
        };
        for (let i = 0; i < tris.length; i += 3) {
          const ia = tris[i], ib = tris[i + 1], ic = tris[i + 2];
          emitDanjiTri(
            flatCoords[ia * 2], flatCoords[ia * 2 + 1],
            flatCoords[ib * 2], flatCoords[ib * 2 + 1],
            flatCoords[ic * 2], flatCoords[ic * 2 + 1],
            0
          );
        }
      } else {
        const numPts = flatCoords.length / 2;
        const baseV = buf.vOff;
        for (let i = 0; i < numPts; i++) {
          pushZoneVert(flatCoords[i * 2], flatCoords[i * 2 + 1]);
        }
        for (let i = 0; i < tris.length; i += 3) {
          const ia = tris[i], ib = tris[i + 1], ic = tris[i + 2];
          const ax = flatCoords[ia * 2], az = flatCoords[ia * 2 + 1];
          const bx = flatCoords[ib * 2], bz = flatCoords[ib * 2 + 1];
          const cx = flatCoords[ic * 2], cz = flatCoords[ic * 2 + 1];
          if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
            buf.idx.push(baseV + ia, baseV + ib, baseV + ic);
          } else {
            buf.idx.push(baseV + ia, baseV + ic, baseV + ib);
          }
        }
      }

      // 3D Championship Golf Flagstick (깃대 + red/yellow flag + white cup rim) at every Riviera CC putting green center!
      if ((z.kind as string) === 'golf_green' && z.rings[0].length >= 3) {
        const ring = z.rings[0];
        let sx = 0, sz = 0;
        for (let i = 0; i < ring.length; i++) {
          sx += ring[i][0];
          sz += ring[i][1];
        }
        const gx = sx / ring.length;
        const gz = sz / ring.length;
        const gy = this.terrain.getHeightAt(gx, gz) + spec.yOff;
        // White hole cup rim
        golfFlagBuilder.addYawBox(gx, gy + 0.02, gz, 0.24, 0.04, 0.24, 1, 0, flagPoleWhite);
        // Slender 2.65m white fiberglass flagstick
        golfFlagBuilder.addYawBox(gx, gy + 1.35, gz, 0.06, 2.70, 0.06, 1, 0, flagPoleWhite);
        // Crisp 3D fluttering golf pennant flag (alternating red & yellow across holes)
        const flagCol = golfGreenCount % 2 === 0 ? flagRed : flagYellow;
        const fAng = 0.45 + (golfGreenCount % 5) * 0.12;
        const fx = Math.cos(fAng), fz = Math.sin(fAng);
        golfFlagBuilder.addYawBox(
          gx + fx * 0.42,
          gy + 2.42,
          gz + fz * 0.42,
          0.04,
          0.48,
          0.84,
          fx,
          fz,
          flagCol
        );
        golfGreenCount++;
      }

      // Low granite-curbed perimeter hedges along Apartment Danji edges (leaving wide gateway openings)
      if (z.kind === 'danji') {
        const outer = z.rings[0];
        for (let i = 0; i < outer.length; i++) {
          const a = outer[i];
          const b = outer[(i + 1) % outer.length];
          const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
          if (len < 8.0) continue;
          const midX = (a[0] + b[0]) * 0.5;
          const midZ = (a[1] + b[1]) * 0.5;
          if (this.terrain.getWaterDistanceAt(midX, midZ) < 6.0) continue;

          const tx = (b[0] - a[0]) / len;
          const tz = (b[1] - a[1]) / len;
          const nx = -tz;
          const nz = tx;

          const segs: [number, number][] =
            len > 26.0
              ? [[1.8, len * 0.5 - 6.0], [len * 0.5 + 6.0, len - 1.8]]
              : [[1.2, len - 1.2]];

          for (const [s0, s1] of segs) {
            if (s1 - s0 < 3.5) continue;
            const x0 = a[0] + tx * s0, z0 = a[1] + tz * s0;
            const x1 = a[0] + tx * s1, z1 = a[1] + tz * s1;
            const y0 = this.terrain.getHeightAt(x0, z0);
            const y1 = this.terrain.getHeightAt(x1, z1);

            // Low granite curb base (0.32m)
            hedgeBuilder.addSlopedWallSegment(
              x0, z0, y0 - 0.15, y0 + 0.30,
              x1, z1, y1 - 0.15, y1 + 0.30,
              nx, nz, 0.52, graniteCurb
            );
            // Clipped boxwood hedge on top of curb
            hedgeBuilder.addSlopedWallSegment(
              x0, z0, y0 + 0.28, y0 + 0.85,
              x1, z1, y1 + 0.28, y1 + 0.85,
              nx, nz, 0.38, hedgeGreen
            );
          }
        }
      }
    }

    const portalCutU = this.terrain.getPortalCutUniforms();
    const applyZoneShader = (mat: THREE.MeshStandardMaterial) => {
      mat.onBeforeCompile = (shader) => {
        if (portalCutU) {
          shader.uniforms.uPortalCutTex = portalCutU.uPortalCutTex;
          shader.uniforms.uPortalCutCount = portalCutU.uPortalCutCount;
        }
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            `#include <common>
            attribute float aSurfaceKind;
            attribute float aNearPortal;
            varying vec3 vZoneWorld;
            varying float vSurfaceKind;
            varying float vZoneNearPortal;`
          )
          .replace(
            '#include <worldpos_vertex>',
            `#include <worldpos_vertex>
            vZoneWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;
            vSurfaceKind = aSurfaceKind;
            vZoneNearPortal = aNearPortal;`
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            ${portalCutU ? 'uniform sampler2D uPortalCutTex;\nuniform int uPortalCutCount;' : ''}
            varying vec3 vZoneWorld;
            varying float vSurfaceKind;
            varying float vZoneNearPortal;
            float zHash(vec2 p) {
              return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `
            ${
              portalCutU
                ? `if (vZoneNearPortal > 0.01 && uPortalCutCount > 0) {
              float invN = 1.0 / float(uPortalCutCount);
              for (int i = 0; i < 360; i++) {
                if (i >= uPortalCutCount) break;
                float u = (float(i) + 0.5) * invN;
                vec4 p0 = texture2D(uPortalCutTex, vec2(u, 0.25));
                vec4 p1 = texture2D(uPortalCutTex, vec2(u, 0.75));
                vec2 d = vZoneWorld.xz - p0.xy;
                float along = dot(d, p0.zw);
                if (along >= -1.8 && along <= p1.y) {
                  float across = abs(-d.x * p0.w + d.y * p0.z);
                  if (across <= p1.x + 0.45) {
                    discard;
                  }
                }
              }
            }`
                : ''
            }
            float dCam = length(cameraPosition - vZoneWorld);
            float fade = 1.0 - smoothstep(550.0, 1650.0, dCam);
            if (vSurfaceKind > 6.5) {
              // Sculpted Riviera CC golf sand bunker: bright warm-cream silica sand with subtle concentric rake ridges
              vec2 bp = vZoneWorld.xz;
              float rake = sin((bp.x * 0.85 + bp.y * 0.55) * 5.2) * 0.022 * fade;
              float grit = (zHash(floor(bp * 8.0)) - 0.5) * 0.030 * fade;
              vec3 warmSand = vec3(0.74, 0.65, 0.46);
              diffuseColor.rgb = clamp(warmSand + rake + grit, 0.0, 1.0);
            } else if (vSurfaceKind > 5.5) {
              // Velvety luminous Riviera CC putting green turf (fine close-cropped radial/micro-stripes)
              vec2 gp = vZoneWorld.xz;
              float microStripe = sin((gp.x * 0.7 - gp.y * 0.7) * 2.4) * 0.018;
              float microGrain = (zHash(floor(gp * 10.0)) - 0.5) * 0.015 * fade;
              vec3 greenLight = vec3(0.088, 0.285, 0.056);
              vec3 greenRich = vec3(0.068, 0.242, 0.045);
              diffuseColor.rgb = clamp(mix(greenRich, greenLight, 0.5 + microStripe * 16.0) + microGrain, 0.0, 1.0);
            } else if (vSurfaceKind > 4.5) {
              // Classic Riviera CC alternating diagonal mowed emerald-green fairway stripes (~5.5m wide bands!)
              vec2 fp = vZoneWorld.xz;
              float diag = (fp.x * 0.766 + fp.y * 0.643) / 5.5;
              float stripeBand = smoothstep(0.42, 0.58, abs(fract(diag) - 0.5) * 2.0);
              vec3 mowLight = vec3(0.092, 0.235, 0.052);
              vec3 mowDark = vec3(0.052, 0.165, 0.034);
              float grassTex = (zHash(floor(fp * 7.5)) - 0.5) * 0.018 * fade;
              diffuseColor.rgb = clamp(mix(mowDark, mowLight, stripeBand) + grassTex, 0.0, 1.0);
            } else if (vSurfaceKind > 3.5) {
              // Public surface parking lot (공영주차장): dark Korean asphalt + crisp white 2.5m x 5.0m painted parking stalls
              vec3 parkAsphalt = vec3(0.042, 0.045, 0.050);
              if (fade > 0.005) {
                vec2 pp = vZoneWorld.xz;
                float grain = (zHash(floor(pp * 10.0)) - 0.5) * 0.014;
                // Alternating 5m stall bays & 5.5m driving aisles (10.5m repeat)
                float aisleU = fract(pp.y / 10.5);
                float inBay = step(0.06, aisleU) * step(aisleU, 0.50);
                float stallX = fract(pp.x / 2.6);
                float stallLine = (1.0 - smoothstep(0.025, 0.055, min(stallX, 1.0 - stallX))) * inBay;
                float backLine = (1.0 - smoothstep(0.012, 0.026, abs(aisleU - 0.50)));
                float paint = max(stallLine, backLine) * 0.85 * fade;
                diffuseColor.rgb = mix(parkAsphalt + grain, vec3(0.60, 0.63, 0.66), paint);
              } else {
                diffuseColor.rgb = parkAsphalt;
              }
            } else if (vSurfaceKind > 2.5) {
              // Warm multi-tone Korean designer interlocking block tiles (디자인 보도블럭) for apartment danji courtyards
              // Calibrated linear-space sandstone-beige, terracotta-taupe clay brick, warm buff granite & dark slate accent bands
              vec3 farTileAvg = vec3(0.225, 0.190, 0.152);
              if (fade > 0.005) {
                vec2 p = vZoneWorld.xz;
                // Staggered running-bond rectangular Korean designer paver blocks (~0.70m x 0.35m)
                float rowIdx = floor(p.y * 2.85);
                float stagger = mod(rowIdx, 2.0) * 0.5;
                float colIdx = floor(p.x * 1.42 + stagger);
                vec2 cellUv = vec2(fract(p.x * 1.42 + stagger), fract(p.y * 2.85));

                // Architectural dark slate-granite accent band tiles every ~4.8m
                vec2 bandF = abs(fract(p * 0.21) - 0.5);
                float isAccentBand = step(min(bandF.x, bandF.y), 0.055);

                float rnd = zHash(vec2(colIdx, rowIdx));
                vec3 sandBeige = vec3(0.285, 0.240, 0.185);
                vec3 clayTaupe = vec3(0.235, 0.168, 0.122);
                vec3 warmBuff = vec3(0.215, 0.192, 0.162);
                vec3 slateAccent = vec3(0.105, 0.102, 0.098);

                vec3 tileCol = rnd < 0.44 ? sandBeige : (rnd < 0.76 ? clayTaupe : warmBuff);
                tileCol = mix(tileCol, slateAccent, isAccentBand);

                // Crisp dark mortar joints between interlocking blocks + natural stone micro-grain
                float edgeDist = min(min(cellUv.x, 1.0 - cellUv.x), min(cellUv.y, 1.0 - cellUv.y));
                float mortar = 1.0 - smoothstep(0.035, 0.085, edgeDist);
                float microG = (zHash(floor(p * 11.0)) - 0.5) * 0.022;
                vec3 detailedTile = clamp(tileCol * (1.0 - mortar * 0.38) + microG, 0.0, 1.0);
                diffuseColor.rgb = mix(farTileAvg, detailedTile, fade);
              } else {
                diffuseColor.rgb = farTileAvg;
              }
            } else if (fade > 0.005) {
              if (vSurfaceKind < 0.5) {
                // Granite flagstone / interlocking paver block grid for commercial plazas (linear-scaled)
                vec2 tileId = floor(vZoneWorld.xz * 0.72);
                vec2 tileUv = abs(fract(vZoneWorld.xz * 0.72) - 0.5);
                float grout = 1.0 - smoothstep(0.02, 0.055, min(tileUv.x, tileUv.y));
                float tileTone = (zHash(tileId) - 0.5) * 0.024;
                float fineGrain = (zHash(floor(vZoneWorld.xz * 9.0)) - 0.5) * 0.018;
                diffuseColor.rgb = clamp(diffuseColor.rgb + (tileTone + fineGrain - grout * 0.042) * fade, 0.0, 1.0);
              } else if (vSurfaceKind < 1.5) {
                // Natural park lawn / sports turf mowing stripe & grass grain (linear-scaled)
                float stripe = sin((vZoneWorld.x + vZoneWorld.z) * 0.75) * 0.012 * fade;
                float micro = (zHash(floor(vZoneWorld.xz * 7.0)) - 0.5) * 0.022 * fade;
                diffuseColor.rgb = clamp(diffuseColor.rgb + stripe + micro, 0.0, 1.0);
              } else {
                // Decomposed granite schoolyard grit
                float grit = (zHash(floor(vZoneWorld.xz * 8.0)) - 0.5) * 0.028 * fade;
                diffuseColor.rgb = clamp(diffuseColor.rgb + grit, 0.0, 1.0);
              }
            }
            `
          );
      };
    };

    for (const buf of Object.values(layers)) {
      if (!buf.idx.length) continue;
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(buf.pos, 3));
      geom.setAttribute('color', new THREE.Float32BufferAttribute(buf.col, 3));
      geom.setAttribute('aSurfaceKind', new THREE.Float32BufferAttribute(buf.kindAttr, 1));
      const zoneNearPortal = new Float32Array(buf.pos.length / 3);
      for (let vi = 0; vi < zoneNearPortal.length; vi++) {
        const vx = buf.pos[vi * 3];
        const vz = buf.pos[vi * 3 + 2];
        for (let p = 0; p < this.portalApproachZones.length; p++) {
          const pz = this.portalApproachZones[p];
          const dx = vx - (pz.x + pz.outX * pz.approachLen * 0.5);
          const dz = vz - (pz.z + pz.outZ * pz.approachLen * 0.5);
          if (dx * dx + dz * dz < 115 * 115) {
            zoneNearPortal[vi] = 1;
            break;
          }
        }
      }
      geom.setAttribute('aNearPortal', new THREE.Float32BufferAttribute(zoneNearPortal, 1));
      geom.setIndex(buf.idx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.88,
        metalness: 0.02,
        polygonOffset: true,
        polygonOffsetFactor: buf.polyOffset,
        polygonOffsetUnits: buf.polyOffset,
      });
      applyZoneShader(mat);
      this.attachNightLightField(mat, 'zone', 0.48, 0.42, 0.28, 0.065);

      const mesh = new THREE.Mesh(geom, mat);
      mesh.receiveShadow = true;
      mesh.renderOrder = buf.renderOrder;
      mesh.name = buf.name;
      this.group.add(mesh);
    }

    if (!hedgeBuilder.isEmpty) {
      const hMesh = new THREE.Mesh(
        hedgeBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 })
      );
      hMesh.castShadow = true;
      hMesh.receiveShadow = true;
      hMesh.name = 'DanjiPerimeterHedges';
      this.group.add(hMesh);
    }

    if (!golfFlagBuilder.isEmpty) {
      const gfMesh = new THREE.Mesh(
        golfFlagBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.15 })
      );
      gfMesh.castShadow = false;
      gfMesh.name = 'RivieraCCGolfFlagsticks';
      this.group.add(gfMesh);
    }
  }

  /**
   * Builds recessed carved water surfaces (using infra-data's carved waterVertexY / waterY so streams
   * ALWAYS sit below banks & bridges), 3D Korean stone revetment embankments (호안 석축),
   * riverside bike/jogging paths, and wooden observation decks (수변 데크)!
   */
  private buildWaterAndEmbankments(zones: PolygonZoneRecord[]): void {
    const waterPos: number[] = [];
    const waterIdx: number[] = [];
    let wVertOffset = 0;

    const stoneBuilder = new ColorMeshBuilder();
    const deckBuilder = new ColorMeshBuilder();
    const trailBuilder = new ColorMeshBuilder();

    const revetStoneA = new THREE.Color('#7c7870');
    const revetStoneB = new THREE.Color('#8e8980');
    const graniteCap = new THREE.Color('#a49f96');
    const timberDeck = new THREE.Color('#8a6142');
    const timberPost = new THREE.Color('#5a402c');
    const darkRail = new THREE.Color('#32373e');
    const bikeRedBrown = new THREE.Color('#7a5448');

    for (const z of zones) {
      if (z.kind !== 'water' || !z.rings.length) continue;

      const flatCoords: number[] = [];
      const holeIndices: number[] = [];
      for (let r = 0; r < z.rings.length; r++) {
        const ring = z.rings[r];
        if (r > 0) holeIndices.push(flatCoords.length / 2);
        for (const pt of ring) flatCoords.push(pt[0], pt[1]);
      }

      if (flatCoords.length < 6) continue;
      const tris = earcut(flatCoords, holeIndices, 2);
      if (!tris.length) continue;

      const numPts = flatCoords.length / 2;
      const hasVertexY = Array.isArray(z.waterVertexY) && z.waterVertexY.length === numPts;

      const computedY = new Float32Array(numPts);
      for (let i = 0; i < numPts; i++) {
        const wx = flatCoords[i * 2];
        const wz = flatCoords[i * 2 + 1];
        let wy: number;
        if (hasVertexY) {
          wy = z.waterVertexY![i];
        } else if (typeof z.waterY === 'number') {
          wy = z.waterY;
        } else {
          // Safe fallback: slightly above carved bed, clamped below nearby bank
          const bedH = this.terrain.getHeightAt(wx, wz);
          const bankMax = Math.max(
            this.terrain.getHeightAt(wx + 14, wz),
            this.terrain.getHeightAt(wx - 14, wz),
            this.terrain.getHeightAt(wx, wz + 14),
            this.terrain.getHeightAt(wx, wz - 14)
          );
          wy = Math.min(bedH + 0.85, bankMax - 0.65);
        }
        computedY[i] = wy;
        waterPos.push(wx, wy, wz);
      }

      for (let i = 0; i < tris.length; i += 3) {
        const ia = tris[i], ib = tris[i + 1], ic = tris[i + 2];
        const ax = flatCoords[ia * 2], az = flatCoords[ia * 2 + 1];
        const bx = flatCoords[ib * 2], bz = flatCoords[ib * 2 + 1];
        const cx = flatCoords[ic * 2], cz = flatCoords[ic * 2 + 1];
        if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
          waterIdx.push(wVertOffset + ia, wVertOffset + ib, wVertOffset + ic);
        } else {
          waterIdx.push(wVertOffset + ia, wVertOffset + ic, wVertOffset + ib);
        }
      }
      wVertOffset += numPts;

      // === 3D Stone Revetment Embankments (호안 석축), Riverside Trails & Wooden Decks ===
      const outer = z.rings[0];
      if (outer.length < 4) continue;
      const isMajorWaterway =
        z.waterKind === 'river' ||
        z.waterKind === 'lake' ||
        z.waterKind === 'stream' ||
        outer.length >= 16;
      if (!isMajorWaterway) continue;

      // Signed area in XZ (+X East, +Z South) to determine guaranteed outward normal
      let signedArea2 = 0;
      for (let i = 0; i < outer.length; i++) {
        const p0 = outer[i];
        const p1 = outer[(i + 1) % outer.length];
        signedArea2 += p0[0] * p1[1] - p1[0] * p0[1];
      }
      const windingSign = signedArea2 >= 0 ? 1 : -1;

      let accumEdgeDist = 0;
      let nextDeckDist = 42.0;

      for (let i = 0; i < outer.length; i++) {
        const a = outer[i];
        const b = outer[(i + 1) % outer.length];
        const dx = b[0] - a[0];
        const dz = b[1] - a[1];
        const segLen = Math.hypot(dx, dz);
        if (segLen < 1.5) continue;

        const tx = dx / segLen;
        const tz = dz / segLen;
        // Outward normal pointing from water into surrounding embankment
        const outX = tz * windingSign;
        const outZ = -tx * windingSign;

        const waY = computedY[i];
        const wbY = computedY[(i + 1) % outer.length];

        // Subdivide long shoreline edges so stone revetments hug the carved terrain cleanly
        const steps = Math.max(1, Math.min(8, Math.ceil(segLen / 18.0)));
        for (let s = 0; s < steps; s++) {
          const t0 = s / steps;
          const t1 = (s + 1) / steps;
          const x0 = a[0] + dx * t0, z0 = a[1] + dz * t0;
          const x1 = a[0] + dx * t1, z1 = a[1] + dz * t1;
          const wy0 = THREE.MathUtils.lerp(waY, wbY, t0);
          const wy1 = THREE.MathUtils.lerp(waY, wbY, t1);

          // Deep sloped stone revetment (호안 석축) scaling batter smoothly for deepened -5m..-7.5m stream channels!
          const probeH0 = this.terrain.getHeightAt(x0 + outX * 3.5, z0 + outZ * 3.5);
          const probeH1 = this.terrain.getHeightAt(x1 + outX * 3.5, z1 + outZ * 3.5);
          const bankRise = Math.max(probeH0 - wy0, probeH1 - wy1, 1.2);
          const bankDist = Math.min(5.2, 2.4 + Math.max(0, bankRise - 2.2) * 0.42);
          const bx0 = x0 + outX * bankDist, bz0 = z0 + outZ * bankDist;
          const bx1 = x1 + outX * bankDist, bz1 = z1 + outZ * bankDist;

          const topY0 = Math.max(this.terrain.getHeightAt(bx0, bz0) + 0.14, wy0 + 1.15);
          const topY1 = Math.max(this.terrain.getHeightAt(bx1, bz1) + 0.14, wy1 + 1.15);
          const toeY0 = wy0 - 1.50;
          const toeY1 = wy1 - 1.50;

          const stoneCol = (i + s) % 2 === 0 ? revetStoneA : revetStoneB;
          // Sloped stone revetment face facing water & sky (respecting polygon windingSign!)
          if (windingSign > 0) {
            stoneBuilder.addQuad(
              x0, toeY0, z0,
              x1, toeY1, z1,
              bx1, topY1, bz1,
              bx0, topY0, bz0,
              stoneCol
            );
          } else {
            stoneBuilder.addQuad(
              x1, toeY1, z1,
              x0, toeY0, z0,
              bx0, topY0, bz0,
              bx1, topY1, bz1,
              stoneCol
            );
          }

          // Top granite embankment coping curb (0.55m wide)
          const cx0 = bx0 + outX * 0.55, cz0 = bz0 + outZ * 0.55;
          const cx1 = bx1 + outX * 0.55, cz1 = bz1 + outZ * 0.55;
          if (windingSign > 0) {
            stoneBuilder.addQuad(
              bx0, topY0, bz0,
              bx1, topY1, bz1,
              cx1, topY1, cz1,
              cx0, topY0, cz0,
              graniteCap,
              0, 1, 0
            );
          } else {
            stoneBuilder.addQuad(
              bx1, topY1, bz1,
              bx0, topY0, bz0,
              cx0, topY0, cz0,
              cx1, topY1, cz1,
              graniteCap,
              0, 1, 0
            );
          }

          // Red-brown Korean riverside bike/jogging path along major rivers & lake (오산천, 치동천, 동탄호수)
          if (z.waterKind === 'river' || z.waterKind === 'lake') {
            const pIn0x = cx0 + outX * 0.35, pIn0z = cz0 + outZ * 0.35;
            const pIn1x = cx1 + outX * 0.35, pIn1z = cz1 + outZ * 0.35;
            const pOut0x = cx0 + outX * 2.55, pOut0z = cz0 + outZ * 2.55;
            const pOut1x = cx1 + outX * 2.55, pOut1z = cz1 + outZ * 2.55;
            const py0 = Math.max(this.terrain.getHeightAt(pOut0x, pOut0z) + 0.12, topY0 - 0.08);
            const py1 = Math.max(this.terrain.getHeightAt(pOut1x, pOut1z) + 0.12, topY1 - 0.08);
            if (windingSign > 0) {
              trailBuilder.addQuad(
                pIn0x, topY0 + 0.03, pIn0z,
                pIn1x, topY1 + 0.03, pIn1z,
                pOut1x, py1, pOut1z,
                pOut0x, py0, pOut0z,
                bikeRedBrown,
                0, 1, 0
              );
            } else {
              trailBuilder.addQuad(
                pIn1x, topY1 + 0.03, pIn1z,
                pIn0x, topY0 + 0.03, pIn0z,
                pOut0x, py0, pOut0z,
                pOut1x, py1, pOut1z,
                bikeRedBrown,
                0, 1, 0
              );
            }
          }
        }

        // Periodic warm wooden riverside observation decks (수변 데크 산책로) on major streams & lakes (kept clear of bridges!)
        accumEdgeDist += segLen;
        if (
          (z.waterKind === 'river' || z.waterKind === 'lake') &&
          accumEdgeDist >= nextDeckDist &&
          segLen >= 10.0
        ) {
          const midX = (a[0] + b[0]) * 0.5;
          const midZ = (a[1] + b[1]) * 0.5;
          if (this.isNearAnyBridgeSpan(midX, midZ, 24.0)) continue;
          nextDeckDist = accumEdgeDist + 85.0;
          const midWy = (waY + wbY) * 0.5;
          const deckLen = Math.min(18.0, segLen * 0.72);
          const deckDepth = 3.2;
          const rawBankTopY = Math.max(
            this.terrain.getHeightAt(midX + outX * 2.5, midZ + outZ * 2.5) + 0.2,
            midWy + 1.25
          );
          // Keep waterside observation decks seated comfortably along the lower riverside terrace on deep -5m..-7m channels
          const bankTopY = Math.min(rawBankTopY, midWy + 2.85);

          // Center deck overhanging slightly toward the water edge
          const dcx = midX + outX * 1.1;
          const dcz = midZ + outZ * 1.1;

          // Timber deck slab
          deckBuilder.addYawBox(dcx, bankTopY, dcz, deckDepth, 0.24, deckLen, tx, tz, timberDeck);

          // Timber support pilings descending deeply into the carved riverbed (-2.4m below waterline!)
          for (const fOff of [-deckLen * 0.42, 0, deckLen * 0.42]) {
            const px = midX - outX * 0.35 + tx * fOff;
            const pz = midZ - outZ * 0.35 + tz * fOff;
            const pileH = bankTopY - (midWy - 2.4);
            deckBuilder.addYawBox(px, midWy - 2.4 + pileH * 0.5, pz, 0.26, pileH, 0.26, tx, tz, timberPost);
          }

          // Water-facing safety railing (top bar + mid bar + vertical posts)
          const railX = midX - outX * 0.42;
          const railZ = midZ - outZ * 0.42;
          deckBuilder.addYawBox(railX, bankTopY + 1.02, railZ, 0.08, 0.08, deckLen, tx, tz, darkRail);
          deckBuilder.addYawBox(railX, bankTopY + 0.56, railZ, 0.06, 0.06, deckLen, tx, tz, darkRail);
          const postCount = Math.max(3, Math.floor(deckLen / 2.6) + 1);
          for (let p = 0; p < postCount; p++) {
            const u = (p / (postCount - 1) - 0.5) * deckLen;
            deckBuilder.addYawBox(
              railX + tx * u,
              bankTopY + 0.55,
              railZ + tz * u,
              0.08,
              1.02,
              0.08,
              tx,
              tz,
              darkRail
            );
          }
        }
      }
    }

    if (waterPos.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(waterPos, 3));
      geom.setIndex(waterIdx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      const waterMat = new THREE.MeshStandardMaterial({
        color: 0x174a67,
        roughness: 0.13,
        metalness: 0.68,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      });

      waterMat.onBeforeCompile = (shader) => {
        shader.uniforms.uTime = this.waterUniforms.uTime;
        shader.uniforms.uSunDir = this.waterUniforms.uSunDir;
        shader.uniforms.uNightMix = this.waterUniforms.uNightMix;

        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vWaterWorld;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvWaterWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );

        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            uniform float uTime;
            uniform vec3 uSunDir;
            uniform float uNightMix;
            varying vec3 vWaterWorld;`
          )
          .replace(
            '#include <normal_fragment_maps>',
            `#include <normal_fragment_maps>
            vec2 wp = vWaterWorld.xz;
            float w1 = sin(wp.x * 0.42 + uTime * 1.45) * cos(wp.y * 0.36 - uTime * 1.15);
            float w2 = sin((wp.x + wp.y) * 0.90 - uTime * 2.05);
            float w3 = cos((wp.x * 1.3 - wp.y * 0.8) + uTime * 1.7);
            vec3 ripple = normalize(vec3((w1 + w2 * 0.5 + w3 * 0.25) * 0.042, 1.0, (w2 - w1 * 0.5) * 0.042));
            vec3 nPerturb = normal + vec3(ripple.x, 0.0, ripple.z);
            normal = nPerturb / max(length(nPerturb), 1e-4);`
          )
          .replace(
            '#include <map_fragment>',
            `
            vec3 toCamW = cameraPosition - vWaterWorld;
            vec3 viewDirW = toCamW / max(length(toCamW), 1e-4);
            float fresnel = pow(max(1.0 - clamp(viewDirW.y, 0.0, 1.0), 1e-4), 3.2);
            vec3 deepWater = mix(vec3(0.015, 0.065, 0.095), vec3(0.005, 0.015, 0.035), uNightMix);
            vec3 skyRefl = mix(vec3(0.14, 0.27, 0.44), vec3(0.02, 0.045, 0.10), uNightMix);
            diffuseColor.rgb = mix(deepWater, skyRefl, clamp(fresnel * 0.75 + 0.12, 0.0, 0.90));
            `
          );
      };

      const waterMesh = new THREE.Mesh(geom, waterMat);
      waterMesh.receiveShadow = true;
      waterMesh.name = 'DongtanWater';
      this.group.add(waterMesh);
    }

    if (!stoneBuilder.isEmpty) {
      const stoneMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.90,
        metalness: 0.03,
      });
      // Procedural stacked river-stone ashlar course lines on embankments
      stoneMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vStoneW;')
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvStoneW = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vStoneW;')
          .replace(
            '#include <map_fragment>',
            `
            float camD = length(cameraPosition - vStoneW);
            float f = 1.0 - smoothstep(400.0, 1200.0, camD);
            if (f > 0.01) {
              float row = floor(vStoneW.y * 2.4);
              float hMortar = 1.0 - smoothstep(0.04, 0.10, abs(fract(vStoneW.y * 2.4) - 0.5));
              float vMortar = 1.0 - smoothstep(0.03, 0.08, abs(fract((vStoneW.x + vStoneW.z) * 0.9 + row * 0.43) - 0.5));
              float stoneVar = fract(sin(dot(vec2(floor((vStoneW.x + vStoneW.z) * 0.9 + row * 0.43), row), vec2(12.9898, 78.233))) * 43758.5453);
              diffuseColor.rgb = clamp(diffuseColor.rgb + ((stoneVar - 0.5) * 0.048 - max(hMortar, vMortar) * 0.055) * f, 0.0, 1.0);
            }
            `
          );
      };
      this.attachNightLightField(stoneMat, 'stone', 0.42, 0.38, 0.24, 0.055);
      const stoneMesh = new THREE.Mesh(stoneBuilder.toGeometry(), stoneMat);
      stoneMesh.castShadow = true;
      stoneMesh.receiveShadow = true;
      stoneMesh.name = 'RiverStoneRevetments';
      this.group.add(stoneMesh);
    }

    if (!trailBuilder.isEmpty) {
      const trailMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.86,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      });
      this.attachNightLightField(trailMat, 'trail', 0.48, 0.46, 0.26, 0.065);
      const trailMesh = new THREE.Mesh(trailBuilder.toGeometry(), trailMat);
      trailMesh.receiveShadow = true;
      trailMesh.name = 'RiversideTrails';
      this.group.add(trailMesh);
    }

    if (!deckBuilder.isEmpty) {
      const deckMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.78, metalness: 0.08 });
      this.attachNightLightField(deckMat, 'deck', 0.48, 0.46, 0.26, 0.065);
      const deckMesh = new THREE.Mesh(deckBuilder.toGeometry(), deckMat);
      deckMesh.castShadow = true;
      deckMesh.receiveShadow = true;
      deckMesh.name = 'RiversideWoodenDecks';
      this.group.add(deckMesh);
    }
  }

  /**
   * Builds REAL 3D Tunnels (경부고속도로 동탄터널 + 동부대로 지하차도 + expressway/arterial tunnels):
   * - Recessed concrete U-trough approach ramps with retaining walls, daylight louvers & translucent sound barriers
   * - Architectural concrete portal facades with Korean green/blue tunnel nameboards, yellow/black chevrons & LCS arrows
   * - Full interior 3D tunnel tubes with concrete fireproof lining, safety walkways, ceiling LED strips,
   *   sky-blue anti-drowsiness light arches, ceiling jet fans & green emergency exit signs
   * - Live traffic splines routed through the portals & interior tubes!
   */
  private buildTunnels(tunnels: TunnelRecord[], roads: RoadSegmentRecord[]): void {
    if (!tunnels.length) return;

    const tunnelGroup = new THREE.Group();
    tunnelGroup.name = 'Dongtan3DTunnels';

    const concreteBuilder = new ColorMeshBuilder();
    const asphaltBuilder = new ColorMeshBuilder();
    const ledWhiteBuilder = new ColorMeshBuilder();
    const ledBlueArchBuilder = new ColorMeshBuilder();
    const ledGreenExitBuilder = new ColorMeshBuilder();
    const glassBarrierBuilder = new ColorMeshBuilder();

    const portalConcrete = new THREE.Color('#928f88');
    const wingWallConcrete = new THREE.Color('#827f78');
    const retainWallConcrete = new THREE.Color('#787670');
    const fireproofUpper = new THREE.Color('#aeb3b8');
    const dadoLower = new THREE.Color('#4a4f55');
    const ceilingVault = new THREE.Color('#5a5f66');
    const outerShellCol = new THREE.Color('#34383e');
    const walkwayCol = new THREE.Color('#888c92');
    const curbYellow = new THREE.Color('#d8a91e');
    const tunnelAsphalt = new THREE.Color('#23262c');
    const laneWhite = new THREE.Color('#d0d6dc');
    const laneYellow = new THREE.Color('#e2ad24');
    const steelDark = new THREE.Color('#424852');
    const glassBlueGrey = new THREE.Color('#6a93aa');
    const ledWhiteCol = new THREE.Color('#eaf4ff');
    const ledBlueCol = new THREE.Color('#38bdf8');
    const ledGreenCol = new THREE.Color('#22c55e');

    // Shared portal sign textures (yellow/black chevrons & green LCS lane arrows)
    const chevronTex = this.getChevronTexture();
    const lcsTex = this.getLcsArrowTexture();
    const chevronMat = new THREE.MeshStandardMaterial({
      map: chevronTex,
      roughness: 0.45,
      metalness: 0.1,
    });
    const lcsMat = new THREE.MeshStandardMaterial({
      map: lcsTex,
      emissive: new THREE.Color('#22c55e'),
      emissiveMap: lcsTex,
      emissiveIntensity: 1.5,
      roughness: 0.25,
    });

    const archSteelBuilder = new ColorMeshBuilder();
    const archShellBuilder = new ColorMeshBuilder();
    const archSteelCol = new THREE.Color('#7f8791');
    const archPortalRingCol = new THREE.Color('#a4acb5');
    const archPolyCol = new THREE.Color('#9cb6c6');

    const portalLcsMatrices: THREE.Matrix4[] = [];
    const portalChevMatrices: THREE.Matrix4[] = [];
    const portalSignItems: Array<{
      tex: THREE.CanvasTexture;
      x: number;
      y: number;
      z: number;
      rotY: number;
      w: number;
      h: number;
    }> = [];

    for (const t of tunnels) {
      if (t.pts.length < 2) continue;

      // Above-grade semicircular steel-ribbed translucent polycarbonate soundproof tunnel (e.g. 동부대로 방음터널!)
      if (t.tunnelType === 'soundproof_arch') {
        this.buildSoundproofArchTunnel(
          t,
          concreteBuilder,
          archSteelBuilder,
          archShellBuilder,
          ledWhiteBuilder,
          retainWallConcrete,
          archSteelCol,
          archPortalRingCol,
          archPolyCol,
          ledWhiteCol,
          portalLcsMatrices,
          portalSignItems
        );
        continue;
      }

      // Resample tunnel centerline every ~18m and compute total length
      const sampled: [number, number][] = [t.pts[0]];
      let totalLen = 0;
      for (let i = 1; i < t.pts.length; i++) {
        const [x0, z0] = t.pts[i - 1];
        const [x1, z1] = t.pts[i];
        const segLen = Math.hypot(x1 - x0, z1 - z0);
        totalLen += segLen;
        const steps = Math.max(1, Math.ceil(segLen / 18.0));
        for (let s = 1; s <= steps; s++) {
          const u = s / steps;
          sampled.push([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u]);
        }
      }
      if (totalLen < 12.0) continue;

      const tTwin = t as TunnelRecord & { isUnifiedTwin?: boolean; cellWidth?: number; centerPierWidth?: number };
      const isUnifiedTwin = Boolean(tTwin.isUnifiedTwin);
      const centerPierW = isUnifiedTwin ? (tTwin.centerPierWidth ?? 0.85) : 0;
      const centerPierHalfW = centerPierW * 0.5;
      const isMotorway = t.cls === 'motorway';
      const rawRoadHalfW = t.width * 0.5;
      const walkW = isMotorway ? 0.95 : 0.75;
      const rawBoreHalfW = rawRoadHalfW + walkW;

      // Clamp twin-bore tube width cleanly when parallel sibling bores (e.g. wide dual-bore mountain tunnels) run side by side!
      const startClear = this.computePortalSiblingClearance(t, t.startPortal, tunnels, rawBoreHalfW);
      const endClear = this.computePortalSiblingClearance(t, t.endPortal, tunnels, rawBoreHalfW);
      const boreHalfW = isUnifiedTwin
        ? rawBoreHalfW
        : Math.min(
            rawBoreHalfW,
            startClear.leftBoreW,
            startClear.rightBoreW,
            endClear.leftBoreW,
            endClear.rightBoreW
          );
      const roadHalfW = isUnifiedTwin
        ? rawRoadHalfW
        : Math.min(rawRoadHalfW, Math.max(2.4, boreHalfW - 0.45));
      const cellRoadW = isUnifiedTwin
        ? (tTwin.cellWidth ?? Math.max(3.5, (t.width - centerPierW) * 0.5))
        : 0;
      const wallThick = 0.50;
      const clr = t.clearanceHeight || (isMotorway ? 6.5 : 5.4);
      const startFloorY = t.startPortal.floorY;
      const endFloorY = t.endPortal.floorY;

      // Precompute cumulative distance & smooth tangent/normal along tunnel centerline
      const cumDist: number[] = [0];
      for (let i = 1; i < sampled.length; i++) {
        cumDist.push(
          cumDist[i - 1] +
            Math.hypot(sampled[i][0] - sampled[i - 1][0], sampled[i][1] - sampled[i - 1][1])
        );
      }

      const normals: [number, number][] = [];
      const tangents: [number, number][] = [];
      const floorYs: number[] = [];

      for (let i = 0; i < sampled.length; i++) {
        let tx = 0, tz = 0;
        if (i < sampled.length - 1) {
          const dx = sampled[i + 1][0] - sampled[i][0];
          const dz = sampled[i + 1][1] - sampled[i][1];
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        if (i > 0) {
          const dx = sampled[i][0] - sampled[i - 1][0];
          const dz = sampled[i][1] - sampled[i - 1][1];
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        const tl = Math.hypot(tx, tz) || 1;
        tx /= tl; tz /= tl;
        tangents.push([tx, tz]);
        normals.push([-tz, tx]); // Right-hand perpendicular in XZ

        const frac = totalLen > 0.01 ? cumDist[i] / totalLen : 0;
        let fy = THREE.MathUtils.lerp(startFloorY, endFloorY, frac);
        // Keep interior tunnel roof safely buried beneath undulating hillsides (prevents black roof slabs poking out of green hills!)
        if (i > 0 && i < sampled.length - 1) {
          const terrH = this.terrain.getHeightAt(sampled[i][0], sampled[i][1]);
          const maxInteriorFloor = terrH - clr - 1.05;
          if (fy > maxInteriorFloor) fy = maxInteriorFloor;
        }
        floorYs.push(fy);
      }

      // === A. Full 3D Interior Tunnel Tube ===
      const dadoH = 1.65;
      for (let i = 0; i < sampled.length - 1; i++) {
        const [x0, z0] = sampled[i];
        const [x1, z1] = sampled[i + 1];
        const [nx0, nz0] = normals[i];
        const [nx1, nz1] = normals[i + 1];
        const y0 = floorYs[i];
        const y1 = floorYs[i + 1];

        // Interior road deck (left edge to right edge)
        const rL0x = x0 - nx0 * roadHalfW, rL0z = z0 - nz0 * roadHalfW;
        const rR0x = x0 + nx0 * roadHalfW, rR0z = z0 + nz0 * roadHalfW;
        const rL1x = x1 - nx1 * roadHalfW, rL1z = z1 - nz1 * roadHalfW;
        const rR1x = x1 + nx1 * roadHalfW, rR1z = z1 + nz1 * roadHalfW;
        asphaltBuilder.addQuad(
          rL0x, y0, rL0z, rR0x, y0, rR0z, rR1x, y1, rR1z, rL1x, y1, rL1z,
          tunnelAsphalt, 0, 1, 0
        );

        // Crisp lane stripes inside tunnel
        const edgeInset = roadHalfW - 0.45;
        if (isUnifiedTwin) {
          const halfLanes = Math.max(1, Math.round(t.lanes / 2));
          for (const side of [-1, 1]) {
            const innerLat = side * (centerPierHalfW + 0.35);
            const outerLat = side * edgeInset;
            const swEdge = 0.14;
            // Solid yellow inner median edge line alongside central divider pier
            asphaltBuilder.addQuad(
              x0 + nx0 * (innerLat - swEdge), y0 + 0.03, z0 + nz0 * (innerLat - swEdge),
              x0 + nx0 * (innerLat + swEdge), y0 + 0.03, z0 + nz0 * (innerLat + swEdge),
              x1 + nx1 * (innerLat + swEdge), y1 + 0.03, z1 + nz1 * (innerLat + swEdge),
              x1 + nx1 * (innerLat - swEdge), y1 + 0.03, z1 + nz1 * (innerLat - swEdge),
              laneYellow, 0, 1, 0
            );
            // Solid white outer edge line
            asphaltBuilder.addQuad(
              x0 + nx0 * (outerLat - swEdge), y0 + 0.03, z0 + nz0 * (outerLat - swEdge),
              x0 + nx0 * (outerLat + swEdge), y0 + 0.03, z0 + nz0 * (outerLat + swEdge),
              x1 + nx1 * (outerLat + swEdge), y1 + 0.03, z1 + nz1 * (outerLat + swEdge),
              x1 + nx1 * (outerLat - swEdge), y1 + 0.03, z1 + nz1 * (outerLat - swEdge),
              laneWhite, 0, 1, 0
            );
            // Dashed white lane dividers inside each cell
            if (halfLanes >= 2 && i % 2 === 0) {
              for (let l = 1; l < halfLanes; l++) {
                const frac = l / halfLanes;
                const lat = THREE.MathUtils.lerp(innerLat, outerLat, frac);
                const sw = 0.10;
                asphaltBuilder.addQuad(
                  x0 + nx0 * (lat - sw), y0 + 0.03, z0 + nz0 * (lat - sw),
                  x0 + nx0 * (lat + sw), y0 + 0.03, z0 + nz0 * (lat + sw),
                  x1 + nx1 * (lat + sw), y1 + 0.03, z1 + nz1 * (lat + sw),
                  x1 + nx1 * (lat - sw), y1 + 0.03, z1 + nz1 * (lat - sw),
                  laneWhite, 0, 1, 0
                );
              }
            }
          }

          // Monolithic central structural concrete divider pier (dado + fireproof upper + yellow base curbs)
          concreteBuilder.addSlopedWallSegment(
            x0, z0, y0, y0 + dadoH,
            x1, z1, y1, y1 + dadoH,
            nx0, nz0, centerPierHalfW, dadoLower
          );
          concreteBuilder.addSlopedWallSegment(
            x0, z0, y0 + dadoH, y0 + clr,
            x1, z1, y1 + dadoH, y1 + clr,
            nx0, nz0, centerPierHalfW, fireproofUpper
          );
          for (const side of [-1, 1]) {
            const pLat = side * (centerPierHalfW + 0.03);
            const px0 = x0 + nx0 * pLat, pz0 = z0 + nz0 * pLat;
            const px1 = x1 + nx1 * pLat, pz1 = z1 + nz1 * pLat;
            if (side < 0) {
              concreteBuilder.addQuad(
                px1, y1, pz1, px0, y0, pz0,
                px0, y0 + 0.42, pz0, px1, y1 + 0.42, pz1,
                curbYellow, -nx0, 0, -nz0
              );
            } else {
              concreteBuilder.addQuad(
                px0, y0, pz0, px1, y1, pz1,
                px1, y1 + 0.42, pz1, px0, y0 + 0.42, pz0,
                curbYellow, nx0, 0, nz0
              );
            }
          }
        } else {
          for (const side of [-1, 1]) {
            const stripeC = side === -1 && t.isOneWay ? laneYellow : laneWhite;
            const sOff = side * edgeInset;
            const sw = 0.14;
            asphaltBuilder.addQuad(
              x0 + nx0 * (sOff - sw), y0 + 0.03, z0 + nz0 * (sOff - sw),
              x0 + nx0 * (sOff + sw), y0 + 0.03, z0 + nz0 * (sOff + sw),
              x1 + nx1 * (sOff + sw), y1 + 0.03, z1 + nz1 * (sOff + sw),
              x1 + nx1 * (sOff - sw), y1 + 0.03, z1 + nz1 * (sOff - sw),
              stripeC, 0, 1, 0
            );
          }
          // Dashed interior lane dividers
          if (t.lanes >= 2 && i % 2 === 0) {
            for (let l = 1; l < t.lanes; l++) {
              const frac = l / t.lanes;
              const lat = THREE.MathUtils.lerp(-edgeInset, edgeInset, frac);
              const sw = 0.10;
              asphaltBuilder.addQuad(
                x0 + nx0 * (lat - sw), y0 + 0.03, z0 + nz0 * (lat - sw),
                x0 + nx0 * (lat + sw), y0 + 0.03, z0 + nz0 * (lat + sw),
                x1 + nx1 * (lat + sw), y1 + 0.03, z1 + nz1 * (lat + sw),
                x1 + nx1 * (lat - sw), y1 + 0.03, z1 + nz1 * (lat - sw),
                laneWhite, 0, 1, 0
              );
            }
          }
        }

        // Raised safety inspection walkways (left & right) + yellow curb stripe
        const wL0x = x0 - nx0 * boreHalfW, wL0z = z0 - nz0 * boreHalfW;
        const wR0x = x0 + nx0 * boreHalfW, wR0z = z0 + nz0 * boreHalfW;
        const wL1x = x1 - nx1 * boreHalfW, wL1z = z1 - nz1 * boreHalfW;
        const wR1x = x1 + nx1 * boreHalfW, wR1z = z1 + nz1 * boreHalfW;
        const walkH = 0.42;

        // Left walkway top + curb face
        concreteBuilder.addQuad(
          wL0x, y0 + walkH, wL0z, rL0x, y0 + walkH, rL0z,
          rL1x, y1 + walkH, rL1z, wL1x, y1 + walkH, wL1z,
          walkwayCol, 0, 1, 0
        );
        concreteBuilder.addQuad(
          rL0x, y0, rL0z, rL1x, y1, rL1z,
          rL1x, y1 + walkH, rL1z, rL0x, y0 + walkH, rL0z,
          curbYellow, nx0, 0, nz0
        );
        // Right walkway top + curb face
        concreteBuilder.addQuad(
          rR0x, y0 + walkH, rR0z, wR0x, y0 + walkH, wR0z,
          wR1x, y1 + walkH, wR1z, rR1x, y1 + walkH, rR1z,
          walkwayCol, 0, 1, 0
        );
        concreteBuilder.addQuad(
          rR1x, y1, rR1z, rR0x, y0, rR0z,
          rR0x, y0 + walkH, rR0z, rR1x, y1 + walkH, rR1z,
          curbYellow, -nx0, 0, -nz0
        );

        // Interior tunnel walls: lower dark slate splash dado (walkH -> dadoH) + bright matte fireproof upper panels (dadoH -> clr)
        // Left wall interior (faces +n)
        concreteBuilder.addQuad(
          wL0x, y0 + walkH, wL0z, wL1x, y1 + walkH, wL1z,
          wL1x, y1 + dadoH, wL1z, wL0x, y0 + dadoH, wL0z,
          dadoLower, nx0, 0, nz0
        );
        concreteBuilder.addQuad(
          wL0x, y0 + dadoH, wL0z, wL1x, y1 + dadoH, wL1z,
          wL1x, y1 + clr, wL1z, wL0x, y0 + clr, wL0z,
          fireproofUpper, nx0, 0, nz0
        );
        // Right wall interior (faces -n)
        concreteBuilder.addQuad(
          wR1x, y1 + walkH, wR1z, wR0x, y0 + walkH, wR0z,
          wR0x, y0 + dadoH, wR0z, wR1x, y1 + dadoH, wR1z,
          dadoLower, -nx0, 0, -nz0
        );
        concreteBuilder.addQuad(
          wR1x, y1 + dadoH, wR1z, wR0x, y0 + dadoH, wR0z,
          wR0x, y0 + clr, wR0z, wR1x, y1 + clr, wR1z,
          fireproofUpper, -nx0, 0, -nz0
        );

        // Interior ceiling slab (faces down: 0, -1, 0)
        concreteBuilder.addQuad(
          wR0x, y0 + clr, wR0z, wL0x, y0 + clr, wL0z,
          wL1x, y1 + clr, wL1z, wR1x, y1 + clr, wR1z,
          ceilingVault, 0, -1, 0
        );

        // Exterior structural roof & outer side walls (only emit exterior roof slab where safely below hillside terrain!)
        const outHalfW = boreHalfW + wallThick;
        const oL0x = x0 - nx0 * outHalfW, oL0z = z0 - nz0 * outHalfW;
        const oR0x = x0 + nx0 * outHalfW, oR0z = z0 + nz0 * outHalfW;
        const oL1x = x1 - nx1 * outHalfW, oL1z = z1 - nz1 * outHalfW;
        const oR1x = x1 + nx1 * outHalfW, oR1z = z1 + nz1 * outHalfW;
        const roofTop = clr + 0.75;
        const midTerrH = this.terrain.getHeightAt((x0 + x1) * 0.5, (z0 + z1) * 0.5);
        if ((y0 + y1) * 0.5 + roofTop <= midTerrH - 0.25) {
          concreteBuilder.addQuad(
            oL0x, y0 + roofTop, oL0z, oR0x, y0 + roofTop, oR0z,
            oR1x, y1 + roofTop, oR1z, oL1x, y1 + roofTop, oL1z,
            outerShellCol, 0, 1, 0
          );
        }
        concreteBuilder.addQuad(
          oL1x, y1 - 0.5, oL1z, oL0x, y0 - 0.5, oL0z,
          oL0x, y0 + roofTop, oL0z, oL1x, y1 + roofTop, oL1z,
          outerShellCol, -nx0, 0, -nz0
        );
        concreteBuilder.addQuad(
          oR0x, y0 - 0.5, oR0z, oR1x, y1 - 0.5, oR1z,
          oR1x, y1 + roofTop, oR1z, oR0x, y0 + roofTop, oR0z,
          outerShellCol, nx0, 0, nz0
        );

        // Continuous rows of glowing cool-white ceiling LED light strips (2 per cell on unified twin-cell!)
        const ledLats = isUnifiedTwin
          ? [
              -(centerPierHalfW + cellRoadW * 0.28),
              -(centerPierHalfW + cellRoadW * 0.72),
              centerPierHalfW + cellRoadW * 0.28,
              centerPierHalfW + cellRoadW * 0.72,
            ]
          : [-roadHalfW * 0.72, roadHalfW * 0.72];
        for (const ledLat of ledLats) {
          const lw = 0.24;
          const ledY0 = y0 + clr - 0.08;
          const ledY1 = y1 + clr - 0.08;
          ledWhiteBuilder.addQuad(
            x0 + nx0 * (ledLat + lw), ledY0, z0 + nz0 * (ledLat + lw),
            x0 + nx0 * (ledLat - lw), ledY0, z0 + nz0 * (ledLat - lw),
            x1 + nx1 * (ledLat - lw), ledY1, z1 + nz1 * (ledLat - lw),
            x1 + nx1 * (ledLat + lw), ledY1, z1 + nz1 * (ledLat + lw),
            ledWhiteCol, 0, -1, 0
          );
        }
      }

      // === Periodic Anti-Drowsiness Sky-Blue LED Arches (#38bdf8), Jet Fans & Green Emergency Exits ===
      if (totalLen >= 100) {
        const archSpacing = isMotorway ? 92.0 : 110.0;
        for (let d = 55.0; d < totalLen - 45.0; d += archSpacing) {
          const sp = this.sampleCenterlineAt(sampled, cumDist, floorYs, tangents, normals, d);
          const [cx, cz] = sp.pos;
          const [tx, tz] = sp.tan;
          const [nx, nz] = sp.norm;
          const fy = sp.floorY;

          // Sky-blue rhythmic LED light arch across walls & ceiling (signature 경부동탄터널 feature!)
          const aw = 0.35;
          // Ceiling bar
          ledBlueArchBuilder.addYawBox(
            cx, fy + clr - 0.14, cz,
            boreHalfW * 1.92, 0.14, aw,
            tx, tz, ledBlueCol
          );
          // Left & right vertical wall accent ribs
          ledBlueArchBuilder.addYawBox(
            cx - nx * (boreHalfW - 0.08), fy + dadoH + (clr - dadoH) * 0.5, cz - nz * (boreHalfW - 0.08),
            0.12, clr - dadoH - 0.2, aw,
            tx, tz, ledBlueCol
          );
          ledBlueArchBuilder.addYawBox(
            cx + nx * (boreHalfW - 0.08), fy + dadoH + (clr - dadoH) * 0.5, cz + nz * (boreHalfW - 0.08),
            0.12, clr - dadoH - 0.2, aw,
            tx, tz, ledBlueCol
          );

          // Twin ceiling cylindrical-box jet fans (제트팬) slightly ahead of arch
          for (const side of [-1, 1]) {
            const jx = cx + nx * (side * roadHalfW * 0.42) + tx * 8.0;
            const jz = cz + nz * (side * roadHalfW * 0.42) + tz * 8.0;
            concreteBuilder.addYawBox(jx, fy + clr - 0.62, jz, 0.95, 0.85, 2.8, tx, tz, steelDark);
          }

          // Glowing green emergency exit sign (비상구) on right wall
          const ex = cx + nx * (boreHalfW - 0.12) - tx * 12.0;
          const ez = cz + nz * (boreHalfW - 0.12) - tz * 12.0;
          ledGreenExitBuilder.addYawBox(ex, fy + 2.35, ez, 0.12, 0.55, 1.35, tx, tz, ledGreenCol);
        }
      }

      // === B. Monumental Portal Headwalls, Signage, Chevrons, LCS Arrows & C. Cut-and-Cover Approach Ramps ===
      for (const [portal, clear] of [
        [t.startPortal, startClear],
        [t.endPortal, endClear],
      ] as const) {
        const feedsSoundproofArch = tunnels.some(
          (other) =>
            other.tunnelType === 'soundproof_arch' &&
            (Math.hypot(other.startPortal.x - portal.x, other.startPortal.z - portal.z) < 22.0 ||
              Math.hypot(other.endPortal.x - portal.x, other.endPortal.z - portal.z) < 22.0)
        );
        this.buildTunnelPortalAndApproach(
          t,
          portal,
          roads,
          totalLen,
          boreHalfW,
          roadHalfW,
          clr,
          isMotorway,
          clear,
          feedsSoundproofArch,
          concreteBuilder,
          asphaltBuilder,
          glassBarrierBuilder,
          portalConcrete,
          wingWallConcrete,
          retainWallConcrete,
          tunnelAsphalt,
          laneWhite,
          laneYellow,
          steelDark,
          glassBlueGrey,
          portalChevMatrices,
          portalLcsMatrices,
          portalSignItems
        );
      }

      // === D. Register Tunnel Traffic Spline (Approach -> Interior -> Exit Approach) ===
      if (totalLen >= 45 && (isMotorway || t.cls === 'trunk' || t.cls === 'primary')) {
        this.registerTunnelTrafficSpline(t, sampled, floorYs);
      }
    }

    if (!concreteBuilder.isEmpty) {
      const m = new THREE.Mesh(
        concreteBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0.05 })
      );
      m.castShadow = true;
      m.receiveShadow = true;
      m.name = 'TunnelConcreteStructures';
      tunnelGroup.add(m);
    }

    if (!asphaltBuilder.isEmpty) {
      const tunnelDeckMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.88, metalness: 0.04 });
      this.attachNightLightField(tunnelDeckMat, 'tunnel_deck', 0.62, 0.36, 0.40, 0.05);
      const m = new THREE.Mesh(asphaltBuilder.toGeometry(), tunnelDeckMat);
      m.receiveShadow = true;
      m.name = 'TunnelRoadDecks';
      tunnelGroup.add(m);
    }

    if (!ledWhiteBuilder.isEmpty) {
      this.tunnelLedMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        emissive: new THREE.Color('#e8f4ff'),
        emissiveIntensity: 2.0,
        roughness: 0.15,
      });
      const m = new THREE.Mesh(ledWhiteBuilder.toGeometry(), this.tunnelLedMat);
      m.name = 'TunnelInteriorLEDs';
      tunnelGroup.add(m);
    }

    if (!ledBlueArchBuilder.isEmpty) {
      this.tunnelBlueArchMat = new THREE.MeshStandardMaterial({
        color: 0x7dd3fc,
        emissive: new THREE.Color('#38bdf8'),
        emissiveIntensity: 1.8,
        roughness: 0.15,
      });
      const m = new THREE.Mesh(ledBlueArchBuilder.toGeometry(), this.tunnelBlueArchMat);
      m.name = 'TunnelBlueDrowsinessArches';
      tunnelGroup.add(m);
    }

    if (!ledGreenExitBuilder.isEmpty) {
      const exitMat = new THREE.MeshStandardMaterial({
        color: 0x4ade80,
        emissive: new THREE.Color('#22c55e'),
        emissiveIntensity: 1.6,
        roughness: 0.2,
      });
      const m = new THREE.Mesh(ledGreenExitBuilder.toGeometry(), exitMat);
      m.name = 'TunnelEmergencyExits';
      tunnelGroup.add(m);
    }

    if (!glassBarrierBuilder.isEmpty) {
      const glassMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.44,
        roughness: 0.15,
        metalness: 0.35,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const m = new THREE.Mesh(glassBarrierBuilder.toGeometry(), glassMat);
      m.name = 'TunnelApproachSoundGlass';
      tunnelGroup.add(m);
    }

    if (!archSteelBuilder.isEmpty) {
      const m = new THREE.Mesh(
        archSteelBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.36,
          metalness: 0.64,
        })
      );
      m.castShadow = true;
      m.receiveShadow = true;
      m.name = 'SoundproofArchSteelRibs';
      tunnelGroup.add(m);
    }

    if (!archShellBuilder.isEmpty) {
      const m = new THREE.Mesh(
        archShellBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.58,
          roughness: 0.16,
          metalness: 0.42,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      m.name = 'SoundproofArchPolycarbonateShell';
      tunnelGroup.add(m);
    }

    // Batch ALL tunnel portal LCS arrows, hazard chevrons & Korean nameboards into just 3 draw calls (was 786!)
    if (portalLcsMatrices.length > 0) {
      const lcsInst = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.95, 0.95), lcsMat, portalLcsMatrices.length);
      for (let i = 0; i < portalLcsMatrices.length; i++) lcsInst.setMatrixAt(i, portalLcsMatrices[i]);
      lcsInst.instanceMatrix.needsUpdate = true;
      lcsInst.name = 'TunnelPortalLCS';
      tunnelGroup.add(lcsInst);
    }
    if (portalChevMatrices.length > 0) {
      const chevInst = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), chevronMat, portalChevMatrices.length);
      for (let i = 0; i < portalChevMatrices.length; i++) chevInst.setMatrixAt(i, portalChevMatrices[i]);
      chevInst.instanceMatrix.needsUpdate = true;
      chevInst.name = 'TunnelPortalChevrons';
      tunnelGroup.add(chevInst);
    }
    if (portalSignItems.length > 0) {
      const texIndex = new Map<THREE.CanvasTexture, number>();
      const uniqueTex: THREE.CanvasTexture[] = [];
      for (const item of portalSignItems) {
        if (!texIndex.has(item.tex)) {
          texIndex.set(item.tex, uniqueTex.length);
          uniqueTex.push(item.tex);
        }
      }
      const cols = Math.min(8, Math.max(1, Math.ceil(Math.sqrt(uniqueTex.length))));
      const rows = Math.max(1, Math.ceil(uniqueTex.length / cols));
      const cellW = uniqueTex.length > 128 ? 256 : uniqueTex.length > 64 ? 384 : 512;
      const cellH = Math.round(cellW * 0.25);
      const atlasCanvas = document.createElement('canvas');
      atlasCanvas.width = cols * cellW;
      atlasCanvas.height = rows * cellH;
      const actx = atlasCanvas.getContext('2d')!;
      actx.fillStyle = '#0f172a';
      actx.fillRect(0, 0, atlasCanvas.width, atlasCanvas.height);
      for (let i = 0; i < uniqueTex.length; i++) {
        const col = i % cols;
        const row = Math.floor(i / cols);
        const srcImg = uniqueTex[i].image as CanvasImageSource | undefined;
        if (srcImg) actx.drawImage(srcImg, col * cellW, row * cellH, cellW, cellH);
      }
      const atlasTex = new THREE.CanvasTexture(atlasCanvas);
      atlasTex.colorSpace = THREE.SRGBColorSpace;
      atlasTex.anisotropy = 4;

      const sPos: number[] = [];
      const sNorm: number[] = [];
      const sUv: number[] = [];
      const sIdx: number[] = [];
      const padU = 0.5 / atlasCanvas.width;
      const padV = 0.5 / atlasCanvas.height;
      const basePlane = new THREE.PlaneGeometry(1, 1);
      const bpPos = basePlane.attributes.position as THREE.BufferAttribute;
      const bpNorm = basePlane.attributes.normal as THREE.BufferAttribute;
      const bpUv = basePlane.attributes.uv as THREE.BufferAttribute;
      const bpIdx = basePlane.index!;
      const tmpMat = new THREE.Matrix4();
      const tmpNm = new THREE.Matrix3();
      const tmpV = new THREE.Vector3();
      const tmpN = new THREE.Vector3();
      const tmpE = new THREE.Euler(0, 0, 0, 'YXZ');
      const tmpQ = new THREE.Quaternion();
      const tmpS = new THREE.Vector3();
      const tmpP = new THREE.Vector3();

      let vBase = 0;
      for (const item of portalSignItems) {
        const ti = texIndex.get(item.tex)!;
        const col = ti % cols;
        const row = Math.floor(ti / cols);
        const u0 = col / cols + padU;
        const u1 = (col + 1) / cols - padU;
        const v0 = 1 - (row + 1) / rows + padV;
        const v1 = 1 - row / rows - padV;
        const du = u1 - u0;
        const dv = v1 - v0;

        tmpE.set(0, item.rotY, 0);
        tmpQ.setFromEuler(tmpE);
        tmpP.set(item.x, item.y, item.z);
        tmpS.set(item.w, item.h, 1);
        tmpMat.compose(tmpP, tmpQ, tmpS);
        tmpNm.getNormalMatrix(tmpMat);

        for (let k = 0; k < bpPos.count; k++) {
          tmpV.set(bpPos.getX(k), bpPos.getY(k), bpPos.getZ(k)).applyMatrix4(tmpMat);
          tmpN.set(bpNorm.getX(k), bpNorm.getY(k), bpNorm.getZ(k)).applyMatrix3(tmpNm).normalize();
          sPos.push(tmpV.x, tmpV.y, tmpV.z);
          sNorm.push(tmpN.x, tmpN.y, tmpN.z);
          sUv.push(u0 + bpUv.getX(k) * du, v0 + bpUv.getY(k) * dv);
        }
        for (let k = 0; k < bpIdx.count; k++) sIdx.push(vBase + bpIdx.getX(k));
        vBase += bpPos.count;
      }
      basePlane.dispose();

      const signGeom = new THREE.BufferGeometry();
      signGeom.setAttribute('position', new THREE.Float32BufferAttribute(sPos, 3));
      signGeom.setAttribute('normal', new THREE.Float32BufferAttribute(sNorm, 3));
      signGeom.setAttribute('uv', new THREE.Float32BufferAttribute(sUv, 2));
      signGeom.setIndex(sIdx);
      signGeom.computeBoundingSphere();

      const signMesh = new THREE.Mesh(
        signGeom,
        new THREE.MeshStandardMaterial({
          map: atlasTex,
          emissiveMap: atlasTex,
          emissive: new THREE.Color('#ffffff'),
          emissiveIntensity: 0.30,
          roughness: 0.35,
        })
      );
      signMesh.name = 'TunnelPortalNameboards';
      tunnelGroup.add(signMesh);
    }

    this.group.add(tunnelGroup);
  }

  /**
   * Builds a photorealistic above-grade semicircular steel-ribbed translucent polycarbonate soundproof tunnel
   * (e.g. 동부대로 방음터널):
   * - 1.8m concrete side Jersey foundation walls + low central median divider
   * - Smooth 14-segment semicircular translucent silver-blue polycarbonate acoustic vault
   * - Galvanized steel semicircular arch ribs every ~4.5m + 7 longitudinal purlin stringers
   * - Brushed-aluminum end portal arch rings + Korean blue portal nameboards & LCS green lane arrows
   * - Dual continuous interior ceiling cool-white LED light strips visible through the translucent roof!
   */
  private buildSoundproofArchTunnel(
    t: TunnelRecord,
    concreteBuilder: ColorMeshBuilder,
    steelBuilder: ColorMeshBuilder,
    shellBuilder: ColorMeshBuilder,
    ledBuilder: ColorMeshBuilder,
    wallConcrete: THREE.Color,
    steelCol: THREE.Color,
    portalRingCol: THREE.Color,
    polyCol: THREE.Color,
    ledCol: THREE.Color,
    portalLcsMatrices: THREE.Matrix4[],
    portalSignItems: Array<{ tex: THREE.CanvasTexture; x: number; y: number; z: number; rotY: number; w: number; h: number }>
  ): void {
    // Resample centerline tightly (~4.5m spacing so every sample hosts a structural steel arch rib!)
    const sampled: [number, number][] = [t.pts[0]];
    let totalLen = 0;
    for (let i = 1; i < t.pts.length; i++) {
      const [x0, z0] = t.pts[i - 1];
      const [x1, z1] = t.pts[i];
      const segLen = Math.hypot(x1 - x0, z1 - z0);
      totalLen += segLen;
      const steps = Math.max(1, Math.round(segLen / 4.5));
      for (let s = 1; s <= steps; s++) {
        const u = s / steps;
        sampled.push([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u]);
      }
    }
    if (sampled.length < 2 || totalLen < 12.0) return;

    const halfW = t.width * 0.5;
    const archH = t.clearanceHeight || 9.5;
    const wallH = 1.85;
    const archRise = Math.max(4.5, archH - wallH);
    const arcSegs = 14;

    const tangents: [number, number][] = [];
    const normals: [number, number][] = [];
    const baseYs: number[] = [];

    for (let i = 0; i < sampled.length; i++) {
      let tx = 0, tz = 0;
      if (i < sampled.length - 1) {
        const dx = sampled[i + 1][0] - sampled[i][0];
        const dz = sampled[i + 1][1] - sampled[i][1];
        const l = Math.hypot(dx, dz) || 1;
        tx += dx / l; tz += dz / l;
      }
      if (i > 0) {
        const dx = sampled[i][0] - sampled[i - 1][0];
        const dz = sampled[i][1] - sampled[i - 1][1];
        const l = Math.hypot(dx, dz) || 1;
        tx += dx / l; tz += dz / l;
      }
      const tl = Math.hypot(tx, tz) || 1;
      tx /= tl; tz /= tl;
      tangents.push([tx, tz]);
      normals.push([-tz, tx]);

      const [px, pz] = sampled[i];
      // Anchor smoothly to higher of left/right bank terrain so concrete base walls never float over graded shoulders
      const hC = this.terrain.getHeightAt(px, pz);
      const hL = this.terrain.getHeightAt(px - (-tz) * halfW, pz - tx * halfW);
      const hR = this.terrain.getHeightAt(px + (-tz) * halfW, pz + tx * halfW);
      baseYs.push(Math.max(hC, (hL + hR) * 0.5) + 0.12);
    }

    // Smooth longitudinal baseY profile to eliminate small DEM ripples along the straight 225m arch ridge
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 1; i < baseYs.length - 1; i++) {
        baseYs[i] = baseYs[i - 1] * 0.25 + baseYs[i] * 0.5 + baseYs[i + 1] * 0.25;
      }
    }

    // Precompute arch ring offsets (theta from 0 = right wall top -> PI = left wall top)
    const ringLat: number[] = [];
    const ringY: number[] = [];
    const ringNx: number[] = [];
    const ringNy: number[] = [];
    for (let a = 0; a <= arcSegs; a++) {
      const theta = (a / arcSegs) * Math.PI;
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      ringLat.push(c * halfW);
      ringY.push(wallH + s * archRise);
      const nl = Math.hypot(c / halfW, s / archRise) || 1;
      ringNx.push((c / halfW) / nl);
      ringNy.push((s / archRise) / nl);
    }

    const purlinIndices = [2, 4, 6, 7, 8, 10, 12];

    for (let i = 0; i < sampled.length - 1; i++) {
      const [x0, z0] = sampled[i];
      const [x1, z1] = sampled[i + 1];
      const [nx0, nz0] = normals[i];
      const [nx1, nz1] = normals[i + 1];
      const y0 = baseYs[i];
      const y1 = baseYs[i + 1];

      // 1. Concrete foundation Jersey side walls along left & right edges (extended deeply to -3.4m to seal sunken underpass-to-arch ramps like 영천지하차도!)
      for (const side of [-1, 1]) {
        const wx0 = x0 + nx0 * (side * (halfW + 0.28));
        const wz0 = z0 + nz0 * (side * (halfW + 0.28));
        const wx1 = x1 + nx1 * (side * (halfW + 0.28));
        const wz1 = z1 + nz1 * (side * (halfW + 0.28));
        concreteBuilder.addSlopedWallSegment(
          wx0, wz0, y0 - 3.4, y0 + wallH + 0.15,
          wx1, wz1, y1 - 3.4, y1 + wallH + 0.15,
          nx0, nz0, 0.38, wallConcrete
        );
      }

      // 2. Translucent silver-blue semicircular polycarbonate shell panels
      for (let a = 0; a < arcSegs; a++) {
        const latA = ringLat[a], latB = ringLat[a + 1];
        const ryA = ringY[a], ryB = ringY[a + 1];
        const midNx = (ringNx[a] + ringNx[a + 1]) * 0.5;
        const midNy = (ringNy[a] + ringNy[a + 1]) * 0.5;
        const nLen = Math.hypot(midNx, midNy) || 1;
        const wNx = (midNx / nLen) * nx0;
        const wNy = midNy / nLen;
        const wNz = (midNx / nLen) * nz0;

        shellBuilder.addQuad(
          x0 + nx0 * latA, y0 + ryA, z0 + nz0 * latA,
          x1 + nx1 * latA, y1 + ryA, z1 + nz1 * latA,
          x1 + nx1 * latB, y1 + ryB, z1 + nz1 * latB,
          x0 + nx0 * latB, y0 + ryB, z0 + nz0 * latB,
          polyCol, wNx, wNy, wNz
        );
      }

      // 3. Longitudinal galvanized steel purlin stringers tying all arch ribs together
      for (const pi of purlinIndices) {
        const lat = ringLat[pi];
        const ry = ringY[pi];
        steelBuilder.addSlopedWallSegment(
          x0 + nx0 * lat, z0 + nz0 * lat, y0 + ry - 0.10, y0 + ry + 0.14,
          x1 + nx1 * lat, z1 + nz1 * lat, y1 + ry - 0.10, y1 + ry + 0.14,
          nx0, nz0, 0.10, steelCol
        );
      }

      // 4. Dual continuous interior ceiling LED light strips visible through translucent arch
      for (const ledIdx of [5, 9]) {
        const lat = ringLat[ledIdx];
        const ry = ringY[ledIdx] - 0.30;
        const lw = 0.22;
        ledBuilder.addQuad(
          x0 + nx0 * (lat + lw), y0 + ry, z0 + nz0 * (lat + lw),
          x0 + nx0 * (lat - lw), y0 + ry, z0 + nz0 * (lat - lw),
          x1 + nx1 * (lat - lw), y1 + ry, z1 + nz1 * (lat - lw),
          x1 + nx1 * (lat + lw), y1 + ry, z1 + nz1 * (lat + lw),
          ledCol, 0, -1, 0
        );
      }
    }

    // 5. Semicircular Galvanized Steel Arch Truss Ribs every ~4.5m + Bold Brushed-Aluminum Portal End Rings!
    for (let i = 0; i < sampled.length; i++) {
      const isEndRing = i === 0 || i === sampled.length - 1;
      const [px, pz] = sampled[i];
      const [tx, tz] = tangents[i];
      const [nx, nz] = normals[i];
      const py = baseYs[i];
      const ribDepth = isEndRing ? 0.85 : 0.24;
      const ribThick = isEndRing ? 0.55 : 0.28;
      const ribColor = isEndRing ? portalRingCol : steelCol;

      for (let a = 0; a < arcSegs; a++) {
        const lat0 = ringLat[a], lat1 = ringLat[a + 1];
        const ry0 = ringY[a], ry1 = ringY[a + 1];
        const mx = px + nx * ((lat0 + lat1) * 0.5);
        const mz = pz + nz * ((lat0 + lat1) * 0.5);
        const my = py + (ry0 + ry1) * 0.5;

        const dLat = lat1 - lat0;
        const dY = ry1 - ry0;
        const segL = Math.hypot(dLat, dY) || 1;
        // Tangent along arch segment
        const segRx = (dLat / segL) * nx;
        const segRy = dY / segL;
        const segRz = (dLat / segL) * nz;
        // Outward radial normal perpendicular to arch chord & tunnel tangent
        const radX = (dY / segL) * nx;
        const radY = -dLat / segL;
        const radZ = (dY / segL) * nz;

        steelBuilder.addOrientedBox(
          mx, my, mz,
          segRx, segRy, segRz,
          radX, radY, radZ,
          tx, 0, tz,
          segL + 0.14, ribThick, ribDepth,
          ribColor
        );
      }
    }

    // 6. North & South Portal Overhead Nameboards ('동부대로 방음터널') & Green LCS Lane Control Arrows!
    for (const endIdx of [0, sampled.length - 1]) {
      const [px, pz] = sampled[endIdx];
      const [tx, tz] = tangents[endIdx];
      const outSign = endIdx === 0 ? -1 : 1;
      const outX = tx * outSign;
      const outZ = tz * outSign;
      const rightX = -outZ;
      const rightZ = outX;
      const py = baseYs[endIdx];
      const portalRotY = Math.atan2(outX, outZ);

      // Horizontal brushed-aluminum portal header truss beam spanning inside the arch at clearance ~6.8m
      const headerY = py + Math.min(archH - 2.3, 6.8);
      steelBuilder.addYawBox(px, headerY, pz, halfW * 1.62, 0.55, 0.55, outX, outZ, portalRingCol);

      // Korean Municipal Blue portal nameboard ('동부대로 방음터널')
      const signTex = this.getPortalNameboardTexture(t.portalLabel || '동부대로 방음터널', false, Math.round(totalLen));
      portalSignItems.push({
        tex: signTex,
        x: px + outX * 0.42,
        y: headerY + 0.95,
        z: pz + outZ * 0.42,
        rotY: portalRotY,
        w: 9.6,
        h: 1.85,
      });

      // Glowing green LCS downward arrows over each of the 6 lanes
      const laneCount = Math.max(2, Math.min(6, t.lanes));
      const lcsQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, portalRotY, 0));
      const unitScale = new THREE.Vector3(1, 1, 1);
      for (let l = 0; l < laneCount; l++) {
        const frac = (l + 0.5) / laneCount;
        const lat = THREE.MathUtils.lerp(-halfW + 2.4, halfW - 2.4, frac);
        const lm = new THREE.Matrix4().compose(
          new THREE.Vector3(
            px + rightX * lat + outX * 0.40,
            headerY - 0.12,
            pz + rightZ * lat + outZ * 0.40
          ),
          lcsQuat,
          unitScale
        );
        portalLcsMatrices.push(lm);
      }
    }
  }

  /** Detects parallel sibling bores (e.g. twin 동부대로 / 동탄터널 portals) so shared median piers & walls never slice into the adjacent bore */
  private computePortalSiblingClearance(
    self: TunnelRecord,
    portal: TunnelPortal,
    allTunnels: TunnelRecord[],
    rawBoreHalfW: number
  ): { leftBoreW: number; rightBoreW: number; leftShared: boolean; rightShared: boolean } {
    const outX = -Math.cos(portal.yaw);
    const outZ = -Math.sin(portal.yaw);
    const rightX = -outZ;
    const rightZ = outX;

    let leftBoreW = rawBoreHalfW;
    let rightBoreW = rawBoreHalfW;
    let leftShared = false;
    let rightShared = false;

    for (let i = 0; i < allTunnels.length; i++) {
      const other = allTunnels[i];
      if (other === self || other.pts.length < 2) continue;
      const otherHalf = other.width * 0.5 + 0.85;
      for (const op of [other.startPortal, other.endPortal]) {
        const dx = op.x - portal.x;
        const dz = op.z - portal.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 1.5 || dist > rawBoreHalfW + otherHalf + 5.5) continue;

        const oOutX = -Math.cos(op.yaw);
        const oOutZ = -Math.sin(op.yaw);
        if (Math.abs(outX * oOutX + outZ * oOutZ) < 0.7) continue;

        const along = dx * outX + dz * outZ;
        if (Math.abs(along) > 18.0) continue;

        const lat = dx * rightX + dz * rightZ;
        const safeHalf = Math.max(2.9, Math.abs(lat) * 0.5 - 0.35);
        if (lat > 0 && Math.abs(lat) < rawBoreHalfW + otherHalf + 4.5) {
          rightShared = true;
          rightBoreW = Math.min(rightBoreW, safeHalf);
        } else if (lat < 0 && Math.abs(lat) < rawBoreHalfW + otherHalf + 4.5) {
          leftShared = true;
          leftBoreW = Math.min(leftBoreW, safeHalf);
        }
      }
    }

    return { leftBoreW, rightBoreW, leftShared, rightShared };
  }

  private buildTunnelPortalAndApproach(
    t: TunnelRecord,
    portal: TunnelPortal,
    roads: RoadSegmentRecord[],
    totalLen: number,
    boreHalfW: number,
    roadHalfW: number,
    clr: number,
    isMotorway: boolean,
    siblingClear: { leftBoreW: number; rightBoreW: number; leftShared: boolean; rightShared: boolean },
    feedsSoundproofArch: boolean,
    concreteBuilder: ColorMeshBuilder,
    asphaltBuilder: ColorMeshBuilder,
    glassBarrierBuilder: ColorMeshBuilder,
    portalConcrete: THREE.Color,
    wingWallConcrete: THREE.Color,
    retainWallConcrete: THREE.Color,
    tunnelAsphalt: THREE.Color,
    laneWhite: THREE.Color,
    laneYellow: THREE.Color,
    steelDark: THREE.Color,
    glassBlueGrey: THREE.Color,
    portalChevMatrices: THREE.Matrix4[],
    portalLcsMatrices: THREE.Matrix4[],
    portalSignItems: Array<{ tex: THREE.CanvasTexture; x: number; y: number; z: number; rotY: number; w: number; h: number }>
  ): void {
    // portal.yaw points INTO tunnel; outDir points OUT toward approaching traffic
    const inX = Math.cos(portal.yaw);
    const inZ = Math.sin(portal.yaw);
    const outX = -inX;
    const outZ = -inZ;
    // Right vector when facing OUTWARD from tunnel (or across portal)
    const rightX = -outZ;
    const rightZ = outX;

    const px = portal.x;
    const pz = portal.z;
    const fy = portal.floorY;
    const gy = Math.max(portal.groundY, this.terrain.getHeightAt(px, pz));
    const approachZone = this.portalApproachByKey.get(this.portalKey(portal));
    const approachLen = approachZone?.approachLen ?? computeTunnelApproachLen(portal.groundY, fy, portal, roads);

    const headwallTopY = Math.max(gy + 1.15, fy + clr + 2.55);
    const outerPierW = isMotorway ? 2.1 : 1.55;
    const leftPierW = siblingClear.leftShared ? 0.58 : outerPierW;
    const rightPierW = siblingClear.rightShared ? 0.58 : outerPierW;
    const headDepth = 2.6;
    const lintelH = Math.max(2.1, headwallTopY - (fy + clr));
    const totalPortalW = boreHalfW * 2 + leftPierW + rightPierW;
    const portalCenterShift = (rightPierW - leftPierW) * 0.5;

    // 1. Sculpted Architectural Concrete Portal Headwall (Left Pier, Right Pier, [Central Pier for Unified Twin], Overhead Lintel, Top Cornice)
    const tTwin = t as TunnelRecord & { isUnifiedTwin?: boolean; cellWidth?: number; centerPierWidth?: number };
    const isUnifiedTwin = Boolean(tTwin.isUnifiedTwin);
    const centerPierW = isUnifiedTwin ? (tTwin.centerPierWidth ?? 0.85) : 0;
    const centerPierHalfW = centerPierW * 0.5;
    const cellRoadW = isUnifiedTwin ? (tTwin.cellWidth ?? Math.max(3.5, (t.width - centerPierW) * 0.5)) : 0;
    if (isUnifiedTwin) {
      // Slim central structural divider pier cleanly separating the twin box cells right at the portal mouth!
      concreteBuilder.addYawBox(
        px,
        fy + clr * 0.5,
        pz,
        centerPierW,
        clr + 0.6,
        headDepth + 0.15,
        outX,
        outZ,
        portalConcrete
      );
    }
    // Left pier (slim central divider pier if shared with sibling twin bore!)
    concreteBuilder.addYawBox(
      px - rightX * (boreHalfW + leftPierW * 0.5),
      fy + (headwallTopY - fy) * 0.5 - 0.3,
      pz - rightZ * (boreHalfW + leftPierW * 0.5),
      leftPierW,
      headwallTopY - fy + 0.6,
      headDepth,
      outX,
      outZ,
      portalConcrete
    );
    // Right pier (slim central divider pier if shared with sibling twin bore!)
    concreteBuilder.addYawBox(
      px + rightX * (boreHalfW + rightPierW * 0.5),
      fy + (headwallTopY - fy) * 0.5 - 0.3,
      pz + rightZ * (boreHalfW + rightPierW * 0.5),
      rightPierW,
      headwallTopY - fy + 0.6,
      headDepth,
      outX,
      outZ,
      portalConcrete
    );
    // Overhead portal lintel spanning cleanly above the bore opening
    concreteBuilder.addYawBox(
      px + rightX * portalCenterShift,
      fy + clr + lintelH * 0.5,
      pz + rightZ * portalCenterShift,
      totalPortalW + 0.15,
      lintelH,
      headDepth + 0.3,
      outX,
      outZ,
      portalConcrete
    );
    // Projecting top architectural coping cornice
    concreteBuilder.addYawBox(
      px + rightX * portalCenterShift + outX * 0.2,
      headwallTopY + 0.24,
      pz + rightZ * portalCenterShift + outZ * 0.2,
      totalPortalW + 0.45,
      0.48,
      headDepth + 0.9,
      outX,
      outZ,
      wingWallConcrete
    );

    // 2. Korean Green/Blue Tunnel Nameboard + Yellow/Black Chevrons + Glowing Green LCS Lane Arrows!
    // rotY maps local +Z (front face of sign planes) to (outX, outZ) facing approaching drivers
    const portalRotY = Math.atan2(outX, outZ);
    const faceOff = headDepth * 0.5 + 0.24;

    // Tunnel nameboard (ONE centered wide Korean sign on unified twin-cell: 동탄순환대로 지하차도 L=106m!)
    const signW = isUnifiedTwin
      ? Math.min(totalPortalW * 0.56, isMotorway ? 14.0 : 10.6)
      : Math.min(totalPortalW * 0.60, isMotorway ? 10.6 : 7.4);
    const signH = isUnifiedTwin ? (isMotorway ? 2.35 : 1.75) : (isMotorway ? 2.15 : 1.50);
    const signTex = this.getPortalNameboardTexture(t.portalLabel || t.name, isMotorway, Math.round(totalLen));
    portalSignItems.push({
      tex: signTex,
      x: px + outX * (faceOff + 0.08),
      y: fy + clr + Math.min(lintelH * 0.56, 1.55),
      z: pz + outZ * (faceOff + 0.08),
      rotY: portalRotY,
      w: signW,
      h: signH,
    });

    // Yellow/black diagonal hazard chevron strips on outer piers (+ central divider pier on unified twin!)
    const chevH = Math.min(clr - 0.6, 4.4);
    const pQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, portalRotY, 0));
    for (const side of [-1, 1]) {
      const pW = side < 0 ? leftPierW : rightPierW;
      const chevW = Math.min(1.0, pW * 0.72);
      const lat = side * (boreHalfW + pW * 0.48);
      portalChevMatrices.push(
        new THREE.Matrix4().compose(
          new THREE.Vector3(
            px + rightX * lat + outX * faceOff,
            fy + 0.45 + chevH * 0.5,
            pz + rightZ * lat + outZ * faceOff
          ),
          pQuat,
          new THREE.Vector3(chevW, chevH, 1)
        )
      );
    }
    if (isUnifiedTwin) {
      portalChevMatrices.push(
        new THREE.Matrix4().compose(
          new THREE.Vector3(px + outX * (faceOff + 0.02), fy + 0.45 + chevH * 0.5, pz + outZ * (faceOff + 0.02)),
          pQuat,
          new THREE.Vector3(Math.max(0.55, centerPierW * 0.78), chevH, 1)
        )
      );
    }

    // Glowing overhead Lane Control Signals (LCS ↓ green downward arrows cleanly centered over EVERY lane of BOTH cells!)
    const unitScale = new THREE.Vector3(1, 1, 1);
    if (isUnifiedTwin) {
      const halfLanes = Math.max(1, Math.min(4, Math.round(t.lanes / 2)));
      for (const side of [-1, 1]) {
        const innerLat = side * (centerPierHalfW + 0.65);
        const outerLat = side * Math.max(centerPierHalfW + 1.2, centerPierHalfW + cellRoadW - 0.65);
        for (let l = 0; l < halfLanes; l++) {
          const frac = (l + 0.5) / halfLanes;
          const lat = THREE.MathUtils.lerp(innerLat, outerLat, frac);
          portalLcsMatrices.push(
            new THREE.Matrix4().compose(
              new THREE.Vector3(
                px + rightX * lat + outX * (faceOff + 0.04),
                fy + clr + 0.52,
                pz + rightZ * lat + outZ * (faceOff + 0.04)
              ),
              pQuat,
              unitScale
            )
          );
        }
      }
    } else {
      const laneCount = Math.max(1, Math.min(6, t.lanes));
      for (let l = 0; l < laneCount; l++) {
        const frac = (l + 0.5) / laneCount;
        const lat = THREE.MathUtils.lerp(-roadHalfW + 0.7, roadHalfW - 0.7, frac);
        portalLcsMatrices.push(
          new THREE.Matrix4().compose(
            new THREE.Vector3(
              px + rightX * lat + outX * (faceOff + 0.04),
              fy + clr + 0.52,
              pz + rightZ * lat + outZ * (faceOff + 0.04)
            ),
            pQuat,
            unitScale
          )
        );
      }
    }

    // 3. Recessed Cut-and-Cover Approach Ramp (Smooth Parabolic U-Trough Roadway + Retaining Walls + Coping Rail + Central Jersey Barrier)
    const endX = px + outX * approachLen;
    const endZ = pz + outZ * approachLen;
    const endGroundY = approachZone?.endRampY ?? (this.terrain.getHeightAt(endX, endZ) + 0.34);
    const rampSteps = isUnifiedTwin ? 14 : 9;

    for (let s = 0; s < rampSteps; s++) {
      const u0 = s / rampSteps;
      const u1 = (s + 1) / rampSteps;
      const d0 = u0 * approachLen;
      const d1 = u1 * approachLen;
      const su0 = u0 * u0 * (3 - 2 * u0);
      const su1 = u1 * u1 * (3 - 2 * u1);

      const ax = px + outX * d0, az = pz + outZ * d0;
      const bx = px + outX * d1, bz = pz + outZ * d1;
      const ry0 = THREE.MathUtils.lerp(fy, endGroundY, su0);
      const ry1 = THREE.MathUtils.lerp(fy, endGroundY, su1);

      // Sloped approach roadway + wide concrete under-slab sealing any terrain-cutout seam between twin bores or retaining walls (zero white sky leaks!)
      asphaltBuilder.addQuad(
        ax - rightX * boreHalfW, ry0, az - rightZ * boreHalfW,
        ax + rightX * boreHalfW, ry0, az + rightZ * boreHalfW,
        bx + rightX * boreHalfW, ry1, bz + rightZ * boreHalfW,
        bx - rightX * boreHalfW, ry1, bz - rightZ * boreHalfW,
        tunnelAsphalt, 0, 1, 0
      );
      const sealW = boreHalfW + 1.35;
      concreteBuilder.addQuad(
        ax - rightX * sealW, ry0 - 0.12, az - rightZ * sealW,
        ax + rightX * sealW, ry0 - 0.12, az + rightZ * sealW,
        bx + rightX * sealW, ry1 - 0.12, bz + rightZ * sealW,
        bx - rightX * sealW, ry1 - 0.12, bz - rightZ * sealW,
        retainWallConcrete, 0, 1, 0
      );
      // Solid -3.0m dark concrete/earth under-skirt walls along both outer edges (zero white terrain void beneath ramp!)
      const skirtOut = boreHalfW + 1.35;
      const sl0x = ax - rightX * skirtOut, sl0z = az - rightZ * skirtOut;
      const sr0x = ax + rightX * skirtOut, sr0z = az + rightZ * skirtOut;
      const sl1x = bx - rightX * skirtOut, sl1z = bz - rightZ * skirtOut;
      const sr1x = bx + rightX * skirtOut, sr1z = bz + rightZ * skirtOut;
      concreteBuilder.addQuad(
        sl1x, ry1 - 3.0, sl1z, sl0x, ry0 - 3.0, sl0z,
        sl0x, ry0 + 0.05, sl0z, sl1x, ry1 + 0.05, sl1z,
        retainWallConcrete, -rightX, 0, -rightZ
      );
      concreteBuilder.addQuad(
        sr0x, ry0 - 3.0, sr0z, sr1x, ry1 - 3.0, sr1z,
        sr1x, ry1 + 0.05, sr1z, sr0x, ry0 + 0.05, sr0z,
        retainWallConcrete, rightX, 0, rightZ
      );

      // Approach road edge markings (+ per-cell yellow median & dashed lanes + tapered central Jersey barrier on unified twin-cell!)
      if (isUnifiedTwin) {
        const halfLanes = Math.max(1, Math.round(t.lanes / 2));
        for (const side of [-1, 1]) {
          const innerLat = side * (centerPierHalfW + 0.35);
          const outerLat = side * (roadHalfW - 0.45);
          asphaltBuilder.addQuad(
            ax + rightX * (innerLat - 0.14), ry0 + 0.03, az + rightZ * (innerLat - 0.14),
            ax + rightX * (innerLat + 0.14), ry0 + 0.03, az + rightZ * (innerLat + 0.14),
            bx + rightX * (innerLat + 0.14), ry1 + 0.03, bz + rightZ * (innerLat + 0.14),
            bx + rightX * (innerLat - 0.14), ry1 + 0.03, bz + rightZ * (innerLat - 0.14),
            laneYellow, 0, 1, 0
          );
          asphaltBuilder.addQuad(
            ax + rightX * (outerLat - 0.14), ry0 + 0.03, az + rightZ * (outerLat - 0.14),
            ax + rightX * (outerLat + 0.14), ry0 + 0.03, az + rightZ * (outerLat + 0.14),
            bx + rightX * (outerLat + 0.14), ry1 + 0.03, bz + rightZ * (outerLat + 0.14),
            bx + rightX * (outerLat - 0.14), ry1 + 0.03, bz + rightZ * (outerLat - 0.14),
            laneWhite, 0, 1, 0
          );
          if (halfLanes >= 2 && s % 2 === 0) {
            for (let l = 1; l < halfLanes; l++) {
              const frac = l / halfLanes;
              const lat = THREE.MathUtils.lerp(innerLat, outerLat, frac);
              asphaltBuilder.addQuad(
                ax + rightX * (lat - 0.10), ry0 + 0.03, az + rightZ * (lat - 0.10),
                ax + rightX * (lat + 0.10), ry0 + 0.03, az + rightZ * (lat + 0.10),
                bx + rightX * (lat + 0.10), ry1 + 0.03, bz + rightZ * (lat + 0.10),
                bx + rightX * (lat - 0.10), ry1 + 0.03, bz + rightZ * (lat - 0.10),
                laneWhite, 0, 1, 0
              );
            }
          }
        }
        // Tapered central concrete Jersey barrier continuing smoothly from central divider pier out along U-trough!
        const bH0 = THREE.MathUtils.lerp(1.05, 0.55, u0);
        const bH1 = THREE.MathUtils.lerp(1.05, 0.55, u1);
        concreteBuilder.addSlopedWallSegment(
          ax, az, ry0 - 0.25, ry0 + bH0,
          bx, bz, ry1 - 0.25, ry1 + bH1,
          rightX, rightZ, Math.min(0.32, centerPierHalfW * 0.78), retainWallConcrete
        );
      } else {
        for (const side of [-1, 1]) {
          const edgeC = side === -1 && t.isOneWay ? laneYellow : laneWhite;
          const lat = side * (roadHalfW - 0.45);
          asphaltBuilder.addQuad(
            ax + rightX * (lat - 0.14), ry0 + 0.03, az + rightZ * (lat - 0.14),
            ax + rightX * (lat + 0.14), ry0 + 0.03, az + rightZ * (lat + 0.14),
            bx + rightX * (lat + 0.14), ry1 + 0.03, bz + rightZ * (lat + 0.14),
            bx + rightX * (lat - 0.14), ry1 + 0.03, bz + rightZ * (lat - 0.14),
            edgeC, 0, 1, 0
          );
        }
      }

      // Flanking Retaining Walls (outer edge) OR sleek low concrete median Jersey barrier (shared twin-bore median!)
      for (const side of [-1, 1]) {
        const isSharedMedian = side < 0 ? siblingClear.leftShared : siblingClear.rightShared;
        if (isSharedMedian) {
          // Sleek 1.05m median Jersey divider between twin approach ramps (never slices into sibling ramp!)
          const medOff = boreHalfW + 0.18;
          const mx0 = ax + rightX * (side * medOff), mz0 = az + rightZ * (side * medOff);
          const mx1 = bx + rightX * (side * medOff), mz1 = bz + rightZ * (side * medOff);
          concreteBuilder.addSlopedWallSegment(
            mx0, mz0, ry0 - 0.35, ry0 + 1.05,
            mx1, mz1, ry1 - 0.35, ry1 + 1.05,
            rightX, rightZ, 0.24, retainWallConcrete
          );
          continue;
        }

        const wallThickHalf = 0.62;
        const wallOffset = boreHalfW + wallThickHalf - 0.12;
        const wx0 = ax + rightX * (side * wallOffset);
        const wz0 = az + rightZ * (side * wallOffset);
        const wx1 = bx + rightX * (side * wallOffset);
        const wz1 = bz + rightZ * (side * wallOffset);

        const terr0 = this.terrain.getHeightAt(wx0 + rightX * side * 2.0, wz0 + rightZ * side * 2.0);
        const terr1 = this.terrain.getHeightAt(wx1 + rightX * side * 2.0, wz1 + rightZ * side * 2.0);

        const top0 = Math.max(terr0 + 0.55, ry0 + 1.15);
        const top1 = Math.max(terr1 + 0.55, ry1 + 1.15);

        concreteBuilder.addSlopedWallSegment(
          wx0, wz0, ry0 - 2.8, top0,
          wx1, wz1, ry1 - 2.8, top1,
          rightX, rightZ, wallThickHalf, retainWallConcrete
        );
        // Smooth architectural concrete coping rail crowning the parabolic U-trough retaining wall
        if (isUnifiedTwin) {
          concreteBuilder.addSlopedWallSegment(
            wx0, wz0, top0, top0 + 0.34,
            wx1, wz1, top1, top1 + 0.34,
            rightX, rightZ, wallThickHalf + 0.14, wingWallConcrete
          );
        }

        // Translucent blue-grey acoustic soundproof panels atop outer expressway retaining walls
        // (Omit when this portal feeds directly into a full-enclosure semicircular soundproof arch tunnel!)
        if ((isMotorway || t.cls === 'trunk') && !feedsSoundproofArch) {
          const panelH = isMotorway ? 3.2 : 2.1;
          glassBarrierBuilder.addQuad(
            wx0, top0 + 0.1, wz0,
            wx1, top1 + 0.1, wz1,
            wx1, top1 + panelH, wz1,
            wx0, top0 + panelH, wz0,
            glassBlueGrey,
            side * rightX, 0, side * rightZ,
            true
          );
          concreteBuilder.addYawBox(
            wx0, top0 + panelH * 0.5, wz0,
            0.22, panelH + 0.15, 0.22,
            outX, outZ, steelDark
          );
        }
      }
    }

    // Solid DOUBLE-SIDED entry lip cross-skirt wall (-12.0m) sealing both sides at s=approachLen (zero white skybox wedge!)
    const lipOut = boreHalfW + 1.65;
    concreteBuilder.addQuad(
      endX - rightX * lipOut, endGroundY - 12.0, endZ - rightZ * lipOut,
      endX + rightX * lipOut, endGroundY - 12.0, endZ + rightZ * lipOut,
      endX + rightX * lipOut, endGroundY + 0.02, endZ + rightZ * lipOut,
      endX - rightX * lipOut, endGroundY + 0.02, endZ - rightZ * lipOut,
      retainWallConcrete, outX, 0, outZ
    );
    concreteBuilder.addQuad(
      endX + rightX * lipOut, endGroundY - 12.0, endZ + rightZ * lipOut,
      endX - rightX * lipOut, endGroundY - 12.0, endZ - rightZ * lipOut,
      endX - rightX * lipOut, endGroundY + 0.02, endZ - rightZ * lipOut,
      endX + rightX * lipOut, endGroundY + 0.02, endZ + rightZ * lipOut,
      retainWallConcrete, -outX, 0, -outZ
    );
    // Only emit flush asphalt lip feather quad when joined smoothly at ground level (never float across an elevated bridge gap!)
    if (Math.abs(endGroundY - (gy + 0.44)) <= 1.0) {
      const lipA_x = endX - outX * 0.4, lipA_z = endZ - outZ * 0.4;
      const lipB_x = endX + outX * 2.2, lipB_z = endZ + outZ * 2.2;
      asphaltBuilder.addQuad(
        lipA_x - rightX * boreHalfW, endGroundY + 0.008, lipA_z - rightZ * boreHalfW,
        lipA_x + rightX * boreHalfW, endGroundY + 0.008, lipA_z + rightZ * boreHalfW,
        lipB_x + rightX * boreHalfW, endGroundY + 0.008, lipB_z + rightZ * boreHalfW,
        lipB_x - rightX * boreHalfW, endGroundY + 0.008, lipB_z - rightZ * boreHalfW,
        tunnelAsphalt, 0, 1, 0
      );
    }

    // 4. Overhead Perforated Daylight Transition Louver Canopy (광량조절 루버) clamped strictly inside safe approachLen!
    if ((isMotorway || t.cls === 'trunk') && !feedsSoundproofArch && approachLen > 12.0) {
      const louverSpan = Math.min(isMotorway ? 18.0 : 12.0, (approachLen - 4.0) * 0.55);
      const louverY = fy + clr + 0.45;
      for (let d = 3.2; d <= louverSpan; d += 2.6) {
        const lx = px + outX * d;
        const lz = pz + outZ * d;
        concreteBuilder.addYawBox(
          lx, louverY, lz,
          boreHalfW * 2 + 0.6, 0.34, 0.55,
          outX, outZ, wingWallConcrete
        );
      }
    }
  }

  private sampleCenterlineAt(
    sampled: [number, number][],
    cumDist: number[],
    floorYs: number[],
    tangents: [number, number][],
    normals: [number, number][],
    targetDist: number
  ): { pos: [number, number]; tan: [number, number]; norm: [number, number]; floorY: number } {
    let idx = 0;
    while (idx < cumDist.length - 2 && cumDist[idx + 1] < targetDist) idx++;
    const segLen = Math.max(0.01, cumDist[idx + 1] - cumDist[idx]);
    const u = THREE.MathUtils.clamp((targetDist - cumDist[idx]) / segLen, 0, 1);
    return {
      pos: [
        THREE.MathUtils.lerp(sampled[idx][0], sampled[idx + 1][0], u),
        THREE.MathUtils.lerp(sampled[idx][1], sampled[idx + 1][1], u),
      ],
      tan: tangents[idx],
      norm: normals[idx],
      floorY: THREE.MathUtils.lerp(floorYs[idx], floorYs[idx + 1], u),
    };
  }

  private registerTunnelTrafficSpline(
    t: TunnelRecord,
    sampled: [number, number][],
    floorYs: number[]
  ): void {
    const sZone = this.portalApproachByKey.get(this.portalKey(t.startPortal));
    const eZone = this.portalApproachByKey.get(this.portalKey(t.endPortal));
    const startApproach = sZone?.approachLen ?? computeTunnelApproachLen(t.startPortal.groundY, t.startPortal.floorY);
    const endApproach = eZone?.approachLen ?? computeTunnelApproachLen(t.endPortal.groundY, t.endPortal.floorY);

    const pts3d: THREE.Vector3[] = [];
    // Lead-in ramp outside startPortal
    const sOutX = -Math.cos(t.startPortal.yaw);
    const sOutZ = -Math.sin(t.startPortal.yaw);
    const sEndX = t.startPortal.x + sOutX * startApproach;
    const sEndZ = t.startPortal.z + sOutZ * startApproach;
    const sEndY = sZone?.endRampY ?? (this.terrain.getHeightAt(sEndX, sEndZ) + 0.34);
    for (let k = 3; k >= 1; k--) {
      const u = k / 3;
      const su = u * u * (3 - 2 * u);
      pts3d.push(
        new THREE.Vector3(
          t.startPortal.x + sOutX * (startApproach * u),
          THREE.MathUtils.lerp(t.startPortal.floorY + 0.08, sEndY, su),
          t.startPortal.z + sOutZ * (startApproach * u)
        )
      );
    }

    // Tunnel interior points
    for (let i = 0; i < sampled.length; i++) {
      pts3d.push(new THREE.Vector3(sampled[i][0], floorYs[i] + 0.08, sampled[i][1]));
    }

    // Lead-out ramp outside endPortal
    const eOutX = -Math.cos(t.endPortal.yaw);
    const eOutZ = -Math.sin(t.endPortal.yaw);
    const eEndX = t.endPortal.x + eOutX * endApproach;
    const eEndZ = t.endPortal.z + eOutZ * endApproach;
    const eEndY = eZone?.endRampY ?? (this.terrain.getHeightAt(eEndX, eEndZ) + 0.34);
    for (let k = 1; k <= 3; k++) {
      const u = k / 3;
      const su = u * u * (3 - 2 * u);
      pts3d.push(
        new THREE.Vector3(
          t.endPortal.x + eOutX * (endApproach * u),
          THREE.MathUtils.lerp(t.endPortal.floorY + 0.08, eEndY, su),
          t.endPortal.z + eOutZ * (endApproach * u)
        )
      );
    }

    const cum: number[] = [0];
    let tot = 0;
    for (let i = 1; i < pts3d.length; i++) {
      tot += pts3d[i].distanceTo(pts3d[i - 1]);
      cum.push(tot);
    }
    if (tot < 60) return;

    const speed = t.cls === 'motorway' ? 24 : 18;
    if (t.isOneWay) {
      this.trafficSplines.push({
        pts: pts3d,
        cumulativeLen: cum,
        totalLen: tot,
        laneOffset: t.width * 0.12,
        speedLimit: speed,
      });
      // Add a second parallel lane spline on wide expressway tunnels like 5-lane 동탄터널!
      if (t.lanes >= 4) {
        this.trafficSplines.push({
          pts: pts3d,
          cumulativeLen: cum,
          totalLen: tot,
          laneOffset: -t.width * 0.16,
          speedLimit: speed * 1.08,
        });
      }
    } else {
      const laneOffset = t.width * 0.24;
      this.trafficSplines.push({
        pts: pts3d,
        cumulativeLen: cum,
        totalLen: tot,
        laneOffset,
        speedLimit: speed,
      });
      const rev = [...pts3d].reverse();
      const revCum = [0];
      let rTot = 0;
      for (let i = 1; i < rev.length; i++) {
        rTot += rev[i].distanceTo(rev[i - 1]);
        revCum.push(rTot);
      }
      this.trafficSplines.push({
        pts: rev,
        cumulativeLen: revCum,
        totalLen: rTot,
        laneOffset,
        speedLimit: speed,
      });
    }
  }

  /** Creates cached high-resolution Korean highway green (#006747) or arterial blue (#0052a4) tunnel nameboard */
  private getPortalNameboardTexture(
    label: string,
    isMotorway: boolean,
    lengthM: number
  ): THREE.CanvasTexture {
    const cleanLabel = (label || '터널').trim();
    const roundedLen = Math.round(lengthM / 10) * 10;
    const key = `${cleanLabel}_${isMotorway ? 'm' : 'u'}_${roundedLen}`;
    const cached = this.portalSignTexCache.get(key);
    if (cached) return cached;

    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;

    // Signature Korean Expressway Green (#006747) or Urban Arterial Blue (#0052a4)
    ctx.fillStyle = isMotorway ? '#006747' : '#0052a4';
    ctx.fillRect(0, 0, 512, 128);

    // Crisp white Korean road-sign outer border
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 7;
    ctx.strokeRect(8, 8, 496, 112);

    // Main Korean tunnel name
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const fontSize = cleanLabel.length > 7 ? 38 : 50;
    ctx.font = `700 ${fontSize}px "Noto Sans KR", "Malgun Gothic", sans-serif`;
    ctx.fillText(cleanLabel, 256, 52);

    // Length & English subtitle
    ctx.fillStyle = 'rgba(240, 248, 245, 0.92)';
    ctx.font = '600 22px "Inter", "Noto Sans KR", sans-serif';
    const subText = cleanLabel.includes('동탄터널')
      ? `Dongtan Tunnel · L=${lengthM.toLocaleString()}m`
      : `L = ${lengthM.toLocaleString()}m`;
    ctx.fillText(subText, 256, 98);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    this.portalSignTexCache.set(key, tex);
    return tex;
  }

  private getChevronTexture(): THREE.CanvasTexture {
    if (this.chevronTex) return this.chevronTex;
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#f2c511';
    ctx.fillRect(0, 0, 64, 256);
    ctx.fillStyle = '#1c1e21';
    for (let y = -64; y < 320; y += 44) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(64, y + 26);
      ctx.lineTo(64, y + 48);
      ctx.lineTo(0, y + 22);
      ctx.closePath();
      ctx.fill();
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    this.chevronTex = tex;
    return tex;
  }

  private getLcsArrowTexture(): THREE.CanvasTexture {
    if (this.lcsArrowTex) return this.lcsArrowTex;
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#14181d';
    ctx.fillRect(0, 0, 64, 64);
    ctx.strokeStyle = '#363d45';
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, 60, 60);
    // Bright green downward lane-open arrow (↓)
    ctx.fillStyle = '#22c55e';
    ctx.beginPath();
    ctx.moveTo(26, 10);
    ctx.lineTo(38, 10);
    ctx.lineTo(38, 34);
    ctx.lineTo(50, 34);
    ctx.lineTo(32, 54);
    ctx.lineTo(14, 34);
    ctx.lineTo(26, 34);
    ctx.closePath();
    ctx.fill();

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    this.lcsArrowTex = tex;
    return tex;
  }

  /**
   * Builds 3D concrete vehicle bridges AND pedestrian footbridges over ALL waterways
   * (box-girder decks, solid abutments on both banks, guardrails & deep riverbed piers descending to bedY - 2.6m),
   * spatially chunked into a 4x4 grid for distance-blur shadow/visibility LOD!
   */
  private buildBridges(bridges: BridgeRecord[]): void {
    if (!bridges.length) return;

    const girderCol = new THREE.Color('#7f7d77');
    const footDeckCol = new THREE.Color('#7d634a');
    const pierCol = new THREE.Color('#74726c');
    const capCol = new THREE.Color('#888680');
    const abutmentCol = new THREE.Color('#6f6d67');
    const railSteel = new THREE.Color('#4a525c');
    const railBarrier = new THREE.Color('#8c8a84');

    const concreteMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.86,
      metalness: 0.04,
    });
    this.attachNightLightField(concreteMat, 'bridge_conc', 0.44, 0.38, 0.28, 0.04);
    const steelMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.45,
      metalness: 0.65,
    });
    const viaductGlassMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      roughness: 0.14,
      metalness: 0.38,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const viaductGlassCol = new THREE.Color('#6a93aa');

    const CHUNK_SIZE = 1600;
    const buckets = new Map<
      string,
      { concrete: ColorMeshBuilder; steel: ColorMeshBuilder; glass: ColorMeshBuilder; box: THREE.Box3 }
    >();

    const getBucket = (cx: number, cz: number) => {
      const key = `${Math.floor(cx / CHUNK_SIZE)}_${Math.floor(cz / CHUNK_SIZE)}`;
      let bkt = buckets.get(key);
      if (!bkt) {
        bkt = {
          concrete: new ColorMeshBuilder(),
          steel: new ColorMeshBuilder(),
          glass: new ColorMeshBuilder(),
          box: new THREE.Box3(),
        };
        buckets.set(key, bkt);
      }
      return bkt;
    };

    for (const b of bridges) {
      if (!b.pts || b.pts.length < 2) continue;
      const isFoot = b.cls === 'footway';
      const rawStart = b.pts[0];
      const rawEnd = b.pts[b.pts.length - 1];
      const matchedRoad = this.matchBridgeRoadSpan(rawStart[0], rawStart[1], rawEnd[0], rawEnd[1]);
      const isFootOverpass =
        isFoot && (Boolean(b.overRoad) || (b.layer ?? 0) >= 1 || Boolean(matchedRoad?.overRoad));
      // Never render low wooden footbridge girders slicing transversely through a highway bridge (elevated 보도육교 overpasses sit +5.6m above!)
      if (isFoot && !isFootOverpass && this.footwayCrossesVehicleBridge(b.pts)) continue;
      const halfW = Math.max(isFootOverpass ? 1.85 : 1.2, b.width * 0.5);

      const bkt = getBucket(b.x, b.z);
      const concreteBuilder = bkt.concrete;
      const steelBuilder = bkt.steel;
      const glassBuilder = bkt.glass;

      // Skip dry-land BridgeRecords whose parent road was demoted to at-grade layer=0 (e.g. Dongbu-daero beside Yeongcheon Underpass!)
      if (!b.overWater && !isFootOverpass && !matchedRoad && ((b.layer ?? 0) >= 1 || b.overRoad)) continue;
      const effLayer = isFoot
        ? isFootOverpass
          ? Math.max(1, b.layer ?? matchedRoad?.layer ?? 1)
          : 0
        : matchedRoad
          ? matchedRoad.layer
          : Math.max(0, b.layer ?? 0);
      const isElevated = !isFoot && (effLayer >= 1 || (matchedRoad ? matchedRoad.overRoad && effLayer >= 1 : Boolean(b.overRoad)));
      if (!b.overWater && !isElevated && !isFootOverpass) continue;
      let deckThick = isFootOverpass
        ? 0.42
        : isFoot
          ? 0.50
          : isElevated
            ? b.cls === 'motorway' || b.cls === 'trunk'
              ? 1.45
              : 1.15
            : b.cls === 'motorway' || b.cls === 'trunk'
              ? 1.25
              : 0.85;

      let pts: [number, number][];
      let deckYs: number[];
      let totalLen = 0;
      const cum: number[] = [0];

      if (matchedRoad?.pts && matchedRoad.deckYs && matchedRoad.pts.length >= 2) {
        // Reuse the EXACT resampled curved polyline & stitched deckYs for ALL matched bridges (both flush stream bridges & elevated viaducts!)
        pts = matchedRoad.pts;
        deckYs = matchedRoad.deckYs;
        for (let i = 1; i < pts.length; i++) {
          totalLen += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
          cum.push(totalLen);
        }
        if (totalLen < 3.5) continue;
        for (let i = 0; i < pts.length; i++) {
          bkt.box.expandByPoint(new THREE.Vector3(pts[i][0], deckYs[i] + (isElevated ? 3.5 : 1.2), pts[i][1]));
          bkt.box.expandByPoint(
            new THREE.Vector3(pts[i][0], Math.min(this.terrain.getHeightAt(pts[i][0], pts[i][1]), b.bedY) - 2.6, pts[i][1])
          );
        }
      } else {
        // Resample bridge polyline cleanly
        pts = [b.pts[0]];
        for (let i = 1; i < b.pts.length; i++) {
          const [x0, z0] = b.pts[i - 1];
          const [x1, z1] = b.pts[i];
          const d = Math.hypot(x1 - x0, z1 - z0);
          totalLen += d;
          const steps = Math.max(1, Math.ceil(d / 8.0));
          for (let s = 1; s <= steps; s++) {
            const u = s / steps;
            pts.push([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u]);
          }
        }
        if (totalLen < 3.5) continue;

        const pStart = pts[0];
        const pEnd = pts[pts.length - 1];
        const layerOff = RoadAndWaterBuilder.LAYER_Y[b.cls] ?? 0.25;
        const elevFallbackLift = isElevated
          ? Math.min(20.0, Math.max(1, effLayer) * RoadAndWaterBuilder.LAYER_LIFT_M)
          : 0;
        const minWaterClear = isFoot
          ? 0.95
          : b.cls === 'motorway' || b.cls === 'trunk'
            ? 1.55
            : 1.15;
        const fallbackStartY = (() => {
          const yT = this.terrain.getHeightAt(pStart[0], pStart[1]) + layerOff + elevFallbackLift;
          const wY = this.getNearbyWaterY(pStart[0], pStart[1], 11.0);
          return wY !== null ? Math.max(yT, wY + minWaterClear) : yT;
        })();
        const fallbackEndY = (() => {
          const yT = this.terrain.getHeightAt(pEnd[0], pEnd[1]) + layerOff + elevFallbackLift;
          const wY = this.getNearbyWaterY(pEnd[0], pEnd[1], 11.0);
          return wY !== null ? Math.max(yT, wY + minWaterClear) : yT;
        })();
        const startBankY = matchedRoad ? matchedRoad.startY : fallbackStartY;
        const endBankY = matchedRoad ? matchedRoad.endY : fallbackEndY;

        for (let i = 1; i < pts.length; i++) {
          cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
        }

        // Pure straight linear bridge grade from startBankY to endBankY (0.00m vertical step at both abutments!)
        deckYs = pts.map((pt, i) => {
          const u = totalLen > 0.01 ? cum[i] / totalLen : 0;
          const linY = THREE.MathUtils.lerp(startBankY, endBankY, u);
          const interiorW = Math.sin(u * Math.PI);
          const terrY =
            this.terrain.getHeightAt(pt[0], pt[1]) +
            layerOff +
            (isElevated ? Math.max(4.8, elevFallbackLift - 1.2) : 0);
          const wY = !isElevated ? this.getNearbyWaterY(pt[0], pt[1], 9.5) : null;
          const minClearY = isElevated ? terrY : wY !== null ? wY + 0.78 : -1e9;
          const y = isElevated ? linY + Math.max(0, minClearY - linY) * interiorW : Math.max(linY, minClearY);
          bkt.box.expandByPoint(new THREE.Vector3(pt[0], y + (isElevated ? 3.5 : 1.2), pt[1]));
          bkt.box.expandByPoint(new THREE.Vector3(pt[0], Math.min(this.terrain.getHeightAt(pt[0], pt[1]), b.bedY) - 2.6, pt[1]));
          return y;
        });
      }

      // Keep flush stream bridge girder soffit cleanly above water without ever forcing the roadway into a camel-back hump!
      if (!isElevated && b.overWater && deckYs.length > 0) {
        const midPt = pts[Math.floor(pts.length * 0.5)];
        const localW = this.getNearbyWaterY(midPt[0], midPt[1], 11.0);
        if (localW !== null) {
          let minDeckY = Infinity;
          for (let i = 0; i < deckYs.length; i++) {
            if (deckYs[i] < minDeckY) minDeckY = deckYs[i];
          }
          deckThick = Math.min(deckThick, Math.max(0.42, minDeckY - localW - 0.16));
        }
      }

      // Compute smooth averaged vertex tangents & mitered normals along the polyline so curved bridges have seamless mitered girders & railings!
      const vTans: [number, number][] = [];
      const vNorms: [number, number][] = [];
      for (let i = 0; i < pts.length; i++) {
        let tx = 0, tz = 0;
        if (i < pts.length - 1) {
          const dx = pts[i + 1][0] - pts[i][0];
          const dz = pts[i + 1][1] - pts[i][1];
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        if (i > 0) {
          const dx = pts[i][0] - pts[i - 1][0];
          const dz = pts[i][1] - pts[i - 1][1];
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        const tl = Math.hypot(tx, tz) || 1;
        tx /= tl; tz /= tl;
        vTans.push([tx, tz]);
        vNorms.push([-tz, tx]);
      }

      const addViaductSoundBarrier =
        isElevated && (b.cls === 'motorway' || b.cls === 'trunk') && totalLen >= 22.0;

      // Dedicated architectural Korean Pedestrian Overpass (보도육교): slender steel-truss arch + glass balustrades + curb-outside piers + stairs & ADA ramps!
      if (isFootOverpass) {
        const deckSilver = new THREE.Color('#c2cad4');
        const archWhite = new THREE.Color('#e2e7ee');
        const overGlass = new THREE.Color('#8db8cf');
        const stairConc = new THREE.Color('#b8bdc4');
        let overpassY = deckYs[0];
        for (let i = 1; i < deckYs.length; i++) overpassY = Math.max(overpassY, deckYs[i]);
        // Guarantee >= 5.6m clear vertical headroom above ALL ground terrain & crossed vehicle roads beneath!
        for (let i = 0; i < pts.length; i++) {
          const [px, pz] = pts[i];
          const gY = this.terrain.getHeightAt(px, pz);
          const roadY = this.surfaceRoadLookup ? this.surfaceRoadLookup(px, pz, 12.0) : null;
          overpassY = Math.max(overpassY, gY + 5.6, (roadY ?? -1e9) + 5.6);
        }
        for (let i = 0; i < pts.length - 1; i++) {
          const [x0, z0] = pts[i];
          const [x1, z1] = pts[i + 1];
          const [nx0, nz0] = vNorms[i];
          const [nx1, nz1] = vNorms[i + 1];
          const [tx0, tz0] = vTans[i];
          const u0 = totalLen > 0.01 ? cum[i] / totalLen : 0;
          const u1 = totalLen > 0.01 ? cum[i + 1] / totalLen : 1;
          const yTop0 = overpassY - 0.04;
          const yTop1 = overpassY - 0.04;
          concreteBuilder.addMiteredBeamSegment(
            x0, z0, yTop0 - deckThick, yTop0, nx0, nz0,
            x1, z1, yTop1 - deckThick, yTop1, nx1, nz1,
            halfW + 0.18, deckSilver, i === 0, i === pts.length - 2
          );
          const archRise0 = 1.45 * Math.sin(u0 * Math.PI);
          const archRise1 = 1.45 * Math.sin(u1 * Math.PI);
          for (const side of [-1, 1]) {
            const eOff = side * (halfW + 0.10);
            const gx0 = x0 + nx0 * eOff, gz0 = z0 + nz0 * eOff;
            const gx1 = x1 + nx1 * eOff, gz1 = z1 + nz1 * eOff;
            // Translucent tempered glass safety balustrade (1.25m)
            glassBuilder.addQuad(
              gx0, yTop0 + 0.04, gz0,
              gx1, yTop1 + 0.04, gz1,
              gx1, yTop1 + 1.25, gz1,
              gx0, yTop0 + 1.25, gz0,
              overGlass, side * nx0, 0, side * nz0, true
            );
            // Stainless steel handrail beam
            steelBuilder.addMiteredBeamSegment(
              gx0, gz0, yTop0 + 1.22, yTop0 + 1.32, nx0, nz0,
              gx1, gz1, yTop1 + 1.22, yTop1 + 1.32, nx1, nz1,
              0.06, archWhite, i === 0, i === pts.length - 2
            );
            // Curved architectural white-steel truss arch chord over the carriageway
            if (totalLen >= 16.0) {
              steelBuilder.addMiteredBeamSegment(
                gx0, gz0, yTop0 + 1.32 + archRise0, yTop0 + 1.54 + archRise0, nx0, nz0,
                gx1, gz1, yTop1 + 1.32 + archRise1, yTop1 + 1.54 + archRise1, nx1, nz1,
                0.09, archWhite, false, false
              );
              // Vertical truss hanger post
              steelBuilder.addYawBox(
                gx0, yTop0 + 0.72 + archRise0 * 0.5, gz0,
                0.09, 1.36 + archRise0, 0.09, tx0, tz0, archWhite
              );
            }
          }
          // Overhead arch cross-tie brace near midspan
          if (totalLen >= 22.0 && u0 >= 0.25 && u0 <= 0.75 && i % 2 === 0) {
            steelBuilder.addYawBox(
              x0, yTop0 + 1.48 + archRise0, z0,
              halfW * 2 + 0.28, 0.14, 0.14, tx0, tz0, archWhite
            );
          }
        }
        // Curb-outside steel piers + clean descending stairs & side ADA ramps at both ends!
        for (const endIdx of [0, pts.length - 1]) {
          const [ex, ez] = pts[endIdx];
          const refIdx = endIdx === 0 ? 1 : pts.length - 2;
          const outDx = ex - pts[refIdx][0], outDz = ez - pts[refIdx][1];
          const outL = Math.hypot(outDx, outDz) || 1;
          const otx = outDx / outL, otz = outDz / outL;
          const onx = -otz, onz = otx;
          const gY = this.terrain.getHeightAt(ex, ez) + 0.12;
          const dropH = Math.max(2.0, overpassY - gY);

          // Place twin steel columns slightly outside the end (only if off vehicle lanes!)
          for (const side of [-1, 1]) {
            const px = ex + onx * side * (halfW - 0.15);
            const pz = ez + onz * side * (halfW - 0.15);
            if (!this.isPointOnLowerVehicleRoad(px, pz, 1.6, 0)) {
              const pBot = this.terrain.getHeightAt(px, pz) - 1.5;
              const pH = Math.max(1.0, overpassY - deckThick - pBot);
              steelBuilder.addYawBox(px, pBot + pH * 0.5, pz, 0.42, pH, 0.42, otx, otz, deckSilver);
            }
          }
          // Landing deck platform extending 2.4m
          const lx = ex + otx * 1.2, lz = ez + otz * 1.2;
          concreteBuilder.addYawBox(lx, overpassY - deckThick * 0.5 - 0.04, lz, halfW * 2 + 0.36, deckThick, 2.4, otx, otz, deckSilver);

          // Descending architectural concrete stair flight (10m run) + handrail side stringers
          const stairRun = Math.min(11.5, Math.max(7.5, dropH * 1.65));
          const sx0 = ex + otx * 2.2, sz0 = ez + otz * 2.2;
          const sx1 = sx0 + otx * stairRun, sz1 = sz0 + otz * stairRun;
          const endGroundY = this.terrain.getHeightAt(sx1, sz1) + 0.12;
          const segSteps = 8;
          for (let s = 0; s < segSteps; s++) {
            const t0 = s / segSteps, t1 = (s + 1) / segSteps;
            const ax = THREE.MathUtils.lerp(sx0, sx1, t0), az = THREE.MathUtils.lerp(sz0, sz1, t0);
            const bx = THREE.MathUtils.lerp(sx0, sx1, t1), bz = THREE.MathUtils.lerp(sz0, sz1, t1);
            const sy0 = THREE.MathUtils.lerp(overpassY - 0.04, endGroundY, t0);
            const sy1 = THREE.MathUtils.lerp(overpassY - 0.04, endGroundY, t1);
            concreteBuilder.addMiteredBeamSegment(
              ax, az, sy0 - 0.32, sy0, onx, onz,
              bx, bz, sy1 - 0.32, sy1, onx, onz,
              1.15, stairConc, s === 0, s === segSteps - 1
            );
            for (const rs of [-1, 1]) {
              steelBuilder.addMiteredBeamSegment(
                ax + onx * rs * 1.12, az + onz * rs * 1.12, sy0 + 0.92, sy0 + 1.00, onx, onz,
                bx + onx * rs * 1.12, bz + onz * rs * 1.12, sy1 + 0.92, sy1 + 1.00, onx, onz,
                0.05, archWhite, false, false
              );
            }
          }
          // Compact side ADA elevator/ramp shaft tower on right edge of landing
          const elevX = lx + onx * (halfW + 1.35), elevZ = lz + onz * (halfW + 1.35);
          if (!this.isPointOnLowerVehicleRoad(elevX, elevZ, 1.5, 0)) {
            const eBot = this.terrain.getHeightAt(elevX, elevZ) - 0.5;
            const eH = overpassY + 2.8 - eBot;
            steelBuilder.addYawBox(elevX, eBot + eH * 0.5, elevZ, 1.95, eH, 1.95, otx, otz, deckSilver);
            concreteBuilder.addYawBox(elevX, overpassY + 2.95, elevZ, 2.2, 0.35, 2.2, otx, otz, archWhite);
          }
        }
        bkt.box.expandByPoint(new THREE.Vector3(b.x, overpassY + 3.5, b.z));
        continue;
      }

      // Mitered polyline-following box-girder / footbridge deck + side crash parapets, guardrails & elevated noise barriers
      for (let i = 0; i < pts.length - 1; i++) {
        const [x0, z0] = pts[i];
        const [x1, z1] = pts[i + 1];
        const [nx0, nz0] = vNorms[i];
        const [nx1, nz1] = vNorms[i + 1];
        const [tx0, tz0] = vTans[i];
        const isFirst = i === 0;
        const isLast = i === pts.length - 2;
        // Keep structural girder strictly BELOW road/footpath deck surface (buried -0.16m on unified decks so staggered abutments never show!)
        const innerSide = !isFoot ? matchedRoad?.pairedInnerSide : undefined;
        const isPairedUnified = innerSide !== undefined && matchedRoad?.medianType !== 'curbed_green';
        const girderDrop = isFoot ? 0.05 : isPairedUnified ? 0.16 : 0.08;
        const y0 = deckYs[i] - girderDrop;
        const y1 = deckYs[i + 1] - girderDrop;

        const innerExpRaw =
          isPairedUnified &&
          matchedRoad?.innerExpand &&
          i + 1 < matchedRoad.innerExpand.length
            ? Math.max(0, (matchedRoad.innerExpand[i] + matchedRoad.innerExpand[i + 1]) * 0.5)
            : 0;
        const hasUnifiedInner = isPairedUnified && innerSide !== undefined;

        if (hasUnifiedInner && innerExpRaw > 0.02 && innerSide !== undefined) {
          // Asymmetric unified wide box-girder deck extending seamlessly across the shared center seam (zero air slit!)
          const outerExtra = isElevated ? 0.48 : 0.35;
          const innerTotal = halfW + innerExpRaw + 0.25;
          const outerTotal = halfW + outerExtra;
          const beamHalfW = (innerTotal + outerTotal) * 0.5;
          const shift = innerSide * (innerTotal - outerTotal) * 0.5;
          concreteBuilder.addMiteredBeamSegment(
            x0 + nx0 * shift, z0 + nz0 * shift, y0 - deckThick, y0, nx0, nz0,
            x1 + nx1 * shift, z1 + nz1 * shift, y1 - deckThick, y1, nx1, nz1,
            beamHalfW,
            girderCol,
            isFirst,
            isLast
          );
        } else {
          concreteBuilder.addMiteredBeamSegment(
            x0, z0, y0 - deckThick, y0, nx0, nz0,
            x1, z1, y1 - deckThick, y1, nx1, nz1,
            halfW + (isFoot ? 0.22 : isElevated ? 0.48 : 0.35),
            isFoot ? footDeckCol : girderCol,
            isFirst,
            isLast
          );
        }

        for (const side of [-1, 1]) {
          // Suppress inner concrete crash parapet, handrail & sound barrier on paired unified bridges!
          if (hasUnifiedInner && side === innerSide) continue;
          const edgeOff = side * (halfW + (isFoot ? 0.12 : isElevated ? 0.24 : 0.18));
          const gx0 = x0 + nx0 * edgeOff, gz0 = z0 + nz0 * edgeOff;
          const gx1 = x1 + nx1 * edgeOff, gz1 = z1 + nz1 * edgeOff;
          // Never slash concrete bridge crash parapets or guardrails across an at-grade intersecting road!
          if (
            !isFoot &&
            !isElevated &&
            (this.isAtGradeCrossStreet(gx0, gz0, tx0, tz0, y0, 5.5) ||
              this.isAtGradeCrossStreet((gx0 + gx1) * 0.5, (gz0 + gz1) * 0.5, tx0, tz0, (y0 + y1) * 0.5, 5.5) ||
              this.isAtGradeCrossStreet(gx1, gz1, tx0, tz0, y1, 5.5))
          ) {
            continue;
          }
          if (!isFoot) {
            const parapetH = isElevated ? 0.95 : 0.52;
            concreteBuilder.addMiteredBeamSegment(
              gx0, gz0, y0 - 0.12, y0 + parapetH, nx0, nz0,
              gx1, gz1, y1 - 0.12, y1 + parapetH, nx1, nz1,
              isElevated ? 0.26 : 0.22,
              railBarrier,
              isFirst,
              isLast
            );
            if (
              addViaductSoundBarrier &&
              (!matchedRoad?.isOneWay || side === matchedRoad.outerBarrierSide)
            ) {
              const glassTop = parapetH + 2.15;
              glassBuilder.addQuad(
                gx0, y0 + parapetH, gz0,
                gx1, y1 + parapetH, gz1,
                gx1, y1 + glassTop, gz1,
                gx0, y0 + glassTop, gz0,
                viaductGlassCol,
                side * nx0, 0, side * nz0,
                true
              );
              steelBuilder.addMiteredBeamSegment(
                gx0, gz0, y0 + glassTop - 0.06, y0 + glassTop + 0.08, nx0, nz0,
                gx1, gz1, y1 + glassTop - 0.06, y1 + glassTop + 0.08, nx1, nz1,
                0.10,
                railSteel,
                isFirst,
                isLast
              );
              steelBuilder.addYawBox(
                gx0, y0 + parapetH + 1.08, gz0,
                0.16, 2.2, 0.16,
                tx0, tz0, railSteel
              );
            }
          } else {
            // Sleek mid-rail for pedestrian footbridges
            steelBuilder.addMiteredBeamSegment(
              gx0, gz0, y0 + 0.48, y0 + 0.56, nx0, nz0,
              gx1, gz1, y1 + 0.48, y1 + 0.56, nx1, nz1,
              0.05,
              railSteel,
              isFirst,
              isLast
            );
          }
          // Upper horizontal steel handrail beam
          const railY = isElevated ? 1.20 : 1.02;
          steelBuilder.addMiteredBeamSegment(
            gx0, gz0, y0 + railY - 0.06, y0 + railY + 0.06, nx0, nz0,
            gx1, gz1, y1 + railY - 0.06, y1 + railY + 0.06, nx1, nz1,
            0.07,
            railSteel,
            isFirst,
            isLast
          );
          // Vertical steel railing stanchion
          steelBuilder.addYawBox(
            gx0,
            y0 + (isFoot ? 0.54 : isElevated ? 1.08 : 0.78),
            gz0,
            0.09,
            isFoot ? 1.04 : isElevated ? 0.34 : 0.56,
            0.09,
            tx0,
            tz0,
            railSteel
          );
        }
      }

      const emitViaductPier = (
        px: number,
        pz: number,
        ntx: number,
        ntz: number,
        girderBotY: number,
        isEndBent = false
      ) => {
        const nx = -ntz, nz = ntx;
        const terrAtP = this.terrain.getHeightAt(px, pz);
        const localW = b.overWater ? this.getNearbyWaterY(px, pz, 14.0) : null;
        // Seat all over-water pier footings >=3.5m below the deepest -5m..-7.5m carved stream bed so zero piers float!
        const bedFloorY = b.overWater
          ? Math.min(terrAtP, b.bedY, localW !== null ? localW - 3.5 : 1e9) - 3.5
          : terrAtP - 3.0;
        const pierH = girderBotY - bedFloorY;
        if (pierH < 0.8) return;

        const needsStraddle =
          isElevated &&
          this.isPointOnLowerVehicleRoad(px, pz, 1.8, Math.max(0, effLayer - 1));

        if (needsStraddle) {
          // Portal Straddle Bent (문형 교각): twin columns straddling OUTSIDE the lower carriageway + deep prestressed crossbeam!
          const straddleOff = halfW + 3.4;
          const capH = 1.25;
          concreteBuilder.addYawBox(
            px, girderBotY - capH * 0.5, pz,
            (straddleOff + 0.85) * 2, capH, 2.05,
            ntx, ntz, capCol
          );
          for (const side of [-1, 1]) {
            const cx = px + nx * (side * straddleOff);
            const cz = pz + nz * (side * straddleOff);
            const colBot = this.terrain.getHeightAt(cx, cz) - 2.6;
            const colTop = girderBotY - capH;
            const colH = Math.max(0.8, colTop - colBot);
            concreteBuilder.addYawBox(
              cx, colBot + colH * 0.5, cz,
              1.45, colH, 1.65,
              ntx, ntz, pierCol
            );
          }
          return;
        }

        const capH = isFoot ? 0.45 : isElevated ? 1.05 : 0.85;
        concreteBuilder.addYawBox(
          px, girderBotY - capH * 0.5, pz,
          halfW * (isEndBent ? 1.96 : 1.88), capH, isFoot ? 1.05 : isElevated ? 2.05 : 1.85,
          ntx, ntz, capCol
        );

        const colH = Math.max(0.6, pierH - capH);
        const colOffsets = !isFoot && b.width >= 9.0 ? [-b.width * 0.28, b.width * 0.28] : [0];
        const colDiam = isFoot ? 0.72 : isElevated ? 1.50 : b.width >= 9.5 ? 1.35 : 1.15;
        for (const off of colOffsets) {
          const cx = px + nx * off;
          const cz = pz + nz * off;
          const cBot = b.overWater ? bedFloorY : this.terrain.getHeightAt(cx, cz) - 3.0;
          const cH = Math.max(0.6, girderBotY - capH - cBot);
          concreteBuilder.addYawBox(
            cx,
            cBot + cH * 0.5,
            cz,
            colDiam,
            cH,
            colDiam * 1.15,
            ntx,
            ntz,
            pierCol
          );
          // Sturdy submerged concrete footing pedestal (기초 푸팅) at waterline on tall deepened-stream piers
          if (b.overWater && localW !== null && girderBotY - localW > 3.6) {
            const footTop = localW + 0.35;
            const footH = Math.max(1.2, footTop - cBot);
            concreteBuilder.addYawBox(
              cx,
              cBot + footH * 0.5,
              cz,
              colDiam + 0.65,
              footH,
              colDiam * 1.15 + 0.65,
              ntx,
              ntz,
              abutmentCol
            );
          }
        }
      };

      // Compact bank abutments (교대) extending deeply below -5m..-7.5m stream beds, or open concrete pier bents at elevated viaduct ends & mid-river joints!
      for (const endIdx of [0, pts.length - 1]) {
        const [ex, ez] = pts[endIdx];
        const refIdx = endIdx === 0 ? 1 : pts.length - 2;
        const tx = pts[refIdx][0] - ex;
        const tz = pts[refIdx][1] - ez;
        const tl = Math.hypot(tx, tz) || 1;
        const ntx = tx / tl, ntz = tz / tl;
        const terrEnd = this.terrain.getHeightAt(ex, ez);
        const endClearH = deckYs[endIdx] - terrEnd;

        if ((isElevated && endClearH > 2.4) || (!isElevated && this.isInternalBridgeJoint(ex, ez, isFoot))) {
          emitViaductPier(ex, ez, ntx, ntz, deckYs[endIdx] - 0.08 - deckThick, true);
        } else {
          // Bury bank abutment caps safely beneath road asphalt (especially on staggered paired expressway decks!)
          const abutTop = deckYs[endIdx] - (isFoot ? 0.16 : 0.42);
          const endW = b.overWater ? this.getNearbyWaterY(ex, ez, 16.0) : null;
          const abutBot = Math.min(terrEnd, b.bedY, endW !== null ? endW - 3.5 : 1e9) - 3.5;
          const abutH = Math.max(1.8, abutTop - abutBot);
          concreteBuilder.addYawBox(
            ex, abutBot + abutH * 0.5, ez,
            halfW * 2 + (isFoot ? 0.5 : 1.0), abutH, isFoot ? 1.1 : 1.6,
            ntx, ntz, abutmentCol
          );
        }
      }

      // Reinforced concrete piers & hammerhead pier caps (교각 & 코핑) with Portal Straddle Bents over lower roads!
      const pierSpacing = isElevated ? 25.0 : b.cls === 'motorway' || b.cls === 'trunk' ? 22.0 : 17.5;
      const minPierSpan = b.overWater ? 11.0 : isElevated ? 16.0 : 14.0;
      const numPiers = totalLen >= minPierSpan ? Math.max(1, Math.round(totalLen / pierSpacing) - 1) : 0;
      for (let p = 1; p <= numPiers; p++) {
        const targetD = (p / (numPiers + 1)) * totalLen;
        let sIdx = 0;
        while (sIdx < cum.length - 2 && cum[sIdx + 1] < targetD) sIdx++;
        const segL = Math.max(0.01, cum[sIdx + 1] - cum[sIdx]);
        const u = THREE.MathUtils.clamp((targetD - cum[sIdx]) / segL, 0, 1);

        const px = THREE.MathUtils.lerp(pts[sIdx][0], pts[sIdx + 1][0], u);
        const pz = THREE.MathUtils.lerp(pts[sIdx][1], pts[sIdx + 1][1], u);
        const tx = pts[sIdx + 1][0] - pts[sIdx][0];
        const tz = pts[sIdx + 1][1] - pts[sIdx][1];
        const tl = Math.hypot(tx, tz) || 1;
        const ntx = tx / tl, ntz = tz / tl;

        const girderBotY = THREE.MathUtils.lerp(deckYs[sIdx], deckYs[sIdx + 1], u) - 0.08 - deckThick;
        emitViaductPier(px, pz, ntx, ntz, girderBotY, false);
      }
    }

    for (const [key, bkt] of buckets) {
      const meshes: THREE.Object3D[] = [];
      const shadowMeshes: THREE.Object3D[] = [];
      if (!bkt.concrete.isEmpty) {
        const m = new THREE.Mesh(bkt.concrete.toGeometry(), concreteMat);
        m.castShadow = true;
        m.receiveShadow = true;
        m.name = `DongtanConcreteBridges_${key}`;
        this.group.add(m);
        meshes.push(m);
        shadowMeshes.push(m);
      }
      if (!bkt.steel.isEmpty) {
        const m = new THREE.Mesh(bkt.steel.toGeometry(), steelMat);
        m.castShadow = true;
        m.name = `BridgeGuardrails_${key}`;
        this.group.add(m);
        meshes.push(m);
        shadowMeshes.push(m);
      }
      if (!bkt.glass.isEmpty) {
        const m = new THREE.Mesh(bkt.glass.toGeometry(), viaductGlassMat);
        m.name = `ViaductSoundGlass_${key}`;
        this.group.add(m);
        meshes.push(m);
      }
      if (meshes.length > 0) {
        this.lodChunks.push({
          box: bkt.box.expandByScalar(15),
          meshes,
          shadowMeshes,
          cullDist: 5500,
          shadowDist: 950,
        });
      }
    }
  }

  /**
   * Builds Korean vehicle roads & footpaths with:
   * - Clean bridge deck elevation (startY -> endY, never dipping into carved rivers!)
   * - Smooth tunnel portal approach ramp alignment
   * - Crisp Korean Blue Bus-Only Lanes (버스전용차로) & directional lane arrows in road shader
   * - Clean dark-asphalt intersection junction pads
   * - Translucent blue-grey highway soundproof barriers (투명 방음벽) along expressway corridors!
   */
  private buildRoadsAndSoundBarriers(roads: RoadSegmentRecord[]): void {
    const vehPos: number[] = [];
    const vehUv: number[] = [];
    const vehMeta: number[] = []; // x = lanes, y = flags (bit0: isOneWay, bit1: hasBusLane), z = totalSegmentLenMeters
    const vehIdx: number[] = [];
    let vehVert = 0;

    const footPos: number[] = [];
    const footUv: number[] = [];
    const footIdx: number[] = [];
    let footVert = 0;

    // Track road endpoints to detect 3+ way intersections for clean asphalt junction pads
    // Strict 2.0m ground-level intersection clustering (never smears discs across medians, portals, or elevated viaducts!)
    interface JunctionCluster {
      x: number;
      z: number;
      y: number;
      maxW: number;
      count: number;
      maxLayer: number;
      dirs: Array<[number, number]>;
      minAbsDot: number;
    }
    const junctionClusters: JunctionCluster[] = [];
    const junctionGrid = new Map<string, number[]>();
    const registerJunctionEndpoint = (
      x: number,
      z: number,
      y: number,
      width: number,
      layerOff: number,
      dx: number,
      dz: number
    ) => {
      if (this.isNearAnyPortal(x, z, 42.0)) return;
      const tH = this.terrain.getHeightAt(x, z);
      if (y - tH > 1.2) return;
      const dl = Math.hypot(dx, dz) || 1;
      const ux = dx / dl;
      const uz = dz / dl;
      const CELL = 4.0;
      const cx = Math.floor(x / CELL);
      const cz = Math.floor(z / CELL);
      for (let oz = -1; oz <= 1; oz++) {
        for (let ox = -1; ox <= 1; ox++) {
          const list = junctionGrid.get(`${cx + ox}_${cz + oz}`);
          if (!list) continue;
          for (let i = 0; i < list.length; i++) {
            const c = junctionClusters[list[i]];
            if (Math.hypot(c.x - x, c.z - z) > 2.0) continue;
            if (Math.abs(c.y - y) > 0.35) continue;
            for (const [pdx, pdz] of c.dirs) {
              const ad = Math.abs(ux * pdx + uz * pdz);
              if (ad < c.minAbsDot) c.minAbsDot = ad;
            }
            c.x = (c.x * c.count + x) / (c.count + 1);
            c.z = (c.z * c.count + z) / (c.count + 1);
            c.y = (c.y * c.count + y) / (c.count + 1);
            c.maxW = Math.max(c.maxW, width);
            c.maxLayer = Math.max(c.maxLayer, layerOff);
            c.dirs.push([ux, uz]);
            c.count++;
            return;
          }
        }
      }
      const id = junctionClusters.length;
      junctionClusters.push({ x, z, y, maxW: width, count: 1, maxLayer: layerOff, dirs: [[ux, uz]], minAbsDot: 1.0 });
      const key = `${cx}_${cz}`;
      let list = junctionGrid.get(key);
      if (!list) {
        list = [];
        junctionGrid.set(key, list);
      }
      list.push(id);
    };

    // Translucent highway soundproof barriers (방음벽), grounded road curb skirts, elevated ramp viaducts & Korean unified medians
    const barrierSolidBuilder = new ColorMeshBuilder();
    const barrierGlassBuilder = new ColorMeshBuilder();
    const roadSkirtBuilder = new ColorMeshBuilder();
    const rampConcreteBuilder = new ColorMeshBuilder();
    const rampSteelBuilder = new ColorMeshBuilder();
    const medianYellowBuilder = new ColorMeshBuilder();
    const medianSteelBuilder = new ColorMeshBuilder();
    const medianConcreteBuilder = new ColorMeshBuilder();
    const jerseyConcrete = new THREE.Color('#7f7d77');
    const postSteel = new THREE.Color('#4a525c');
    const glassAcoustic = new THREE.Color('#6a93aa');
    const curbSkirtCol = new THREE.Color('#686660');
    const grassEmbankCol = new THREE.Color('#446f33');
    const rampGirderCol = new THREE.Color('#7e7c76');
    const rampWallCol = new THREE.Color('#73716b');
    const rampParapetCol = new THREE.Color('#8c8a84');
    const rampCapCol = new THREE.Color('#888680');
    const medianYellowCol = new THREE.Color('#d89212');
    const medianSteelCol = new THREE.Color('#252a32');
    const medianReflectorCol = new THREE.Color('#f4bc2e');
    const medianJerseyBaseCol = new THREE.Color('#7e7c76');
    const medianJerseyTopCol = new THREE.Color('#908e88');

    // Continuous polyline-segment spatial index for symmetric shared median-axis Y-snapping (zero staggered-vertex sawtooth!)
    const MED_SNAP_CELL = 10.0;
    interface MedianEdgeSeg {
      ax: number;
      az: number;
      ay: number;
      bx: number;
      bz: number;
      by: number;
      layer: number;
      owner: RoadSegmentRecord;
    }
    const medianEdgeSegs = new Map<string, MedianEdgeSeg[]>();
    const recordMedianEdgeSeg = (seg: MedianEdgeSeg) => {
      const minX = Math.floor(Math.min(seg.ax, seg.bx) / MED_SNAP_CELL);
      const maxX = Math.floor(Math.max(seg.ax, seg.bx) / MED_SNAP_CELL);
      const minZ = Math.floor(Math.min(seg.az, seg.bz) / MED_SNAP_CELL);
      const maxZ = Math.floor(Math.max(seg.az, seg.bz) / MED_SNAP_CELL);
      for (let gz = minZ; gz <= maxZ; gz++) {
        for (let gx = minX; gx <= maxX; gx++) {
          const key = `${seg.layer}_${gx}_${gz}`;
          let arr = medianEdgeSegs.get(key);
          if (!arr) {
            arr = [];
            medianEdgeSegs.set(key, arr);
          }
          arr.push(seg);
        }
      }
    };
    const lookupOppositeMedianY = (
      x: number,
      z: number,
      origY: number,
      layer: number,
      owner: RoadSegmentRecord
    ): { y: number; matched: boolean } => {
      const cx = Math.floor(x / MED_SNAP_CELL);
      const cz = Math.floor(z / MED_SNAP_CELL);
      let bestD = 4.6;
      let bestY = origY;
      let matched = false;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const arr = medianEdgeSegs.get(`${layer}_${cx + dx}_${cz + dz}`);
          if (!arr) continue;
          for (let i = 0; i < arr.length; i++) {
            const s = arr[i];
            if (s.owner === owner) continue;
            const vx = s.bx - s.ax;
            const vz = s.bz - s.az;
            const lSq = vx * vx + vz * vz;
            const t = lSq > 1e-6 ? Math.max(0, Math.min(1, ((x - s.ax) * vx + (z - s.az) * vz) / lSq)) : 0;
            const projX = s.ax + vx * t;
            const projZ = s.az + vz * t;
            const projY = s.ay + (s.by - s.ay) * t;
            if (Math.abs(projY - origY) > 4.5) continue;
            const d = Math.hypot(projX - x, projZ - z);
            if (d < bestD) {
              bestD = d;
              bestY = Math.max(origY, projY);
              matched = true;
            }
          }
        }
      }
      return { y: bestY, matched };
    };

    const MED_DEDUP_CELL = 4.0;
    const medianDrawnCells = new Map<string, Array<{ x: number; z: number; y: number; layer: number }>>();
    const wasMedianDrawn = (x: number, z: number, y: number, layer: number): boolean => {
      const cx = Math.floor(x / MED_DEDUP_CELL);
      const cz = Math.floor(z / MED_DEDUP_CELL);
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const arr = medianDrawnCells.get(`${layer}_${cx + dx}_${cz + dz}`);
          if (!arr) continue;
          for (let i = 0; i < arr.length; i++) {
            const p = arr[i];
            if (Math.abs(p.y - y) < 1.8 && Math.hypot(p.x - x, p.z - z) < 2.6) {
              return true;
            }
          }
        }
      }
      return false;
    };
    const markMedianDrawn = (x: number, z: number, y: number, layer: number) => {
      const key = `${layer}_${Math.floor(x / MED_DEDUP_CELL)}_${Math.floor(z / MED_DEDUP_CELL)}`;
      let arr = medianDrawnCells.get(key);
      if (!arr) {
        arr = [];
        medianDrawnCells.set(key, arr);
      }
      arr.push({ x, z, y, layer });
    };

    interface PreparedRoad {
      r: RoadSegmentRecord;
      isFoot: boolean;
      effBridge: boolean;
      effLayer: number;
      halfW: number;
      totalSegLen: number;
      roadFlags: number;
      nearBridgeApproach: boolean;
      buildBarrier: boolean;
      innerSide: 1 | -1 | undefined;
      isCurbedGreen: boolean;
      resampled: [number, number][];
      sampleYs: number[];
      sampleOrigYs: number[];
      sampleLifts: number[];
      sampleInnerExp: number[];
      sampleHasMedian: boolean[];
      sampleLeftEdgeH: number[];
      sampleRightEdgeH: number[];
      sampleDist: number[];
      sampleTan: [number, number][];
      sampleNorm: [number, number][];
      bridgeSpanRef?: BridgeRoadSpan;
    }
    const preparedRoads: PreparedRoad[] = [];

    const LAYER_Y = RoadAndWaterBuilder.LAYER_Y;

    // Spatial lookup of exact rendered non-bridge surface road vertex heights so ALL bridge endpoints stitch with 0.000m vertical step!
    const NODE_CELL = 6;
    const surfaceNodes = new Map<string, Array<{ x: number; z: number; y: number; isFoot: boolean }>>();
    const recordSurfaceNode = (x: number, z: number, y: number, isFoot: boolean) => {
      const key = `${Math.floor(x / NODE_CELL)}_${Math.floor(z / NODE_CELL)}`;
      let arr = surfaceNodes.get(key);
      if (!arr) {
        arr = [];
        surfaceNodes.set(key, arr);
      }
      arr.push({ x, z, y, isFoot });
    };
    const lookupSurfaceNodeY = (
      x: number,
      z: number,
      isFoot: boolean,
      maxDist = 3.5,
      expectedY?: number,
      maxVertDiff = 3.2
    ): number | null => {
      const cx = Math.floor(x / NODE_CELL);
      const cz = Math.floor(z / NODE_CELL);
      let bestScore = Infinity;
      let bestY: number | null = null;
      const maxDistSq = maxDist * maxDist;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const arr = surfaceNodes.get(`${cx + dx}_${cz + dz}`);
          if (!arr) continue;
          for (let i = 0; i < arr.length; i++) {
            const n = arr[i];
            if (n.isFoot !== isFoot) continue;
            const dSq = (n.x - x) * (n.x - x) + (n.z - z) * (n.z - z);
            if (dSq >= maxDistSq) continue;
            if (expectedY !== undefined && Math.abs(n.y - expectedY) > maxVertDiff) continue;
            const score = expectedY !== undefined ? dSq + Math.abs(n.y - expectedY) * 1.5 : dSq;
            if (score < bestScore) {
              bestScore = score;
              bestY = n.y;
            }
          }
        }
      }
      return bestY;
    };

    const computeRampLift = (distAlong: number, totalLen: number, prof: RoadLiftProfile): number => {
      const sL = prof.startLift;
      const eL = prof.endLift;
      const slope = RoadAndWaterBuilder.RAMP_SLOPE;
      // Civil-engineering parabolic vertical curve (25% BVC quadratic ease -> 50% constant tangent grade -> 25% EVC quadratic ease!)
      const parabolicCurve = (tRaw: number): number => {
        const t = THREE.MathUtils.clamp(tRaw, 0, 1);
        const k = 0.25;
        const norm = 1.0 - k; // area factor so f(1) == 1.0 and f'(0) == f'(1) == 0.0
        if (t <= k) {
          return (t * t) / (2.0 * k * norm);
        }
        if (t >= 1.0 - k) {
          const u = 1.0 - t;
          return 1.0 - (u * u) / (2.0 * k * norm);
        }
        return (t - k * 0.5) / norm;
      };
      const vCurve = (d: number, maxL: number): number => {
        if (maxL <= 0.05) return 0;
        const rLen = Math.min(totalLen, maxL / slope);
        if (rLen <= 0.01 || d >= rLen) return 0;
        return maxL * parabolicCurve(1.0 - d / rLen);
      };
      if (sL > 0.05 && eL > 0.05) {
        if (totalLen <= (sL + eL) / slope + 25.0) {
          const u = totalLen > 0.01 ? distAlong / totalLen : 0;
          return THREE.MathUtils.lerp(sL, eL, parabolicCurve(u));
        }
        return Math.max(vCurve(distAlong, sL), vCurve(totalLen - distAlong, eL));
      }
      if (sL > 0.05) return vCurve(distAlong, sL);
      if (eL > 0.05) return vCurve(totalLen - distAlong, eL);
      return 0;
    };

    // Process ALL non-bridge surface roads & under-bridge riverside trails FIRST (Pass 1), then solve multi-segment bridge-to-bridge junction heights, then ALL true bridge roads SECOND (Pass 2)!
    const isEffectiveBridge = (r: RoadSegmentRecord): boolean => {
      if (!r.isBridge || r.underBridge) return false;
      const isFootOverpass = r.cls === 'footway' && (Boolean(r.overRoad) || (r.layer ?? 0) >= 1);
      if (isFootOverpass) return true;
      if (this.demotedLayer0Roads.has(r) && r.overRoad) return false;
      if (r.cls === 'footway' && this.footwayCrossesVehicleBridge(r.pts)) return false;
      return true;
    };
    const pass1Roads: RoadSegmentRecord[] = [];
    const pass2Roads: RoadSegmentRecord[] = [];
    for (const r of roads) {
      if (r.isTunnel || r.pts.length < 2) continue;
      if (isEffectiveBridge(r)) pass2Roads.push(r);
      else pass1Roads.push(r);
    }
    const orderedRoads: RoadSegmentRecord[] = [...pass1Roads, ...pass2Roads];

    // Also pre-unify shared bridge-to-bridge joint elevations (keyed by layer so multi-level tiers never collide!)
    const bridgeJointY = new Map<string, number>();
    const bridgeJointKey = (x: number, z: number, isFoot: boolean, layer: number) =>
      `${isFoot ? 'f' : 'v'}_${layer}_${Math.round(x * 0.5)}_${Math.round(z * 0.5)}`;
    this.maxBridgeEndpointStep = 0;

    // Solves harmonic linear elevations for interior bridge-to-bridge junction nodes over water (e.g. Y-fork bridges over Chidongcheon!) so NO multi-segment bridge ever bends into a V-shape mid-river!
    let solvedBridgeGraph = false;
    const solvedFlushBridgeEnds = new Map<RoadSegmentRecord, [number, number]>();
    const solveFlushBridgeGraphYs = () => {
      if (solvedBridgeGraph) return;
      solvedBridgeGraph = true;

      interface BNode {
        x: number;
        z: number;
        isFoot: boolean;
        y: number;
        minSafeY: number;
        fixed: boolean;
        degree: number;
        neighbors: Array<{ id: number; w: number }>;
      }
      const bNodes: BNode[] = [];
      const bHash = new Map<string, number[]>();
      const bRoadEndpoints: Array<{ br: RoadSegmentRecord; u: number; v: number }> = [];
      const BSNAP = 2.5;
      const getBNode = (x: number, z: number, isFoot: boolean, baseOff: number, minClear: number): number => {
        const cx = Math.floor(x / BSNAP);
        const cz = Math.floor(z / BSNAP);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const arr = bHash.get(`${isFoot ? 'f' : 'v'}_${cx + dx}_${cz + dz}`);
            if (!arr) continue;
            for (let i = 0; i < arr.length; i++) {
              const id = arr[i];
              if (Math.hypot(bNodes[id].x - x, bNodes[id].z - z) <= BSNAP) {
                return id;
              }
            }
          }
        }
        const connY = lookupSurfaceNodeY(x, z, isFoot, 3.5);
        const yTerr = this.terrain.getHeightAt(x, z) + baseOff;
        const wY = this.getNearbyWaterY(x, z, 10.5);
        const minSafeY = wY !== null ? Math.max(yTerr, wY + minClear) : yTerr;
        const id = bNodes.length;
        bNodes.push({
          x,
          z,
          isFoot,
          // Trust Pass 1's bank-stitched road elevation directly (only guarding literal submersion below water + 0.78m — zero camel-back jump!)
          y: connY !== null ? Math.max(connY, wY !== null ? wY + 0.78 : -1e9) : minSafeY,
          minSafeY: connY !== null ? Math.max(connY, wY !== null ? wY + 0.78 : -1e9) : minSafeY,
          fixed: connY !== null,
          degree: 0,
          neighbors: [],
        });
        const key = `${isFoot ? 'f' : 'v'}_${cx}_${cz}`;
        let arr = bHash.get(key);
        if (!arr) {
          arr = [];
          bHash.set(key, arr);
        }
        arr.push(id);
        return id;
      };

      for (const br of pass2Roads) {
        const isFoot = br.cls === 'footway';
        // Bridges with authoritative pre-carve `ptYs` skip Laplace re-solving completely!
        if (br.ptYs && br.ptYs.length === br.pts.length) continue;
        const brLift = isFoot ? undefined : this.roadLiftProfiles.get(br);
        const effLayer =
          isFoot || this.demotedLayer0Roads.has(br)
            ? 0
            : brLift && brLift.segLift > 0.1
              ? Math.max(1, Math.round(brLift.segLift / RoadAndWaterBuilder.LAYER_LIFT_M))
              : Math.max(0, br.layer ?? (br.overRoad ? 1 : 0));
        if (effLayer >= 1) continue;
        const baseOff = LAYER_Y[br.cls];
        const minClear = isFoot
          ? 0.95
          : br.cls === 'motorway' || br.cls === 'trunk'
            ? 1.55
            : 1.15;
        const pS = br.pts[0];
        const pE = br.pts[br.pts.length - 1];
        let segLen = 0;
        for (let i = 1; i < br.pts.length; i++) {
          segLen += Math.hypot(br.pts[i][0] - br.pts[i - 1][0], br.pts[i][1] - br.pts[i - 1][1]);
        }
        const u = getBNode(pS[0], pS[1], isFoot, baseOff, minClear);
        const v = getBNode(pE[0], pE[1], isFoot, baseOff, minClear);
        bRoadEndpoints.push({ br, u, v });
        if (u === v) continue;
        const w = 1.0 / Math.max(2.0, segLen);
        bNodes[u].neighbors.push({ id: v, w });
        bNodes[v].neighbors.push({ id: u, w });
        bNodes[u].degree++;
        bNodes[v].degree++;
      }

      // Harmonic linear Laplace relaxation across connected bridge spans so mid-river Y-junctions stay strictly planar!
      for (let iter = 0; iter < 24; iter++) {
        for (let i = 0; i < bNodes.length; i++) {
          const n = bNodes[i];
          if (n.fixed || n.neighbors.length === 0) continue;
          let sumWY = 0;
          let sumW = 0;
          for (let j = 0; j < n.neighbors.length; j++) {
            const nb = n.neighbors[j];
            sumWY += nb.w * bNodes[nb.id].y;
            sumW += nb.w;
          }
          if (sumW > 1e-6) {
            n.y = Math.max(n.minSafeY, sumWY / sumW);
          }
        }
      }

      // Also stitch any unpinned T-junction endpoint (like a slip-lane fork joining the interior of a merged river bridge!)
      // directly onto the linear span of the parent bridge so there is 0.000m step and zero mid-river bank abutment box!
      for (let i = 0; i < bNodes.length; i++) {
        const n = bNodes[i];
        if (n.fixed) continue;
        let bestD = 2.6;
        let snapY: number | null = null;
        for (let e = 0; e < bRoadEndpoints.length; e++) {
          const { br, u, v } = bRoadEndpoints[e];
          if (u === i || v === i) continue;
          if ((br.cls === 'footway') !== n.isFoot) continue;
          let totL = 0;
          const segLens: number[] = [];
          for (let k = 1; k < br.pts.length; k++) {
            const sl = Math.hypot(br.pts[k][0] - br.pts[k - 1][0], br.pts[k][1] - br.pts[k - 1][1]);
            segLens.push(sl);
            totL += sl;
          }
          if (totL < 1.0) continue;
          let cumL = 0;
          for (let k = 0; k < br.pts.length - 1; k++) {
            const [ax, az] = br.pts[k];
            const [bx, bz] = br.pts[k + 1];
            const vx = bx - ax, vz = bz - az;
            const lSq = vx * vx + vz * vz;
            const t = lSq > 1e-4 ? Math.max(0, Math.min(1, ((n.x - ax) * vx + (n.z - az) * vz) / lSq)) : 0;
            const d = Math.hypot(n.x - (ax + vx * t), n.z - (az + vz * t));
            if (d < bestD) {
              bestD = d;
              const frac = (cumL + segLens[k] * t) / totL;
              snapY = THREE.MathUtils.lerp(bNodes[u].y, bNodes[v].y, frac);
            }
            cumL += segLens[k];
          }
        }
        if (snapY !== null) {
          n.y = Math.max(n.minSafeY, snapY);
          n.fixed = true;
          this.internalBridgeJoints.push({ x: n.x, z: n.z, isFoot: n.isFoot });
        }
      }

      for (let i = 0; i < bRoadEndpoints.length; i++) {
        const { br, u, v } = bRoadEndpoints[i];
        solvedFlushBridgeEnds.set(br, [bNodes[u].y, bNodes[v].y]);
      }

      for (let i = 0; i < bNodes.length; i++) {
        const n = bNodes[i];
        bridgeJointY.set(bridgeJointKey(n.x, n.z, n.isFoot, 0), n.y);
        if (!n.fixed && n.degree >= 2) {
          this.internalBridgeJoints.push({ x: n.x, z: n.z, isFoot: n.isFoot });
        }
      }
    };

    for (const r of orderedRoads) {
      const isFoot = r.cls === 'footway';
      const effBridge = isEffectiveBridge(r);
      if (effBridge && !solvedBridgeGraph) {
        solveFlushBridgeGraphYs();
      }
      const halfW = r.width * 0.5;
      const baseOffset = LAYER_Y[r.cls];
      const liftProf = isFoot ? undefined : this.roadLiftProfiles.get(r);
      const effLayer =
        isFoot || this.demotedLayer0Roads.has(r)
          ? 0
          : liftProf && liftProf.segLift > 0.1
            ? Math.max(1, Math.round(liftProf.segLift / RoadAndWaterBuilder.LAYER_LIFT_M))
            : Math.max(0, r.layer ?? (r.overRoad ? 1 : 0));
      const hasRampLift = Boolean(
        liftProf && (liftProf.startLift > 0.1 || liftProf.endLift > 0.1 || liftProf.segLift > 0.1)
      );
      const minWaterClear = isFoot
        ? 0.95
        : r.cls === 'motorway' || r.cls === 'trunk'
          ? 1.55
          : 1.15;
      const innerSide = !isFoot ? r.pairedInnerSide : undefined;
      const isCurbedGreen = r.medianType === 'curbed_green';
      const hasUnifiedPair = innerSide !== undefined && !isCurbedGreen;
      const isOneWayFlag = r.isOneWay ? 1.0 : 0.0;
      const hasBusLane =
        !isFoot &&
        r.lanes >= 3 &&
        (r.cls === 'motorway' || r.cls === 'trunk' || r.cls === 'primary')
          ? 2.0
          : 0.0;
      const supLeftFlag = hasUnifiedPair && innerSide === -1 ? 4.0 : 0.0;
      const supRightFlag = hasUnifiedPair && innerSide === 1 ? 8.0 : 0.0;
      const curbMedLeftFlag = isCurbedGreen && innerSide === -1 ? 16.0 : 0.0;
      const curbMedRightFlag = isCurbedGreen && innerSide === 1 ? 32.0 : 0.0;
      const roadFlags =
        isOneWayFlag + hasBusLane + supLeftFlag + supRightFlag + curbMedLeftFlag + curbMedRightFlag;

      // Register ground-level non-bridge vehicle road endpoints using strict <=2.0m, |dy|<=0.35m, portal-free clustering
      if (!isFoot && !effBridge && effLayer === 0 && r.pts.length >= 2) {
        const hasEpsY = Boolean(r.ptYs && r.ptYs.length === r.pts.length);
        const y0 = hasEpsY ? r.ptYs![0] + baseOffset : this.terrain.getHeightAt(r.pts[0][0], r.pts[0][1]) + baseOffset;
        const y1 = hasEpsY
          ? r.ptYs![r.ptYs!.length - 1] + baseOffset
          : this.terrain.getHeightAt(r.pts[r.pts.length - 1][0], r.pts[r.pts.length - 1][1]) + baseOffset;
        if ((liftProf?.startLift ?? 0) <= 0.25) {
          registerJunctionEndpoint(
            r.pts[0][0],
            r.pts[0][1],
            y0,
            r.width,
            baseOffset,
            r.pts[1][0] - r.pts[0][0],
            r.pts[1][1] - r.pts[0][1]
          );
        }
        const last = r.pts.length - 1;
        if ((liftProf?.endLift ?? 0) <= 0.25) {
          registerJunctionEndpoint(
            r.pts[last][0],
            r.pts[last][1],
            y1,
            r.width,
            baseOffset,
            r.pts[last - 1][0] - r.pts[last][0],
            r.pts[last - 1][1] - r.pts[last][1]
          );
        }
      }

      const hasPtYs = Boolean(r.ptYs && r.ptYs.length === r.pts.length);
      const rawInnerExp =
        hasUnifiedPair && r.innerExpand && r.innerExpand.length === r.pts.length ? r.innerExpand : undefined;
      const fallbackInnerExp = hasUnifiedPair ? Math.max(0, r.innerFlushM ?? 0) : 0;
      const resampled: [number, number][] = [r.pts[0]];
      const samplePtYs: number[] = [hasPtYs ? r.ptYs![0] : 0];
      const sampleInnerExp: number[] = [rawInnerExp ? Math.max(0, rawInnerExp[0]) : fallbackInnerExp];
      let totalSegLen = 0;
      const nearPortal =
        !isFoot &&
        !effBridge &&
        !hasRampLift &&
        (this.isNearAnyPortal(r.pts[0][0], r.pts[0][1]) ||
          this.isNearAnyPortal(r.pts[r.pts.length - 1][0], r.pts[r.pts.length - 1][1]));
      const nearBridgeApproach =
        !effBridge &&
        !hasRampLift &&
        !r.underBridge &&
        (this.isNearAnyBridgeApproach(r.pts[0][0], r.pts[0][1]) ||
          this.isNearAnyBridgeApproach(r.pts[r.pts.length - 1][0], r.pts[r.pts.length - 1][1]));
      // Subdivide vehicle roads <= 9.5m (<= 5m near portals/slopes/bridge approaches/elevated ramps) so DEM ridges NEVER poke through!
      for (let i = 1; i < r.pts.length; i++) {
        const [x0, z0] = r.pts[i - 1];
        const [x1, z1] = r.pts[i];
        const segLen = Math.hypot(x1 - x0, z1 - z0);
        totalSegLen += segLen;
        const slopeDrop = Math.abs(this.terrain.getHeightAt(x1, z1) - this.terrain.getHeightAt(x0, z0));
        const stepSize =
          hasRampLift || effLayer >= 1
            ? 5.0
            : nearBridgeApproach
              ? 4.5
              : isFoot
                ? 8.5
                : nearPortal || slopeDrop > 0.55
                  ? 5.5
                  : 9.5;
        const steps = Math.max(1, Math.ceil(segLen / stepSize));
        const e0 = rawInnerExp ? Math.max(0, rawInnerExp[i - 1]) : fallbackInnerExp;
        const e1 = rawInnerExp ? Math.max(0, rawInnerExp[i]) : fallbackInnerExp;
        const y0Pt = hasPtYs ? r.ptYs![i - 1] : 0;
        const y1Pt = hasPtYs ? r.ptYs![i] : 0;
        for (let s = 1; s <= steps; s++) {
          const t = s / steps;
          resampled.push([x0 + (x1 - x0) * t, z0 + (z1 - z0) * t]);
          sampleInnerExp.push(e0 + (e1 - e0) * t);
          samplePtYs.push(y0Pt + (y1Pt - y0Pt) * t);
        }
      }

      if (resampled.length < 2) continue;

      // Exact 0.00m stitched bridge endpoints: match the actual connecting surface/ramp road vertex height!
      let bridgeStartY = 0;
      let bridgeEndY = 0;
      const bridgeSegLift =
        effLayer >= 1 ? (liftProf?.segLift ?? Math.min(20.0, effLayer * RoadAndWaterBuilder.LAYER_LIFT_M)) : 0;
      if (effBridge) {
        const pS = resampled[0];
        const pE = resampled[resampled.length - 1];
        const startEpLift = effLayer >= 1 ? (liftProf?.startLift ?? bridgeSegLift) : 0;
        const endEpLift = effLayer >= 1 ? (liftProf?.endLift ?? bridgeSegLift) : 0;
        const resolveBridgeEndpointY = (px: number, pz: number, epLift: number): number => {
          const yTerr = this.terrain.getHeightAt(px, pz) + baseOffset;
          const expectedY = effLayer >= 1 ? yTerr + epLift : undefined;
          const connY = lookupSurfaceNodeY(px, pz, isFoot, 3.5, expectedY, 3.2);
          const jKey = bridgeJointKey(px, pz, isFoot, effLayer);
          const wY = effLayer === 0 ? this.getNearbyWaterY(px, pz, 10.5) : null;
          if (connY !== null) {
            const safeConnY = wY !== null ? Math.max(connY, wY + 0.78) : connY;
            bridgeJointY.set(jKey, safeConnY);
            return safeConnY;
          }
          const existingJoint = bridgeJointY.get(jKey);
          if (existingJoint !== undefined) return existingJoint;
          if (effLayer >= 1) {
            const y = yTerr + epLift;
            bridgeJointY.set(jKey, y);
            return y;
          }
          const y = wY !== null ? Math.max(yTerr, wY + minWaterClear) : yTerr;
          bridgeJointY.set(jKey, y);
          return y;
        };
        const solvedEnds = effLayer === 0 ? solvedFlushBridgeEnds.get(r) : undefined;
        if (hasPtYs) {
          // Round 31 Single Source of Truth: bridge endpoints ALWAYS match authoritative `ptYs` (zero double-lift or bridge-joint tearing!)
          bridgeStartY = samplePtYs[0] + baseOffset;
          bridgeEndY = samplePtYs[samplePtYs.length - 1] + baseOffset;
        } else if (solvedEnds) {
          bridgeStartY = solvedEnds[0];
          bridgeEndY = solvedEnds[1];
        } else {
          bridgeStartY = resolveBridgeEndpointY(pS[0], pS[1], startEpLift);
          bridgeEndY = resolveBridgeEndpointY(pE[0], pE[1], endEpLift);
        }
      }

      const sampleYs: number[] = [];
      const sampleLifts: number[] = [];
      const sampleLeftEdgeH: number[] = [];
      const sampleRightEdgeH: number[] = [];
      const sampleDist: number[] = [];
      const sampleTan: [number, number][] = [];
      const sampleNorm: [number, number][] = [];
      let distAlong = 0;
      const startVert = isFoot ? footVert : vehVert;

      // Track barrier points for expressway translucent soundproof barriers (keep IC link ramps sleek & open)
      const buildBarrier =
        !isFoot &&
        !effBridge &&
        !r.isLink &&
        (r.cls === 'motorway' || (r.cls === 'trunk' && r.lanes >= 3)) &&
        totalSegLen >= 35.0;

      for (let i = 0; i < resampled.length; i++) {
        const [px, pz] = resampled[i];
        if (i > 0) {
          distAlong += Math.hypot(px - resampled[i - 1][0], pz - resampled[i - 1][1]);
        }
        sampleDist.push(distAlong);

        let tx = 0, tz = 0;
        if (i < resampled.length - 1) {
          const dx = resampled[i + 1][0] - px;
          const dz = resampled[i + 1][1] - pz;
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        if (i > 0) {
          const dx = px - resampled[i - 1][0];
          const dz = pz - resampled[i - 1][1];
          const l = Math.hypot(dx, dz) || 1;
          tx += dx / l; tz += dz / l;
        }
        const tl = Math.hypot(tx, tz) || 1;
        tx /= tl; tz /= tl;
        const nx = -tz;
        const nz = tx;
        sampleTan.push([tx, tz]);
        sampleNorm.push([nx, nz]);

        const exp = sampleInnerExp[i];
        const lExt = hasUnifiedPair && innerSide === -1 && exp > 0.02 ? exp + 0.18 : 0;
        const rExt = hasUnifiedPair && innerSide === 1 && exp > 0.02 ? exp + 0.18 : 0;
        const lx = px - nx * (halfW + lExt);
        const lz = pz - nz * (halfW + lExt);
        const rx = px + nx * (halfW + rExt);
        const rz = pz + nz * (halfW + rExt);

        const lh = this.terrain.getHeightAt(lx, lz);
        const rh = this.terrain.getHeightAt(rx, rz);
        sampleLeftEdgeH.push(lh);
        sampleRightEdgeH.push(rh);

        let roadY: number;
        let liftVal = 0;
        if (effBridge) {
          const u = totalSegLen > 0.01 ? distAlong / totalSegLen : 0;
          if (isFoot && (Boolean(r.overRoad) || effLayer >= 1)) {
            // Elevated Korean Pedestrian Overpass (보도육교): strictly >= 5.6m above all terrain & crossed vehicle roads!
            const gH = this.terrain.getHeightAt(px, pz);
            const baseO = hasPtYs ? Math.max(gH, samplePtYs[i]) : gH;
            roadY = baseO + 5.6;
            liftVal = 5.6;
          } else if (hasPtYs) {
            // Round 31 Single Source of Truth: ALL bridges (layer 0,1,2,3) use authoritative `ptYs` directly — ZERO camel-hump sin(u*PI)!
            const civilY = samplePtYs[i] + baseOffset;
            const wY = effLayer === 0 ? this.getNearbyWaterY(px, pz, 9.5) : null;
            roadY = wY !== null ? Math.max(civilY, wY + 0.78) : civilY;
            const tCenter = this.terrain.getHeightAt(px, pz);
            liftVal = Math.max(0, roadY - Math.min(tCenter, lh, rh));
          } else {
            // Strict linear bank-to-bank bridge grade from bridgeStartY -> bridgeEndY (ZERO V-shape dip & ZERO camel-back hump!)
            const linY = THREE.MathUtils.lerp(bridgeStartY, bridgeEndY, u);
            if (effLayer === 0) {
              const wY = this.getNearbyWaterY(px, pz, 9.5);
              const minWaterY = wY !== null ? wY + 0.78 : -1e9;
              roadY = Math.max(linY, minWaterY);
            } else {
              const startL = liftProf?.startLift ?? bridgeSegLift;
              const endL = liftProf?.endLift ?? bridgeSegLift;
              const minEndL = Math.min(startL, endL);
              const interiorW = Math.sin(u * Math.PI);
              const baseGroundY = hasPtYs ? samplePtYs[i] + baseOffset : this.terrain.getHeightAt(px, pz) + baseOffset;
              const clearLift = minEndL < 0.5 ? Math.max(0.4, THREE.MathUtils.lerp(startL, endL, u) - 0.8) : Math.max(4.8, bridgeSegLift - 1.2);
              const terrY = baseGroundY + clearLift;
              roadY = hasPtYs ? baseGroundY + Math.max(THREE.MathUtils.lerp(startL, endL, u), bridgeSegLift * interiorW) : linY + Math.max(0, terrY - linY) * interiorW;
              liftVal = Math.max(0, roadY - baseGroundY);
            }
          }
        } else if (hasPtYs) {
          // Authoritative Round 18 pre-carve civil plateau elevation (erases 100% of pre-2013 hills & river-approach dips!)
          const centerH = this.terrain.getHeightAt(px, pz);
          const underVehBridge = isFoot && (Boolean(r.underBridge) || this.isPointUnderVehicleBridge(px, pz, 3.5));
          const civilY = samplePtYs[i] + (underVehBridge ? 0.14 : baseOffset);
          if (underVehBridge) {
            roadY = Math.max(civilY, centerH + 0.12);
          } else {
            if (liftProf) {
              liftVal = computeRampLift(distAlong, totalSegLen, liftProf);
            }
            if (liftVal > 0.05) {
              roadY = civilY + liftVal;
            } else {
              // Round 31 Single Source of Truth: NO double-lift from liftProf or overpass overrides on `hasPtYs` roads!
              const portalY = isFoot
                ? civilY
                : this.sampleRoadHeightWithPortalRamp(px, pz, civilY, Boolean(r.isLink));
              const inPortal = !isFoot && portalY < civilY - 0.05;
              const underElevVeh = !isFoot && !inPortal && this.isPointUnderVehicleBridge(px, pz, 2.5);
              roadY = inPortal
                ? portalY
                : isFoot
                  ? Math.max(portalY, centerH + 0.18)
                  : underElevVeh
                    ? Math.max(portalY, centerH + 0.16)
                    : Math.max(portalY, centerH + 0.24, lh + 0.24, rh + 0.24);
              liftVal = Math.max(0, roadY - (centerH + baseOffset));
            }
          }
        } else {
          // Sample 5 points across road width using exact barycentric terrain height -> ZERO terrain poking through road!
          const centerH = this.terrain.getHeightAt(px, pz);
          const underVehBridge = isFoot && (Boolean(r.underBridge) || this.isPointUnderVehicleBridge(px, pz, 3.5));
          if (underVehBridge) {
            // Keep under-bridge riverside trails strictly on the lower riverside embankment, well beneath the overhead bridge deck!
            roadY = centerH + 0.14;
          } else {
            const mLh = isFoot ? centerH : this.terrain.getHeightAt(px - nx * (halfW * 0.5), pz - nz * (halfW * 0.5));
            const mRh = isFoot ? centerH : this.terrain.getHeightAt(px + nx * (halfW * 0.5), pz + nz * (halfW * 0.5));
            let rawY = Math.max(lh, mLh, centerH, mRh, rh) + baseOffset;
            if (liftProf) {
              liftVal = computeRampLift(distAlong, totalSegLen, liftProf);
            }
            if (liftVal > 0.05) {
              roadY = rawY + liftVal;
            } else {
              const rampBoostY = nearBridgeApproach
                ? this.sampleBridgeApproachRamp(px, pz, rawY, isFoot)
                : rawY;
              const portalY = isFoot
                ? rampBoostY
                : this.sampleRoadHeightWithPortalRamp(px, pz, rampBoostY, Boolean(r.isLink));
              // When a bridge approach abutment meets a tunnel portal approach (e.g. Gyeongbu Expressway over Chidongcheon), preserve bridge clearance!
              let finalSurfaceY = nearBridgeApproach && rampBoostY > rawY + 0.05 ? Math.max(portalY, rampBoostY) : portalY;
              if (!isFoot) {
                const ovY = this.sampleDongbuSunhwanOverpassY(px, pz, finalSurfaceY, Boolean(r.isLink));
                if (ovY > finalSurfaceY + 0.05) {
                  finalSurfaceY = ovY;
                  liftVal = Math.max(liftVal, finalSurfaceY - (centerH + baseOffset));
                }
              }
              const maxEdgeGuard = isFoot ? centerH + 0.18 : Math.max(lh, centerH, rh) + 0.24;
              roadY =
                !isFoot && portalY < rampBoostY - 0.05
                  ? finalSurfaceY
                  : Math.max(finalSurfaceY, maxEdgeGuard);
            }
          }
        }

        sampleYs.push(roadY);
        sampleLifts.push(liftVal);
      }

      // Smooth elevated climbing ramp interiors (5 passes, keeping endpoints 100% pinned!) so viaduct transitions have zero angular crease
      if (!isFoot && !effBridge && hasRampLift && sampleYs.length >= 3) {
        for (let pass = 0; pass < 5; pass++) {
          for (let i = 1; i < sampleYs.length - 1; i++) {
            if (sampleLifts[i] > 0.4) {
              const sm = sampleYs[i - 1] * 0.25 + sampleYs[i] * 0.5 + sampleYs[i + 1] * 0.25;
              const minY = this.terrain.getHeightAt(resampled[i][0], resampled[i][1]) + baseOffset + 0.15;
              sampleYs[i] = Math.max(minY, sm);
            }
          }
        }
      }

      // 2-pass midpoint DEM-diagonal clearance check on non-ptYs ground surface vehicle roads so convex triangle ridges NEVER pierce road chords!
      if (!isFoot && !effBridge && !hasPtYs) {
        for (let pass = 0; pass < 2; pass++) {
          for (let i = 0; i < resampled.length - 1; i++) {
            if (sampleLifts[i] > 0.4 || sampleLifts[i + 1] > 0.4) continue;
            const mx = (resampled[i][0] + resampled[i + 1][0]) * 0.5;
            const mz = (resampled[i][1] + resampled[i + 1][1]) * 0.5;
            const [nx, nz] = sampleNorm[i];
            const midExp = Math.max(0, (sampleInnerExp[i] + sampleInnerExp[i + 1]) * 0.5);
            const mLExt = hasUnifiedPair && innerSide === -1 && midExp > 0.02 ? midExp + 0.18 : 0;
            const mRExt = hasUnifiedPair && innerSide === 1 && midExp > 0.02 ? midExp + 0.18 : 0;
            const midMaxH = Math.max(
              this.terrain.getHeightAt(mx, mz),
              this.terrain.getHeightAt(mx - nx * (halfW + mLExt), mz - nz * (halfW + mLExt)),
              this.terrain.getHeightAt(mx + nx * (halfW + mRExt), mz + nz * (halfW + mRExt))
            );
            const needed = this.sampleRoadHeightWithPortalRamp(mx, mz, midMaxH + baseOffset * 0.85, Boolean(r.isLink));
            const chordMid = (sampleYs[i] + sampleYs[i + 1]) * 0.5;
            if (needed > chordMid) {
              const lift = needed - chordMid + 0.03;
              sampleYs[i] += lift;
              sampleYs[i + 1] += lift;
            }
          }
        }
      }

      // Push stitched bridge span (including exact curved resampled pts, deckYs & unified pairing metadata!)
      let bridgeSpanRef: BridgeRoadSpan | undefined;
      if (effBridge) {
        const pS = resampled[0];
        const pE = resampled[resampled.length - 1];
        bridgeSpanRef = {
          sx: pS[0],
          sz: pS[1],
          ex: pE[0],
          ez: pE[1],
          startY: sampleYs[0],
          endY: sampleYs[sampleYs.length - 1],
          layer: effLayer,
          overRoad: Boolean(r.overRoad),
          isOneWay: r.isOneWay,
          isFoot,
          pairedInnerSide: innerSide,
          innerExpand: hasUnifiedPair ? sampleInnerExp : undefined,
          medianType: r.medianType,
          pts: resampled,
          deckYs: sampleYs,
        };
        this.bridgeRoadSpans.push(bridgeSpanRef);
      }

      // Record ALL final rendered non-bridge road vertices (including climbing ramp tops!) so Pass 2 bridges & viaducts stitch at 0.000m step!
      if (!effBridge) {
        // Snap surface road endpoints within 2.5m horizontally & <=1.2m vertically and feather smoothly over up to 24m (zero intersection kink!)
        if (!isFoot && !hasPtYs && resampled.length >= 2) {
          for (const endIdx of [0, resampled.length - 1]) {
            const ep = resampled[endIdx];
            const prevY = lookupSurfaceNodeY(ep[0], ep[1], false, 2.5, sampleYs[endIdx], 1.2);
            if (prevY !== null && Math.abs(prevY - sampleYs[endIdx]) > 0.01) {
              const delta = prevY - sampleYs[endIdx];
              const blendDist = 24.0;
              const endDist = sampleDist[endIdx];
              for (let k = 0; k < resampled.length; k++) {
                const d = Math.abs(sampleDist[k] - endDist);
                if (d >= blendDist) continue;
                const w = 1.0 - d / blendDist;
                sampleYs[k] += delta * w * w * (3.0 - 2.0 * w);
              }
            }
          }
        }
        for (let i = 0; i < resampled.length; i++) {
          recordSurfaceNode(resampled[i][0], resampled[i][1], sampleYs[i], isFoot);
        }
      }

      // Record continuous unified median-edge polyline segments (including touching/overlapping 0m-gap pairs!) for smooth 0.000m Y-snapping
      const sampleOrigYs = [...sampleYs];
      const sampleHasMedian = new Array<boolean>(resampled.length).fill(false);
      if (hasUnifiedPair && innerSide !== undefined) {
        for (let i = 0; i < resampled.length - 1; i++) {
          const e0 = sampleInnerExp[i];
          const e1 = sampleInnerExp[i + 1];
          const ax = resampled[i][0] + sampleNorm[i][0] * innerSide * (halfW + e0);
          const az = resampled[i][1] + sampleNorm[i][1] * innerSide * (halfW + e0);
          const bx = resampled[i + 1][0] + sampleNorm[i + 1][0] * innerSide * (halfW + e1);
          const bz = resampled[i + 1][1] + sampleNorm[i + 1][1] * innerSide * (halfW + e1);
          recordMedianEdgeSeg({
            ax,
            az,
            ay: sampleOrigYs[i],
            bx,
            bz,
            by: sampleOrigYs[i + 1],
            layer: effLayer,
            owner: r,
          });
        }
      }

      preparedRoads.push({
        r,
        isFoot,
        effBridge,
        effLayer,
        halfW,
        totalSegLen,
        roadFlags,
        nearBridgeApproach,
        buildBarrier,
        innerSide,
        isCurbedGreen,
        resampled,
        sampleYs,
        sampleOrigYs,
        sampleLifts,
        sampleInnerExp,
        sampleHasMedian,
        sampleLeftEdgeH,
        sampleRightEdgeH,
        sampleDist,
        sampleTan,
        sampleNorm,
        bridgeSpanRef,
      });
    }

    // Symmetric shared-median Y-snap using continuous segment projection + laser-straight bridge flattening + smooth interior blending!
    for (const pr of preparedRoads) {
      if (pr.innerSide === undefined || pr.isCurbedGreen) continue;
      let changed = false;
      for (let i = 0; i < pr.resampled.length; i++) {
        const exp = pr.sampleInnerExp[i];
        const mx = pr.resampled[i][0] + pr.sampleNorm[i][0] * pr.innerSide * (pr.halfW + exp);
        const mz = pr.resampled[i][1] + pr.sampleNorm[i][1] * pr.innerSide * (pr.halfW + exp);
        const hasPtYsNow = Boolean(pr.r.ptYs && pr.r.ptYs.length === pr.r.pts.length);
        const snap = lookupOppositeMedianY(mx, mz, pr.sampleOrigYs[i], pr.effLayer, pr.r);
        pr.sampleHasMedian[i] = exp > 0.02 || snap.matched;
        const maxAllowedJump = hasPtYsNow ? 0.85 : 4.5;
        if (snap.y > pr.sampleYs[i] && snap.y - pr.sampleOrigYs[i] <= maxAllowedJump) {
          pr.sampleYs[i] = snap.y;
          changed = true;
        }
      }
      if (pr.resampled.length >= 3 && changed) {
        if (pr.effBridge && pr.effLayer === 0) {
          // Keep flush river bridges strictly planar end-to-end (zero mid-span sawtooth or hump!)
          const y0 = pr.sampleYs[0];
          const yLast = pr.sampleYs[pr.sampleYs.length - 1];
          const totLen = Math.max(0.01, pr.sampleDist[pr.sampleDist.length - 1]);
          for (let i = 1; i < pr.sampleYs.length - 1; i++) {
            const linY = THREE.MathUtils.lerp(y0, yLast, pr.sampleDist[i] / totLen);
            pr.sampleYs[i] = Math.max(pr.sampleOrigYs[i], linY);
          }
        } else {
          // Gentle 2-pass smoothing on interior unified road vertices so cross-slopes transition cleanly without kinks
          for (let pass = 0; pass < 2; pass++) {
            const prev = [...pr.sampleYs];
            for (let i = 1; i < pr.sampleYs.length - 1; i++) {
              const sm = prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25;
              pr.sampleYs[i] = Math.max(pr.sampleOrigYs[i], sm);
            }
          }
        }
      }
      if (changed && pr.bridgeSpanRef) {
        pr.bridgeSpanRef.startY = pr.sampleYs[0];
        pr.bridgeSpanRef.endY = pr.sampleYs[pr.sampleYs.length - 1];
      }
    }

    // Stitch short unpaired connector stubs (e.g. 4–6m bridge-end stubs like 경부고속도로 idx=1217/1375)
    // seamlessly onto snapped paired endpoints AND inherit innerSide/innerExpand/medianType so zero inner parapets,
    // zero asphalt slits, and zero Jersey-barrier gaps appear at staggered paired abutments!
    const PAIRED_END_CELL = 6.0;
    interface SnappedPairedEnd {
      x: number;
      z: number;
      y: number;
      layer: number;
      tx: number;
      tz: number;
      innerSide: 1 | -1;
      innerExp: number;
      medianType?: RoadMedianType;
    }
    const snappedPairedEnds = new Map<string, SnappedPairedEnd[]>();
    for (const pr of preparedRoads) {
      if (pr.isFoot || pr.innerSide === undefined || pr.isCurbedGreen) continue;
      const last = pr.resampled.length - 1;
      for (const ei of [0, last]) {
        const [ex, ez] = pr.resampled[ei];
        const key = `${pr.effLayer}_${Math.floor(ex / PAIRED_END_CELL)}_${Math.floor(ez / PAIRED_END_CELL)}`;
        let arr = snappedPairedEnds.get(key);
        if (!arr) {
          arr = [];
          snappedPairedEnds.set(key, arr);
        }
        arr.push({
          x: ex,
          z: ez,
          y: pr.sampleYs[ei],
          layer: pr.effLayer,
          tx: pr.sampleTan[ei][0],
          tz: pr.sampleTan[ei][1],
          innerSide: pr.innerSide,
          innerExp: pr.sampleInnerExp[ei],
          medianType: pr.r.medianType,
        });
      }
    }
    const lookupSnappedPairedEnd = (
      x: number,
      z: number,
      origY: number,
      layer: number
    ): SnappedPairedEnd | null => {
      const cx = Math.floor(x / PAIRED_END_CELL);
      const cz = Math.floor(z / PAIRED_END_CELL);
      let bestD = 2.6;
      let best: SnappedPairedEnd | null = null;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const arr = snappedPairedEnds.get(`${layer}_${cx + dx}_${cz + dz}`);
          if (!arr) continue;
          for (let i = 0; i < arr.length; i++) {
            const p = arr[i];
            if (Math.abs(p.y - origY) > 2.2) continue;
            const d = Math.hypot(p.x - x, p.z - z);
            if (d < bestD) {
              bestD = d;
              best = p;
            }
          }
        }
      }
      return best;
    };
    for (const pr of preparedRoads) {
      if (pr.isFoot || pr.innerSide !== undefined || pr.totalSegLen > 18.0 || pr.resampled.length < 2) continue;
      const last = pr.resampled.length - 1;
      const endS = lookupSnappedPairedEnd(pr.resampled[0][0], pr.resampled[0][1], pr.sampleYs[0], pr.effLayer);
      const endE = lookupSnappedPairedEnd(pr.resampled[last][0], pr.resampled[last][1], pr.sampleYs[last], pr.effLayer);
      if (!endS && !endE) continue;
      const startY = endS ? Math.max(pr.sampleYs[0], endS.y) : pr.sampleYs[0];
      const endY = endE ? Math.max(pr.sampleYs[last], endE.y) : pr.sampleYs[last];
      const totLen = Math.max(0.01, pr.sampleDist[last]);
      for (let i = 0; i <= last; i++) {
        pr.sampleYs[i] = Math.max(pr.sampleOrigYs[i], THREE.MathUtils.lerp(startY, endY, pr.sampleDist[i] / totLen));
      }
      // If both ends (or an aligned one-way connector stub) tie into a unified corridor, inherit full unified pairing!
      const refEnd = endS ?? endE;
      if (pr.r.isOneWay && refEnd && endS && endE) {
        const dotS = pr.sampleTan[0][0] * endS.tx + pr.sampleTan[0][1] * endS.tz;
        const dotE = pr.sampleTan[last][0] * endE.tx + pr.sampleTan[last][1] * endE.tz;
        if (Math.abs(dotS) > 0.7 && Math.abs(dotE) > 0.7) {
          const sSide = dotS >= 0 ? endS.innerSide : (-endS.innerSide as 1 | -1);
          const eSide = dotE >= 0 ? endE.innerSide : (-endE.innerSide as 1 | -1);
          if (sSide === eSide) {
            pr.innerSide = sSide;
            pr.isCurbedGreen = false;
            pr.r.medianType = endS.medianType ?? endE.medianType;
            // Re-pack suppression bitmask flags on shader so inner curb/yellow line stay suppressed across the stub
            const supBit = sSide === -1 ? 4.0 : 8.0;
            pr.roadFlags = (pr.roadFlags % 4.0) + supBit;
            for (let i = 0; i <= last; i++) {
              const u = pr.sampleDist[i] / totLen;
              pr.sampleInnerExp[i] = THREE.MathUtils.lerp(endS.innerExp, endE.innerExp, u);
              pr.sampleHasMedian[i] = true;
            }
          }
        }
      }
      if (pr.bridgeSpanRef) {
        pr.bridgeSpanRef.startY = pr.sampleYs[0];
        pr.bridgeSpanRef.endY = pr.sampleYs[last];
      }
    }

    // Populate spatial index of all rendered vehicle segments for citywide at-grade cross-street suppression!
    const CROSS_CELL = 20;
    for (const pr of preparedRoads) {
      if (pr.isFoot || pr.r.isTunnel || pr.r.underBridge) continue;
      for (let i = 0; i < pr.resampled.length - 1; i++) {
        const [ax, az] = pr.resampled[i];
        const [bx, bz] = pr.resampled[i + 1];
        const dx = bx - ax, dz = bz - az;
        const dl = Math.hypot(dx, dz);
        if (dl < 0.25) continue;
        const seg = {
          ax,
          az,
          ay: pr.sampleYs[i],
          bx,
          bz,
          by: pr.sampleYs[i + 1],
          tx: dx / dl,
          tz: dz / dl,
          halfW: pr.halfW,
        };
        const minCx = Math.floor((Math.min(ax, bx) - pr.halfW) / CROSS_CELL);
        const maxCx = Math.floor((Math.max(ax, bx) + pr.halfW) / CROSS_CELL);
        const minCz = Math.floor((Math.min(az, bz) - pr.halfW) / CROSS_CELL);
        const maxCz = Math.floor((Math.max(az, bz) + pr.halfW) / CROSS_CELL);
        for (let cz = minCz; cz <= maxCz; cz++) {
          for (let cx = minCx; cx <= maxCx; cx++) {
            const key = `${cx}_${cz}`;
            let arr = this.renderedVehSegGrid.get(key);
            if (!arr) {
              arr = [];
              this.renderedVehSegGrid.set(key, arr);
            }
            arr.push(seg);
          }
        }
      }
    }

    // Pre-compute strict intersection clusters for steel median opening check & asphalt pads
    const activeJunctions = junctionClusters.filter(
      (j) => j.count >= 3 && j.maxW >= 6.0 && j.minAbsDot < 0.85
    );
    const isInsideJunction = (x: number, z: number, pad = 2.0): boolean => {
      for (let i = 0; i < activeJunctions.length; i++) {
        const j = activeJunctions[i];
        const rad = j.maxW * 0.55 + pad;
        if (Math.hypot(x - j.x, z - j.z) <= rad) return true;
      }
      return false;
    };

    // Emit road geometry, curb skirts, ramps, outer soundproof barriers & deduplicated Korean center medians!
    for (const pr of preparedRoads) {
      const {
        r,
        isFoot,
        effBridge,
        effLayer,
        halfW,
        totalSegLen,
        roadFlags,
        nearBridgeApproach,
        buildBarrier,
        innerSide,
        isCurbedGreen,
        resampled,
        sampleYs,
        sampleLifts,
        sampleInnerExp,
        sampleHasMedian,
        sampleLeftEdgeH,
        sampleRightEdgeH,
        sampleDist,
        sampleTan,
        sampleNorm,
      } = pr;
      const hasUnifiedPair = innerSide !== undefined && !isCurbedGreen;
      const startVert = isFoot ? footVert : vehVert;
      const bPts: Array<{ x: number; y: number; z: number; nx: number; nz: number; tx: number; tz: number }> = [];

      for (let i = 0; i < resampled.length; i++) {
        const [px, pz] = resampled[i];
        const [tx, tz] = sampleTan[i];
        const [nx, nz] = sampleNorm[i];
        const roadY = sampleYs[i];
        const exp = sampleInnerExp[i];
        const lExt = hasUnifiedPair && innerSide === -1 && exp > 0.02 ? exp + 0.18 : 0;
        const rExt = hasUnifiedPair && innerSide === 1 && exp > 0.02 ? exp + 0.18 : 0;
        const lx = px - nx * (halfW + lExt);
        const lz = pz - nz * (halfW + lExt);
        const rx = px + nx * (halfW + rExt);
        const rz = pz + nz * (halfW + rExt);

        if (buildBarrier) {
          bPts.push({ x: px, y: roadY, z: pz, nx, nz, tx, tz });
        }

        if (isFoot) {
          footPos.push(lx, roadY, lz, rx, roadY, rz);
          footUv.push(-1, sampleDist[i], 1, sampleDist[i]);
          footVert += 2;
        } else {
          vehPos.push(lx, roadY, lz, rx, roadY, rz);
          const uLeft = -1 - lExt / halfW;
          const uRight = 1 + rExt / halfW;
          vehUv.push(uLeft, sampleDist[i], uRight, sampleDist[i]);
          vehMeta.push(r.lanes, roadFlags, totalSegLen, r.lanes, roadFlags, totalSegLen);
          vehVert += 2;
        }
      }

      const segCount = resampled.length - 1;
      const targetIdx = isFoot ? footIdx : vehIdx;
      let rampPierAccum = 11.0;
      let medianPostAccum = 0;
      for (let i = 0; i < segCount; i++) {
        if (!isFoot && !effBridge) {
          const mx = (resampled[i][0] + resampled[i + 1][0]) * 0.5;
          const mz = (resampled[i][1] + resampled[i + 1][1]) * 0.5;
          const dx = resampled[i + 1][0] - resampled[i][0];
          const dz = resampled[i + 1][1] - resampled[i][1];
          const dl = Math.hypot(dx, dz) || 1;
          // Skip quads inside tunnel approach ramps or tunnel boxes (drawn seamlessly by buildTunnels!) so no floating/crossing slab slices into any mouth
          const segMidY = (sampleYs[i] + sampleYs[i + 1]) * 0.5;
          const ntxSeg = dx / dl, ntzSeg = dz / dl;
          if (
            this.isAlignedInPortalApproach(mx, mz, ntxSeg, ntzSeg, Boolean(r.isLink)) ||
            this.isAlignedInTunnelBox(mx, mz, ntxSeg, ntzSeg, segMidY) ||
            this.isDepressedInPortalApproach(mx, mz, segMidY)
          ) continue;

          const [nx0, nz0] = sampleNorm[i];
          const [nx1, nz1] = sampleNorm[i + 1];
          const y0 = sampleYs[i];
          const y1 = sampleYs[i + 1];
          const avgLift = (sampleLifts[i] + sampleLifts[i + 1]) * 0.5;
          const isOverYeongcheonBox = mx >= 274 && mx <= 303 && mz >= -1056 && mz <= -1020;
          const hasRoadPtYs = Boolean(r.ptYs && r.ptYs.length === r.pts.length);
          const canyonGap =
            nearBridgeApproach || hasRoadPtYs
              ? Math.max(
                  y0 - Math.min(sampleLeftEdgeH[i], sampleRightEdgeH[i]),
                  y1 - Math.min(sampleLeftEdgeH[i + 1], sampleRightEdgeH[i + 1])
                )
              : 0;
          const segInnerExp = Math.max(0, (sampleInnerExp[i] + sampleInnerExp[i + 1]) * 0.5);
          const segHasUnifiedInner = hasUnifiedPair && segInnerExp > 0.02;
          const needsGirderBridge = avgLift <= 0.35 && (hasRoadPtYs ? canyonGap > 1.25 : canyonGap > 0.75);

          if (avgLift > 0.35 || needsGirderBridge) {
            // Solid 3D concrete interchange sloped embankment OR open bridge-girder extension across deepened stream canyon rims / 영천지하차도 deck!
            const x0 = resampled[i][0], z0 = resampled[i][1];
            const x1 = resampled[i + 1][0], z1 = resampled[i + 1][1];
            const ntx = dx / dl, ntz = dz / dl;
            const gTop0 = y0 - 0.08, gTop1 = y1 - 0.08;
            const outerExtra = 0.35;
            const gHalfW = segHasUnifiedInner ? ((halfW + outerExtra) + (halfW + segInnerExp + 0.25)) * 0.5 : halfW + outerExtra;
            const gShift = segHasUnifiedInner && innerSide !== undefined ? innerSide * ((segInnerExp + 0.25 - outerExtra) * 0.5) : 0;
            const gx0 = x0 + nx0 * gShift, gz0 = z0 + nz0 * gShift;
            const gx1 = x1 + nx1 * gShift, gz1 = z1 + nz1 * gShift;

            if (isOverYeongcheonBox) {
              // Open 0.55m overpass bridge slab directly over 영천지하차도 (keeps the 5.2m underpass opening 100% clear!)
              rampConcreteBuilder.addMiteredBeamSegment(
                gx0, gz0, gTop0 - 0.55, gTop0, nx0, nz0,
                gx1, gz1, gTop1 - 0.55, gTop1, nx1, nz1,
                gHalfW, rampGirderCol, false, false
              );
            } else if (needsGirderBridge) {
              // Open prestressed box-girder bridge extension across carved -5m..-7m stream canyon slopes (+ grounded piers when > 2.2m tall!)
              const gThick = r.cls === 'motorway' || r.cls === 'trunk' ? 1.25 : 0.85;
              rampConcreteBuilder.addMiteredBeamSegment(
                gx0, gz0, gTop0 - gThick, gTop0, nx0, nz0,
                gx1, gz1, gTop1 - gThick, gTop1, nx1, nz1,
                gHalfW, rampGirderCol, false, false
              );
              if (canyonGap > 2.2) {
                rampPierAccum += dl;
                if (rampPierAccum >= 22.0) {
                  rampPierAccum = 0;
                  const girderBot = (gTop0 + gTop1) * 0.5 - gThick;
                  const capH = 0.85;
                  rampConcreteBuilder.addYawBox(
                    mx + nx0 * gShift, girderBot - capH * 0.5, mz + nz0 * gShift,
                    gHalfW * 1.85, capH, 1.75,
                    ntx, ntz, rampCapCol
                  );
                  const colOffsets = r.width >= 9.0 ? [-r.width * 0.26, r.width * 0.26] : [0];
                  for (const off of colOffsets) {
                    const cx = mx + nx0 * off;
                    const cz = mz + nz0 * off;
                    const cBot = this.terrain.getHeightAt(cx, cz) - 3.2;
                    const cH = Math.max(0.6, girderBot - capH - cBot);
                    rampConcreteBuilder.addYawBox(cx, cBot + cH * 0.5, cz, 1.25, cH, 1.45, ntx, ntz, rampWallCol);
                  }
                }
              }
            } else if (avgLift < 4.0) {
              const base0 = Math.min(sampleLeftEdgeH[i], sampleRightEdgeH[i]) - 1.5;
              const base1 = Math.min(sampleLeftEdgeH[i + 1], sampleRightEdgeH[i + 1]) - 1.5;
              rampConcreteBuilder.addMiteredBeamSegment(
                gx0, gz0, base0, gTop0, nx0, nz0,
                gx1, gz1, base1, gTop1, nx1, nz1,
                gHalfW, rampWallCol, false, false
              );
            } else {
              const rampDeckThick = 1.05;
              rampConcreteBuilder.addSlopedWallSegment(
                gx0, gz0, gTop0 - rampDeckThick, gTop0,
                gx1, gz1, gTop1 - rampDeckThick, gTop1,
                nx0, nz0, gHalfW + 0.07, rampGirderCol
              );
              rampPierAccum += dl;
              if (rampPierAccum >= 22.0) {
                rampPierAccum = 0;
                const girderBot = (gTop0 + gTop1) * 0.5 - rampDeckThick;
                const needsStraddle = this.isPointOnLowerVehicleRoad(mx, mz, 1.8, 0);
                if (needsStraddle) {
                  const straddleOff = halfW + 3.2;
                  const capH = 1.15;
                  rampConcreteBuilder.addYawBox(
                    mx, girderBot - capH * 0.5, mz,
                    (straddleOff + 0.8) * 2, capH, 1.85,
                    ntx, ntz, rampCapCol
                  );
                  for (const side of [-1, 1]) {
                    const cx = mx + nx0 * (side * straddleOff);
                    const cz = mz + nz0 * (side * straddleOff);
                    const cBot = this.terrain.getHeightAt(cx, cz) - 2.6;
                    const cH = Math.max(0.8, girderBot - capH - cBot);
                    rampConcreteBuilder.addYawBox(cx, cBot + cH * 0.5, cz, 1.35, cH, 1.5, ntx, ntz, rampWallCol);
                  }
                } else {
                  const capH = 0.95;
                  rampConcreteBuilder.addYawBox(
                    mx, girderBot - capH * 0.5, mz,
                    halfW * 1.82, capH, 1.85,
                    ntx, ntz, rampCapCol
                  );
                  const colOffsets = r.width >= 9.0 ? [-r.width * 0.26, r.width * 0.26] : [0];
                  for (const off of colOffsets) {
                    const cx = mx + nx0 * off;
                    const cz = mz + nz0 * off;
                    const cBot = this.terrain.getHeightAt(cx, cz) - 2.6;
                    const cH = Math.max(0.6, girderBot - capH - cBot);
                    rampConcreteBuilder.addYawBox(cx, cBot + cH * 0.5, cz, 1.35, cH, 1.5, ntx, ntz, rampWallCol);
                  }
                }
              }
            }

            // Concrete crash parapets & steel handrail on outer ramp / canyon-rim bridge extension edges (skip unified inner edge & at-grade cross-streets!)
            if (avgLift > 0.35 || canyonGap > 0.65) {
              const parapetH = needsGirderBridge ? 0.52 : 0.85;
              const railY = needsGirderBridge ? 1.02 : 1.10;
              for (const side of [-1, 1]) {
                if (segHasUnifiedInner && side === innerSide) continue;
                const eOff = side * (halfW + 0.20);
                const px0 = x0 + nx0 * eOff, pz0 = z0 + nz0 * eOff;
                const px1 = x1 + nx1 * eOff, pz1 = z1 + nz1 * eOff;
                // Strictly suppress crash walls/guardrails inside any at-grade intersecting vehicle road (e.g. 치동천5교교차로!)
                if (
                  avgLift <= 2.2 &&
                  (this.isAtGradeCrossStreet(px0, pz0, ntx, ntz, gTop0, 5.5) ||
                    this.isAtGradeCrossStreet((px0 + px1) * 0.5, (pz0 + pz1) * 0.5, ntx, ntz, (gTop0 + gTop1) * 0.5, 5.5) ||
                    this.isAtGradeCrossStreet(px1, pz1, ntx, ntz, gTop1, 5.5))
                ) {
                  continue;
                }
                rampConcreteBuilder.addMiteredBeamSegment(
                  px0, pz0, gTop0 - 0.12, gTop0 + parapetH, nx0, nz0,
                  px1, pz1, gTop1 - 0.12, gTop1 + parapetH, nx1, nz1,
                  0.22, rampParapetCol, false, false
                );
                rampSteelBuilder.addMiteredBeamSegment(
                  px0, pz0, gTop0 + railY - 0.05, gTop0 + railY + 0.05, nx0, nz0,
                  px1, pz1, gTop1 + railY - 0.05, gTop1 + railY + 0.05, nx1, nz1,
                  0.06, postSteel, false, false
                );
              }
            }
          } else {
            const crbDrop = Math.min(0.55, Math.max(0.28, r.cls === 'motorway' || r.cls === 'trunk' ? 0.50 : 0.40));
            // Crisp granite curb apron at outer ground road edge transitioning seamlessly into green grass embankment!
            if (!(segHasUnifiedInner && innerSide === -1) && (y0 - sampleLeftEdgeH[i] > 0.10 || y1 - sampleLeftEdgeH[i + 1] > 0.10)) {
              const lx0 = resampled[i][0] - nx0 * halfW, lz0 = resampled[i][1] - nz0 * halfW;
              const lx1 = resampled[i + 1][0] - nx1 * halfW, lz1 = resampled[i + 1][1] - nz1 * halfW;
              const lCurb0 = y0 - crbDrop, lCurb1 = y1 - crbDrop;
              roadSkirtBuilder.addQuad(
                lx1, lCurb1, lz1,
                lx0, lCurb0, lz0,
                lx0, y0, lz0,
                lx1, y1, lz1,
                curbSkirtCol, -nx0, 0, -nz0
              );
              const lBot0 = Math.max(y0 - 4.5, Math.min(lCurb0, sampleLeftEdgeH[i] - 0.35));
              const lBot1 = Math.max(y1 - 4.5, Math.min(lCurb1, sampleLeftEdgeH[i + 1] - 0.35));
              if (lCurb0 - lBot0 > 0.05 || lCurb1 - lBot1 > 0.05) {
                const toeOff = 1.2;
                roadSkirtBuilder.addQuad(
                  lx1 - nx1 * toeOff, lBot1, lz1 - nz1 * toeOff,
                  lx0 - nx0 * toeOff, lBot0, lz0 - nz0 * toeOff,
                  lx0, lCurb0, lz0,
                  lx1, lCurb1, lz1,
                  grassEmbankCol
                );
              }
            }
            if (!(segHasUnifiedInner && innerSide === 1) && (y0 - sampleRightEdgeH[i] > 0.10 || y1 - sampleRightEdgeH[i + 1] > 0.10)) {
              const rx0 = resampled[i][0] + nx0 * halfW, rz0 = resampled[i][1] + nz0 * halfW;
              const rx1 = resampled[i + 1][0] + nx1 * halfW, rz1 = resampled[i + 1][1] + nz1 * halfW;
              const rCurb0 = y0 - crbDrop, rCurb1 = y1 - crbDrop;
              roadSkirtBuilder.addQuad(
                rx0, rCurb0, rz0,
                rx1, rCurb1, rz1,
                rx1, y1, rz1,
                rx0, y0, rz0,
                curbSkirtCol, nx0, 0, nz0
              );
              const rBot0 = Math.max(y0 - 4.5, Math.min(rCurb0, sampleRightEdgeH[i] - 0.35));
              const rBot1 = Math.max(y1 - 4.5, Math.min(rCurb1, sampleRightEdgeH[i + 1] - 0.35));
              if (rCurb0 - rBot0 > 0.05 || rCurb1 - rBot1 > 0.05) {
                const toeOff = 1.2;
                roadSkirtBuilder.addQuad(
                  rx0 + nx0 * toeOff, rBot0, rz0 + nz0 * toeOff,
                  rx1 + nx1 * toeOff, rBot1, rz1 + nz1 * toeOff,
                  rx1, rCurb1, rz1,
                  rx0, rCurb0, rz0,
                  grassEmbankCol
                );
              }
            }
          }
        } else if (isFoot && !effBridge && !r.underBridge && (nearBridgeApproach || Boolean(r.ptYs && r.ptYs.length === r.pts.length))) {
          // Timber footbridge deck + steel handrail extension across the 22.5m DEM canyon rim slope into deepened stream footbridges!
          const y0 = sampleYs[i];
          const y1 = sampleYs[i + 1];
          const fGap = Math.max(
            y0 - Math.min(sampleLeftEdgeH[i], sampleRightEdgeH[i]),
            y1 - Math.min(sampleLeftEdgeH[i + 1], sampleRightEdgeH[i + 1])
          );
          if (fGap > 0.55) {
            const x0 = resampled[i][0], z0 = resampled[i][1];
            const x1 = resampled[i + 1][0], z1 = resampled[i + 1][1];
            const [nx0, nz0] = sampleNorm[i];
            const [nx1, nz1] = sampleNorm[i + 1];
            const fTop0 = y0 - 0.05, fTop1 = y1 - 0.05;
            rampConcreteBuilder.addMiteredBeamSegment(
              x0, z0, fTop0 - 0.50, fTop0, nx0, nz0,
              x1, z1, fTop1 - 0.50, fTop1, nx1, nz1,
              halfW + 0.22, new THREE.Color('#7d634a'), false, false
            );
            for (const side of [-1, 1]) {
              const eOff = side * (halfW + 0.12);
              const px0 = x0 + nx0 * eOff, pz0 = z0 + nz0 * eOff;
              const px1 = x1 + nx1 * eOff, pz1 = z1 + nz1 * eOff;
              rampSteelBuilder.addMiteredBeamSegment(
                px0, pz0, fTop0 + 0.96, fTop0 + 1.06, nx0, nz0,
                px1, pz1, fTop1 + 0.96, fTop1 + 1.06, nx1, nz1,
                0.06, postSteel, false, false
              );
              rampSteelBuilder.addMiteredBeamSegment(
                px0, pz0, fTop0 + 0.48, fTop0 + 0.56, nx0, nz0,
                px1, pz1, fTop1 + 0.48, fTop1 + 0.56, nx1, nz1,
                0.05, postSteel, false, false
              );
            }
          }
        }

        // Authentic Korean deduplicated center median along unified dual-carriageway seam (incl. touching 0m-gap pairs like 용구대로!)
        if (!isFoot && hasUnifiedPair && innerSide !== undefined && r.medianType) {
          const e0 = sampleInnerExp[i];
          const e1 = sampleInnerExp[i + 1];
          if (sampleHasMedian[i] || sampleHasMedian[i + 1]) {
            const [nx0, nz0] = sampleNorm[i];
            const [nx1, nz1] = sampleNorm[i + 1];
            const mx0 = resampled[i][0] + nx0 * innerSide * (halfW + e0);
            const mz0 = resampled[i][1] + nz0 * innerSide * (halfW + e0);
            const mx1 = resampled[i + 1][0] + nx1 * innerSide * (halfW + e1);
            const mz1 = resampled[i + 1][1] + nz1 * innerSide * (halfW + e1);
            const midX = (mx0 + mx1) * 0.5;
            const midZ = (mz0 + mz1) * 0.5;
            const my0 = sampleYs[i];
            const my1 = sampleYs[i + 1];
            const midY = (my0 + my1) * 0.5;
            const dx = mx1 - mx0;
            const dz = mz1 - mz0;
            const segL = Math.hypot(dx, dz) || 1;
            const ntx = dx / segL;
            const ntz = dz / segL;
            const inPortal = !effBridge && this.isAlignedInPortalApproach(midX, midZ, ntx, ntz, Boolean(r.isLink));
            if (!inPortal && !wasMedianDrawn(midX, midZ, midY, effLayer)) {
              markMedianDrawn(midX, midZ, midY, effLayer);
              const atCrossing =
                effLayer === 0 &&
                !effBridge &&
                r.medianType !== 'concrete_barrier' &&
                (this.isNearCrosswalk(midX, midZ, 3.0) ||
                  isInsideJunction(midX, midZ, 2.5) ||
                  this.isAtGradeCrossStreet(mx0, mz0, ntx, ntz, my0, 5.0) ||
                  this.isAtGradeCrossStreet(midX, midZ, ntx, ntz, midY, 5.0) ||
                  this.isAtGradeCrossStreet(mx1, mz1, ntx, ntz, my1, 5.0));

              if (r.medianType === 'concrete_barrier') {
                // Flanking Korean yellow median shoulder lines alongside Jersey barrier base
                for (const sSide of [-1, 1]) {
                  const sOff = sSide * 0.52;
                  medianYellowBuilder.addMiteredBeamSegment(
                    mx0 + nx0 * sOff, mz0 + nz0 * sOff, my0 + 0.024, my0 + 0.042, nx0, nz0,
                    mx1 + nx1 * sOff, mz1 + nz1 * sOff, my1 + 0.024, my1 + 0.042, nx1, nz1,
                    0.072, medianYellowCol, false, false
                  );
                }
                // Tapered Korean expressway concrete Jersey median barrier (0.68m base + 0.26m upper spine)
                medianConcreteBuilder.addMiteredBeamSegment(
                  mx0, mz0, my0 - 0.04, my0 + 0.36, nx0, nz0,
                  mx1, mz1, my1 - 0.04, my1 + 0.36, nx1, nz1,
                  0.34, medianJerseyBaseCol, false, false
                );
                medianConcreteBuilder.addMiteredBeamSegment(
                  mx0, mz0, my0 + 0.34, my0 + 1.12, nx0, nz0,
                  mx1, mz1, my1 + 0.34, my1 + 1.12, nx1, nz1,
                  0.13, medianJerseyTopCol, false, false
                );
                medianPostAccum += segL;
                if (medianPostAccum >= 12.0) {
                  medianPostAccum = 0;
                  medianSteelBuilder.addYawBox(
                    midX, midY + 1.18, midZ,
                    0.18, 0.14, 0.08,
                    ntx, ntz, medianReflectorCol
                  );
                }
              } else {
                // Centered Korean double-yellow solid centerline (황색 복선: two 0.15m stripes at ±0.185m)
                if (!atCrossing) {
                  for (const sSide of [-1, 1]) {
                    const sOff = sSide * 0.185;
                    medianYellowBuilder.addMiteredBeamSegment(
                      mx0 + nx0 * sOff, mz0 + nz0 * sOff, my0 + 0.024, my0 + 0.044, nx0, nz0,
                      mx1 + nx1 * sOff, mz1 + nz1 * sOff, my1 + 0.024, my1 + 0.044, nx1, nz1,
                      0.078, medianYellowCol, false, false
                    );
                  }
                }
                // Sleek black tubular Korean steel median divider fence (중앙분리대 펜스), broken cleanly at crosswalks & intersections
                if (r.medianType === 'steel_median' && !atCrossing) {
                  medianSteelBuilder.addMiteredBeamSegment(
                    mx0, mz0, my0 + 0.80, my0 + 0.88, nx0, nz0,
                    mx1, mz1, my1 + 0.80, my1 + 0.88, nx1, nz1,
                    0.042, medianSteelCol, false, false
                  );
                  medianSteelBuilder.addMiteredBeamSegment(
                    mx0, mz0, my0 + 0.43, my0 + 0.50, nx0, nz0,
                    mx1, mz1, my1 + 0.43, my1 + 0.50, nx1, nz1,
                    0.036, medianSteelCol, false, false
                  );
                  medianPostAccum += segL;
                  if (medianPostAccum >= 3.2) {
                    medianPostAccum = 0;
                    medianSteelBuilder.addYawBox(
                      midX, midY + 0.45, midZ,
                      0.09, 0.90, 0.09,
                      ntx, ntz, medianSteelCol
                    );
                    medianSteelBuilder.addYawBox(
                      midX, midY + 0.72, midZ,
                      0.105, 0.09, 0.105,
                      ntx, ntz, medianReflectorCol
                    );
                  }
                }
              }
            }
          }
        }

        // Elevated 보도육교 decks are rendered as unified architectural steel-truss overpasses in buildBridges()
        if (isFoot && effBridge && (Boolean(r.overRoad) || effLayer >= 1)) continue;
        const a = startVert + i * 2;
        targetIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }

      if (
        !isFoot &&
        (r.cls === 'motorway' || r.cls === 'primary' || r.cls === 'secondary' || r.cls === 'trunk') &&
        resampled.length >= 3
      ) {
        this.maybeRegisterTrafficSpline(resampled, sampleYs, r);
      }

      // Build Korean translucent highway soundproof barriers (투명 방음벽) on outer side of expressways
      if (buildBarrier && bPts.length >= 2) {
        // Always place on outer edge (opposite pairedInnerSide if paired!)
        const sides = r.isOneWay ? [innerSide === 1 ? -1 : 1] : [-1, 1];
        const wallH = r.cls === 'motorway' ? 4.4 : 3.2;
        const jerseyH = 1.15;

        for (const side of sides) {
          const edgeDist = halfW + 0.55;
          for (let i = 0; i < bPts.length - 1; i++) {
            const p0 = bPts[i];
            const p1 = bPts[i + 1];
            // Skip right at portal mouth where portal retaining walls already carry sound barriers
            if (this.isInsidePortalApproach(p0.x, p0.z)) continue;

            const bx0 = p0.x + p0.nx * (side * edgeDist);
            const bz0 = p0.z + p0.nz * (side * edgeDist);
            const bx1 = p1.x + p1.nx * (side * edgeDist);
            const bz1 = p1.z + p1.nz * (side * edgeDist);

            // Lower concrete Jersey acoustic barrier base (1.15m)
            barrierSolidBuilder.addSlopedWallSegment(
              bx0, bz0, p0.y - 0.3, p0.y + jerseyH,
              bx1, bz1, p1.y - 0.3, p1.y + jerseyH,
              p0.nx, p0.nz, 0.24, jerseyConcrete
            );

            // Upper translucent blue-grey acrylic/glass acoustic panel
            barrierGlassBuilder.addQuad(
              bx0, p0.y + jerseyH, bz0,
              bx1, p1.y + jerseyH, bz1,
              bx1, p1.y + wallH, bz1,
              bx0, p0.y + wallH, bz0,
              glassAcoustic,
              side * p0.nx, 0, side * p0.nz,
              true
            );

            // Top curved acoustic steel cap beam
            barrierSolidBuilder.addSlopedWallSegment(
              bx0, bz0, p0.y + wallH - 0.08, p0.y + wallH + 0.12,
              bx1, bz1, p1.y + wallH - 0.08, p1.y + wallH + 0.12,
              p0.nx, p0.nz, 0.16, postSteel
            );

            // Vertical steel H-beam posts every ~6m
            const segL = Math.hypot(bx1 - bx0, bz1 - bz0);
            const nPosts = Math.max(1, Math.floor(segL / 6.0));
            for (let k = 0; k < nPosts; k++) {
              const u = k / nPosts;
              const px = THREE.MathUtils.lerp(bx0, bx1, u);
              const pz = THREE.MathUtils.lerp(bz0, bz1, u);
              const py = THREE.MathUtils.lerp(p0.y, p1.y, u);
              barrierSolidBuilder.addYawBox(
                px, py + wallH * 0.5, pz,
                0.22, wallH + 0.1, 0.22,
                p0.tx, p0.tz, postSteel
              );
            }
          }
        }
      }
    }

    if (vehPos.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(vehPos, 3));
      geom.setAttribute('uv', new THREE.Float32BufferAttribute(vehUv, 2));
      geom.setAttribute('aRoadMeta', new THREE.Float32BufferAttribute(vehMeta, 3));
      geom.setIndex(vehIdx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      const roadMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.84,
        metalness: 0.04,
        polygonOffset: true,
        polygonOffsetFactor: -3,
        polygonOffsetUnits: -3,
      });

      roadMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            `#include <common>
            attribute vec3 aRoadMeta;
            varying vec2 vRoadUv;
            varying vec3 vRoadMeta;
            varying vec3 vRoadWorld;`
          )
          .replace(
            '#include <worldpos_vertex>',
            `#include <worldpos_vertex>
            vRoadUv = uv;
            vRoadMeta = aRoadMeta;
            vRoadWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;`
          );

        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            varying vec2 vRoadUv;
            varying vec3 vRoadMeta;
            varying vec3 vRoadWorld;

            float rHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }

            bool hasFlag(float f, float bitVal) {
              return mod(floor(f / bitVal + 0.001), 2.0) > 0.5;
            }

            // Procedural Korean directional straight lane arrow mask
            float laneArrowMask(float localU, float localV) {
              // Shaft
              float shaft = step(abs(localU), 0.09) * step(0.15, localV) * step(localV, 0.68);
              // Triangular arrowhead pointing toward localV = 0.90
              float headW = max(0.0, (0.92 - localV) * 0.95);
              float head = step(abs(localU), headW) * step(0.62, localV) * step(localV, 0.92);
              return max(shaft, head);
            }`
          )
          .replace(
            '#include <map_fragment>',
            `
            float lat = vRoadUv.x; // -1 (left/median) .. +1 (right/sidewalk), extending past ±1 on unified center asphalt
            float along = vRoadUv.y;
            float lanes = max(1.0, vRoadMeta.x);
            float flags = vRoadMeta.y;
            bool isOneWay = hasFlag(flags, 1.0);
            bool hasBusLane = hasFlag(flags, 2.0);
            bool supLeft = hasFlag(flags, 4.0);
            bool supRight = hasFlag(flags, 8.0);
            bool curbMedLeft = hasFlag(flags, 16.0);
            bool curbMedRight = hasFlag(flags, 32.0);
            float totalLen = vRoadMeta.z;
            float absLat = abs(lat);

            // Korean dark aggregate asphalt (properly calibrated LINEAR-space albedos!)
            float grain = (rHash(floor(vRoadWorld.xz * 14.0)) - 0.5) * 0.016;
            vec3 asphalt = vec3(0.036, 0.039, 0.044) + grain;

            // Keep granite pedestrian sidewalk strictly on OUTER edge; suppress inner curb on unified roads, crisp narrow granite curb on curbed_green!
            float leftCurb = supLeft ? 0.0 : (curbMedLeft ? smoothstep(0.955, 0.985, -lat) : smoothstep(0.93, 0.96, -lat));
            float rightCurb = supRight ? 0.0 : (curbMedRight ? smoothstep(0.955, 0.985, lat) : smoothstep(0.89, 0.92, lat));
            float curbMask = isOneWay
              ? max(leftCurb, rightCurb)
              : smoothstep(0.89, 0.92, absLat);
            vec3 curbCol = vec3(0.185, 0.180, 0.172) + grain * 0.6;
            vec3 col = mix(asphalt, curbCol, curbMask);

            // Fade road paint cleanly near segment junctions so intersections stay crisp
            float endClear = smoothstep(2.2, 6.0, along) * smoothstep(2.2, 6.0, totalLen - along);
            float distFade = (1.0 - smoothstep(1800.0, 4200.0, length(cameraPosition - vRoadWorld))) * endClear;

            if (distFade > 0.01 && curbMask < 0.5) {
              vec3 yellowPaint = vec3(0.76, 0.40, 0.025);
              vec3 whitePaint = vec3(0.60, 0.63, 0.66);
              vec3 busBluePaint = vec3(0.018, 0.16, 0.72);
              float dash = step(0.54, fract(along * 0.095));

              if (isOneWay) {
                // Keep lane markings strictly inside original carriageway space [-0.88, +0.85] so expanded unified center asphalt stays clean!
                float inLaneBounds = step(-0.88, lat) * step(lat, 0.85);

                // Left median edge (-0.85): single solid yellow line ONLY on non-unified / curbed_green edges
                if (!supLeft) {
                  float leftYellow = 1.0 - smoothstep(0.013, 0.028, abs(lat + 0.85));
                  col = mix(col, yellowPaint, leftYellow * 0.92 * distFade);
                }

                // Right outer shoulder (+0.81): single solid white line ONLY on outer edge
                if (!supRight) {
                  float rightWhite = 1.0 - smoothstep(0.013, 0.028, abs(lat - 0.81));
                  col = mix(col, whitePaint, rightWhite * 0.86 * distFade);
                }

                if (lanes >= 2.0 && inLaneBounds > 0.5) {
                  float laneU = (lat + 0.85) / 1.66 * lanes; // 0..lanes
                  float divDist = min(fract(laneU), 1.0 - fract(laneU));
                  float isInner = step(0.45, laneU) * step(laneU, lanes - 0.45);
                  float laneDash = (1.0 - smoothstep(0.022, 0.048, divDist)) * isInner * dash;

                  // Korean Blue Bus-Only Lane (버스전용차로) along innermost median lane (lane 0->1 divider)
                  if (hasBusLane && lanes >= 3.0) {
                    float busDivider = 1.0 - smoothstep(0.018, 0.042, abs(laneU - 1.0));
                    float busDouble = 1.0 - smoothstep(0.015, 0.035, abs(laneU - 0.92));
                    col = mix(col, busBluePaint, max(busDivider, busDouble * 0.85) * 0.92 * distFade);
                    // Subtle cool-blue tint inside bus lane (linear space)
                    float inBus = step(0.08, laneU) * step(laneU, 0.92);
                    col = mix(col, vec3(0.028, 0.048, 0.082), inBus * 0.35 * distFade);
                  }
                  col = mix(col, whitePaint, laneDash * 0.85 * distFade);

                  // Crisp directional straight lane arrows approaching intersections
                  float nearEnd = step(10.0, totalLen - along) * step(totalLen - along, 19.0);
                  if (nearEnd > 0.5 && totalLen > 32.0) {
                    float cellU = (fract(laneU) - 0.5) * 2.0;
                    float cellV = (along - (totalLen - 19.0)) / 9.0;
                    float arrow = laneArrowMask(cellU, cellV);
                    col = mix(col, whitePaint, arrow * 0.78 * distFade);
                  }
                }
              } else {
                // Two-way undivided road
                float edgeWhite = 1.0 - smoothstep(0.012, 0.026, abs(absLat - 0.82));
                col = mix(col, whitePaint, edgeWhite * 0.82 * distFade);

                if (lanes >= 2.0) {
                  float cDist = lanes >= 4.0 ? abs(absLat - 0.020) : absLat;
                  float centerYellow = 1.0 - smoothstep(0.010, 0.023, cDist);
                  col = mix(col, yellowPaint, centerYellow * 0.92 * distFade);
                }

                if (lanes >= 4.0) {
                  float halfLanes = floor(lanes * 0.5);
                  float laneU = (absLat / 0.82) * halfLanes;
                  float divDist = min(fract(laneU), 1.0 - fract(laneU));
                  float isInner = step(0.45, laneU) * step(laneU, halfLanes - 0.45);
                  float laneDash = (1.0 - smoothstep(0.022, 0.048, divDist)) * isInner * dash;

                  if (hasBusLane && halfLanes >= 2.0) {
                    float busDivider = 1.0 - smoothstep(0.018, 0.042, abs(laneU - (halfLanes - 1.0)));
                    col = mix(col, busBluePaint, busDivider * 0.90 * distFade);
                  }
                  col = mix(col, whitePaint, laneDash * 0.85 * distFade);
                }
              }
            }

            diffuseColor.rgb = col;
            `
          );
      };

      this.attachNightLightField(roadMat, 'road', 0.68, 0.42, 0.44, 0.055);
      const roadMesh = new THREE.Mesh(geom, roadMat);
      roadMesh.receiveShadow = true;
      roadMesh.name = 'DongtanVehicleRoads';
      this.group.add(roadMesh);
    }

    // Expose exact rendered surface road & flush bridge elevation lookups so crosswalks, intersection pads & Dongtan Tram rails align to 0.000m!
    this.surfaceRoadLookup = (x: number, z: number, maxDist = 8.0) =>
      lookupSurfaceNodeY(x, z, false, maxDist);

    const FLANK_CELL = 16;
    interface FlankPt { x: number; z: number; y: number; isBridge: boolean }
    const flankGrid = new Map<string, FlankPt[]>();
    const addFlankPt = (x: number, z: number, y: number, isBridge: boolean) => {
      const key = `${Math.floor(x / FLANK_CELL)}_${Math.floor(z / FLANK_CELL)}`;
      let arr = flankGrid.get(key);
      if (!arr) {
        arr = [];
        flankGrid.set(key, arr);
      }
      arr.push({ x, z, y, isBridge });
    };
    const bridgeSamplePts: Array<{ x: number; z: number; y: number }> = [];
    for (const pr of preparedRoads) {
      if (pr.isFoot || pr.r.isTunnel || pr.r.underBridge) continue;
      // Include ground/arterial roads, flush river bridges & 동탄순환대로 raised overpass (exclude high IC ramps > 9m)
      if (pr.effLayer >= 2) continue;
      const isMajor =
        pr.r.cls === 'primary' || pr.r.cls === 'secondary' || pr.r.cls === 'trunk' || pr.r.cls === 'motorway';
      if (!isMajor && !pr.effBridge) continue;
      for (let i = 0; i < pr.resampled.length; i++) {
        const [px, pz] = pr.resampled[i];
        const py = pr.sampleYs[i];
        addFlankPt(px, pz, py, pr.effBridge);
        if (pr.effBridge && pr.effLayer === 0) {
          bridgeSamplePts.push({ x: px, z: pz, y: py });
        }
      }
    }
    this.bridgeRoadLookup = (x: number, z: number, maxDist = 28.0): number | null => {
      const rCells = Math.ceil(maxDist / FLANK_CELL);
      const cx = Math.floor(x / FLANK_CELL);
      const cz = Math.floor(z / FLANK_CELL);
      // Collect nearest flush-bridge point and nearest road point (and weighted average of top 2 opposite flanking points!)
      const candidates: Array<{ d: number; y: number; dx: number; dz: number; isBridge: boolean }> = [];
      for (let dz = -rCells; dz <= rCells; dz++) {
        for (let dx = -rCells; dx <= rCells; dx++) {
          const arr = flankGrid.get(`${cx + dx}_${cz + dz}`);
          if (!arr) continue;
          for (let i = 0; i < arr.length; i++) {
            const p = arr[i];
            const vx = p.x - x, vz = p.z - z;
            const d = Math.hypot(vx, vz);
            if (d <= maxDist) {
              candidates.push({ d, y: p.y, dx: vx, dz: vz, isBridge: p.isBridge });
            }
          }
        }
      }
      if (!candidates.length) return null;
      candidates.sort((a, b) => a.d - b.d);
      const nearBridges = candidates.filter((c) => c.isBridge && c.d <= maxDist);
      const pool = nearBridges.length > 0 && nearBridges[0].d <= 24.0 ? nearBridges : candidates;
      const a = pool[0];
      // Find closest flanking point on the OPPOSITE side of (x, z) so wide 동탄대로 NB/SB pairs average cleanly!
      for (let i = 1; i < Math.min(pool.length, 48); i++) {
        const b = pool[i];
        if (b.d > maxDist) break;
        const dot = a.dx * b.dx + a.dz * b.dz;
        if (dot < -0.2 * a.d * b.d && Math.abs(b.y - a.y) < 3.5) {
          return (a.y + b.y) * 0.5;
        }
      }
      return a.y;
    };

    // Clean Dark-Asphalt Intersection Junction Pads (strictly ground-level, portal-free, multi-angle, capped radius!)
    const junctions = activeJunctions;
    if (junctions.length > 0) {
      const disc = new THREE.CircleGeometry(1, 16);
      disc.rotateX(-Math.PI / 2);
      const padMat = new THREE.MeshStandardMaterial({
        color: 0x35393e,
        roughness: 0.84,
        metalness: 0.04,
        polygonOffset: true,
        polygonOffsetFactor: -3.5,
        polygonOffsetUnits: -3.5,
      });
      // Match road shader's exact linear aggregate asphalt color (vec3(0.036, 0.039, 0.044))
      padMat.color.setRGB(0.036, 0.039, 0.044);
      this.attachNightLightField(padMat, 'pad', 0.68, 0.42, 0.44, 0.055);
      const padInst = new THREE.InstancedMesh(disc, padMat, junctions.length);
      const dummy = new THREE.Object3D();
      junctions.forEach((j, idx) => {
        const renderedY = lookupSurfaceNodeY(j.x, j.z, false, 4.0);
        const y = (renderedY !== null ? renderedY : j.y) + 0.008;
        const rad = Math.min(j.maxW * 0.40, 5.5);
        dummy.position.set(j.x, y, j.z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(rad, 1, rad);
        dummy.updateMatrix();
        padInst.setMatrixAt(idx, dummy.matrix);
      });
      padInst.receiveShadow = true;
      padInst.name = 'IntersectionAsphaltPads';
      this.group.add(padInst);
    }

    if (footPos.length > 0) {
      const fGeom = new THREE.BufferGeometry();
      fGeom.setAttribute('position', new THREE.Float32BufferAttribute(footPos, 3));
      fGeom.setAttribute('uv', new THREE.Float32BufferAttribute(footUv, 2));
      fGeom.setIndex(footIdx);
      fGeom.computeVertexNormals();
      fGeom.computeBoundingSphere();

      const fMat = new THREE.MeshStandardMaterial({
        color: 0x766c62,
        roughness: 0.88,
        metalness: 0.02,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
      });
      this.attachNightLightField(fMat, 'foot', 0.52, 0.46, 0.30, 0.065);
      const footMesh = new THREE.Mesh(fGeom, fMat);
      footMesh.receiveShadow = true;
      footMesh.name = 'DongtanFootpaths';
      this.group.add(footMesh);
    }

    if (!roadSkirtBuilder.isEmpty) {
      const skirtMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.90, metalness: 0.02 });
      this.attachNightLightField(skirtMat, 'skirt', 0.46, 0.40, 0.28, 0.055);
      const skirtMesh = new THREE.Mesh(roadSkirtBuilder.toGeometry(), skirtMat);
      skirtMesh.receiveShadow = true;
      skirtMesh.name = 'RoadCurbEmbankmentSkirts';
      this.group.add(skirtMesh);
    }

    // Elevated Interchange Climbing Ramp Concrete Structures (MSE walls, box girders, crash parapets & piers!)
    if (!rampConcreteBuilder.isEmpty) {
      const rampMesh = new THREE.Mesh(
        rampConcreteBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.86, metalness: 0.04 })
      );
      rampMesh.castShadow = true;
      rampMesh.receiveShadow = true;
      rampMesh.name = 'ElevatedRampStructures';
      this.group.add(rampMesh);
    }
    if (!rampSteelBuilder.isEmpty) {
      const rampRailMesh = new THREE.Mesh(
        rampSteelBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.65 })
      );
      rampRailMesh.castShadow = false;
      rampRailMesh.name = 'ElevatedRampGuardrails';
      this.group.add(rampRailMesh);
    }

    // Highway Soundproof Barriers (투명 방음벽)
    if (!barrierSolidBuilder.isEmpty) {
      const solidMesh = new THREE.Mesh(
        barrierSolidBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, metalness: 0.35 })
      );
      solidMesh.castShadow = true;
      solidMesh.receiveShadow = true;
      solidMesh.name = 'HighwaySoundBarrierFrames';
      this.group.add(solidMesh);
    }
    // Korean Unified Dual-Carriageway Medians (황색 복선, 중앙분리대 펜스, 콘크리트 중앙분리대)
    if (!medianYellowBuilder.isEmpty) {
      const medYellowMesh = new THREE.Mesh(
        medianYellowBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.72,
          metalness: 0.04,
          polygonOffset: true,
          polygonOffsetFactor: -5,
          polygonOffsetUnits: -5,
        })
      );
      medYellowMesh.receiveShadow = true;
      medYellowMesh.name = 'UnifiedMedianYellowLines';
      this.group.add(medYellowMesh);
    }
    if (!medianSteelBuilder.isEmpty) {
      const medSteelMesh = new THREE.Mesh(
        medianSteelBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.42,
          metalness: 0.55,
        })
      );
      medSteelMesh.castShadow = false;
      medSteelMesh.receiveShadow = true;
      medSteelMesh.name = 'UnifiedSteelMedianFences';
      this.group.add(medSteelMesh);
    }
    if (!medianConcreteBuilder.isEmpty) {
      const medConcMesh = new THREE.Mesh(
        medianConcreteBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.85,
          metalness: 0.04,
        })
      );
      medConcMesh.castShadow = true;
      medConcMesh.receiveShadow = true;
      medConcMesh.name = 'UnifiedConcreteJerseyMedians';
      this.group.add(medConcMesh);
    }
    if (!barrierGlassBuilder.isEmpty) {
      const glassMesh = new THREE.Mesh(
        barrierGlassBuilder.toGeometry(),
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.42,
          roughness: 0.14,
          metalness: 0.38,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      glassMesh.name = 'HighwaySoundBarrierGlass';
      this.group.add(glassMesh);
    }
  }

  private isInsidePortalApproach(x: number, z: number): boolean {
    for (let i = 0; i < this.portalApproachZones.length; i++) {
      const pz = this.portalApproachZones[i];
      const dx = x - pz.x;
      const dz = z - pz.z;
      const along = dx * pz.outX + dz * pz.outZ;
      if (along < -4.0 || along > pz.approachLen + 2.0) continue;
      const across = Math.abs(-dx * pz.outZ + dz * pz.outX);
      if (across <= pz.halfW + 3.0) return true;
    }
    return false;
  }

  /** Renders Korean zebra-stripe crosswalks (횡단보도) snapped to avenue crossings */
  private buildCrosswalks(crosswalks: CrosswalkRecord[]): void {
    if (!crosswalks.length) return;

    const plane = new THREE.PlaneGeometry(1, 1);
    plane.rotateX(-Math.PI / 2);

    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 256, 128);
    ctx.fillStyle = 'rgba(238, 242, 246, 0.92)';
    const stripes = 9;
    const sw = 256 / (stripes * 2 - 1);
    for (let i = 0; i < stripes; i++) {
      ctx.fillRect(i * sw * 2, 10, sw * 1.15, 108);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.82,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -5,
      polygonOffsetUnits: -5,
    });
    this.attachNightLightField(mat, 'crosswalk', 0.62, 0.38, 0.40, 0.04);

    const inst = new THREE.InstancedMesh(plane, mat, crosswalks.length);
    const dummy = new THREE.Object3D();
    const crosswalkRefY = (cw: CrosswalkRecord) => {
      const roadY = this.surfaceRoadLookup ? this.surfaceRoadLookup(cw.x, cw.z, 9.0) : null;
      return roadY !== null ? roadY + 0.032 : this.terrain.getHeightAt(cw.x, cw.z) + 0.48;
    };
    crosswalks.forEach((cw, i) => {
      const y = crosswalkRefY(cw);
      dummy.position.set(cw.x, y, cw.z);
      dummy.rotation.set(0, -cw.yaw + Math.PI * 0.5, 0);
      dummy.scale.set(cw.width, 1, cw.length);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.receiveShadow = true;
    inst.name = 'KoreanCrosswalks';
    this.group.add(inst);
  }

  /**
   * Builds 258 realistic Korean Traffic Signal Gantries (신호등 갠트리) at intersections:
   * - Dark-charcoal galvanized steel vertical pole + cantilevered horizontal mast arm spanning OVER the road
   * - Horizontal 4-lens Korean traffic signal head with animated glowing Red/Green LEDs
   * - Backlit green/white Korean street-name sign plate + pedestrian signal box!
   */
  private buildTrafficSignals(signals: TrafficSignalRecord[]): void {
    if (!signals.length) return;

    // Split signals into North-South (Phase A) vs East-West (Phase B) for realistic opposing light phases
    const phaseA: TrafficSignalRecord[] = [];
    const phaseB: TrafficSignalRecord[] = [];
    for (const s of signals) {
      const isNS = Math.abs(Math.sin(s.yaw)) >= Math.abs(Math.cos(s.yaw));
      if (isNS) phaseA.push(s);
      else phaseB.push(s);
    }

    // Local coordinates: pole at X=0, mast arm extends toward +X (out over road lanes), signal faces -Z (oncoming traffic)
    const armLen = 5.4;
    const poleH = 6.5;

    const frameGeom = mergeLocalParts(
      [
        // Concrete base plinth
        { geom: localBox(0.52, 0.35, 0.52, 0, 0.17, 0), color: '#8f9296' },
        // Tapered dark-charcoal galvanized steel vertical pole
        { geom: localCyl(0.11, 0.16, poleH, 8, 0, poleH * 0.5, 0), color: '#3a4048' },
        // Horizontal cantilevered mast arm spanning OVER traffic lanes (+X)
        { geom: localCyl(0.08, 0.11, armLen, 8, armLen * 0.5, poleH - 0.35, 0, Math.PI * 0.5), color: '#3a4048' },
        // Pedestrian signal pole stub & housing facing crosswalk
        { geom: localBox(0.32, 0.68, 0.24, 0.22, 3.1, -0.06), color: '#24292f' },
        // Horizontal 4-lens Korean signal housing (hanging at armX = 3.6m, facing -Z)
        { geom: localBox(1.52, 0.44, 0.28, 3.6, poleH - 0.72, -0.10), color: '#1b1f24' },
        // Secondary outer signal housing on wider roads
        { geom: localBox(1.20, 0.38, 0.26, 1.85, poleH - 0.70, -0.10), color: '#1b1f24' },
        // Korean green/white backlit street-name signboard mounted beside mast arm
        { geom: localBox(1.65, 0.42, 0.08, 1.35, poleH + 0.12, 0), color: '#1c5e3c' },
        { geom: localBox(1.52, 0.14, 0.10, 1.35, poleH + 0.12, -0.02), color: '#eef4f0' },
      ],
      true
    );

    const redLensGeom = mergeLocalParts([
      { geom: localBox(0.26, 0.26, 0.12, 3.06, poleH - 0.72, -0.24) },
      { geom: localBox(0.22, 0.22, 0.12, 1.46, poleH - 0.70, -0.24) },
    ]);
    const greenLensGeom = mergeLocalParts([
      { geom: localBox(0.26, 0.26, 0.12, 4.12, poleH - 0.72, -0.24) },
      { geom: localBox(0.22, 0.22, 0.12, 2.24, poleH - 0.70, -0.24) },
      // Pedestrian green light dot
      { geom: localBox(0.18, 0.18, 0.08, 0.22, 2.94, -0.20) },
    ]);

    const frameMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.48,
      metalness: 0.62,
    });
    this.signalPhaseARedMat = new THREE.MeshStandardMaterial({
      color: 0xff2b2b,
      emissive: new THREE.Color('#ff2222'),
      emissiveIntensity: 1.5,
      roughness: 0.2,
    });
    this.signalPhaseAGreenMat = new THREE.MeshStandardMaterial({
      color: 0x22e568,
      emissive: new THREE.Color('#18e060'),
      emissiveIntensity: 1.5,
      roughness: 0.2,
    });
    this.signalPhaseBRedMat = new THREE.MeshStandardMaterial({
      color: 0xff2b2b,
      emissive: new THREE.Color('#ff2222'),
      emissiveIntensity: 1.5,
      roughness: 0.2,
    });
    this.signalPhaseBGreenMat = new THREE.MeshStandardMaterial({
      color: 0x22e568,
      emissive: new THREE.Color('#18e060'),
      emissiveIntensity: 1.5,
      roughness: 0.2,
    });

    const CHUNK_SIZE = 1400;
    const spawnPhaseGroup = (
      list: TrafficSignalRecord[],
      redMat: THREE.Material,
      greenMat: THREE.Material,
      suffix: string
    ) => {
      if (!list.length) return;
      const chunks = new Map<string, TrafficSignalRecord[]>();
      for (const s of list) {
        const key = `${Math.floor(s.x / CHUNK_SIZE)}_${Math.floor(s.z / CHUNK_SIZE)}`;
        let arr = chunks.get(key);
        if (!arr) {
          arr = [];
          chunks.set(key, arr);
        }
        arr.push(s);
      }

      const dummy = new THREE.Object3D();
      for (const [ckey, chunkList] of chunks) {
        const frameInst = new THREE.InstancedMesh(frameGeom, frameMat, chunkList.length);
        const redInst = new THREE.InstancedMesh(redLensGeom, redMat, chunkList.length);
        const greenInst = new THREE.InstancedMesh(greenLensGeom, greenMat, chunkList.length);
        frameInst.castShadow = true;
        const box = new THREE.Box3();

        chunkList.forEach((s, i) => {
          const rightX = -Math.sin(s.yaw);
          const rightZ = Math.cos(s.yaw);
          const curbOff = s.roadWidth * 0.5 + 0.75;
          const px = s.x + rightX * curbOff;
          const pz = s.z + rightZ * curbOff;
          const py = this.terrain.getHeightAt(px, pz);

          const armScale = THREE.MathUtils.clamp((s.roadWidth * 0.55 + 1.8) / armLen, 0.75, 1.45);
          dummy.position.set(px, py, pz);
          dummy.rotation.set(0, Math.PI * 0.5 - s.yaw, 0);
          dummy.scale.set(armScale, 1, 1);
          dummy.updateMatrix();

          frameInst.setMatrixAt(i, dummy.matrix);
          redInst.setMatrixAt(i, dummy.matrix);
          greenInst.setMatrixAt(i, dummy.matrix);
          box.expandByPoint(new THREE.Vector3(px, py, pz));
          box.expandByPoint(new THREE.Vector3(px, py + 7.5, pz));
        });

        frameInst.name = `KoreanTrafficSignals_${suffix}_${ckey}`;
        this.group.add(frameInst, redInst, greenInst);
        this.lodChunks.push({
          box: box.expandByScalar(10),
          meshes: [frameInst, redInst, greenInst],
          shadowMeshes: [frameInst],
          cullDist: 3800,
          shadowDist: 900,
        });
      }
    };

    spawnPhaseGroup(phaseA, this.signalPhaseARedMat, this.signalPhaseAGreenMat, 'NS');
    spawnPhaseGroup(phaseB, this.signalPhaseBRedMat, this.signalPhaseBGreenMat, 'EW');
  }

  /**
   * Builds 317 Gyeonggi Glass & Steel Bus Shelters (경기도 버스정류장) snapped to outer sidewalks:
   * - Dark-charcoal steel cantilevered frame + tinted tempered glass canopy roof & rear windbreak
   * - Warm wooden waiting bench + illuminated BIS (Bus Information System) digital totem + blue bus-stop sign pole!
   */
  private buildBusShelters(busStops: BusStopRecord[]): void {
    if (!busStops.length) return;

    // Local coordinates: shelter faces +X (toward road), rear windbreak at -X, length along Z (4.6m)
    const frameGeom = mergeLocalParts(
      [
        // Granite sidewalk curb platform
        { geom: localBox(1.85, 0.14, 5.1, 0, 0.07, 0), color: '#a8a49c' },
        // Dark-charcoal tubular steel structural columns (rear posts)
        { geom: localBox(0.11, 2.55, 0.11, -0.68, 1.34, -2.05), color: '#383e46' },
        { geom: localBox(0.11, 2.55, 0.11, -0.68, 1.34, 0.0), color: '#383e46' },
        { geom: localBox(0.11, 2.55, 0.11, -0.68, 1.34, 2.05), color: '#383e46' },
        // Cantilevered flat roof fascia beam
        { geom: localBox(1.82, 0.16, 4.65, 0.08, 2.66, 0), color: '#343a42' },
        // Warm teak wooden waiting bench + steel legs
        { geom: localBox(0.46, 0.08, 2.6, -0.34, 0.52, -0.35), color: '#946842' },
        { geom: localBox(0.08, 0.44, 0.08, -0.34, 0.28, -1.35), color: '#383e46' },
        { geom: localBox(0.08, 0.44, 0.08, -0.34, 0.28, 0.65), color: '#383e46' },
        // Illuminated BIS (Bus Information System) dark totem stand at +Z end
        { geom: localBox(0.42, 2.32, 0.22, 0.35, 1.22, 2.25), color: '#2b3038' },
        // Korean Gyeonggi blue circular bus stop sign pole at -Z end
        { geom: localCyl(0.04, 0.04, 2.75, 6, 0.45, 1.44, -2.30), color: '#474f59' },
        { geom: localBox(0.08, 0.56, 0.56, 0.45, 2.65, -2.30), color: '#1a60b8' },
      ],
      true
    );

    const glassGeom = mergeLocalParts([
      // Rear tempered glass windbreak wall
      { geom: localBox(0.05, 2.05, 4.05, -0.68, 1.48, 0) },
      // Tinted cantilevered skylight glass roof inlay
      { geom: localBox(1.58, 0.04, 4.35, 0.08, 2.75, 0) },
      // Side glass wind-panel at -Z end
      { geom: localBox(1.35, 2.05, 0.05, -0.02, 1.48, -2.05) },
    ]);

    const bisScreenGeom = mergeLocalParts([
      // Glowing Gyeonggi real-time bus arrival display screen on BIS totem + illuminated route map panel
      { geom: localBox(0.32, 0.72, 0.25, 0.35, 1.66, 2.25) },
      { geom: localBox(0.08, 0.95, 1.05, -0.64, 1.52, 1.22) },
    ]);

    const frameMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.52,
      metalness: 0.48,
    });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0xb8ccd8,
      transparent: true,
      opacity: 0.42,
      roughness: 0.1,
      metalness: 0.55,
      depthWrite: false,
    });
    this.busBisMat = new THREE.MeshStandardMaterial({
      color: 0x60a5fa,
      emissive: new THREE.Color('#3b82f6'),
      emissiveIntensity: 1.1,
      roughness: 0.2,
    });

    const CHUNK_SIZE = 1400;
    const chunks = new Map<string, BusStopRecord[]>();
    for (const bs of busStops) {
      const key = `${Math.floor(bs.x / CHUNK_SIZE)}_${Math.floor(bs.z / CHUNK_SIZE)}`;
      let arr = chunks.get(key);
      if (!arr) {
        arr = [];
        chunks.set(key, arr);
      }
      arr.push(bs);
    }

    const dummy = new THREE.Object3D();
    for (const [ckey, chunkList] of chunks) {
      const frameInst = new THREE.InstancedMesh(frameGeom, frameMat, chunkList.length);
      const glassInst = new THREE.InstancedMesh(glassGeom, glassMat, chunkList.length);
      const bisInst = new THREE.InstancedMesh(bisScreenGeom, this.busBisMat, chunkList.length);
      frameInst.castShadow = true;
      frameInst.receiveShadow = true;
      const box = new THREE.Box3();

      chunkList.forEach((bs, i) => {
        const py = this.terrain.getHeightAt(bs.x, bs.z) + 0.04;
        dummy.position.set(bs.x, py, bs.z);
        dummy.rotation.set(0, Math.PI * 0.5 - bs.yaw, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();

        frameInst.setMatrixAt(i, dummy.matrix);
        glassInst.setMatrixAt(i, dummy.matrix);
        bisInst.setMatrixAt(i, dummy.matrix);
        box.expandByPoint(new THREE.Vector3(bs.x, py, bs.z));
        box.expandByPoint(new THREE.Vector3(bs.x, py + 3.5, bs.z));
      });

      frameInst.name = `GyeonggiBusShelters_${ckey}`;
      this.group.add(frameInst, glassInst, bisInst);
      this.lodChunks.push({
        box: box.expandByScalar(8),
        meshes: [frameInst, glassInst, bisInst],
        shadowMeshes: [frameInst],
        cullDist: 3800,
        shadowDist: 900,
      });
    }
  }

  private maybeRegisterTrafficSpline(
    pts2d: [number, number][],
    sampleYs: number[],
    road: RoadSegmentRecord
  ): void {
    const pts: THREE.Vector3[] = [];
    const cum: number[] = [0];
    let total = 0;

    for (let i = 0; i < pts2d.length; i++) {
      const [x, z] = pts2d[i];
      const y = sampleYs[i] + 0.04;
      const v = new THREE.Vector3(x, y, z);
      if (i > 0) {
        total += v.distanceTo(pts[i - 1]);
        cum.push(total);
      }
      pts.push(v);
    }

    if (total < 90) return;
    const speed =
      road.cls === 'motorway' ? 25 : road.cls === 'trunk' ? 19 : road.cls === 'primary' ? 15 : 12;

    if (road.isOneWay) {
      this.trafficSplines.push({
        pts,
        cumulativeLen: cum,
        totalLen: total,
        laneOffset: road.width * 0.12,
        speedLimit: speed,
      });
    } else {
      const laneOffset = road.width * 0.24;
      this.trafficSplines.push({
        pts,
        cumulativeLen: cum,
        totalLen: total,
        laneOffset,
        speedLimit: speed,
      });

      const revPts = [...pts].reverse();
      const revCum = [0];
      let rTot = 0;
      for (let i = 1; i < revPts.length; i++) {
        rTot += revPts[i].distanceTo(revPts[i - 1]);
        revCum.push(rTot);
      }
      this.trafficSplines.push({
        pts: revPts,
        cumulativeLen: revCum,
        totalLen: rTot,
        laneOffset,
        speedLimit: speed,
      });
    }
  }
}
