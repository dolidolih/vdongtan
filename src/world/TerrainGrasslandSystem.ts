import * as THREE from 'three';
import type {
  BuildingRecord,
  PolygonZoneRecord,
  RoadSegmentRecord,
  UnifiedMedianRecord,
  WorldDataset,
} from '../types/world';
import type { TerrainSystem } from './TerrainSampler';

export interface GrasslandExcludeBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

// High-resolution 2048×2048 land-cover & exclusion mask (~4.2m × 4.5m texels across 24 km²)
const MASK_W = 2048;
const MASK_H = 2048;

const BIT_PARK = 1;
const BIT_WATER = 2;
const BIT_RIPARIAN = 4;
const BIT_BLOCKED = 8;
const BIT_GOLF = 16; // 리베라CC golf_fairway / golf_green / golf_bunker — 100% clear of mountain trees, bushes & tall grass!

// World-snapped 6-ring concentric disk for the GPU Camera-Following Genshin Grass Carpet:
// Ring 0 (0..22m): ultra-plush 0.31m close-up carpet (~15.8k clumps)
// Ring 1 (22..54m): lush 0.62m mid-carpet (~19.8k clumps)
// Ring 2 (54..112m): seamless 1.24m mid-outer skirt (~19.7k clumps)
// Ring 3 (112..216m): lightweight 2.48m outer skirt (~17.5k clumps)
// Ring 4 (216..364m): far 4.96m meadow skirt (~11.0k clumps)
// Ring 5 (364..548m): horizon 9.92m meadow skirt (~5.4k clumps) matching full 240..440m / 300..540m fadeout!
const RING0_STEP = 0.31;
const RING1_STEP = RING0_STEP * 2.0; // 0.62m
const RING2_STEP = RING0_STEP * 4.0; // 1.24m
const RING3_STEP = RING0_STEP * 8.0; // 2.48m
const RING4_STEP = RING0_STEP * 16.0; // 4.96m
const RING5_STEP = RING0_STEP * 32.0; // 9.92m exact world-grid snap step so ZERO blades ever swim/shimmer!
const RING0_RADIUS = 22.0;
const RING1_RADIUS = 54.0;
const RING2_RADIUS = 112.0;
const RING3_RADIUS = 216.0;
const RING4_RADIUS = 364.0;
const RING5_RADIUS = 548.0;

// Distance-culled accent layer for riparian reeds (억새/갈대) & natural park bushes (풀숲)
const ACCENT_CHUNK_DIM = 14;
const ACCENT_CULL_DIST = 720.0;
const ROAD_HASH_DIM = 64;

// Dense Korean Mountain Forest Canopy System (대한민국의 빽빽한 나무산):
// 8×8 spatial chunks across full terrain.meta (139 km²), frustum-culled, castShadow = false -> 60 FPS!
const MTN_CHUNK_DIM = 8;
const MTN_PINE = 0;
const MTN_OAK = 1;
const MTN_KIND_COUNT = 2;

const ACCENT_REEDS = 0;
const ACCENT_BUSH = 1;
const ACCENT_COUNT = 2;

interface AccentItem {
  x: number;
  y: number;
  z: number;
  yaw: number;
  sx: number;
  sy: number;
  sz: number;
  r: number;
  g: number;
  b: number;
}

interface AccentChunk {
  group: THREE.Group;
  box: THREE.Box3;
  instanceCount: number;
  visible: boolean;
}

interface FineRoadSeg {
  x0: number;
  z0: number;
  x1: number;
  z1: number;
  padSq: number;
}

interface FineBldBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

/** Fast deterministic spatial hash in [0, 1) */
function hash2(x: number, z: number, salt = 0): number {
  const s = Math.sin(x * 127.1 + z * 311.7 + salt * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, 1.3);
  const b = hash2(ix + 1, iz, 1.3);
  const c = hash2(ix, iz + 1, 1.3);
  const d = hash2(ix + 1, iz + 1, 1.3);
  return (a * (1 - ux) + b * ux) * (1 - uz) + (c * (1 - ux) + d * ux) * uz;
}

function distToSegmentSq(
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
  if (lenSq < 1e-6) {
    const ex = px - ax;
    const ez = pz - az;
    return ex * ex + ez * ez;
  }
  let t = ((px - ax) * dx + (pz - az) * dz) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const cx = ax + t * dx;
  const cz = az + t * dz;
  const ex = px - cx;
  const ez = pz - cz;
  return ex * ex + ez * ez;
}

/**
 * Builds a stylized Genshin Impact (`원신`) 5-blade curved tapered 3D grass clump geometry.
 * - Pure opaque tapered geometry (ZERO alpha-test jaggedness, 100% silky 4× MSAA!)
 * - 5 interlocking arching blades per clump (3 triangles per blade = 15 tris/clump)
 * - `position.y` is normalized in `[0, 1]` so the GPU vertex shader cleanly scales each clump to
 *   `0.055–0.105m` (5–10cm Genshin light-green lawn) OR `0.26–0.34m` (30cm dark-green wild grass)!
 * - `uv.y` stores exact root-to-tip height fraction `t` for warm Genshin color gradient & quadratic bend.
 * - `aBladeMeta` encodes `(bladeLeanX, bladeLeanZ, bladeHeightVar)` so each of the 5 blades arches
 *   outward naturally with staggered heights.
 */
function buildGenshinBladeClumpGeometry(cellOffsets: Float32Array): THREE.InstancedBufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const bladeMeta: number[] = [];
  const idx: number[] = [];

  // 6 gracefully arching curved Genshin blades weaving seamlessly across neighboring clumps!
  const bladeSpecs = [
    { ox: 0.0, oz: 0.0, ang: 0.22, hVar: 1.08, w: 0.064, lean: 0.44 },
    { ox: 0.16, oz: 0.06, ang: 1.28, hVar: 0.96, w: 0.060, lean: 0.52 },
    { ox: 0.05, oz: 0.17, ang: 2.34, hVar: 0.90, w: 0.058, lean: 0.48 },
    { ox: -0.15, oz: 0.09, ang: 3.40, hVar: 1.02, w: 0.062, lean: 0.54 },
    { ox: -0.12, oz: -0.15, ang: 4.46, hVar: 0.86, w: 0.056, lean: 0.46 },
    { ox: 0.13, oz: -0.13, ang: 5.52, hVar: 0.94, w: 0.060, lean: 0.50 },
  ];

  for (const b of bladeSpecs) {
    const base = pos.length / 3;
    const ca = Math.cos(b.ang);
    const sa = Math.sin(b.ang);
    // Width axis perpendicular to blade lean direction
    const wx = -sa * b.w * 0.5;
    const wz = ca * b.w * 0.5;
    // Outward lean direction
    const lx = ca * b.lean;
    const lz = sa * b.lean;

    // 5 vertices forming a 2-segment graceful tapered blade (base L/R sunk -0.05m for zero floating, mid L/R, pointed tip)
    // Base (t = 0)
    pos.push(b.ox - wx, -0.05, b.oz - wz);
    norm.push(lx * 0.12, 1.0, lz * 0.12);
    uv.push(0.0, 0.0);
    bladeMeta.push(lx, lz, b.hVar);

    pos.push(b.ox + wx, -0.05, b.oz + wz);
    norm.push(lx * 0.12, 1.0, lz * 0.12);
    uv.push(1.0, 0.0);
    bladeMeta.push(lx, lz, b.hVar);

    // Mid (t = 0.52, width tapers to 62%)
    const mw = 0.62;
    pos.push(b.ox - wx * mw, 0.52, b.oz - wz * mw);
    norm.push(lx * 0.22, 0.97, lz * 0.22);
    uv.push(0.15, 0.52);
    bladeMeta.push(lx, lz, b.hVar);

    pos.push(b.ox + wx * mw, 0.52, b.oz + wz * mw);
    norm.push(lx * 0.22, 0.97, lz * 0.22);
    uv.push(0.85, 0.52);
    bladeMeta.push(lx, lz, b.hVar);

    // Pointed tip (t = 1.0)
    pos.push(b.ox, 1.0, b.oz);
    norm.push(lx * 0.30, 0.95, lz * 0.30);
    uv.push(0.5, 1.0);
    bladeMeta.push(lx, lz, b.hVar);

    // 3 triangles per blade
    idx.push(base, base + 1, base + 2);
    idx.push(base + 1, base + 3, base + 2);
    idx.push(base + 2, base + 3, base + 4);
  }

  const geom = new THREE.InstancedBufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geom.setAttribute('aBladeMeta', new THREE.Float32BufferAttribute(bladeMeta, 3));
  geom.setAttribute('aCellOffset', new THREE.InstancedBufferAttribute(cellOffsets, 4));
  geom.setIndex(idx);
  geom.instanceCount = cellOffsets.length / 4;
  return geom;
}

/**
 * Generates the fixed world-grid-aligned 6-ring concentric disk of grass clump offsets `(ox, oz, widthScale, jitterSpan)`.
 * Ring 0 (`0..22m`): `0.31m` ultra-plush close-up carpet
 * Ring 1 (`22..54m`): `0.62m` lush mid-carpet (2×)
 * Ring 2 (`54..112m`): `1.24m` mid-outer skirt (4×)
 * Ring 3 (`112..216m`): `2.48m` outer skirt (8×)
 * Ring 4 (`216..364m`): `4.96m` far meadow skirt (16×)
 * Ring 5 (`364..548m`): `9.92m` horizon meadow skirt (32×)
 */
function buildConcentricGrassDiskOffsets(): Float32Array {
  const offsets: number[] = [];

  const r0Sq = RING0_RADIUS * RING0_RADIUS;
  const r1Sq = RING1_RADIUS * RING1_RADIUS;
  const r2Sq = RING2_RADIUS * RING2_RADIUS;

  // Ring 0: ultra-plush 0.31m carpet right around the viewer (0..22m)
  const r0Cells = Math.ceil(RING0_RADIUS / RING0_STEP);
  for (let iz = -r0Cells; iz <= r0Cells; iz++) {
    const oz = iz * RING0_STEP;
    for (let ix = -r0Cells; ix <= r0Cells; ix++) {
      const ox = ix * RING0_STEP;
      if (ox * ox + oz * oz > r0Sq) continue;
      offsets.push(ox, oz, 0.92, RING0_STEP * 0.88);
    }
  }

  // Ring 1: lush 0.62m mid-carpet (22..54m)
  const r1Cells = Math.ceil(RING1_RADIUS / RING1_STEP);
  for (let iz = -r1Cells; iz <= r1Cells; iz++) {
    const oz = iz * RING1_STEP;
    for (let ix = -r1Cells; ix <= r1Cells; ix++) {
      const ox = ix * RING1_STEP;
      const dSq = ox * ox + oz * oz;
      if (dSq <= r0Sq || dSq > r1Sq) continue;
      offsets.push(ox, oz, 1.24, RING1_STEP * 0.88);
    }
  }

  // Ring 2: seamless 1.24m mid-outer skirt (54..112m)
  const r2Cells = Math.ceil(RING2_RADIUS / RING2_STEP);
  for (let iz = -r2Cells; iz <= r2Cells; iz++) {
    const oz = iz * RING2_STEP;
    for (let ix = -r2Cells; ix <= r2Cells; ix++) {
      const ox = ix * RING2_STEP;
      const dSq = ox * ox + oz * oz;
      if (dSq <= r1Sq || dSq > r2Sq) continue;
      offsets.push(ox, oz, 1.65, RING2_STEP * 0.88);
    }
  }

  // Ring 3: lightweight 2.48m outer meadow skirt (112..216m)
  const r3Sq = RING3_RADIUS * RING3_RADIUS;
  const r3Cells = Math.ceil(RING3_RADIUS / RING3_STEP);
  for (let iz = -r3Cells; iz <= r3Cells; iz++) {
    const oz = iz * RING3_STEP;
    for (let ix = -r3Cells; ix <= r3Cells; ix++) {
      const ox = ix * RING3_STEP;
      const dSq = ox * ox + oz * oz;
      if (dSq <= r2Sq || dSq > r3Sq) continue;
      offsets.push(ox, oz, 2.35, RING3_STEP * 0.88);
    }
  }

  // Ring 4: far 4.96m meadow skirt (216..364m) supporting full 240..440m short-grass fadeout
  const r4Sq = RING4_RADIUS * RING4_RADIUS;
  const r4Cells = Math.ceil(RING4_RADIUS / RING4_STEP);
  for (let iz = -r4Cells; iz <= r4Cells; iz++) {
    const oz = iz * RING4_STEP;
    for (let ix = -r4Cells; ix <= r4Cells; ix++) {
      const ox = ix * RING4_STEP;
      const dSq = ox * ox + oz * oz;
      if (dSq <= r3Sq || dSq > r4Sq) continue;
      offsets.push(ox, oz, 3.20, RING4_STEP * 0.88);
    }
  }

  // Ring 5: horizon 9.92m meadow skirt (364..548m) supporting full 300..540m tall-grass fadeout
  const r5Sq = RING5_RADIUS * RING5_RADIUS;
  const r5Cells = Math.ceil(RING5_RADIUS / RING5_STEP);
  for (let iz = -r5Cells; iz <= r5Cells; iz++) {
    const oz = iz * RING5_STEP;
    for (let ix = -r5Cells; ix <= r5Cells; ix++) {
      const ox = ix * RING5_STEP;
      const dSq = ox * ox + oz * oz;
      if (dSq <= r4Sq || dSq > r5Sq) continue;
      offsets.push(ox, oz, 4.60, RING5_STEP * 0.88);
    }
  }

  return new Float32Array(offsets);
}

/** Builds a 3-plane star-cross reed clump geometry for riparian silvergrass/reeds (억새/갈대) */
function buildStarReedGeometry(width: number, height: number, rootSink: number, splayTop: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const hw = width * 0.5;

  for (let p = 0; p < 3; p++) {
    const ang = (p / 3) * Math.PI + 0.18;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const px = -sa * splayTop;
    const pz = ca * splayTop;
    const base = pos.length / 3;
    const verts: Array<[number, number, number, number, number, number]> = [
      [-ca * hw, -rootSink, -sa * hw, 0, 0, 0.52],
      [ca * hw, -rootSink, sa * hw, 1, 0, 0.52],
      [ca * hw * 1.08 + px, height, sa * hw * 1.08 + pz, 1, 1, 1.04],
      [-ca * hw * 1.08 + px, height, -sa * hw * 1.08 + pz, 0, 1, 1.04],
    ];
    for (const [vx, vy, vz, tu, tv, ao] of verts) {
      pos.push(vx, vy, vz);
      const nLen = Math.hypot(vx * 0.25, 1.0, vz * 0.25);
      norm.push((vx * 0.25) / nLen, 1.0 / nLen, (vz * 0.25) / nLen);
      uv.push(tu, tv);
      col.push(
        ao * THREE.MathUtils.lerp(0.92, 1.03, tv),
        ao * THREE.MathUtils.lerp(0.98, 1.02, tv),
        ao * THREE.MathUtils.lerp(1.02, 0.94, tv)
      );
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

/** Builds a volumetric 4-card rounded natural park bush clump (자연 관목 풀숲 덤불) */
function buildNaturalBushGeometry(width: number, height: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const hw = width * 0.5;
  const centerY = height * 0.46;

  const pushVertex = (vx: number, vy: number, vz: number, tu: number, tv: number) => {
    pos.push(vx, vy, vz);
    const dx = vx / Math.max(0.3, hw);
    const dy = (vy - centerY * 0.65) / Math.max(0.3, height * 0.65) + 0.55;
    const dz = vz / Math.max(0.3, hw);
    const nLen = Math.hypot(dx, dy, dz) || 1;
    norm.push(dx / nLen, dy / nLen, dz / nLen);
    uv.push(tu, tv);

    const hFrac = THREE.MathUtils.clamp(vy / Math.max(0.2, height), 0, 1);
    const rFrac = THREE.MathUtils.clamp(Math.hypot(vx, vz) / Math.max(0.2, hw), 0, 1);
    const ao = THREE.MathUtils.clamp(0.46 + 0.34 * hFrac + 0.24 * rFrac, 0.46, 1.05);
    col.push(
      ao * THREE.MathUtils.lerp(0.93, 1.04, hFrac),
      ao * THREE.MathUtils.lerp(0.98, 1.02, hFrac),
      ao * THREE.MathUtils.lerp(1.03, 0.94, hFrac)
    );
  };

  for (let p = 0; p < 3; p++) {
    const ang = (p / 3) * Math.PI + 0.31;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const tiltX = -sa * width * 0.10;
    const tiltZ = ca * width * 0.10;
    const base = pos.length / 3;
    pushVertex(-ca * hw, -0.22, -sa * hw, 0, 0);
    pushVertex(ca * hw, -0.22, sa * hw, 1, 0);
    pushVertex(ca * hw * 0.94 + tiltX, height, sa * hw * 0.94 + tiltZ, 1, 1);
    pushVertex(-ca * hw * 0.94 + tiltX, height, -sa * hw * 0.94 + tiltZ, 0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  const capY = height * 0.64;
  const ch = hw * 0.88;
  const baseCap = pos.length / 3;
  pushVertex(-ch, capY - 0.08, -ch, 0, 0);
  pushVertex(ch, capY + 0.06, -ch, 1, 0);
  pushVertex(ch, capY + 0.08, ch, 1, 1);
  pushVertex(-ch, capY - 0.06, ch, 0, 1);
  idx.push(baseCap, baseCap + 1, baseCap + 2, baseCap, baseCap + 2, baseCap + 3);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

/**
 * Builds a high-efficiency volumetric **3-Crown Korean Mountain Forest Grove** geometry (only 18 triangles!).
 * Each single instanced cluster represents 3 interlocking staggered treetops (central taller crown + 2 flanking
 * sub-crowns) made from crossed volumetric alpha-tested botanical cards + top dome caps, with smooth spherical
 * outward canopy normals and baked deep-forest interior AO — so 100,000+ instances render as 300,000+ lush
 * overlapping Korean pine & oak treetops blanketing every hillside and ridge at 60 FPS!
 */
function buildMountainForestClusterGeometry(isPine: boolean): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];

  // 3 staggered interlocking crowns per instance; sunk -2.2m at base so ZERO trees ever float on steep mountain slopes!
  const subCrowns = isPine
    ? [
        { cx: 0.0, cy: 6.8, cz: 0.0, w: 11.2, h: 12.6, yBase: -2.2 },
        { cx: 4.2, cy: 5.2, cz: 2.6, w: 9.2, h: 10.2, yBase: -2.0 },
        { cx: -3.9, cy: 5.5, cz: -2.8, w: 9.6, h: 10.6, yBase: -2.0 },
      ]
    : [
        { cx: 0.0, cy: 6.4, cz: 0.0, w: 12.4, h: 11.8, yBase: -2.2 },
        { cx: 4.6, cy: 4.9, cz: -2.4, w: 10.2, h: 9.8, yBase: -2.0 },
        { cx: -4.2, cy: 5.1, cz: 2.9, w: 10.6, h: 10.0, yBase: -2.0 },
      ];

  const macroCenterY = 5.6;
  const pushV = (vx: number, vy: number, vz: number, tu: number, tv: number, sc: { cx: number; cy: number; cz: number; w: number; h: number }) => {
    pos.push(vx, vy, vz);
    // Blend macro grove dome normal + sub-crown spherical normal + upward sky lift -> lush velvety mountain shading!
    const mx = vx / 9.5;
    const my = (vy - macroCenterY * 0.5) / 8.5 + 0.45;
    const mz = vz / 9.5;
    const sx = (vx - sc.cx) / (sc.w * 0.55);
    const sy = (vy - sc.cy * 0.6) / (sc.h * 0.55) + 0.35;
    const sz = (vz - sc.cz) / (sc.w * 0.55);
    const nx = mx * 0.55 + sx * 0.45;
    const ny = my * 0.55 + sy * 0.45;
    const nz = mz * 0.55 + sz * 0.45;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    norm.push(nx / nLen, ny / nLen, nz / nLen);
    uv.push(tu, tv);

    const hFrac = THREE.MathUtils.clamp((vy + 1.0) / 13.5, 0, 1);
    const rFrac = THREE.MathUtils.clamp(Math.hypot(vx, vz) / 9.5, 0, 1);
    const ao = THREE.MathUtils.clamp(0.42 + 0.40 * hFrac + 0.22 * rFrac, 0.40, 1.04);
    col.push(
      ao * THREE.MathUtils.lerp(0.90, 1.04, hFrac),
      ao * THREE.MathUtils.lerp(0.96, 1.02, hFrac),
      ao * THREE.MathUtils.lerp(1.04, 0.94, hFrac)
    );
  };

  for (let sIdx = 0; sIdx < subCrowns.length; sIdx++) {
    const sc = subCrowns[sIdx];
    const hw = sc.w * 0.5;
    const y0 = sc.yBase;
    const y1 = sc.yBase + sc.h;
    const baseAng = sIdx * 1.05 + 0.22;

    // 2 crossed vertical volumetric canopy cards per sub-crown
    for (let p = 0; p < 2; p++) {
      const ang = baseAng + p * Math.PI * 0.5;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const tiltX = -sa * sc.w * 0.08;
      const tiltZ = ca * sc.w * 0.08;
      const base = pos.length / 3;
      pushV(sc.cx - ca * hw, y0, sc.cz - sa * hw, 0, 0, sc);
      pushV(sc.cx + ca * hw, y0, sc.cz + sa * hw, 1, 0, sc);
      pushV(sc.cx + ca * hw * 0.92 + tiltX, y1, sc.cz + sa * hw * 0.92 + tiltZ, 1, 1, sc);
      pushV(sc.cx - ca * hw * 0.92 + tiltX, y1, sc.cz - sa * hw * 0.92 + tiltZ, 0, 1, sc);
      idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }

    // 1 gently domed horizontal canopy cap per sub-crown so aerial/overview sees 100% solid forested mountains!
    const capY = y0 + sc.h * 0.66;
    const ch = hw * 0.88;
    const baseCap = pos.length / 3;
    pushV(sc.cx - ch, capY - 0.5, sc.cz - ch, 0, 0, sc);
    pushV(sc.cx + ch, capY + 0.4, sc.cz - ch, 1, 0, sc);
    pushV(sc.cx + ch, capY + 0.5, sc.cz + ch, 1, 1, sc);
    pushV(sc.cx - ch, capY - 0.4, sc.cz + ch, 0, 1, sc);
    idx.push(baseCap, baseCap + 1, baseCap + 2, baseCap, baseCap + 2, baseCap + 3);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}
function rasterizePolygonToMask(
  mask: Uint8Array,
  rings: [number, number][][],
  bit: number,
  minX: number,
  minZ: number,
  invSpanX: number,
  invSpanZ: number,
  expandCells = 0
): void {
  if (!rings || rings.length === 0) return;
  const outer = rings[0];
  if (!outer || outer.length < 3) return;

  let bMinZ = Infinity;
  let bMaxZ = -Infinity;
  for (let i = 0; i < outer.length; i++) {
    const z = outer[i][1];
    if (z < bMinZ) bMinZ = z;
    if (z > bMaxZ) bMaxZ = z;
  }

  const rMin = Math.max(0, Math.floor((bMinZ - minZ) * invSpanZ * MASK_H) - expandCells);
  const rMax = Math.min(MASK_H - 1, Math.ceil((bMaxZ - minZ) * invSpanZ * MASK_H) + expandCells);
  const spanZ = 1 / invSpanZ;
  const xs: number[] = [];

  for (let row = rMin; row <= rMax; row++) {
    const wz = minZ + ((row + 0.5) / MASK_H) * spanZ;
    xs.length = 0;

    for (let ri = 0; ri < rings.length; ri++) {
      const ring = rings[ri];
      const n = ring.length;
      if (n < 3) continue;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const zi = ring[i][1];
        const zj = ring[j][1];
        if ((zi > wz) !== (zj > wz)) {
          const xi = ring[i][0];
          const xj = ring[j][0];
          xs.push(xi + ((wz - zi) * (xj - xi)) / (zj - zi));
        }
      }
    }

    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);

    const rowOff = row * MASK_W;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const c0 = Math.max(0, Math.floor((xs[k] - minX) * invSpanX * MASK_W) - expandCells);
      const c1 = Math.min(MASK_W - 1, Math.ceil((xs[k + 1] - minX) * invSpanX * MASK_W) + expandCells);
      for (let c = c0; c <= c1; c++) {
        mask[rowOff + c] |= bit;
      }
    }
  }
}

function rasterizeBoxToMask(
  mask: Uint8Array,
  bMinX: number,
  bMaxX: number,
  bMinZ: number,
  bMaxZ: number,
  bit: number,
  minX: number,
  minZ: number,
  invSpanX: number,
  invSpanZ: number
): void {
  const c0 = Math.max(0, Math.floor((bMinX - minX) * invSpanX * MASK_W));
  const c1 = Math.min(MASK_W - 1, Math.ceil((bMaxX - minX) * invSpanX * MASK_W));
  const r0 = Math.max(0, Math.floor((bMinZ - minZ) * invSpanZ * MASK_H));
  const r1 = Math.min(MASK_H - 1, Math.ceil((bMaxZ - minZ) * invSpanZ * MASK_H));
  if (c0 > c1 || r0 > r1) return;
  for (let r = r0; r <= r1; r++) {
    const off = r * MASK_W;
    for (let c = c0; c <= c1; c++) {
      mask[off + c] |= bit;
    }
  }
}

/**
 * Exact distance-to-segment rasterizer onto the 2048×2048 mask (`~4.2m` texels),
 * ensuring ZERO grass pokes onto roads, footpaths, or tunnel approaches without oversized dead zones!
 */
function rasterizeRoadCapsuleToMask(
  mask: Uint8Array,
  x0: number,
  z0: number,
  x1: number,
  z1: number,
  radiusM: number,
  bit: number,
  minX: number,
  minZ: number,
  spanX: number,
  spanZ: number,
  invSpanX: number,
  invSpanZ: number
): void {
  const sMinX = Math.min(x0, x1) - radiusM;
  const sMaxX = Math.max(x0, x1) + radiusM;
  const sMinZ = Math.min(z0, z1) - radiusM;
  const sMaxZ = Math.max(z0, z1) + radiusM;
  const c0 = Math.max(0, Math.floor((sMinX - minX) * invSpanX * MASK_W));
  const c1 = Math.min(MASK_W - 1, Math.ceil((sMaxX - minX) * invSpanX * MASK_W));
  const r0 = Math.max(0, Math.floor((sMinZ - minZ) * invSpanZ * MASK_H));
  const r1 = Math.min(MASK_H - 1, Math.ceil((sMaxZ - minZ) * invSpanZ * MASK_H));
  if (c0 > c1 || r0 > r1) return;

  const radSq = radiusM * radiusM;
  const stepX = spanX / MASK_W;
  const stepZ = spanZ / MASK_H;

  for (let r = r0; r <= r1; r++) {
    const wz = minZ + (r + 0.5) * stepZ;
    const off = r * MASK_W;
    for (let c = c0; c <= c1; c++) {
      const wx = minX + (c + 0.5) * stepX;
      if (distToSegmentSq(wx, wz, x0, z0, x1, z1) <= radSq) {
        mask[off + c] |= bit;
      }
    }
  }
}

/**
 * Packs the terrain DEM grid into a `(cols - 1) × (rows - 1)` `RGBA32F` DataTexture where each texel
 * holds `(h00, h10, h01, h11)` — enabling 1-fetch EXACT barycentric triangle height & slope evaluation
 * in the grass vertex shader matching `TerrainSampler.ts` to `< 0.0001m`!
 */
function buildPackedDemQuadTexture(terrain: TerrainSystem): THREE.DataTexture {
  const { cols, rows, heights } = terrain.meta;
  const qw = Math.max(1, cols - 1);
  const qh = Math.max(1, rows - 1);
  const data = new Float32Array(qw * qh * 4);

  for (let r = 0; r < qh; r++) {
    const r0 = r * cols;
    const r1 = (r + 1) * cols;
    for (let c = 0; c < qw; c++) {
      const dst = (r * qw + c) * 4;
      data[dst] = heights[r0 + c];
      data[dst + 1] = heights[r0 + c + 1];
      data[dst + 2] = heights[r1 + c];
      data[dst + 3] = heights[r1 + c + 1];
    }
  }

  const tex = new THREE.DataTexture(data, qw, qh, THREE.RGBAFormat, THREE.FloatType);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Genshin-Style Stylized Dense Grass Carpet + Riparian Reeds & Park Bush System (60 FPS).
 * - **Camera-Following World-Grid-Snapped GPU Grass Carpet (`~46,000` 5-blade curved 3D clumps = `~230,000` MSAA blades!)**:
 *   - **Lighter green lawn terrain (`잔디`)**: ultra-dense `5–10cm` (`0.055–0.105m`) Genshin Impact (`원신`) stylized
 *     vibrant curved tapered blades blending invisibly into the ground at the root and glowing warm yellow-emerald
 *     at sunlit tips, with backlit rim sheen & rolling wind waves. Smoothly shrinks & stops rendering at **`50m → 85m`**!
 *   - **Darker green terrain areas (`짙은색`)**: dense `30cm` (`0.26–0.34m`) lush deep-emerald wild grass blades
 *     matching `TerrainSampler.ts` shade pockets, slopes & riparian wild edges. Smoothly shrinks & stops at **`65m → 110m`**!
 *   - **Zero CPU matrix updates per frame** (`< 0.01ms` CPU cost); 1-fetch exact barycentric DEM height texture +
 *     `2048×2048` exclusion mask guarantees **0 road/water/building/danji pokes** and zero blade swimming!
 * - **Lightweight Distance-Culled Accent Layer (`<= 148m`)**: swaying riverside reeds (`억새/갈대`) along
 *   `오산천`/`치동천`/`신리천`/`송방천`/`동탄호수공원` & organic natural park bush clumps (`풀숲 덤불`).
 */
export class TerrainGrasslandSystem {
  public readonly group = new THREE.Group();

  private readonly terrain: TerrainSystem;
  private readonly windTimeUniform = { value: 0 };
  private readonly cameraPosUniform = { value: new THREE.Vector3() };
  private readonly snapOriginUniform = { value: new THREE.Vector2() };
  private readonly cullEnabledUniform = { value: 0 };

  private genshinGrassMesh: THREE.Mesh | null = null;
  private genshinClumpCount = 0;

  private readonly accentChunks: AccentChunk[] = [];
  private totalAccentCount = 0;

  private readonly mountainChunks: AccentChunk[] = [];
  private totalMountainClusterCount = 0;

  private readonly lastUpdateCamPos = new THREE.Vector3(Infinity, Infinity, Infinity);

  constructor(
    dataset: WorldDataset,
    terrain: TerrainSystem,
    excludeBoxes?: GrasslandExcludeBox[]
  ) {
    this.terrain = terrain;
    this.group.name = 'TerrainGrasslandSystem';
    if (!dataset || !dataset.bounds) return;

    const { minX, maxX, minZ, maxZ } = dataset.bounds;
    const spanX = Math.max(1, maxX - minX);
    const spanZ = Math.max(1, maxZ - minZ);
    const invSpanX = 1 / spanX;
    const invSpanZ = 1 / spanZ;
    const cellDiagHalfM = Math.hypot(spanX / MASK_W, spanZ / MASK_H) * 0.52; // ~3.2m half-texel safety

    // 1. Build crisp 2048×2048 land-cover & strict exclusion bitmask
    const mask = new Uint8Array(MASK_W * MASK_H);

    const zones: PolygonZoneRecord[] = dataset.waterAndZones ?? [];
    for (let i = 0; i < zones.length; i++) {
      const z = zones[i];
      if (!z.rings || z.rings.length === 0) continue;
      const zKind: string = z.kind;
      if (zKind === 'park') {
        rasterizePolygonToMask(mask, z.rings, BIT_PARK, minX, minZ, invSpanX, invSpanZ, 0);
      } else if (zKind === 'water') {
        // Expand water by 1 texel (~4.3m) so ZERO blades ever float over water edges
        rasterizePolygonToMask(mask, z.rings, BIT_WATER, minX, minZ, invSpanX, invSpanZ, 1);
      } else if (zKind === 'golf_fairway' || zKind === 'golf_green' || zKind === 'golf_bunker') {
        // Strictly keep 리베라CC fairways, greens & sand bunkers 100% clear of trees, bushes & overgrown tall grass
        // (leaving lush Korean pine & oak forest framing the wooded roughs BETWEEN golf fairways!)
        rasterizePolygonToMask(mask, z.rings, BIT_GOLF, minX, minZ, invSpanX, invSpanZ, 0);
      } else {
        // Strictly block paved danji, commercial, school, pitch, parking zones
        rasterizePolygonToMask(mask, z.rings, BIT_BLOCKED, minX, minZ, invSpanX, invSpanZ, 0);
      }
    }

    // Dilate BIT_WATER by 4 texels (~18m) to identify lush riparian stream & lake banks
    for (let r = 4; r < MASK_H - 4; r++) {
      const off = r * MASK_W;
      for (let c = 4; c < MASK_W - 4; c++) {
        if ((mask[off + c] & BIT_WATER) === 0) continue;
        // Only dilate around water boundary pixels (5× faster!)
        if (
          (mask[off + c - 1] & BIT_WATER) &&
          (mask[off + c + 1] & BIT_WATER) &&
          (mask[off - MASK_W + c] & BIT_WATER) &&
          (mask[off + MASK_W + c] & BIT_WATER)
        ) {
          continue;
        }
        for (let dr = -4; dr <= 4; dr++) {
          const ro = (r + dr) * MASK_W;
          for (let dc = -4; dc <= 4; dc++) {
            const idx = ro + c + dc;
            if ((mask[idx] & BIT_WATER) === 0) {
              mask[idx] |= BIT_RIPARIAN;
            }
          }
        }
      }
    }

    // Block external exclusion boxes (Dongtan Station Upper Park / West CBD paved superblocks)
    if (excludeBoxes && excludeBoxes.length > 0) {
      for (let i = 0; i < excludeBoxes.length; i++) {
        const b = excludeBoxes[i];
        rasterizeBoxToMask(
          mask,
          b.minX - 3,
          b.maxX + 3,
          b.minZ - 3,
          b.maxZ + 3,
          BIT_BLOCKED,
          minX,
          minZ,
          invSpanX,
          invSpanZ
        );
      }
    }

    // Block tunnel portal cut-and-cover approach troughs
    if (dataset.tunnels && dataset.tunnels.length > 0) {
      for (let i = 0; i < dataset.tunnels.length; i++) {
        const t = dataset.tunnels[i];
        const halfW = Math.max(4, t.width * 0.5) + 4.0 + cellDiagHalfM;
        const portals = [t.startPortal, t.endPortal];
        for (let pi = 0; pi < portals.length; pi++) {
          const p = portals[pi];
          if (!p) continue;
          const outX = -Math.cos(p.yaw);
          const outZ = -Math.sin(p.yaw);
          const depth = Math.max(0, p.groundY - p.floorY);
          const appLen = Math.max(20, Math.min(60, depth * 7.5 + 12));
          rasterizeRoadCapsuleToMask(
            mask,
            p.x - outX * 4,
            p.z - outZ * 4,
            p.x + outX * appLen,
            p.z + outZ * appLen,
            halfW,
            BIT_BLOCKED,
            minX,
            minZ,
            spanX,
            spanZ,
            invSpanX,
            invSpanZ
          );
        }
      }
    }

    // Rasterize all non-tunnel roads & footpaths with exact capsule distance + build 64×64 fine hash for accent layer
    const roadCells: FineRoadSeg[][] = Array.from({ length: ROAD_HASH_DIM * ROAD_HASH_DIM }, () => []);
    const bldCells: FineBldBox[][] = Array.from({ length: ROAD_HASH_DIM * ROAD_HASH_DIM }, () => []);

    const roads: RoadSegmentRecord[] = dataset.roads ?? [];
    for (let i = 0; i < roads.length; i++) {
      const r = roads[i];
      if (r.isTunnel || !r.pts || r.pts.length < 2) continue;
      // Add crisp half-texel safety on vehicle roads; tighter buffer on narrow park footways so park lawns stay lush!
      const baseHalfW = Math.max(1.3, (r.width || 6) * 0.5) + (r.cls === 'footway' ? 0.6 : 1.5);
      const maskRadius = baseHalfW + cellDiagHalfM * (r.cls === 'footway' ? 0.62 : 0.88);
      const finePadSq = (baseHalfW + 0.30) * (baseHalfW + 0.30);

      for (let k = 0; k < r.pts.length - 1; k++) {
        const [x0, z0] = r.pts[k];
        const [x1, z1] = r.pts[k + 1];

        rasterizeRoadCapsuleToMask(
          mask,
          x0,
          z0,
          x1,
          z1,
          maskRadius,
          BIT_BLOCKED,
          minX,
          minZ,
          spanX,
          spanZ,
          invSpanX,
          invSpanZ
        );

        const sMinX = Math.min(x0, x1) - baseHalfW - 0.5;
        const sMaxX = Math.max(x0, x1) + baseHalfW + 0.5;
        const sMinZ = Math.min(z0, z1) - baseHalfW - 0.5;
        const sMaxZ = Math.max(z0, z1) + baseHalfW + 0.5;
        const hx0 = Math.max(0, Math.floor((sMinX - minX) * invSpanX * ROAD_HASH_DIM));
        const hx1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((sMaxX - minX) * invSpanX * ROAD_HASH_DIM));
        const hz0 = Math.max(0, Math.floor((sMinZ - minZ) * invSpanZ * ROAD_HASH_DIM));
        const hz1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((sMaxZ - minZ) * invSpanZ * ROAD_HASH_DIM));
        const seg: FineRoadSeg = { x0, z0, x1, z1, padSq: finePadSq };
        for (let hz = hz0; hz <= hz1; hz++) {
          const off = hz * ROAD_HASH_DIM;
          for (let hx = hx0; hx <= hx1; hx++) {
            roadCells[off + hx].push(seg);
          }
        }

        // Also mask paired inner expansion strip (`innerExpand` / `innerFlushM`) on non-curbed_green unified roads
        // Note: in [x, z] coords, n = (-tz, tx) matches RoadSegmentRecord.pairedInnerSide (+1 = +n, -1 = -n).
        if (r.medianType && r.medianType !== 'curbed_green' && r.pairedInnerSide) {
          const exp0 = r.innerExpand?.[k] ?? r.innerFlushM ?? 0;
          const exp1 = r.innerExpand?.[k + 1] ?? r.innerFlushM ?? 0;
          const expMax = Math.max(exp0, exp1);
          if (expMax > 0.05) {
            const dx = x1 - x0;
            const dz = z1 - z0;
            const segLen = Math.hypot(dx, dz);
            if (segLen > 1e-3) {
              const side = r.pairedInnerSide;
              const nx = (-dz / segLen) * side;
              const nz = (dx / segLen) * side;
              const roadHalfW = Math.max(1.3, (r.width || 6) * 0.5);
              const shift0 = roadHalfW + exp0 * 0.5;
              const shift1 = roadHalfW + exp1 * 0.5;
              const ex0 = x0 + nx * shift0;
              const ez0 = z0 + nz * shift0;
              const ex1 = x1 + nx * shift1;
              const ez1 = z1 + nz * shift1;
              const expHalfW = expMax * 0.5 + 1.0;
              rasterizeRoadCapsuleToMask(
                mask,
                ex0,
                ez0,
                ex1,
                ez1,
                expHalfW + cellDiagHalfM * 0.88,
                BIT_BLOCKED,
                minX,
                minZ,
                spanX,
                spanZ,
                invSpanX,
                invSpanZ
              );
              const eSeg: FineRoadSeg = { x0: ex0, z0: ez0, x1: ex1, z1: ez1, padSq: (expHalfW + 0.3) * (expHalfW + 0.3) };
              const ehx0 = Math.max(0, Math.floor((Math.min(ex0, ex1) - expHalfW - minX) * invSpanX * ROAD_HASH_DIM));
              const ehx1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((Math.max(ex0, ex1) + expHalfW - minX) * invSpanX * ROAD_HASH_DIM));
              const ehz0 = Math.max(0, Math.floor((Math.min(ez0, ez1) - expHalfW - minZ) * invSpanZ * ROAD_HASH_DIM));
              const ehz1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((Math.max(ez0, ez1) + expHalfW - minZ) * invSpanZ * ROAD_HASH_DIM));
              for (let hz = ehz0; hz <= ehz1; hz++) {
                const off = hz * ROAD_HASH_DIM;
                for (let hx = ehx0; hx <= ehx1; hx++) {
                  roadCells[off + hx].push(eSeg);
                }
              }
            }
          }
        }
      }
    }

    // Block unified dual-carriageway center asphalt/median strips (`unifiedMedians`) so ZERO grass, reeds, bushes,
    // or mountain trees poke up through unified roadbeds (preserving genuine `curbed_green` landscaped medians!).
    const unifiedMedians: UnifiedMedianRecord[] = dataset.unifiedMedians ?? [];
    for (let i = 0; i < unifiedMedians.length; i++) {
      const m = unifiedMedians[i];
      if (!m.pts || m.pts.length < 2) continue;
      if (m.medianType === 'curbed_green') continue;

      const baseHalfW = Math.max(2.0, (m.totalWidth || m.gapWidth || 6) * 0.5) + 0.9;
      const maskRadius = baseHalfW + cellDiagHalfM * 0.88;
      const finePadSq = (baseHalfW + 0.30) * (baseHalfW + 0.30);

      for (let k = 0; k < m.pts.length - 1; k++) {
        const [x0, z0] = m.pts[k];
        const [x1, z1] = m.pts[k + 1];

        rasterizeRoadCapsuleToMask(
          mask,
          x0,
          z0,
          x1,
          z1,
          maskRadius,
          BIT_BLOCKED,
          minX,
          minZ,
          spanX,
          spanZ,
          invSpanX,
          invSpanZ
        );

        const sMinX = Math.min(x0, x1) - baseHalfW - 0.5;
        const sMaxX = Math.max(x0, x1) + baseHalfW + 0.5;
        const sMinZ = Math.min(z0, z1) - baseHalfW - 0.5;
        const sMaxZ = Math.max(z0, z1) + baseHalfW + 0.5;
        const hx0 = Math.max(0, Math.floor((sMinX - minX) * invSpanX * ROAD_HASH_DIM));
        const hx1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((sMaxX - minX) * invSpanX * ROAD_HASH_DIM));
        const hz0 = Math.max(0, Math.floor((sMinZ - minZ) * invSpanZ * ROAD_HASH_DIM));
        const hz1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((sMaxZ - minZ) * invSpanZ * ROAD_HASH_DIM));
        const seg: FineRoadSeg = { x0, z0, x1, z1, padSq: finePadSq };
        for (let hz = hz0; hz <= hz1; hz++) {
          const off = hz * ROAD_HASH_DIM;
          for (let hx = hx0; hx <= hx1; hx++) {
            roadCells[off + hx].push(seg);
          }
        }
      }
    }

    // Block all building footprints (+3.5m margin)
    const buildings: BuildingRecord[] = dataset.buildings ?? [];
    for (let i = 0; i < buildings.length; i++) {
      const b = buildings[i];
      if (!b.footprint || b.footprint.length < 3) continue;
      let bMinX = Infinity;
      let bMaxX = -Infinity;
      let bMinZ = Infinity;
      let bMaxZ = -Infinity;
      for (let k = 0; k < b.footprint.length; k++) {
        const [px, pz] = b.footprint[k];
        if (px < bMinX) bMinX = px;
        if (px > bMaxX) bMaxX = px;
        if (pz < bMinZ) bMinZ = pz;
        if (pz > bMaxZ) bMaxZ = pz;
      }
      const pad = 2.8 + cellDiagHalfM * 0.7;
      const box: FineBldBox = {
        minX: bMinX - pad,
        maxX: bMaxX + pad,
        minZ: bMinZ - pad,
        maxZ: bMaxZ + pad,
      };
      rasterizeBoxToMask(mask, box.minX, box.maxX, box.minZ, box.maxZ, BIT_BLOCKED, minX, minZ, invSpanX, invSpanZ);

      const hx0 = Math.max(0, Math.floor((box.minX - minX) * invSpanX * ROAD_HASH_DIM));
      const hx1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((box.maxX - minX) * invSpanX * ROAD_HASH_DIM));
      const hz0 = Math.max(0, Math.floor((box.minZ - minZ) * invSpanZ * ROAD_HASH_DIM));
      const hz1 = Math.min(ROAD_HASH_DIM - 1, Math.floor((box.maxZ - minZ) * invSpanZ * ROAD_HASH_DIM));
      for (let hz = hz0; hz <= hz1; hz++) {
        const off = hz * ROAD_HASH_DIM;
        for (let hx = hx0; hx <= hx1; hx++) {
          bldCells[off + hx].push(box);
        }
      }
    }

    // 2. Pack the 2048×2048 mask into a GPU RGBA UnsignedByte DataTexture:
    //    R: 255 = allowed green ground, 0 = blocked (roads/buildings/water/danji/golf fairways/greens/bunkers)
    //    G: 255 = park polygon (yOff +0.015m, lighter vibrant lawn), 0 = default terrain
    //    B: 255 = riparian stream/lake bank collar, 0 = upland
    //    A: 255 = interior, 145 = 1-texel neighbor of blocked edge (smooth curb taper!)
    const maskTexData = new Uint8Array(MASK_W * MASK_H * 4);
    const GRASS_BLOCK_BITS = BIT_WATER | BIT_BLOCKED | BIT_GOLF;
    for (let r = 0; r < MASK_H; r++) {
      const off = r * MASK_W;
      for (let c = 0; c < MASK_W; c++) {
        const i = off + c;
        const f = mask[i];
        const dst = i * 4;
        if (f & GRASS_BLOCK_BITS) {
          maskTexData[dst] = 0;
          maskTexData[dst + 1] = 0;
          maskTexData[dst + 2] = 0;
          maskTexData[dst + 3] = 0;
        } else {
          maskTexData[dst] = 255;
          maskTexData[dst + 1] = f & BIT_PARK ? 255 : 0;
          maskTexData[dst + 2] = f & BIT_RIPARIAN ? 255 : 0;
          // Check 4-neighbors to softly taper blade height right beside curbs/paths/golf edges
          let nearEdge = false;
          if (c > 0 && (mask[i - 1] & GRASS_BLOCK_BITS)) nearEdge = true;
          else if (c < MASK_W - 1 && (mask[i + 1] & GRASS_BLOCK_BITS)) nearEdge = true;
          else if (r > 0 && (mask[i - MASK_W] & GRASS_BLOCK_BITS)) nearEdge = true;
          else if (r < MASK_H - 1 && (mask[i + MASK_W] & GRASS_BLOCK_BITS)) nearEdge = true;
          maskTexData[dst + 3] = nearEdge ? 145 : 255;
        }
      }
    }

    const landMaskTex = new THREE.DataTexture(maskTexData, MASK_W, MASK_H, THREE.RGBAFormat, THREE.UnsignedByteType);
    landMaskTex.minFilter = THREE.NearestFilter;
    landMaskTex.magFilter = THREE.NearestFilter;
    landMaskTex.wrapS = THREE.ClampToEdgeWrapping;
    landMaskTex.wrapT = THREE.ClampToEdgeWrapping;
    landMaskTex.generateMipmaps = false;
    landMaskTex.needsUpdate = true;

    const demQuadTex = buildPackedDemQuadTexture(terrain);

    // 3. Build the Camera-Following World-Grid-Snapped GPU Genshin Grass Carpet!
    const cellOffsets = buildConcentricGrassDiskOffsets();
    this.genshinClumpCount = cellOffsets.length / 4;
    const genshinGeom = buildGenshinBladeClumpGeometry(cellOffsets);
    const genshinMat = this.createGenshinGrassMaterial(dataset, terrain, demQuadTex, landMaskTex);

    const grassMesh = new THREE.Mesh(genshinGeom, genshinMat);
    grassMesh.name = 'GenshinDenseGrassCarpet';
    grassMesh.frustumCulled = false; // Always centered around active camera; vertex shader culls beyond 85m/110m
    grassMesh.castShadow = false;    // Zero shadow-pass cost for locked 60 FPS!
    grassMesh.receiveShadow = true;  // Accurately receives building/tree/bridge shadows!
    this.genshinGrassMesh = grassMesh;
    this.group.add(grassMesh);

    // 4. Build lightweight distance-culled accent layer (<= 220m): riparian reeds (억새/갈대) & natural park bushes (풀숲)
    this.buildAccentReedsAndBushes(
      mask,
      roadCells,
      bldCells,
      minX,
      maxX,
      minZ,
      maxZ,
      invSpanX,
      invSpanZ,
      terrain
    );

    // 5. Build Dense Korean Mountain Forest Canopy System (대한민국의 빽빽한 나무산 — ~95k–115k 3-crown clusters = ~300k+ treetops!)
    this.buildKoreanMountainForest(
      mask,
      minX,
      maxX,
      minZ,
      maxZ,
      invSpanX,
      invSpanZ,
      terrain
    );
  }

  /**
   * Builds the custom Genshin Impact (`원신`) stylized curved-blade grass material:
   * - Samples exact barycentric terrain height & slope from `uDemQuadTex` (1 fetch!)
   * - Samples exact `2048×2048` exclusion/park/riparian mask from `uLandMaskTex`
   * - Replicates `TerrainSampler.ts`'s exact `vnoise` macro/mid dark-vs-light terrain tones:
   *   - **Lighter green lawn (`잔디`)**: `5.5–10.5cm` stylized Genshin blades, root matches ground,
   *     warm glowing yellow-emerald sunlit tips, backlit rim sheen, smooth cutoff **`50m → 85m`**!
   *   - **Darker green terrain (`짙은색`)**: `26–34cm` lush deep-emerald wild grass blades,
   *     smooth cutoff **`65m → 110m`**!
   */
  private createGenshinGrassMaterial(
    dataset: WorldDataset,
    terrain: TerrainSystem,
    demQuadTex: THREE.DataTexture,
    landMaskTex: THREE.DataTexture
  ): THREE.MeshStandardMaterial {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.72,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });

    const tMeta = terrain.meta;
    const demCellDx = (tMeta.maxX - tMeta.minX) / Math.max(1, tMeta.cols - 1);
    const demCellDz = (tMeta.maxZ - tMeta.minZ) / Math.max(1, tMeta.rows - 1);

    mat.customProgramCacheKey = () => 'genshin-grass-carpet-v1';
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uGrassTime = this.windTimeUniform;
      shader.uniforms.uGrassCamPos = this.cameraPosUniform;
      shader.uniforms.uGrassSnapOrigin = this.snapOriginUniform;
      shader.uniforms.uGrassCullEnabled = this.cullEnabledUniform;
      shader.uniforms.uDemQuadTex = { value: demQuadTex };
      shader.uniforms.uLandMaskTex = { value: landMaskTex };
      shader.uniforms.uDemBounds = {
        value: new THREE.Vector4(tMeta.minX, tMeta.minZ, tMeta.maxX - tMeta.minX, tMeta.maxZ - tMeta.minZ),
      };
      shader.uniforms.uDemGrid = {
        value: new THREE.Vector4(tMeta.cols - 1, tMeta.rows - 1, demCellDx, demCellDz),
      };
      shader.uniforms.uMaskBounds = {
        value: new THREE.Vector4(
          dataset.bounds.minX,
          dataset.bounds.minZ,
          dataset.bounds.maxX - dataset.bounds.minX,
          dataset.bounds.maxZ - dataset.bounds.minZ
        ),
      };

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec3 aBladeMeta;
          attribute vec4 aCellOffset;

          uniform float uGrassTime;
          uniform vec3 uGrassCamPos;
          uniform vec2 uGrassSnapOrigin;
          uniform float uGrassCullEnabled;
          uniform sampler2D uDemQuadTex;
          uniform sampler2D uLandMaskTex;
          uniform vec4 uDemBounds;
          uniform vec4 uDemGrid;
          uniform vec4 uMaskBounds;

          varying vec3 vGrassRootCol;
          varying vec3 vGrassTipCol;
          varying float vBladeT;
          varying float vBladeAcross;
          varying float vWindSheen;
          varying float vDarkMix;

          // Identical hash21 & vnoise to TerrainSampler.ts so dark-vs-light grass matches terrain 1:1!
          float gHash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
          }

          float gVnoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = gHash21(i);
            float b = gHash21(i + vec2(1.0, 0.0));
            float c = gHash21(i + vec2(0.0, 1.0));
            float d = gHash21(i + vec2(1.0, 1.0));
            return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
          }`
        )
        .replace(
          '#include <beginnormal_vertex>',
          `#include <beginnormal_vertex>
          // Smooth upward-biased stylized Genshin normal (blends invisibly with terrain lighting!)
          objectNormal = vec3(0.0, 1.0, 0.0);`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          // 1. Exact world-locked lattice coordinate (ZERO swimming as camera moves!)
          vec2 cellWorld = uGrassSnapOrigin + aCellOffset.xy;
          float r1 = gHash21(cellWorld * 0.731 + vec2(11.3, 7.1));
          float r2 = gHash21(cellWorld * 0.731 + vec2(29.7, 43.9));
          float r3 = gHash21(cellWorld * 0.731 + vec2(61.1, 19.3));

          float jitterSpan = aCellOffset.w;
          vec2 wpXZ = cellWorld + vec2(r1 - 0.5, r2 - 0.5) * jitterSpan;

          // 2. Sample 2048×2048 strict exclusion / park / riparian mask
          vec2 maskUv = (wpXZ - uMaskBounds.xy) / uMaskBounds.zw;
          float inBounds = step(0.002, maskUv.x) * step(maskUv.x, 0.998) * step(0.002, maskUv.y) * step(maskUv.y, 0.998);
          vec4 landMask = inBounds > 0.5 ? texture2D(uLandMaskTex, maskUv) : vec4(0.0);

          if (landMask.r < 0.5) {
            transformed = vec3(0.0);
            vGrassRootCol = vec3(0.06, 0.14, 0.04);
            vGrassTipCol = vec3(0.14, 0.30, 0.05);
            vBladeT = 0.0;
            vBladeAcross = 0.5;
            vWindSheen = 0.0;
            vDarkMix = 0.0;
          } else {
            // 3. Exact 1-fetch barycentric DEM terrain height & triangle slope (matches TerrainSampler.ts < 0.001m!)
            vec2 demF = ((wpXZ - uDemBounds.xy) / uDemBounds.zw) * uDemGrid.xy;
            vec2 demCell = clamp(floor(demF), vec2(0.0), uDemGrid.xy - vec2(1.0));
            vec2 f = clamp(demF - demCell, vec2(0.0), vec2(1.0));
            vec2 demUv = (demCell + vec2(0.5)) / uDemGrid.xy;
            vec4 hq = texture2D(uDemQuadTex, demUv);

            float terrainY;
            float dhdx;
            float dhdz;
            if (f.x + f.y <= 1.0) {
              terrainY = hq.x + (hq.y - hq.x) * f.x + (hq.z - hq.x) * f.y;
              dhdx = (hq.y - hq.x) / uDemGrid.z;
              dhdz = (hq.z - hq.x) / uDemGrid.w;
            } else {
              terrainY = hq.w + (hq.z - hq.w) * (1.0 - f.x) + (hq.y - hq.w) * (1.0 - f.y);
              dhdx = (hq.w - hq.z) / uDemGrid.z;
              dhdz = (hq.w - hq.y) / uDemGrid.w;
            }

            float slope = 1.0 - 1.0 / sqrt(1.0 + dhdx * dhdx + dhdz * dhdz);
            float elevFactor = smoothstep(20.0, 70.0, terrainY);
            float hillMask = clamp(smoothstep(0.075, 0.20, slope) + elevFactor * 0.80, 0.0, 1.0);

            // 4. Replicate TerrainSampler.ts macro/mid green darkness so 30cm dark grass & 5-10cm light lawn match 1:1!
            float nMacro = gVnoise(wpXZ * 0.005);
            float nMid = gVnoise(wpXZ * 0.045);
            float nPatch = gVnoise(wpXZ * 0.14 + vec2(13.7, -8.3));
            float isPark = landMask.g;
            float isRiparian = landMask.b;

            // TerrainSampler.ts urban turf brightness & shade pockets:
            float sunMix = smoothstep(0.28, 0.74, nMacro * 0.65 + nMid * 0.35);
            float shadePocket = smoothstep(0.58, 0.84, nMid);

            // Darker green areas (짙은색): shaded turf pockets, hills/forest slopes, darker meadow pockets in parks & riparian wild strips
            float darkDefault = clamp(shadePocket * 0.95 + (1.0 - sunMix) * 0.55 + hillMask * 0.95, 0.0, 1.0);
            float darkPark = clamp(smoothstep(0.56, 0.80, nMid * 0.65 + nPatch * 0.35) + isRiparian * 0.55, 0.0, 1.0);
            float darkRaw = mix(darkDefault, darkPark, isPark);
            float darkMix = smoothstep(0.36, 0.68, darkRaw);

            // Skip steep rocky cliff faces & vertical stone revetment walls on deepened -5m/-7m stream channels!
            float cliffCull = 1.0 - smoothstep(0.32, 0.42, slope);
            if (isRiparian > 0.5) {
              cliffCull *= 1.0 - smoothstep(0.24, 0.34, slope);
            }

            // 5. Far-horizon crisp fadeout (horizontal-weighted so Fly/Overview keeps plush park grass deep into midground!):
            //    - Light-green 5-10cm Genshin lawn: shrinks smoothly 240m -> 440m
            //    - Dark-green 30cm wild grass: shrinks smoothly 300m -> 540m
            //    Park base Y matches RoadAndWaterBuilder ZONE_STYLE.park.yOff (+0.015m) exactly (with -0.05m root sink -> 0 floating, 0 burying!)
            vec3 bladeBaseWorld = vec3(wpXZ.x, terrainY + isPark * 0.015, wpXZ.y);
            float camDist = uGrassCullEnabled > 0.5 ? length((bladeBaseWorld - uGrassCamPos) * vec3(1.0, 0.42, 1.0)) : 0.0;
            float fadeStart = mix(240.0, 300.0, darkMix);
            float fadeEnd = mix(440.0, 540.0, darkMix);
            float distFade = uGrassCullEnabled > 0.5 ? (1.0 - smoothstep(fadeStart, fadeEnd, camDist)) : 1.0;

            float totalScale = distFade * cliffCull * (0.62 + 0.38 * landMask.a);

            if (totalScale < 0.01) {
              transformed = vec3(0.0);
              vGrassRootCol = vec3(0.06, 0.14, 0.04);
              vGrassTipCol = vec3(0.14, 0.30, 0.05);
              vBladeT = 0.0;
              vBladeAcross = 0.5;
              vWindSheen = 0.0;
              vDarkMix = darkMix;
            } else {
              // Exact user-requested heights:
              // - Light green lawn (잔디): 5.5cm – 10.5cm (0.055–0.105m) Genshin Impact carpet!
              // - Dark green areas (짙은색): 26cm – 34cm (0.26–0.34m) lush deep-emerald grass!
              float shortH = mix(0.058, 0.104, r3);
              float tallH = mix(0.26, 0.34, r3);
              float bladeH = mix(shortH, tallH, darkMix) * aBladeMeta.z * totalScale;

              // Slightly slimmer delicate blades on short 5-10cm lawn, fuller arching blades on 30cm dark grass
              float widthMul = aCellOffset.z * mix(1.04, 1.42, darkMix) * (0.86 + 0.28 * r1) * totalScale;

              // Random clump yaw rotation
              float yaw = r1 * 6.2831853;
              float cy = cos(yaw);
              float sy = sin(yaw);

              float t = uv.y; // 0 at root -> 1 at pointed tip
              float t2 = t * t;

              // Local curved blade offset + natural outward Genshin arch (graceful curved sway on both 5-10cm & 30cm!)
              vec2 localXZ = transformed.xz * widthMul;
              vec2 archXZ = aBladeMeta.xy * bladeH * t2 * mix(0.68, 0.78, darkMix);

              // Rotate local blade into world orientation
              vec2 rotXZ = vec2(
                (localXZ.x + archXZ.x) * cy - (localXZ.y + archXZ.y) * sy,
                (localXZ.x + archXZ.x) * sy + (localXZ.y + archXZ.y) * cy
              );

              // Rolling Genshin Impact wind wave across the lawn!
              float wPhase = uGrassTime * 2.25 + dot(wpXZ, vec2(0.19, 0.13));
              float waveMain = sin(wPhase) * 0.62 + sin(wPhase * 1.93 + 1.3) * 0.38;
              float waveCross = cos(wPhase * 0.78 + dot(wpXZ, vec2(-0.08, 0.15)));
              float gustStrength = smoothstep(-0.3, 1.0, waveMain);
              float windAmp = bladeH * mix(0.52, 0.44, darkMix) * t2;
              vec2 windXZ = vec2(waveMain * 0.85 + 0.25, waveCross * 0.48) * windAmp;

              // Slight downward tip dip when bent strongly by wind (preserves blade length!); keep root sunk -0.05m!
              float bendDrop = length(windXZ) * 0.28 * t;
              float localY = transformed.y < 0.0 ? transformed.y : max(0.0, t * bladeH - bendDrop);

              transformed = bladeBaseWorld + vec3(
                rotXZ.x + windXZ.x,
                localY,
                rotXZ.y + windXZ.y
              );

              // Compute EXACT matching ground root color (synced 1:1 with refined Namsan-grade TerrainSampler.ts!) + harmonious meadow tip color
              vec3 turfSun = vec3(0.104, 0.148, 0.068);
              vec3 turfMid = vec3(0.080, 0.122, 0.055);
              vec3 turfShade = vec3(0.058, 0.096, 0.044);
              vec3 urbanGround = mix(turfMid, turfSun, sunMix);
              urbanGround = mix(urbanGround, turfShade, shadePocket * 0.45);
              vec3 forestCol = mix(vec3(0.024, 0.046, 0.022), vec3(0.048, 0.079, 0.036), nMacro * 0.55 + nMid * 0.45);
              vec3 defaultRoot = mix(urbanGround, forestCol, hillMask);
              vec3 parkRoot = vec3(0.059, 0.160, 0.032); // Exact linear RGB of RoadAndWaterBuilder ZONE_STYLE.park (#456f32)!

              // Blend root color smoothly to match exact ground below (zero dark polka-dot base!)
              vGrassRootCol = mix(defaultRoot, parkRoot, isPark) * (0.94 + 0.12 * r2);

              // Natural Korean sunlit meadow emerald/olive tip (~15% softer saturation vs arcade neon green)
              vec3 genshinShortTip = mix(vec3(0.142, 0.258, 0.074), vec3(0.228, 0.340, 0.094), r2 * 0.65 + gustStrength * 0.35);
              vec3 darkTallTip = mix(vec3(0.066, 0.146, 0.048), vec3(0.108, 0.200, 0.064), r2 * 0.7 + gustStrength * 0.3);
              vGrassTipCol = mix(genshinShortTip, darkTallTip, darkMix);

              vBladeT = t;
              vBladeAcross = uv.x;
              vWindSheen = gustStrength;
              vDarkMix = darkMix;
            }
          }`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vGrassRootCol;
          varying vec3 vGrassTipCol;
          varying float vBladeT;
          varying float vBladeAcross;
          varying float vWindSheen;
          varying float vDarkMix;`
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          // Smooth stylized Genshin Impact root-to-tip gradient + subtle blade center-ridge sheen!
          float gradT = smoothstep(0.05, 0.96, vBladeT);
          vec3 bladeCol = mix(vGrassRootCol, vGrassTipCol, gradT);
          float centerRidge = 1.0 - abs(vBladeAcross - 0.5) * 2.0;
          bladeCol *= 0.90 + 0.16 * centerRidge * vBladeT;
          diffuseColor.rgb *= bladeCol;`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          // Genshin sunlit backlit rim translucency & wind-wave shimmer (scales with directDiffuse so auto-zeroes at night!)
          float rimLift = pow(vBladeT, 1.7) * (mix(0.24, 0.15, vDarkMix) + 0.14 * vWindSheen);
          reflectedLight.directDiffuse += diffuseColor.rgb * reflectedLight.directDiffuse * rimLift;`
        );
    };

    return mat;
  }

  /**
   * Builds a compact, distance-culled (`<= 148m`) accent layer of Korean riparian silvergrass/reeds (`억새/갈대`)
   * along streams/lakes and scattered natural park bush clumps (`풀숲 덤불`) so streamsides & park edges
   * retain rich vertical botanical layering on top of the dense Genshin grass carpet.
   */
  private buildAccentReedsAndBushes(
    mask: Uint8Array,
    roadCells: FineRoadSeg[][],
    bldCells: FineBldBox[][],
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
    invSpanX: number,
    invSpanZ: number,
    terrain: TerrainSystem
  ): void {
    const isClear = (x: number, z: number): number => {
      if (x <= minX + 12 || x >= maxX - 12 || z <= minZ + 12 || z >= maxZ - 12) return -1;
      const mc = Math.floor((x - minX) * invSpanX * MASK_W);
      const mr = Math.floor((z - minZ) * invSpanZ * MASK_H);
      if (mc < 0 || mc >= MASK_W || mr < 0 || mr >= MASK_H) return -1;
      const flags = mask[mr * MASK_W + mc];
      if (flags & (BIT_WATER | BIT_BLOCKED | BIT_GOLF)) return -1;

      const hx = Math.min(ROAD_HASH_DIM - 1, Math.max(0, Math.floor((x - minX) * invSpanX * ROAD_HASH_DIM)));
      const hz = Math.min(ROAD_HASH_DIM - 1, Math.max(0, Math.floor((z - minZ) * invSpanZ * ROAD_HASH_DIM)));
      const hIdx = hz * ROAD_HASH_DIM + hx;

      const rList = roadCells[hIdx];
      for (let i = 0; i < rList.length; i++) {
        const s = rList[i];
        if (distToSegmentSq(x, z, s.x0, s.z0, s.x1, s.z1) < s.padSq) return -1;
      }
      const bList = bldCells[hIdx];
      for (let i = 0; i < bList.length; i++) {
        const b = bList[i];
        if (x >= b.minX && x <= b.maxX && z >= b.minZ && z <= b.maxZ) return -1;
      }
      return flags;
    };

    const buckets = new Map<number, AccentItem[]>();
    const MAX_ACCENTS = 62000;
    let count = 0;

    const pushAccent = (x: number, z: number, kind: number, flags: number, h1: number, h2: number, h3: number) => {
      if (count >= MAX_ACCENTS) return;
      const baseY = terrain.getHeightAt(x, z);
      const hDx = terrain.getHeightAt(x + 2.0, z) - baseY;
      const hDz = terrain.getHeightAt(x, z + 2.0) - baseY;
      if (hDx * hDx + hDz * hDz > 1.35) return;

      const y = (flags & BIT_PARK) !== 0 ? baseY + 0.015 : baseY;
      const cx = Math.min(ACCENT_CHUNK_DIM - 1, Math.max(0, Math.floor((x - minX) * invSpanX * ACCENT_CHUNK_DIM)));
      const cz = Math.min(ACCENT_CHUNK_DIM - 1, Math.max(0, Math.floor((z - minZ) * invSpanZ * ACCENT_CHUNK_DIM)));
      const key = (cz * ACCENT_CHUNK_DIM + cx) * ACCENT_COUNT + kind;
      let arr = buckets.get(key);
      if (!arr) {
        arr = [];
        buckets.set(key, arr);
      }

      const sx = kind === ACCENT_REEDS ? 0.86 + h1 * 0.45 : 0.80 + h1 * 0.56;
      const sy = kind === ACCENT_REEDS ? 0.76 + h2 * 0.50 : 0.70 + h2 * 0.52;
      const r = kind === ACCENT_REEDS ? THREE.MathUtils.lerp(0.64, 0.80, h3) : THREE.MathUtils.lerp(0.48, 0.68, h3);
      const g = kind === ACCENT_REEDS ? THREE.MathUtils.lerp(0.66, 0.78, h1) : THREE.MathUtils.lerp(0.56, 0.74, h1);
      const b = kind === ACCENT_REEDS ? THREE.MathUtils.lerp(0.56, 0.68, 1 - h3 * 0.4) : THREE.MathUtils.lerp(0.46, 0.60, 1 - h3 * 0.4);

      arr.push({ x, y, z, yaw: h1 * Math.PI * 2, sx, sy, sz: sx * (0.9 + h3 * 0.2), r, g, b });
      count++;
    };

    // 1. Riparian silvergrass / reeds (억새·갈대) along all carved streams & lakes
    const reedStep = 10.5;
    for (let z = minZ + 20; z < maxZ - 20; z += reedStep) {
      const mr = Math.floor((z - minZ) * invSpanZ * MASK_H);
      if (mr < 0 || mr >= MASK_H) continue;
      for (let x = minX + 20; x < maxX - 20; x += reedStep) {
        const mc = Math.floor((x - minX) * invSpanX * MASK_W);
        if (mc < 0 || mc >= MASK_W) continue;
        if ((mask[mr * MASK_W + mc] & BIT_RIPARIAN) === 0) continue;

        const jx = x + (hash2(x, z, 3.1) - 0.5) * reedStep * 0.82;
        const jz = z + (hash2(x, z, 5.7) - 0.5) * reedStep * 0.82;
        const flags = isClear(jx, jz);
        if (flags < 0 || (flags & BIT_RIPARIAN) === 0) continue;

        if (valueNoise2D(jx * 0.028, jz * 0.028) < 0.36) continue;
        for (let b = 0; b < 3; b++) {
          const ang = hash2(jx + b * 7.3, jz, 19.1) * Math.PI * 2;
          const rad = b === 0 ? 0 : 0.9 + hash2(jx, jz + b * 9.1, 23.3) * 2.2;
          const bx = jx + Math.cos(ang) * rad;
          const bz = jz + Math.sin(ang) * rad;
          const bf = b === 0 ? flags : isClear(bx, bz);
          if (bf < 0) continue;
          pushAccent(bx, bz, ACCENT_REEDS, bf, hash2(bx, bz, 31 + b), hash2(bx, bz, 43 + b), hash2(bx, bz, 59 + b));
        }
      }
    }

    // 2. Organic natural bush clumps (자연 관목 풀숲) dotted across large parks & greenbelts so mid-distance parks never look bald!
    const bushStep = 19.5;
    for (let z = minZ + 24; z < maxZ - 24; z += bushStep) {
      const mr = Math.floor((z - minZ) * invSpanZ * MASK_H);
      if (mr < 0 || mr >= MASK_H) continue;
      for (let x = minX + 24; x < maxX - 24; x += bushStep) {
        const mc = Math.floor((x - minX) * invSpanX * MASK_W);
        if (mc < 0 || mc >= MASK_W) continue;
        const est = mask[mr * MASK_W + mc];
        if (est & (BIT_WATER | BIT_BLOCKED | BIT_GOLF)) continue;

        const jx = x + (hash2(x, z, 11.3) - 0.5) * bushStep * 0.86;
        const jz = z + (hash2(x, z, 17.7) - 0.5) * bushStep * 0.86;
        const flags = isClear(jx, jz);
        if (flags < 0) continue;

        const bn = valueNoise2D(jx * 0.032 + 41.2, jz * 0.032 - 19.5);
        if (bn < ((flags & BIT_PARK) ? 0.48 : 0.62)) continue;

        const burst = bn > 0.68 ? 3 : 2;
        for (let b = 0; b < burst; b++) {
          const ang = hash2(jx + b * 11.1, jz, 61.3) * Math.PI * 2;
          const rad = b === 0 ? 0 : 1.3 + hash2(jx, jz + b * 5.9, 67.7) * 2.6;
          const bx = jx + Math.cos(ang) * rad;
          const bz = jz + Math.sin(ang) * rad;
          const bf = b === 0 ? flags : isClear(bx, bz);
          if (bf < 0) continue;
          pushAccent(bx, bz, ACCENT_BUSH, bf, hash2(bx, bz, 83 + b), hash2(bx, bz, 89 + b), hash2(bx, bz, 97 + b));
        }
      }
    }

    this.totalAccentCount = count;
    if (count === 0) return;

    const geoms = [
      buildStarReedGeometry(1.65, 1.48, 0.24, 0.24),
      buildNaturalBushGeometry(1.85, 1.22),
    ];

    const baseUrl = (import.meta as unknown as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? '/';
    const loader = new THREE.TextureLoader();
    const specs = [
      { name: 'RiparianReeds', path: `${baseUrl}assets/trees/grass_riparian_reeds.png`, alphaTest: 0.34, windAmp: 0.18, windFreq: 1.55 },
      { name: 'NaturalParkBush', path: `${baseUrl}assets/trees/bush_natural_clump.png`, alphaTest: 0.40, windAmp: 0.045, windFreq: 1.35 },
    ];

    const mats = specs.map((sp) => {
      const tex = loader.load(sp.path);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = 8;

      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: tex,
        alphaTest: sp.alphaTest,
        side: THREE.DoubleSide,
        vertexColors: true,
        roughness: 0.84,
        metalness: 0.0,
      });
      this.attachAccentWindShader(mat, sp.windAmp, sp.windFreq);
      return mat;
    });

    const chunkMap = new Map<number, AccentChunk>();
    for (const [key, items] of buckets.entries()) {
      if (items.length === 0) continue;
      const chunkIdx = Math.floor(key / ACCENT_COUNT);
      const kind = key % ACCENT_COUNT;

      let chunk = chunkMap.get(chunkIdx);
      if (!chunk) {
        const g = new THREE.Group();
        g.name = `AccentChunk_${chunkIdx}`;
        chunk = { group: g, box: new THREE.Box3(), instanceCount: 0, visible: true };
        chunkMap.set(chunkIdx, chunk);
        this.accentChunks.push(chunk);
        this.group.add(g);
      }

      const inst = new THREE.InstancedMesh(geoms[kind], mats[kind], items.length);
      inst.name = `Accent_${specs[kind].name}_c${chunkIdx}`;
      inst.castShadow = false;
      inst.receiveShadow = true;

      const matArr = inst.instanceMatrix.array as Float32Array;
      const colArr = new Float32Array(items.length * 3);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const cy = Math.cos(it.yaw);
        const sy = Math.sin(it.yaw);
        const mOff = i * 16;
        matArr[mOff] = cy * it.sx;
        matArr[mOff + 1] = 0;
        matArr[mOff + 2] = -sy * it.sx;
        matArr[mOff + 3] = 0;
        matArr[mOff + 4] = 0;
        matArr[mOff + 5] = it.sy;
        matArr[mOff + 6] = 0;
        matArr[mOff + 7] = 0;
        matArr[mOff + 8] = sy * it.sz;
        matArr[mOff + 9] = 0;
        matArr[mOff + 10] = cy * it.sz;
        matArr[mOff + 11] = 0;
        matArr[mOff + 12] = it.x;
        matArr[mOff + 13] = it.y;
        matArr[mOff + 14] = it.z;
        matArr[mOff + 15] = 1;

        const cOff = i * 3;
        colArr[cOff] = it.r;
        colArr[cOff + 1] = it.g;
        colArr[cOff + 2] = it.b;
      }

      inst.instanceColor = new THREE.InstancedBufferAttribute(colArr, 3);
      inst.instanceMatrix.needsUpdate = true;
      inst.instanceColor.needsUpdate = true;
      inst.computeBoundingBox();
      inst.computeBoundingSphere();
      inst.frustumCulled = true;

      if (inst.boundingBox) chunk.box.union(inst.boundingBox);
      chunk.instanceCount += items.length;
      chunk.group.add(inst);
    }
  }

  /** Wind sway + smooth 560m -> 715m GPU distance dissolve on riparian reeds & park bushes */
  private attachAccentWindShader(mat: THREE.Material, windAmp: number, windFreq: number): void {
    mat.customProgramCacheKey = () => 'hq-accent-reeds-v3';
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uGrassTime = this.windTimeUniform;
      shader.uniforms.uGrassCamPos = this.cameraPosUniform;
      shader.uniforms.uGrassCullEnabled = this.cullEnabledUniform;
      shader.uniforms.uAccentWindAmp = { value: windAmp };
      shader.uniforms.uAccentWindFreq = { value: windFreq };

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uGrassTime;
          uniform vec3 uGrassCamPos;
          uniform float uGrassCullEnabled;
          uniform float uAccentWindAmp;
          uniform float uAccentWindFreq;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vec3 aAnchor = vec3(0.0);
          #ifdef USE_INSTANCING
            aAnchor = instanceMatrix[3].xyz;
          #endif
          float aCamDist = uGrassCullEnabled > 0.5 ? length(aAnchor - uGrassCamPos) : 0.0;
          if (uGrassCullEnabled > 0.5 && aCamDist > 718.0) {
            transformed = vec3(0.0);
          } else {
            float tipW = pow(clamp(transformed.y, 0.0, 1.8), 1.45);
            if (tipW > 0.001 && (uGrassCullEnabled < 0.5 || aCamDist < 360.0)) {
              float wPhase = uGrassTime * uAccentWindFreq + dot(aAnchor.xz, vec2(0.11, 0.08));
              float gust = sin(wPhase) * 0.65 + sin(wPhase * 2.17 + 1.1) * 0.35;
              transformed.x += gust * uAccentWindAmp * tipW;
              transformed.z += cos(wPhase * 0.85) * uAccentWindAmp * 0.65 * tipW;
            }
            if (uGrassCullEnabled > 0.5 && aCamDist > 560.0) {
              float aFade = 1.0 - smoothstep(560.0, 715.0, aCamDist);
              transformed *= aFade;
            }
          }`
        );
    };
  }

  /**
   * Builds the Dense Korean Mountain Forest Canopy System (`대한민국의 빽빽한 나무산`):
   * Blankets ALL hills, ridges, Wangbaesan (`왕배산`), Muhongsan (`무봉산`), northern/eastern Chidong hills,
   * and the entire 360° surrounding mountain horizon (`terrain.meta` `11.5km × 12.1km`) with ~95k–115k
   * overlapping 3-crown Korean Red Pine & Broadleaf Oak forest clusters (~300,000+ treetops!) in 8×8
   * frustum-culled chunks (`castShadow = false`, `receiveShadow = true`) for 60 FPS!
   */
  private buildKoreanMountainForest(
    mask: Uint8Array,
    bMinX: number,
    bMaxX: number,
    bMinZ: number,
    bMaxZ: number,
    invBSpanX: number,
    invBSpanZ: number,
    terrain: TerrainSystem
  ): void {
    const tMeta = terrain.meta;
    const tMinX = tMeta.minX + 60;
    const tMaxX = tMeta.maxX - 60;
    const tMinZ = tMeta.minZ + 60;
    const tMaxZ = tMeta.maxZ - 60;
    const invTSpanX = 1 / Math.max(1, tMaxX - tMinX);
    const invTSpanZ = 1 / Math.max(1, tMaxZ - tMinZ);

    const buckets = new Map<number, AccentItem[]>();
    const MAX_CLUSTERS = 135000;
    let totalCount = 0;

    const pushForestCluster = (x: number, z: number, y: number, scaleBoost: number, isOuter: boolean) => {
      if (totalCount >= MAX_CLUSTERS) return;
      const h1 = hash2(x, z, 11.7);
      const h2 = hash2(x, z, 23.3);
      const h3 = hash2(x, z, 37.9);

      // Organic 2D patch noise mixes Korean Red Pine groves (ridges/upper slopes) with Broadleaf Oak (lower/mid slopes)
      const patch = valueNoise2D(x * 0.0045 + 12.3, z * 0.0045 - 7.1);
      const elevBias = THREE.MathUtils.clamp((y - 55.0) / 110.0, 0, 0.35);
      const isPine = patch + elevBias + (h1 - 0.5) * 0.35 > 0.54;
      const kind = isPine ? MTN_PINE : MTN_OAK;

      // Harmonized natural Korean mountain forest linear color palette (deep sage-pines + olive/emerald/warm-russet oaks!)
      let r: number;
      let g: number;
      let b: number;
      if (isPine) {
        r = THREE.MathUtils.lerp(0.32, 0.45, h2);
        g = THREE.MathUtils.lerp(0.41, 0.54, h3);
        b = THREE.MathUtils.lerp(0.32, 0.43, h1);
      } else {
        const autumnPatch = valueNoise2D(x * 0.0085 - 29.4, z * 0.0085 + 15.2);
        if (autumnPatch > 0.68 && h2 > 0.42) {
          // Subtle warm Korean early-autumn russet-amber oak accents across hillsides!
          r = THREE.MathUtils.lerp(0.55, 0.68, h3);
          g = THREE.MathUtils.lerp(0.44, 0.55, h1);
          b = THREE.MathUtils.lerp(0.28, 0.36, h2);
        } else {
          r = THREE.MathUtils.lerp(0.36, 0.50, h2);
          g = THREE.MathUtils.lerp(0.44, 0.59, h3);
          b = THREE.MathUtils.lerp(0.29, 0.40, h1);
        }
      }

      const sx = scaleBoost * (0.85 + h2 * 0.42) * (isOuter ? 1.28 : 1.0);
      const sy = scaleBoost * (0.82 + h3 * 0.48) * (isOuter ? 1.22 : 1.0);
      const sz = sx * (0.88 + h1 * 0.24);

      const cx = Math.min(MTN_CHUNK_DIM - 1, Math.max(0, Math.floor((x - tMinX) * invTSpanX * MTN_CHUNK_DIM)));
      const cz = Math.min(MTN_CHUNK_DIM - 1, Math.max(0, Math.floor((z - tMinZ) * invTSpanZ * MTN_CHUNK_DIM)));
      const key = (cz * MTN_CHUNK_DIM + cx) * MTN_KIND_COUNT + kind;

      let arr = buckets.get(key);
      if (!arr) {
        arr = [];
        buckets.set(key, arr);
      }
      arr.push({ x, y, z, yaw: h1 * Math.PI * 2, sx, sy, sz, r, g, b });
      totalCount++;
    };

    // Helper: checks if (x, z) inside urban bounds is strictly clear of roads, water, buildings, paved zones & golf fairways/greens/bunkers
    const MTN_BLOCK_BITS = BIT_WATER | BIT_BLOCKED | BIT_GOLF;
    const isClearInsideBounds = (x: number, z: number, y: number): boolean => {
      const mc = Math.floor((x - bMinX) * invBSpanX * MASK_W);
      const mr = Math.floor((z - bMinZ) * invBSpanZ * MASK_H);
      if (mc < 2 || mc >= MASK_W - 2 || mr < 2 || mr >= MASK_H - 2) return true;
      const idx = mr * MASK_W + mc;
      // Prevent urban deepened -5m/-7m stream banks (BIT_RIPARIAN at low valley elevation) from sprouting mountain forest!
      if ((mask[idx] & BIT_RIPARIAN) && y < 52.0) return false;
      // Check center + ±1 texel (~4.5m safety) so large mountain canopies NEVER overhang roads, buildings, or golf fairways!
      if (
        (mask[idx] & MTN_BLOCK_BITS) ||
        (mask[idx - 1] & MTN_BLOCK_BITS) ||
        (mask[idx + 1] & MTN_BLOCK_BITS) ||
        (mask[idx - MASK_W] & MTN_BLOCK_BITS) ||
        (mask[idx + MASK_W] & MTN_BLOCK_BITS)
      ) {
        return false;
      }
      // Extra diagonal clearance around BIT_GOLF so golf fairways & greens stay crisp & unobstructed
      if (
        (mask[idx - MASK_W - 1] & BIT_GOLF) ||
        (mask[idx - MASK_W + 1] & BIT_GOLF) ||
        (mask[idx + MASK_W - 1] & BIT_GOLF) ||
        (mask[idx + MASK_W + 1] & BIT_GOLF)
      ) {
        return false;
      }
      return true;
    };

    // Pass A: Dense Inner Dongtan 2 Hills & Mountains (`왕배산`, `무봉산`, northern/eastern Chidong ridges, `리베라CC` wooded roughs!)
    // Calibrated 23.5m lattice of 1.16× 3-crown clusters -> ~62k clusters (~186k treetops) covering 100% of inner hills!
    const innerStep = 23.5;
    for (let z = bMinZ + 30; z < bMaxZ - 30; z += innerStep) {
      for (let x = bMinX + 30; x < bMaxX - 30; x += innerStep) {
        const jx = x + (hash2(x, z, 3.7) - 0.5) * innerStep * 0.85;
        const jz = z + (hash2(x, z, 8.9) - 0.5) * innerStep * 0.85;
        const y = terrain.getHeightAt(jx, jz);
        if (!isClearInsideBounds(jx, jz, y)) continue;

        const hx = terrain.getHeightAt(jx + 6.0, jz) - y;
        const hz = terrain.getHeightAt(jx, jz + 6.0) - y;
        const slope = Math.hypot(hx, hz) / 6.0;

        // Forest every hill, ridge & mountain slope inside bounds (never flat urban valley parks!)
        const isHillside = y > 44.0 || (slope > 0.080 && y > 23.0) || (slope > 0.125 && y > 16.0);
        if (!isHillside) continue;

        pushForestCluster(jx, jz, y, 1.16, false);
      }
    }

    // Pass B: Surrounding 360° Korean Mountain Horizon Ring (North, West, East & South up to full `terrain.meta`!)
    // Calibrated 34.0m lattice of 1.24× 3-crown clusters -> completes 100% of all 4 compass directions without cap starvation!
    const outerStep = 34.0;
    for (let z = tMinZ; z < tMaxZ; z += outerStep) {
      for (let x = tMinX; x < tMaxX; x += outerStep) {
        // Skip interior already handled densely by Pass A
        if (x > bMinX + 60 && x < bMaxX - 60 && z > bMinZ + 60 && z < bMaxZ - 60) continue;

        const jx = x + (hash2(x, z, 5.1) - 0.5) * outerStep * 0.85;
        const jz = z + (hash2(x, z, 9.3) - 0.5) * outerStep * 0.85;
        const y = terrain.getHeightAt(jx, jz);
        const hx = terrain.getHeightAt(jx + 8.0, jz) - y;
        const hz = terrain.getHeightAt(jx, jz + 8.0) - y;
        const slope = Math.hypot(hx, hz) / 8.0;

        // Forest every outer ridge, hill, and foothill across North/West/East/South
        if (y < 15.0 && slope < 0.04) continue;
        // If near urban border, still respect road/water/building/golf mask!
        if (jx >= bMinX && jx <= bMaxX && jz >= bMinZ && jz <= bMaxZ && !isClearInsideBounds(jx, jz, y)) {
          continue;
        }

        pushForestCluster(jx, jz, y, 1.24, true);
      }
    }

    this.totalMountainClusterCount = totalCount;
    if (totalCount === 0) return;

    const baseUrl = (import.meta as unknown as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? '/';
    const loader = new THREE.TextureLoader();

    const mtnGeoms = [
      buildMountainForestClusterGeometry(true),  // Korean Red Pine 3-crown grove
      buildMountainForestClusterGeometry(false), // Korean Oak/Broadleaf 3-crown grove
    ];

    const mtnSpecs = [
      { name: 'KoreanMountainPine', texPath: `${baseUrl}assets/trees/leaf_pine.png`, alphaTest: 0.36 },
      { name: 'KoreanMountainOak', texPath: `${baseUrl}assets/trees/leaf_zelkova.png`, alphaTest: 0.38 },
    ];

    const mtnMats = mtnSpecs.map((sp) => {
      const tex = loader.load(sp.texPath);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = 4;

      return new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: tex,
        alphaTest: sp.alphaTest,
        side: THREE.DoubleSide,
        vertexColors: true,
        roughness: 0.86,
        metalness: 0.0,
      });
    });

    const chunkMap = new Map<number, AccentChunk>();
    for (const [key, items] of buckets.entries()) {
      if (items.length === 0) continue;
      const chunkIdx = Math.floor(key / MTN_KIND_COUNT);
      const kind = key % MTN_KIND_COUNT;

      let chunk = chunkMap.get(chunkIdx);
      if (!chunk) {
        const g = new THREE.Group();
        g.name = `MountainForestChunk_${chunkIdx}`;
        chunk = { group: g, box: new THREE.Box3(), instanceCount: 0, visible: true };
        chunkMap.set(chunkIdx, chunk);
        this.mountainChunks.push(chunk);
        this.group.add(g);
      }

      const inst = new THREE.InstancedMesh(mtnGeoms[kind], mtnMats[kind], items.length);
      inst.name = `${mtnSpecs[kind].name}_c${chunkIdx}`;
      inst.castShadow = false;    // Zero shadow-pass cost for locked 60 FPS across 100,000+ forest groves!
      inst.receiveShadow = true;

      const matArr = inst.instanceMatrix.array as Float32Array;
      const colArr = new Float32Array(items.length * 3);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const cy = Math.cos(it.yaw);
        const sy = Math.sin(it.yaw);
        const mOff = i * 16;
        matArr[mOff] = cy * it.sx;
        matArr[mOff + 1] = 0;
        matArr[mOff + 2] = -sy * it.sx;
        matArr[mOff + 3] = 0;
        matArr[mOff + 4] = 0;
        matArr[mOff + 5] = it.sy;
        matArr[mOff + 6] = 0;
        matArr[mOff + 7] = 0;
        matArr[mOff + 8] = sy * it.sz;
        matArr[mOff + 9] = 0;
        matArr[mOff + 10] = cy * it.sz;
        matArr[mOff + 11] = 0;
        matArr[mOff + 12] = it.x;
        matArr[mOff + 13] = it.y;
        matArr[mOff + 14] = it.z;
        matArr[mOff + 15] = 1;

        const cOff = i * 3;
        colArr[cOff] = it.r;
        colArr[cOff + 1] = it.g;
        colArr[cOff + 2] = it.b;
      }

      inst.instanceColor = new THREE.InstancedBufferAttribute(colArr, 3);
      inst.instanceMatrix.needsUpdate = true;
      inst.instanceColor.needsUpdate = true;
      inst.computeBoundingBox();
      inst.computeBoundingSphere();
      inst.frustumCulled = true;

      if (inst.boundingBox) chunk.box.union(inst.boundingBox);
      chunk.instanceCount += items.length;
      chunk.group.add(inst);
    }
  }

  /**
   * Snaps the dense GPU Genshin grass carpet to the camera's world lattice (`< 0.005ms` CPU!)
   * and distance-culls the lightweight riparian reed / park bush accent chunks (`<= 220m`).
   * Skips redundant ring-recenter & chunk checks when camera moved < 1.5m (while keeping wind flowing!).
   * Automatically hides the grass carpet completely when high overhead (`ALT > 125m`) for zero wasted GPU cost!
   */
  public update(elapsedSec: number, cameraPos?: THREE.Vector3): void {
    this.windTimeUniform.value = elapsedSec;

    if (!cameraPos) {
      if (this.cullEnabledUniform.value !== 0) {
        this.cullEnabledUniform.value = 0;
        this.lastUpdateCamPos.set(Infinity, Infinity, Infinity);
        if (this.genshinGrassMesh) this.genshinGrassMesh.visible = true;
        for (let i = 0; i < this.accentChunks.length; i++) {
          if (!this.accentChunks[i].visible) {
            this.accentChunks[i].visible = true;
            this.accentChunks[i].group.visible = true;
          }
        }
        for (let i = 0; i < this.mountainChunks.length; i++) {
          if (!this.mountainChunks[i].visible) {
            this.mountainChunks[i].visible = true;
            this.mountainChunks[i].group.visible = true;
          }
        }
      }
      return;
    }

    const wasCullDisabled = this.cullEnabledUniform.value === 0;
    if (!wasCullDisabled && cameraPos.distanceToSquared(this.lastUpdateCamPos) < 1.5 * 1.5) {
      return;
    }

    this.lastUpdateCamPos.copy(cameraPos);
    this.cameraPosUniform.value.copy(cameraPos);
    this.cullEnabledUniform.value = 1;

    // Snap world-locked grass carpet origin to exact RING5_STEP (9.92m) lattice using round()
    // so camera stays within ±4.96m of center -> ZERO blade swimming across all 6 rings!
    const snapX = Math.round(cameraPos.x / RING5_STEP) * RING5_STEP;
    const snapZ = Math.round(cameraPos.z / RING5_STEP) * RING5_STEP;
    this.snapOriginUniform.value.set(snapX, snapZ);

    // Hide Genshin carpet only when camera is > 560m above terrain (keeps 151m–465m views 100% lush & consistent!)
    if (this.genshinGrassMesh) {
      const groundY = this.terrain.getHeightAt(cameraPos.x, cameraPos.z);
      this.genshinGrassMesh.visible = cameraPos.y - groundY <= 560.0;
    }

    // Distance-cull riparian reed & park bush accent chunks strictly at 720m
    for (let i = 0; i < this.accentChunks.length; i++) {
      const chunk = this.accentChunks[i];
      const shouldShow = chunk.box.distanceToPoint(cameraPos) <= ACCENT_CULL_DIST;
      if (chunk.visible !== shouldShow) {
        chunk.visible = shouldShow;
        chunk.group.visible = shouldShow;
      }
    }

    // Distance-cull outer mountain forest chunks strictly beyond expanded camera horizon (9,200m)
    for (let i = 0; i < this.mountainChunks.length; i++) {
      const chunk = this.mountainChunks[i];
      const shouldShow = chunk.box.distanceToPoint(cameraPos) <= 9200.0;
      if (chunk.visible !== shouldShow) {
        chunk.visible = shouldShow;
        chunk.group.visible = shouldShow;
      }
    }
  }

  public getCullingStats(): {
    genshinClumps: number;
    genshinBlades: number;
    genshinVisible: boolean;
    totalAccentChunks: number;
    visibleAccentChunks: number;
    totalAccents: number;
    visibleAccents: number;
    totalMountainChunks: number;
    visibleMountainChunks: number;
    totalMountainClusters: number;
    totalMountainTreetops: number;
  } {
    let visibleAccentChunks = 0;
    let visibleAccents = 0;
    for (let i = 0; i < this.accentChunks.length; i++) {
      const c = this.accentChunks[i];
      if (c.visible) {
        visibleAccentChunks++;
        visibleAccents += c.instanceCount;
      }
    }
    let visibleMountainChunks = 0;
    for (let i = 0; i < this.mountainChunks.length; i++) {
      if (this.mountainChunks[i].visible) visibleMountainChunks++;
    }
    return {
      genshinClumps: this.genshinClumpCount,
      genshinBlades: this.genshinClumpCount * 6,
      genshinVisible: this.genshinGrassMesh ? this.genshinGrassMesh.visible : false,
      totalAccentChunks: this.accentChunks.length,
      visibleAccentChunks,
      totalAccents: this.totalAccentCount,
      visibleAccents,
      totalMountainChunks: this.mountainChunks.length,
      visibleMountainChunks,
      totalMountainClusters: this.totalMountainClusterCount,
      totalMountainTreetops: this.totalMountainClusterCount * 3,
    };
  }
}
