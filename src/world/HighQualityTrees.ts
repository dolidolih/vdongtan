import * as THREE from 'three';
import type { PolygonZoneRecord, TreePlacementRecord } from '../types/world';
import type { TerrainSystem } from './TerrainSampler';

export type TreeRecordWithOptionalY = TreePlacementRecord & { y?: number };

const SPECIES_COUNT = 6;
const VARIANTS_PER_SPECIES = 3;
const SPATIAL_GRID_DIM = 4; // 4x4 spatial chunks (~1.2km each) matching shadow frustum for 60 FPS across 32,000+ trees

type BarkKey = 'zelkova' | 'pine' | 'broadleaf' | 'metasequoia';

interface SpeciesSpec {
  id: number;
  name: string;
  leafTexPath: string;
  barkKey: BarkKey;
  barkTint: number;
  windAmplitude: number;
  flutterAmplitude: number;
  alphaTest: number;
}

const SPECIES_SPECS: SpeciesSpec[] = [
  {
    id: 0,
    name: 'Zelkova', // 느티나무
    leafTexPath: 'assets/trees/leaf_zelkova.png',
    barkKey: 'zelkova',
    barkTint: 0x9c9082,
    windAmplitude: 0.085,
    flutterAmplitude: 0.032,
    alphaTest: 0.42,
  },
  {
    id: 1,
    name: 'KoreanRedPine', // 조형 소나무 (적송)
    leafTexPath: 'assets/trees/leaf_pine.png',
    barkKey: 'pine',
    barkTint: 0xba6844, // Signature rich warm reddish-terracotta 적송 bark
    windAmplitude: 0.055,
    flutterAmplitude: 0.018,
    alphaTest: 0.40,
  },
  {
    id: 2,
    name: 'Ginkgo', // 은행나무
    leafTexPath: 'assets/trees/leaf_ginkgo.png',
    barkKey: 'broadleaf',
    barkTint: 0x8e8274,
    windAmplitude: 0.095,
    flutterAmplitude: 0.036,
    alphaTest: 0.42,
  },
  {
    id: 3,
    name: 'CherryBlossom', // 왕벚나무
    leafTexPath: 'assets/trees/leaf_cherry.png',
    barkKey: 'broadleaf',
    barkTint: 0x6a4a40, // Rich dark cherry-mahogany bark
    windAmplitude: 0.09,
    flutterAmplitude: 0.036,
    alphaTest: 0.40,
  },
  {
    id: 4,
    name: 'KoreanMaple', // 단풍나무
    leafTexPath: 'assets/trees/leaf_maple.png',
    barkKey: 'zelkova',
    barkTint: 0x887c72,
    windAmplitude: 0.08,
    flutterAmplitude: 0.038,
    alphaTest: 0.40,
  },
  {
    id: 5,
    name: 'Metasequoia', // 메타세쿼이아
    leafTexPath: 'assets/trees/leaf_metasequoia.png',
    barkKey: 'metasequoia',
    barkTint: 0x9e6e52,
    windAmplitude: 0.11,
    flutterAmplitude: 0.028,
    alphaTest: 0.38,
  },
];

interface MeshBuffers {
  pos: number[];
  norm: number[];
  uv: number[];
  col: number[];
  idx: number[];
}

interface LeafVertexMeta {
  lobeCenter: THREE.Vector3;
}

interface TreeVariantGeometry {
  bark: THREE.BufferGeometry;
  foliage: THREE.BufferGeometry;
}

interface TreeSpatialChunk {
  group: THREE.Group;
  box: THREE.Box3;
  barkMeshes: THREE.InstancedMesh[];
  leafMeshes: THREE.InstancedMesh[];
  treeCount: number;
  visible: boolean;
  barkShadow: boolean;
  leafShadow: boolean;
}

const TREE_CHUNK_CULL_DIST = 6000;
const TREE_SHADOW_CULL_DIST = 1400;
const TREE_LEAF_SHADOW_CULL_DIST = 580;
const TREE_UPDATE_MOVE_THRESHOLD_SQ = 2.0 * 2.0;

/** Deterministic PRNG (mulberry32) */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic spatial hash in [0, 1) */
function spatialHash(x: number, z: number, salt: number): number {
  const s = Math.sin(x * 12.9898 + z * 78.233 + salt * 37.719) * 43758.5453123;
  return s - Math.floor(s);
}

function createBuffers(): MeshBuffers {
  return { pos: [], norm: [], uv: [], col: [], idx: [] };
}

function buildGeometryFromBuffers(buf: MeshBuffers, withColor: boolean): THREE.BufferGeometry {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(buf.pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(buf.norm, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(buf.uv, 2));
  if (withColor && buf.col.length > 0) {
    geom.setAttribute('color', new THREE.Float32BufferAttribute(buf.col, 3));
  }
  geom.setIndex(buf.idx);
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

/**
 * Adds a smooth tapered tubular branch along a 3D Catmull-Rom spline using
 * a rotation-minimizing parallel transport frame (zero twist/pinch on vertical or curved limbs!).
 */
function addBranchTube(
  buf: MeshBuffers,
  controlPts: THREE.Vector3[],
  rStart: number,
  rEnd: number,
  lengthSegs: number,
  radialSegs: number,
  rootFlare = false
): THREE.Vector3[] {
  const curve = new THREE.CatmullRomCurve3(controlPts, false, 'centripetal', 0.5);
  const pts: THREE.Vector3[] = [];
  const tangents: THREE.Vector3[] = [];

  for (let i = 0; i <= lengthSegs; i++) {
    const t = i / lengthSegs;
    pts.push(curve.getPoint(t));
    tangents.push(curve.getTangent(t).normalize());
  }

  // Build rotation-minimizing frame along the spline
  const normals: THREE.Vector3[] = [];
  const binormals: THREE.Vector3[] = [];
  const initRef = Math.abs(tangents[0].y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const n0 = new THREE.Vector3().crossVectors(tangents[0], initRef).normalize();
  const b0 = new THREE.Vector3().crossVectors(tangents[0], n0).normalize();
  normals.push(n0);
  binormals.push(b0);

  const qRot = new THREE.Quaternion();
  for (let i = 1; i <= lengthSegs; i++) {
    qRot.setFromUnitVectors(tangents[i - 1], tangents[i]);
    const ni = normals[i - 1].clone().applyQuaternion(qRot).normalize();
    // Re-orthogonalize against tangent
    ni.addScaledVector(tangents[i], -ni.dot(tangents[i])).normalize();
    const bi = new THREE.Vector3().crossVectors(tangents[i], ni).normalize();
    normals.push(ni);
    binormals.push(bi);
  }

  const baseVertex = buf.pos.length / 3;
  let arcLen = 0;
  const avgR = Math.max(0.04, 0.5 * (rStart + rEnd));
  const vTileDenom = Math.max(0.45, Math.PI * 2 * avgR * 1.4);

  for (let i = 0; i <= lengthSegs; i++) {
    const t = i / lengthSegs;
    if (i > 0) arcLen += pts[i].distanceTo(pts[i - 1]);
    let radius = THREE.MathUtils.lerp(rStart, rEnd, Math.pow(t, 0.85));
    // Root buttress flare near ground level for planted realism
    if (rootFlare && t < 0.25) {
      const f = 1.0 - t / 0.25;
      radius *= 1.0 + 0.42 * f * f;
    }

    const p = pts[i];
    const N = normals[i];
    const B = binormals[i];
    const vCoord = arcLen / vTileDenom;

    for (let s = 0; s <= radialSegs; s++) {
      const u = s / radialSegs;
      const phi = u * Math.PI * 2;
      // Subtle organic root fluting at base
      const flute = rootFlare && t < 0.28 ? 1.0 + 0.1 * (1 - t / 0.28) * Math.sin(phi * 5.0) : 1.0;
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);
      const nx = N.x * cosP + B.x * sinP;
      const ny = N.y * cosP + B.y * sinP;
      const nz = N.z * cosP + B.z * sinP;

      buf.pos.push(p.x + nx * radius * flute, p.y + ny * radius * flute, p.z + nz * radius * flute);
      buf.norm.push(nx, ny, nz);
      buf.uv.push(u, vCoord);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < lengthSegs; i++) {
    for (let s = 0; s < radialSegs; s++) {
      const a = baseVertex + i * stride + s;
      const b = baseVertex + (i + 1) * stride + s;
      const c = baseVertex + (i + 1) * stride + (s + 1);
      const d = baseVertex + i * stride + (s + 1);
      buf.idx.push(a, b, d, b, c, d);
    }
  }

  return pts;
}

/**
 * Adds a 3D crossed-pair botanical leaf-cluster sprig centered at `center`,
 * oriented organically along `dir` with width `w` and height `h`.
 * Uses 2 intersecting angled quads (4 triangles) so foliage has rich volume
 * from every viewing angle (street level, oblique fly, and straight overhead!).
 */
function addCrossedLeafSprig(
  buf: MeshBuffers,
  meta: LeafVertexMeta[],
  center: THREE.Vector3,
  lobeCenter: THREE.Vector3,
  dir: THREE.Vector3,
  width: number,
  height: number,
  rollAngle: number,
  crossTilt = 0.22,
  horizontalMode = false
): void {
  const upDir = dir.clone().normalize();
  const ref = Math.abs(upDir.y) < 0.92 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const right0 = new THREE.Vector3().crossVectors(ref, upDir).normalize();
  const fwd0 = new THREE.Vector3().crossVectors(upDir, right0).normalize();

  // Apply random roll around growth axis
  const cr = Math.cos(rollAngle);
  const sr = Math.sin(rollAngle);
  const right = right0.clone().multiplyScalar(cr).addScaledVector(fwd0, sr).normalize();
  const fwd = fwd0.clone().multiplyScalar(cr).addScaledVector(right0, -sr).normalize();

  const hw = width * 0.5;
  const hh = height * 0.5;

  // Card 1 & Card 2 configurations
  const cards: Array<{ uAxis: THREE.Vector3; vAxis: THREE.Vector3; offset: THREE.Vector3 }> = [];

  if (horizontalMode) {
    // Cloud-pruned pine / layered maple pad: broad horizontal domed card + tilted cross card!
    const tiltA = right.clone().multiplyScalar(Math.cos(crossTilt)).addScaledVector(upDir, Math.sin(crossTilt)).normalize();
    const tiltB = fwd.clone().multiplyScalar(Math.cos(-crossTilt * 0.8)).addScaledVector(upDir, Math.sin(-crossTilt * 0.8)).normalize();
    cards.push({ uAxis: tiltA, vAxis: tiltB, offset: new THREE.Vector3(0, 0.04 * height, 0) });

    // Intersecting angled canopy card so side/street views also see rich thick needle volume!
    const sideV = upDir.clone().multiplyScalar(0.76).addScaledVector(fwd, 0.65).normalize();
    cards.push({ uAxis: right, vAxis: sideV, offset: new THREE.Vector3(0, -0.05 * height, 0) });
  } else {
    // Broadleaf / conifer crossed 3D botanical sprig: two intersecting V-tilted cards (~80 deg apart)
    const v1 = upDir.clone().addScaledVector(fwd, crossTilt).normalize();
    const v2 = upDir.clone().addScaledVector(right, -crossTilt).normalize();
    cards.push({ uAxis: right, vAxis: v1, offset: new THREE.Vector3(0, 0, 0) });
    cards.push({ uAxis: fwd, vAxis: v2, offset: new THREE.Vector3(0, 0.03 * height, 0) });
  }

  const tmp = new THREE.Vector3();
  for (const card of cards) {
    const baseIdx = buf.pos.length / 3;
    const corners: Array<[number, number, number, number]> = [
      [-hw, -hh, 0, 0],
      [hw, -hh, 1, 0],
      [hw, hh, 1, 1],
      [-hw, hh, 0, 1],
    ];
    for (const [cu, cv, tu, tv] of corners) {
      tmp
        .copy(center)
        .add(card.offset)
        .addScaledVector(card.uAxis, cu)
        .addScaledVector(card.vAxis, cv);
      buf.pos.push(tmp.x, tmp.y, tmp.z);
      buf.norm.push(0, 1, 0); // Replaced in finalizeCanopyNormalsAndAO
      buf.uv.push(tu, tv);
      buf.col.push(1, 1, 1); // Replaced in finalizeCanopyNormalsAndAO
      meta.push({ lobeCenter });
    }
    buf.idx.push(baseIdx, baseIdx + 1, baseIdx + 2, baseIdx, baseIdx + 2, baseIdx + 3);
  }
}

/**
 * Replaces flat card normals with smooth radial-outward spherical canopy normals
 * (blending macro crown normal + sub-lobe cloud normal + sky lift) and bakes
 * volumetric canopy ambient occlusion into vertex colors!
 */
function finalizeCanopyNormalsAndAO(
  buf: MeshBuffers,
  meta: LeafVertexMeta[],
  crownCenter: THREE.Vector3,
  crownRadii: THREE.Vector3
): void {
  const count = buf.pos.length / 3;
  if (count === 0) return;

  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const y = buf.pos[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanY = Math.max(0.5, maxY - minY);

  const p = new THREE.Vector3();
  const nMacro = new THREE.Vector3();
  const nLobe = new THREE.Vector3();
  const nFinal = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    p.set(buf.pos[i * 3], buf.pos[i * 3 + 1], buf.pos[i * 3 + 2]);

    nMacro.set(
      (p.x - crownCenter.x) / Math.max(0.5, crownRadii.x),
      (p.y - crownCenter.y) / Math.max(0.5, crownRadii.y),
      (p.z - crownCenter.z) / Math.max(0.5, crownRadii.z)
    );
    const distNorm = nMacro.length();
    if (distNorm > 1e-4) nMacro.divideScalar(distNorm);
    else nMacro.set(0, 1, 0);

    nLobe.subVectors(p, meta[i].lobeCenter);
    if (nLobe.lengthSq() > 1e-5) nLobe.normalize();
    else nLobe.copy(nMacro);

    // Smooth volumetric canopy lighting normal with soft sky lift
    nFinal
      .copy(nMacro)
      .multiplyScalar(0.58)
      .addScaledVector(nLobe, 0.28)
      .add(new THREE.Vector3(0, 0.36, 0))
      .normalize();

    buf.norm[i * 3] = nFinal.x;
    buf.norm[i * 3 + 1] = nFinal.y;
    buf.norm[i * 3 + 2] = nFinal.z;

    // Baked volumetric canopy AO + warm sunlit top / cool shadowed core bias
    const heightNorm = THREE.MathUtils.clamp((p.y - minY) / spanY, 0, 1);
    const radialAO = THREE.MathUtils.clamp(distNorm, 0, 1.15);
    const ao = THREE.MathUtils.clamp(0.46 + 0.30 * radialAO + 0.28 * heightNorm, 0.44, 1.06);

    const sunWarmth = heightNorm * 0.5 + Math.min(1, radialAO) * 0.5;
    buf.col[i * 3] = ao * THREE.MathUtils.lerp(0.93, 1.04, sunWarmth);
    buf.col[i * 3 + 1] = ao * THREE.MathUtils.lerp(0.98, 1.02, sunWarmth);
    buf.col[i * 3 + 2] = ao * THREE.MathUtils.lerp(1.04, 0.95, sunWarmth);
  }
}

// ============================================================================
// SPECIES 0: ZELKOVA (느티나무) — Multi-forked spreading vase trunk & lush dome
// ============================================================================
function buildZelkovaVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(1001 + variantIdx * 97);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 7.0 + variantIdx * 0.55 + rng() * 0.45;
  const forkY = 2.0 + rng() * 0.45;
  const leanX = (rng() - 0.5) * 0.28;
  const leanZ = (rng() - 0.5) * 0.28;

  // Main sturdy trunk anchored -0.45m below ground
  const trunkTop = new THREE.Vector3(leanX, forkY, leanZ);
  addBranchTube(
    bark,
    [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(leanX * 0.3, forkY * 0.45, leanZ * 0.3),
      trunkTop,
    ],
    0.24,
    0.16,
    4,
    6,
    true
  );

  // 4-5 primary vase-shaped spreading boughs + secondary sub-limbs
  const boughCount = 4 + (variantIdx % 2);
  const baseYaw = rng() * Math.PI * 2;
  const lobes: Array<{ center: THREE.Vector3; radius: number }> = [];

  for (let i = 0; i < boughCount; i++) {
    const az = baseYaw + (i / boughCount) * Math.PI * 2 + (rng() - 0.5) * 0.42;
    const spread = 1.45 + rng() * 0.55;
    const boughTopY = totalH - 1.35 + (rng() - 0.5) * 0.65;
    const ca = Math.cos(az);
    const sa = Math.sin(az);

    const mid = new THREE.Vector3(
      trunkTop.x + ca * spread * 0.48,
      THREE.MathUtils.lerp(forkY, boughTopY, 0.56),
      trunkTop.z + sa * spread * 0.48
    );
    const tip = new THREE.Vector3(
      trunkTop.x + ca * spread,
      boughTopY,
      trunkTop.z + sa * spread
    );

    addBranchTube(bark, [trunkTop.clone().add(new THREE.Vector3(0, -0.1, 0)), mid, tip], 0.12, 0.042, 4, 5);
    lobes.push({ center: tip.clone().add(new THREE.Vector3(0, 0.38, 0)), radius: 1.15 + rng() * 0.25 });

    // 2 secondary limbs per primary bough
    for (let s = 0; s < 2; s++) {
      const subAz = az + (s === 0 ? -0.58 : 0.58) + (rng() - 0.5) * 0.25;
      const subSpread = 0.68 + rng() * 0.36;
      const subOrigin = mid.clone().lerp(tip, 0.35 + s * 0.28);
      const subTip = new THREE.Vector3(
        subOrigin.x + Math.cos(subAz) * subSpread,
        subOrigin.y + 0.72 + rng() * 0.58,
        subOrigin.z + Math.sin(subAz) * subSpread
      );
      addBranchTube(bark, [subOrigin, subOrigin.clone().lerp(subTip, 0.5).add(new THREE.Vector3(0, 0.16, 0)), subTip], 0.065, 0.024, 2, 4);
      lobes.push({ center: subTip.clone().add(new THREE.Vector3(0, 0.2, 0)), radius: 0.95 + rng() * 0.22 });
    }
  }

  // Central upper crown leader lobe for lush umbrella dome silhouette
  const apexCenter = new THREE.Vector3(leanX * 0.7, totalH - 0.72, leanZ * 0.7);
  addBranchTube(
    bark,
    [trunkTop, new THREE.Vector3(leanX * 0.8, forkY + 1.8, leanZ * 0.8), apexCenter.clone().add(new THREE.Vector3(0, -0.4, 0))],
    0.10,
    0.032,
    3,
    4
  );
  lobes.push({ center: apexCenter, radius: 1.35 });

  // Populate lush overlapping botanical leaf-cluster sprigs around each branch lobe
  const crownCenter = new THREE.Vector3(leanX * 0.7, totalH * 0.65, leanZ * 0.7);
  for (const lobe of lobes) {
    const sprigCount = lobe.radius > 1.12 ? 4 : 3;
    for (let k = 0; k < sprigCount; k++) {
      const a = rng() * Math.PI * 2;
      const el = (rng() - 0.25) * 0.85;
      const dist = lobe.radius * (0.24 + rng() * 0.38);
      const pos = new THREE.Vector3(
        lobe.center.x + Math.cos(a) * Math.cos(el) * dist,
        lobe.center.y + Math.sin(el) * dist * 0.72,
        lobe.center.z + Math.sin(a) * Math.cos(el) * dist
      );
      const dir = pos.clone().sub(crownCenter).add(new THREE.Vector3(0, 1.4, 0)).normalize();
      const size = 1.32 + rng() * 0.42;
      addCrossedLeafSprig(foliage, meta, pos, lobe.center, dir, size, size * 0.94, rng() * Math.PI * 2, 0.24, false);
    }
  }

  // Top horizontal umbrella cap sprigs for dense aerial overview fullness + inner core volume
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2 + rng() * 0.4;
    const r = k === 0 ? 0.25 : 0.95 + rng() * 0.55;
    const pos = new THREE.Vector3(
      crownCenter.x + Math.cos(a) * r,
      totalH - 0.5 - (k === 0 ? -0.35 : rng() * 0.45),
      crownCenter.z + Math.sin(a) * r
    );
    addCrossedLeafSprig(foliage, meta, pos, apexCenter, new THREE.Vector3(0, 1, 0), 1.65, 1.55, rng() * Math.PI * 2, 0.22, true);
  }
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * Math.PI * 2 + rng() * 0.5;
    const pos = new THREE.Vector3(
      crownCenter.x + Math.cos(a) * 0.68,
      forkY + 1.45 + rng() * 0.9,
      crownCenter.z + Math.sin(a) * 0.68
    );
    addCrossedLeafSprig(foliage, meta, pos, crownCenter, new THREE.Vector3(Math.cos(a) * 0.3, 1, Math.sin(a) * 0.3), 1.55, 1.45, rng() * Math.PI * 2, 0.26, false);
  }

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(2.4, 2.2, 2.4));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

// ============================================================================
// SPECIES 1: KOREAN RED PINE / 조형 소나무 (적송) — Sinuous reddish trunk & cloud pads!
// ============================================================================
function buildKoreanPineVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(2002 + variantIdx * 113);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 5.4 + variantIdx * 0.45 + rng() * 0.4;
  const leanDir = rng() * Math.PI * 2;
  const cx = Math.cos(leanDir);
  const cz = Math.sin(leanDir);
  const px = -cz;
  const pz = cx;

  // Signature S-curved sinuous 적송 main trunk
  const bend1 = 0.65 + rng() * 0.35;
  const bend2 = -0.25 + rng() * 0.45;
  const trunkPts = [
    new THREE.Vector3(0, -0.45, 0),
    new THREE.Vector3(cx * bend1 * 0.5, totalH * 0.25, cz * bend1 * 0.5),
    new THREE.Vector3(cx * bend1 + px * 0.22, totalH * 0.54, cz * bend1 + pz * 0.22),
    new THREE.Vector3(cx * (bend1 * 0.6 + bend2) - px * 0.15, totalH * 0.80, cz * (bend1 * 0.6 + bend2) - pz * 0.15),
    new THREE.Vector3(cx * (bend1 * 0.45 + bend2 * 0.5), totalH * 0.94, cz * (bend1 * 0.45 + bend2 * 0.5)),
  ];
  const sampledTrunk = addBranchTube(bark, trunkPts, 0.23, 0.06, 6, 6, true);

  const pads: Array<{ center: THREE.Vector3; rx: number; ry: number }> = [];

  // Variant 2 features iconic Korean twin-trunk (쌍간형) sculpted pine!
  if (variantIdx === 2) {
    const sDir = leanDir + Math.PI * 0.72;
    const scx = Math.cos(sDir);
    const scz = Math.sin(sDir);
    const subTip = new THREE.Vector3(scx * 1.15, totalH * 0.72, scz * 1.15);
    addBranchTube(
      bark,
      [
        new THREE.Vector3(0, 0.15, 0),
        new THREE.Vector3(scx * 0.6, totalH * 0.36, scz * 0.6),
        subTip,
      ],
      0.15,
      0.048,
      5,
      5
    );
    pads.push({ center: subTip.clone().add(new THREE.Vector3(0, 0.22, 0)), rx: 1.12, ry: 0.48 });
  }

  // 4-5 sweeping horizontal gnarled cloud-pruned pine limbs at tiered elevations
  const limbCount = 4 + (variantIdx === 1 ? 1 : 0);
  for (let i = 0; i < limbCount; i++) {
    const hFrac = 0.44 + (i / limbCount) * 0.44;
    const idx = Math.min(sampledTrunk.length - 1, Math.floor(hFrac * (sampledTrunk.length - 1)));
    const origin = sampledTrunk[idx];
    const az = leanDir + i * 2.15 + (rng() - 0.5) * 0.5;
    const reach = (1.42 - hFrac * 0.38) + rng() * 0.42;
    const ca = Math.cos(az);
    const sa = Math.sin(az);

    // Classic horizontal dip then graceful upturn at cloud-pad tip!
    const mid = new THREE.Vector3(
      origin.x + ca * reach * 0.52,
      origin.y - 0.10 + rng() * 0.22,
      origin.z + sa * reach * 0.52
    );
    const tip = new THREE.Vector3(
      origin.x + ca * reach,
      origin.y + 0.16 + rng() * 0.28,
      origin.z + sa * reach
    );
    addBranchTube(bark, [origin, mid, tip], 0.088 - hFrac * 0.026, 0.032, 3, 5);
    pads.push({ center: tip.clone().add(new THREE.Vector3(0, 0.22, 0)), rx: 1.02 + rng() * 0.28, ry: 0.46 });

    // Optional smaller side sub-pad on lower wide limbs
    if (i < 2) {
      const sAz = az + (i % 2 === 0 ? 0.75 : -0.75);
      const sTip = new THREE.Vector3(
        mid.x + Math.cos(sAz) * 0.72,
        mid.y + 0.24,
        mid.z + Math.sin(sAz) * 0.72
      );
      addBranchTube(bark, [mid, sTip], 0.05, 0.022, 2, 4);
      pads.push({ center: sTip.clone().add(new THREE.Vector3(0, 0.2, 0)), rx: 0.82, ry: 0.4 });
    }
  }

  // Crown apex cloud pad
  const apex = sampledTrunk[sampledTrunk.length - 1].clone().add(new THREE.Vector3(0, 0.24, 0));
  pads.push({ center: apex, rx: 1.28, ry: 0.52 });

  // Build velvety layered horizontal pine-needle cloud pads!
  const crownCenter = new THREE.Vector3(cx * bend1 * 0.4, totalH * 0.68, cz * bend1 * 0.4);
  for (const pad of pads) {
    // Center domed cloud cap
    addCrossedLeafSprig(
      foliage,
      meta,
      pad.center.clone().add(new THREE.Vector3(0, 0.1, 0)),
      pad.center,
      new THREE.Vector3(0, 1, 0),
      pad.rx * 1.42,
      pad.rx * 1.32,
      rng() * Math.PI * 2,
      0.26,
      true
    );
    // 4-5 overlapping peripheral needle rosette sprigs forming the flattened sculpted cloud pad!
    const ringCount = pad.rx > 1.08 ? 5 : 4;
    for (let k = 0; k < ringCount; k++) {
      const a = (k / ringCount) * Math.PI * 2 + rng() * 0.4;
      const dist = pad.rx * (0.42 + rng() * 0.22);
      const pos = new THREE.Vector3(
        pad.center.x + Math.cos(a) * dist,
        pad.center.y - 0.05 + (rng() - 0.5) * 0.2,
        pad.center.z + Math.sin(a) * dist
      );
      const dir = new THREE.Vector3(Math.cos(a) * 0.35, 1.0, Math.sin(a) * 0.35).normalize();
      const w = pad.rx * (0.94 + rng() * 0.24);
      addCrossedLeafSprig(foliage, meta, pos, pad.center, dir, w, w * 0.88, rng() * Math.PI * 2, 0.32, true);
    }
  }

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(2.3, 1.7, 2.3));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

// ============================================================================
// SPECIES 2: GINKGO (은행나무) — Tall upright pyramidal Korean boulevard tree
// ============================================================================
function buildGinkgoVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(3003 + variantIdx * 127);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 8.0 + variantIdx * 0.65 + rng() * 0.45;
  const swayX = (rng() - 0.5) * 0.22;
  const swayZ = (rng() - 0.5) * 0.22;

  // Tall straight central leader trunk
  const trunkPts = [
    new THREE.Vector3(0, -0.45, 0),
    new THREE.Vector3(swayX * 0.4, totalH * 0.32, swayZ * 0.4),
    new THREE.Vector3(swayX, totalH * 0.68, swayZ),
    new THREE.Vector3(swayX * 0.7, totalH * 0.92, swayZ * 0.7),
  ];
  const sampled = addBranchTube(bark, trunkPts, 0.22, 0.04, 6, 6, true);

  // Ascending tiered branches forming an upright pyramidal silhouette
  const crownCenter = new THREE.Vector3(swayX * 0.6, totalH * 0.60, swayZ * 0.6);
  const tiers = 4;
  for (let tier = 0; tier < tiers; tier++) {
    const tFrac = tier / (tiers - 1); // 0 bottom .. 1 top
    const hFrac = 0.28 + tFrac * 0.52;
    const idx = Math.min(sampled.length - 1, Math.floor(hFrac * (sampled.length - 1)));
    const origin = sampled[idx];
    const branchCount = tier === 0 ? 4 : tier === 1 ? 4 : tier === 2 ? 3 : 3;
    const maxR = THREE.MathUtils.lerp(1.48, 0.65, Math.pow(tFrac, 0.85));

    for (let b = 0; b < branchCount; b++) {
      const az = tier * 1.15 + (b / branchCount) * Math.PI * 2 + (rng() - 0.5) * 0.35;
      const reach = maxR * (0.82 + rng() * 0.3);
      const rise = 0.85 + (1 - tFrac) * 0.55 + rng() * 0.3;
      const ca = Math.cos(az);
      const sa = Math.sin(az);

      const mid = new THREE.Vector3(origin.x + ca * reach * 0.5, origin.y + rise * 0.45, origin.z + sa * reach * 0.5);
      const tip = new THREE.Vector3(origin.x + ca * reach, origin.y + rise, origin.z + sa * reach);
      addBranchTube(bark, [origin, mid, tip], 0.075 * (1 - tFrac * 0.45), 0.022, 2, 4);

      const lobeC = tip.clone().add(new THREE.Vector3(0, 0.2, 0));
      // 2-3 ascending fan-leaf sprigs per branch
      const nSprigs = tier < 2 ? 3 : 2;
      for (let k = 0; k < nSprigs; k++) {
        const along = 0.45 + (k / Math.max(1, nSprigs - 1)) * 0.55;
        const pos = origin.clone().lerp(tip, Math.min(1.06, along));
        pos.x += (rng() - 0.5) * 0.42;
        pos.y += (rng() - 0.3) * 0.4;
        pos.z += (rng() - 0.5) * 0.42;
        const size = THREE.MathUtils.lerp(1.28, 0.96, tFrac) * (0.9 + rng() * 0.24);
        const dir = pos.clone().sub(crownCenter).add(new THREE.Vector3(0, 1.6, 0)).normalize();
        addCrossedLeafSprig(foliage, meta, pos, lobeC, dir, size, size * 1.06, rng() * Math.PI * 2, 0.24, false);
      }
    }
  }

  // Crisp pyramidal crown spire sprigs
  const apex = new THREE.Vector3(swayX * 0.7, totalH - 0.32, swayZ * 0.7);
  for (let k = 0; k < 3; k++) {
    const pos = apex.clone().add(new THREE.Vector3((rng() - 0.5) * 0.38, -k * 0.45, (rng() - 0.5) * 0.38));
    addCrossedLeafSprig(foliage, meta, pos, apex, new THREE.Vector3(0, 1, 0), 1.15, 1.35, rng() * Math.PI * 2, 0.22, false);
  }

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(1.85, 3.0, 1.85));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

// ============================================================================
// SPECIES 3: CHERRY BLOSSOM / 왕벚나무 — Full volumetric multi-layered billowing blossom dome
// ============================================================================
function buildCherryVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(4004 + variantIdx * 139);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 5.9 + variantIdx * 0.45 + rng() * 0.35;
  const forkY = 1.5 + rng() * 0.25;
  const leanX = (rng() - 0.5) * 0.22;
  const leanZ = (rng() - 0.5) * 0.22;

  const trunkTop = new THREE.Vector3(leanX, forkY, leanZ);
  addBranchTube(
    bark,
    [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(leanX * 0.4, forkY * 0.5, leanZ * 0.4),
      trunkTop,
    ],
    0.27,
    0.18,
    4,
    6,
    true
  );

  // 5 wide gracefully arching cherry limbs reaching outward & gently drooping
  const limbCount = 5;
  const baseYaw = rng() * Math.PI * 2;
  const crownCenter = new THREE.Vector3(leanX * 0.45, totalH * 0.62, leanZ * 0.45);
  const lobes: Array<{ center: THREE.Vector3; radius: number; sprigs: number }> = [];

  for (let i = 0; i < limbCount; i++) {
    const az = baseYaw + (i / limbCount) * Math.PI * 2 + (rng() - 0.5) * 0.36;
    const spread = 1.6 + rng() * 0.48;
    const archPeakY = totalH - 1.35 + (rng() - 0.5) * 0.45;
    const ca = Math.cos(az);
    const sa = Math.sin(az);

    const mid = new THREE.Vector3(trunkTop.x + ca * spread * 0.55, archPeakY, trunkTop.z + sa * spread * 0.55);
    // Graceful drooping outer cherry bough tip (lower skirt volume!)
    const tip = new THREE.Vector3(trunkTop.x + ca * spread, archPeakY - 0.68 + rng() * 0.28, trunkTop.z + sa * spread);
    addBranchTube(bark, [trunkTop.clone().add(new THREE.Vector3(0, -0.08, 0)), mid, tip], 0.115, 0.036, 4, 5);

    // Lower drooping outer bough lobe (fills out side profile from y ~ 2.4m..4.0m!)
    lobes.push({ center: tip.clone().add(new THREE.Vector3(0, 0.08, 0)), radius: 1.05, sprigs: 3 });
    // Mid-height billowing bough lobe
    lobes.push({ center: mid.clone().add(new THREE.Vector3(0, 0.32, 0)), radius: 1.15, sprigs: 3 });

    // Ascending upper secondary arch for full rounded dome crown (not a flat pancake!)
    const upTip = new THREE.Vector3(
      mid.x * 0.72 + trunkTop.x * 0.28 + ca * 0.35,
      totalH - 0.65 + (rng() - 0.5) * 0.35,
      mid.z * 0.72 + trunkTop.z * 0.28 + sa * 0.35
    );
    addBranchTube(bark, [mid.clone().lerp(trunkTop, 0.3), upTip], 0.072, 0.026, 2, 4);
    lobes.push({ center: upTip.clone().add(new THREE.Vector3(0, 0.12, 0)), radius: 1.12, sprigs: 3 });
  }

  // Central inner-crown core + lush rounded dome apex
  const innerCore = new THREE.Vector3(leanX * 0.5, forkY + 1.55, leanZ * 0.5);
  const apex = new THREE.Vector3(leanX * 0.55, totalH - 0.35, leanZ * 0.55);
  addBranchTube(bark, [trunkTop, innerCore, apex.clone().add(new THREE.Vector3(0, -0.5, 0))], 0.10, 0.032, 2, 4);
  lobes.push({ center: innerCore, radius: 1.25, sprigs: 4 });
  lobes.push({ center: apex, radius: 1.32, sprigs: 5 });

  // Populate rich volumetric 3D crossed cherry foliage + blossom clusters
  for (const lobe of lobes) {
    for (let k = 0; k < lobe.sprigs; k++) {
      const a = (k / lobe.sprigs) * Math.PI * 2 + rng() * 0.65;
      const el = (rng() - 0.35) * 1.15;
      const r = lobe.radius * (0.2 + rng() * 0.48);
      const pos = new THREE.Vector3(
        lobe.center.x + Math.cos(a) * Math.cos(el) * r,
        lobe.center.y + Math.sin(el) * r * 0.85,
        lobe.center.z + Math.sin(a) * Math.cos(el) * r
      );
      const dir = pos.clone().sub(crownCenter).add(new THREE.Vector3(0, 1.15, 0)).normalize();
      const sz = 1.48 + rng() * 0.44;
      // Mostly upright 3D crossed sprigs (not flat horizontal pancakes!) for lush rounded height!
      addCrossedLeafSprig(foliage, meta, pos, lobe.center, dir, sz, sz * 1.02, rng() * Math.PI * 2, 0.26, false);
    }
  }

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(2.5, 2.2, 2.5));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

// ============================================================================
// SPECIES 4: KOREAN MAPLE / 단풍나무 — Multi-stem sculptural trunk & lacy crimson tiers
// ============================================================================
function buildMapleVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(5005 + variantIdx * 151);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 4.6 + variantIdx * 0.4 + rng() * 0.35;
  const stemCount = 2 + (variantIdx % 2); // Graceful 2-3 stem 다간형 courtyard maple!
  const baseYaw = rng() * Math.PI * 2;
  const crownCenter = new THREE.Vector3(0, totalH * 0.64, 0);
  const pads: Array<{ center: THREE.Vector3; radius: number }> = [];

  // Shared root crown collar
  addBranchTube(
    bark,
    [new THREE.Vector3(0, -0.45, 0), new THREE.Vector3(0, 0.35, 0)],
    0.20,
    0.16,
    2,
    6,
    true
  );

  for (let s = 0; s < stemCount; s++) {
    const az = baseYaw + (s / stemCount) * Math.PI * 2 + (rng() - 0.5) * 0.4;
    const ca = Math.cos(az);
    const sa = Math.sin(az);
    const stemH = totalH * (0.78 + rng() * 0.2);
    const spread = 0.85 + rng() * 0.4;

    const p1 = new THREE.Vector3(ca * spread * 0.35, stemH * 0.42, sa * spread * 0.35);
    const p2 = new THREE.Vector3(ca * spread * 0.78, stemH * 0.78, sa * spread * 0.78);
    const p3 = new THREE.Vector3(ca * spread, stemH, sa * spread);
    addBranchTube(bark, [new THREE.Vector3(0, 0.15, 0), p1, p2, p3], 0.095, 0.028, 4, 5);
    pads.push({ center: p3.clone().add(new THREE.Vector3(0, 0.14, 0)), radius: 1.02 });

    // 2 horizontal lacy maple side-boughs per stem
    for (let b = 0; b < 2; b++) {
      const bAz = az + (b === 0 ? -0.78 : 0.78) + (rng() - 0.5) * 0.3;
      const bOrig = b === 0 ? p1.clone().lerp(p2, 0.55) : p2;
      const bLen = 0.82 + rng() * 0.38;
      const bTip = new THREE.Vector3(
        bOrig.x + Math.cos(bAz) * bLen,
        bOrig.y + 0.22 + rng() * 0.3,
        bOrig.z + Math.sin(bAz) * bLen
      );
      addBranchTube(bark, [bOrig, bTip], 0.05, 0.018, 2, 4);
      pads.push({ center: bTip.clone().add(new THREE.Vector3(0, 0.12, 0)), radius: 0.9 });
    }
  }

  // Central crown cap
  pads.push({ center: new THREE.Vector3(0, totalH * 0.88, 0), radius: 1.12 });

  // Layered lacy horizontal maple foliage fans
  for (const pad of pads) {
    const count = 4;
    for (let k = 0; k < count; k++) {
      const a = (k / count) * Math.PI * 2 + rng() * 0.5;
      const dist = k === 0 ? 0.12 : pad.radius * (0.38 + rng() * 0.28);
      const pos = new THREE.Vector3(
        pad.center.x + Math.cos(a) * dist,
        pad.center.y + (rng() - 0.45) * 0.32,
        pad.center.z + Math.sin(a) * dist
      );
      const dir = new THREE.Vector3(Math.cos(a) * 0.3, 1.0, Math.sin(a) * 0.3).normalize();
      const sz = 1.12 + rng() * 0.32;
      addCrossedLeafSprig(foliage, meta, pos, pad.center, dir, sz, sz * 0.9, rng() * Math.PI * 2, 0.28, true);
    }
  }

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(2.0, 1.6, 2.0));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

// ============================================================================
// SPECIES 5: METASEQUOIA / 메타세쿼이아 — Dense lush conical feathery streamside spire!
// ============================================================================
function buildMetasequoiaVariant(variantIdx: number): TreeVariantGeometry {
  const rng = createRng(6006 + variantIdx * 167);
  const bark = createBuffers();
  const foliage = createBuffers();
  const meta: LeafVertexMeta[] = [];

  const totalH = 9.6 + variantIdx * 0.75 + rng() * 0.5;
  const swayX = (rng() - 0.5) * 0.14;
  const swayZ = (rng() - 0.5) * 0.14;

  // Noble straight fluted-buttress conical trunk
  const trunkPts = [
    new THREE.Vector3(0, -0.45, 0),
    new THREE.Vector3(swayX * 0.3, totalH * 0.3, swayZ * 0.3),
    new THREE.Vector3(swayX * 0.8, totalH * 0.65, swayZ * 0.8),
    new THREE.Vector3(swayX * 0.6, totalH * 0.96, swayZ * 0.6),
  ];
  const sampled = addBranchTube(bark, trunkPts, 0.30, 0.035, 7, 6, true);

  const crownCenter = new THREE.Vector3(swayX * 0.5, totalH * 0.52, swayZ * 0.5);

  // 11 densely overlapping conical tiers from y ~ 1.65m all the way to the pointed spire top (ZERO bare pole gaps!)
  const tiers = 11;
  for (let t = 0; t < tiers; t++) {
    const u = t / (tiers - 1); // 0 bottom .. 1 near apex
    const hFrac = 0.17 + u * 0.78;
    const fIdx = hFrac * (sampled.length - 1);
    const i0 = Math.min(sampled.length - 2, Math.floor(fIdx));
    const origin = sampled[i0].clone().lerp(sampled[i0 + 1], fIdx - i0);

    // Classic graceful Dawn Redwood conical taper: full bottom skirt tapering smoothly to sharp spire!
    const tierRadius = THREE.MathUtils.lerp(2.05, 0.34, Math.pow(u, 0.92));
    const whorlCount = u < 0.45 ? 6 : u < 0.75 ? 5 : 4;

    // Inner core foliage wrap right around the trunk so no bare pole gaps ever show through!
    const coreSz = THREE.MathUtils.lerp(1.85, 0.82, u);
    addCrossedLeafSprig(
      foliage,
      meta,
      origin.clone().add(new THREE.Vector3((rng() - 0.5) * 0.18, 0.1, (rng() - 0.5) * 0.18)),
      origin,
      new THREE.Vector3(0, 1, 0),
      coreSz,
      coreSz * 1.12,
      rng() * Math.PI * 2,
      0.22,
      false
    );

    for (let b = 0; b < whorlCount; b++) {
      const az = t * 1.18 + (b / whorlCount) * Math.PI * 2 + (rng() - 0.5) * 0.24;
      const ca = Math.cos(az);
      const sa = Math.sin(az);
      const reach = tierRadius * (0.86 + rng() * 0.24);
      const yOff = THREE.MathUtils.lerp(-0.22, 0.35, u);
      const tip = new THREE.Vector3(origin.x + ca * reach, origin.y + yOff, origin.z + sa * reach);

      // Structural branch limbs on lower/mid whorls
      if (u < 0.65 && t % 2 === 0) {
        addBranchTube(bark, [origin, origin.clone().lerp(tip, 0.55).add(new THREE.Vector3(0, -0.06, 0)), tip], 0.062 * (1 - u * 0.5), 0.018, 2, 4);
      }

      const lobeC = tip.clone();
      const midPos = origin.clone().lerp(tip, 0.62);
      midPos.y += (rng() - 0.45) * 0.25;
      const sz = THREE.MathUtils.lerp(1.78, 0.78, u) * (0.9 + rng() * 0.2);
      // Upright-angled 3D crossed fronds give lush full conical volume from BOTH eye-level & overview!
      const dir = new THREE.Vector3(ca * 0.42, 0.92, sa * 0.42).normalize();
      addCrossedLeafSprig(foliage, meta, midPos, lobeC, dir, sz, sz * 1.06, rng() * Math.PI * 2, 0.26, false);
    }
  }

  // Crisp feathery spire crown tip
  const spire = new THREE.Vector3(swayX * 0.6, totalH - 0.12, swayZ * 0.6);
  addCrossedLeafSprig(foliage, meta, spire, spire, new THREE.Vector3(0, 1, 0), 0.85, 1.35, rng() * Math.PI * 2, 0.18, false);
  addCrossedLeafSprig(foliage, meta, spire.clone().add(new THREE.Vector3(0, -0.55, 0)), spire, new THREE.Vector3(0, 1, 0), 1.05, 1.25, rng() * Math.PI * 2, 0.22, false);

  finalizeCanopyNormalsAndAO(foliage, meta, crownCenter, new THREE.Vector3(2.2, 4.4, 2.2));
  return {
    bark: buildGeometryFromBuffers(bark, false),
    foliage: buildGeometryFromBuffers(foliage, true),
  };
}

function buildVariantGeometry(species: number, variantIdx: number): TreeVariantGeometry {
  switch (species) {
    case 0:
      return buildZelkovaVariant(variantIdx);
    case 1:
      return buildKoreanPineVariant(variantIdx);
    case 2:
      return buildGinkgoVariant(variantIdx);
    case 3:
      return buildCherryVariant(variantIdx);
    case 4:
      return buildMapleVariant(variantIdx);
    case 5:
      return buildMetasequoiaVariant(variantIdx);
    default:
      return buildZelkovaVariant(variantIdx);
  }
}

/**
 * Per-instance linear-space botanical tint multiplier!
 * Calibrated in linear space (< 0.80) with refined natural Korean sage-emerald/olive harmony
 * so sunlit foliage blends seamlessly with Namsan-grade warm-sun/cool-sky lighting & SSAO.
 */
function computeSpeciesInstanceColor(species: number, h1: number, h2: number, out: THREE.Color): void {
  switch (species) {
    case 0: {
      // 느티나무 Zelkova: natural Korean sage-emerald to warm sunlit olive-green (~14% softer saturation)
      const r = THREE.MathUtils.lerp(0.56, 0.70, h1);
      const g = THREE.MathUtils.lerp(0.60, 0.72, h2);
      const b = THREE.MathUtils.lerp(0.52, 0.62, 1 - h1 * 0.5);
      out.setRGB(r, g, b);
      break;
    }
    case 1: {
      // 조형 소나무 Korean Red Pine: velvety natural forest evergreen
      const r = THREE.MathUtils.lerp(0.49, 0.62, h1);
      const g = THREE.MathUtils.lerp(0.55, 0.66, h2);
      const b = THREE.MathUtils.lerp(0.51, 0.61, h1 * 0.5 + 0.3);
      out.setRGB(r, g, b);
      break;
    }
    case 2: {
      // 은행나무 Ginkgo: natural sunlit olive-chartreuse to warm Korean autumn gold!
      if (h1 > 0.52) {
        const t = (h1 - 0.52) / 0.48;
        out.setRGB(
          THREE.MathUtils.lerp(0.68, 0.80, t),
          THREE.MathUtils.lerp(0.64, 0.69, h2),
          THREE.MathUtils.lerp(0.48, 0.34, t)
        );
      } else {
        out.setRGB(
          THREE.MathUtils.lerp(0.56, 0.68, h1 / 0.52),
          THREE.MathUtils.lerp(0.62, 0.70, h2),
          THREE.MathUtils.lerp(0.54, 0.48, h1 / 0.52)
        );
      }
      break;
    }
    case 3: {
      // 왕벚나무 Cherry Blossom: soft rose-blush & refined spring sage-green (strictly < 0.72 linear!)
      if (h1 < 0.45) {
        out.setRGB(
          THREE.MathUtils.lerp(0.65, 0.73, h2),
          THREE.MathUtils.lerp(0.56, 0.63, h2),
          THREE.MathUtils.lerp(0.59, 0.66, h2)
        );
      } else {
        out.setRGB(
          THREE.MathUtils.lerp(0.58, 0.67, h2),
          THREE.MathUtils.lerp(0.61, 0.68, h2),
          THREE.MathUtils.lerp(0.55, 0.63, h2)
        );
      }
      break;
    }
    case 4: {
      // 단풍나무 Korean Maple: refined crimson, warm vermilion, and muted amber-gold
      const r = THREE.MathUtils.lerp(0.66, 0.80, h1);
      const g = THREE.MathUtils.lerp(0.51, 0.70, h2);
      const b = THREE.MathUtils.lerp(0.47, 0.56, 1 - h1 * 0.4);
      out.setRGB(r, g, b);
      break;
    }
    case 5:
    default: {
      // 메타세쿼이아 Metasequoia: natural riparian sage-emerald to warm russet-olive
      const r = THREE.MathUtils.lerp(0.54, 0.70, h1);
      const g = THREE.MathUtils.lerp(0.59, 0.70, h2);
      const b = THREE.MathUtils.lerp(0.51, 0.49, h1);
      out.setRGB(r, g, b);
      break;
    }
  }
}

/**
 * High-Quality 3D Botanical Korean Urban Trees System (~14,000+ trees at 60 FPS).
 * - 6 distinct Korean tree species × 3 sculpted organic variants = 18 unique tree meshes
 * - Real CC0 Poly Haven photogrammetry bark Diffuse + OpenGL Normal maps
 * - High-resolution supersampled alpha-bleeded botanical leaf-cluster sprites
 * - Smooth radial-outward spherical canopy normals + baked volumetric canopy AO
 * - Alpha-tested dappled shadow casting (customDepthMaterial)
 * - GPU vertex-shader organic wind sway & leaf flutter
 * - 4x4 spatial chunk InstancedMesh partitioning for fast camera & shadow frustum culling
 */
function pointInRing2D(px: number, pz: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const zi = ring[i][1];
    const xj = ring[j][0];
    const zj = ring[j][1];
    if (zi > pz !== zj > pz && px < ((xj - xi) * (pz - zi)) / (zj - zi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function pointInPolygon2D(px: number, pz: number, rings: [number, number][][]): boolean {
  if (!rings.length || !pointInRing2D(px, pz, rings[0])) return false;
  for (let r = 1; r < rings.length; r++) {
    if (pointInRing2D(px, pz, rings[r])) return false;
  }
  return true;
}

export class HighQualityTrees {
  public readonly group = new THREE.Group();
  private readonly windTimeUniform = { value: 0 };
  private readonly cameraPosUniform = { value: new THREE.Vector3() };
  private readonly cullEnabledUniform = { value: 0 };
  private readonly chunks: TreeSpatialChunk[] = [];
  private readonly lastUpdateCamPos = new THREE.Vector3(Infinity, Infinity, Infinity);
  private anyChunkVisible = true;
  private totalTreeCount = 0;

  constructor(
    rawTrees: TreeRecordWithOptionalY[],
    terrain: TerrainSystem,
    excludeZones?: PolygonZoneRecord[]
  ) {
    this.group.name = 'HighQualityTrees';
    if (!rawTrees || rawTrees.length === 0) return;

    // Optional strict clearance filter for golf fairways/greens/bunkers (`리베라CC`) when zones are provided
    let trees = rawTrees;
    if (excludeZones && excludeZones.length > 0) {
      const golfZones: Array<{ minX: number; maxX: number; minZ: number; maxZ: number; rings: [number, number][][] }> = [];
      for (let i = 0; i < excludeZones.length; i++) {
        const z = excludeZones[i];
        const k: string = z.kind;
        if ((k === 'golf_fairway' || k === 'golf_green' || k === 'golf_bunker') && z.rings.length > 0) {
          let bMinX = Infinity, bMaxX = -Infinity, bMinZ = Infinity, bMaxZ = -Infinity;
          for (const [px, pz] of z.rings[0]) {
            if (px < bMinX) bMinX = px;
            if (px > bMaxX) bMaxX = px;
            if (pz < bMinZ) bMinZ = pz;
            if (pz > bMaxZ) bMaxZ = pz;
          }
          golfZones.push({ minX: bMinX - 2.5, maxX: bMaxX + 2.5, minZ: bMinZ - 2.5, maxZ: bMaxZ + 2.5, rings: z.rings });
        }
      }
      if (golfZones.length > 0) {
        trees = rawTrees.filter((t) => {
          for (let i = 0; i < golfZones.length; i++) {
            const gz = golfZones[i];
            if (t.x >= gz.minX && t.x <= gz.maxX && t.z >= gz.minZ && t.z <= gz.maxZ) {
              if (pointInPolygon2D(t.x, t.z, gz.rings)) return false;
            }
          }
          return true;
        });
      }
    }
    if (trees.length === 0) return;
    this.totalTreeCount = trees.length;

    const loader = new THREE.TextureLoader();

    const baseUrl = import.meta.env.BASE_URL ?? '/';
    // 1. Load 4 real Poly Haven CC0 photogrammetry bark PBR texture pairs
    const barkTexMap = new Map<BarkKey, { map: THREE.Texture; normalMap: THREE.Texture }>();
    const barkKeys: BarkKey[] = ['zelkova', 'pine', 'broadleaf', 'metasequoia'];
    for (const bk of barkKeys) {
      const diff = loader.load(`${baseUrl}assets/trees/bark_${bk}_diff.jpg`);
      diff.colorSpace = THREE.SRGBColorSpace;
      diff.wrapS = THREE.RepeatWrapping;
      diff.wrapT = THREE.RepeatWrapping;
      diff.anisotropy = 8;

      const nor = loader.load(`${baseUrl}assets/trees/bark_${bk}_nor.jpg`);
      nor.wrapS = THREE.RepeatWrapping;
      nor.wrapT = THREE.RepeatWrapping;
      nor.anisotropy = 8;

      barkTexMap.set(bk, { map: diff, normalMap: nor });
    }

    // 2. Build shared species materials (6 bark + 6 foliage + 6 alpha-tested shadow depth materials)
    const barkMaterials: THREE.MeshStandardMaterial[] = [];
    const foliageMaterials: THREE.MeshStandardMaterial[] = [];
    const depthMaterials: THREE.MeshDepthMaterial[] = [];

    for (const spec of SPECIES_SPECS) {
      const bTex = barkTexMap.get(spec.barkKey)!;
      const barkMat = new THREE.MeshStandardMaterial({
        color: spec.barkTint,
        map: bTex.map,
        normalMap: bTex.normalMap,
        normalScale: new THREE.Vector2(1.15, 1.15),
        roughness: 0.94,
        metalness: 0.0,
      });
      this.attachWindShader(barkMat, spec.windAmplitude, 0.0, 'hq-tree-bark-v2');
      barkMaterials.push(barkMat);

      const leafTex = loader.load(`${baseUrl}${spec.leafTexPath}`);
      leafTex.colorSpace = THREE.SRGBColorSpace;
      leafTex.minFilter = THREE.LinearMipmapLinearFilter;
      leafTex.magFilter = THREE.LinearFilter;
      leafTex.anisotropy = 8;

      const leafMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: leafTex,
        alphaTest: spec.alphaTest,
        side: THREE.DoubleSide,
        vertexColors: true,
        roughness: 0.80,
        metalness: 0.0,
      });
      this.attachWindShader(leafMat, spec.windAmplitude, spec.flutterAmplitude, 'hq-tree-leaf-v2', true);
      foliageMaterials.push(leafMat);

      const depthMat = new THREE.MeshDepthMaterial({
        depthPacking: THREE.RGBADepthPacking,
        map: leafTex,
        alphaTest: spec.alphaTest,
        side: THREE.DoubleSide,
      });
      this.attachWindShader(depthMat, spec.windAmplitude, spec.flutterAmplitude * 0.5, 'hq-tree-depth-v2');
      depthMaterials.push(depthMat);
    }

    // 3. Generate 6 species × 3 organic structural variants = 18 sculpted botanical geometries
    const variants: TreeVariantGeometry[][] = [];
    for (let s = 0; s < SPECIES_COUNT; s++) {
      const spVars: TreeVariantGeometry[] = [];
      for (let v = 0; v < VARIANTS_PER_SPECIES; v++) {
        spVars.push(buildVariantGeometry(s, v));
      }
      variants.push(spVars);
    }

    // 4. Detect whether dataset already emits 0..5 species or legacy 0..2 species
    let maxSpecies = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < trees.length; i++) {
      const t = trees[i];
      if (t.species > maxSpecies) maxSpecies = t.species;
      if (t.x < minX) minX = t.x;
      if (t.x > maxX) maxX = t.x;
      if (t.z < minZ) minZ = t.z;
      if (t.z > maxZ) maxZ = t.z;
    }
    const spanX = Math.max(1, maxX - minX);
    const spanZ = Math.max(1, maxZ - minZ);
    const useNativeSixSpecies = maxSpecies >= 3;

    // 5. Partition trees into (spatialCell, species, variant) buckets for fast frustum & distance culling
    const bucketKey = (cell: number, species: number, variant: number) =>
      (cell * SPECIES_COUNT + species) * VARIANTS_PER_SPECIES + variant;
    const buckets = new Map<
      number,
      { cell: number; species: number; variant: number; items: TreeRecordWithOptionalY[] }
    >();

    for (let i = 0; i < trees.length; i++) {
      const t = trees[i];
      const hSpecies = spatialHash(t.x, t.z, 11.3);
      let sp: number;
      if (useNativeSixSpecies) {
        sp = Math.max(0, Math.min(SPECIES_COUNT - 1, Math.floor(t.species)));
      } else {
        // Seamless fallback when dataset only uses species 0..2: diversify authentically across all 6 Korean species!
        if (t.species === 1) {
          sp = hSpecies < 0.88 ? 1 : 5; // Danji sculpted Korean Red Pine + occasional Metasequoia
        } else if (t.species === 0) {
          sp = hSpecies < 0.62 ? 0 : 2; // Boulevard Zelkova + Ginkgo
        } else {
          // Courtyard trees: Zelkova, Cherry Blossom, Korean Maple, Metasequoia
          if (hSpecies < 0.34) sp = 0;
          else if (hSpecies < 0.64) sp = 3;
          else if (hSpecies < 0.88) sp = 4;
          else sp = 5;
        }
      }

      const variant = Math.floor(spatialHash(t.x, t.z, 23.7) * VARIANTS_PER_SPECIES) % VARIANTS_PER_SPECIES;
      const gx = Math.min(SPATIAL_GRID_DIM - 1, Math.max(0, Math.floor(((t.x - minX) / spanX) * SPATIAL_GRID_DIM)));
      const gz = Math.min(SPATIAL_GRID_DIM - 1, Math.max(0, Math.floor(((t.z - minZ) / spanZ) * SPATIAL_GRID_DIM)));
      const cell = gz * SPATIAL_GRID_DIM + gx;

      const key = bucketKey(cell, sp, variant);
      let bucket = buckets.get(key);
      if (!bucket) {
        bucket = { cell, species: sp, variant, items: [] };
        buckets.set(key, bucket);
      }
      bucket.items.push(t);
    }

    // 6. Populate spatial-chunked InstancedMeshes grouped into 4×4 TreeSpatialChunk nodes
    const chunkMap = new Map<number, TreeSpatialChunk>();
    const dummy = new THREE.Object3D();
    const leafCol = new THREE.Color();
    const barkCol = new THREE.Color();

    for (const bucket of buckets.values()) {
      const { cell, species, variant, items } = bucket;
      const count = items.length;
      if (count === 0) continue;

      let chunk = chunkMap.get(cell);
      if (!chunk) {
        const cellGroup = new THREE.Group();
        cellGroup.name = `TreeChunk_${cell}`;
        chunk = {
          group: cellGroup,
          box: new THREE.Box3(),
          barkMeshes: [],
          leafMeshes: [],
          treeCount: 0,
          visible: true,
          barkShadow: true,
          leafShadow: true,
        };
        chunkMap.set(cell, chunk);
        this.chunks.push(chunk);
        this.group.add(cellGroup);
      }

      const geomPair = variants[species][variant];
      const barkInst = new THREE.InstancedMesh(geomPair.bark, barkMaterials[species], count);
      const leafInst = new THREE.InstancedMesh(geomPair.foliage, foliageMaterials[species], count);

      barkInst.name = `TreesBark_${SPECIES_SPECS[species].name}_v${variant}`;
      leafInst.name = `TreesFoliage_${SPECIES_SPECS[species].name}_v${variant}`;

      barkInst.castShadow = true;
      barkInst.receiveShadow = true;

      leafInst.castShadow = true;
      leafInst.receiveShadow = true;
      leafInst.customDepthMaterial = depthMaterials[species];

      for (let i = 0; i < count; i++) {
        const t = items[i];
        const y = t.y !== undefined ? t.y : terrain.getHeightAt(t.x, t.z);

        const hYaw = spatialHash(t.x, t.z, 3.1);
        const hTiltX = spatialHash(t.x, t.z, 5.7) - 0.5;
        const hTiltZ = spatialHash(t.x, t.z, 7.9) - 0.5;
        const hScaleXZ = 0.90 + spatialHash(t.x, t.z, 13.3) * 0.20;
        const hScaleY = 0.88 + spatialHash(t.x, t.z, 17.1) * 0.26;
        const hCol1 = spatialHash(t.x, t.z, 29.3);
        const hCol2 = spatialHash(t.x, t.z, 41.9);

        const baseScale = Math.max(0.55, Math.min(1.55, t.scale || 1.0));
        dummy.position.set(t.x, y, t.z);
        dummy.rotation.set(hTiltX * 0.08, hYaw * Math.PI * 2, hTiltZ * 0.08);
        dummy.scale.set(baseScale * hScaleXZ, baseScale * hScaleY, baseScale * hScaleXZ);
        dummy.updateMatrix();

        barkInst.setMatrixAt(i, dummy.matrix);
        leafInst.setMatrixAt(i, dummy.matrix);

        computeSpeciesInstanceColor(species, hCol1, hCol2, leafCol);
        leafInst.setColorAt(i, leafCol);

        const bShade = 0.86 + hCol1 * 0.24;
        barkCol.setRGB(bShade, bShade * 0.99, bShade * 0.97);
        barkInst.setColorAt(i, barkCol);
      }

      barkInst.instanceMatrix.needsUpdate = true;
      if (barkInst.instanceColor) barkInst.instanceColor.needsUpdate = true;
      barkInst.computeBoundingBox();
      barkInst.computeBoundingSphere();
      barkInst.frustumCulled = true;

      leafInst.instanceMatrix.needsUpdate = true;
      if (leafInst.instanceColor) leafInst.instanceColor.needsUpdate = true;
      leafInst.computeBoundingBox();
      leafInst.computeBoundingSphere();
      leafInst.frustumCulled = true;

      if (barkInst.boundingBox) chunk.box.union(barkInst.boundingBox);
      if (leafInst.boundingBox) chunk.box.union(leafInst.boundingBox);
      chunk.barkMeshes.push(barkInst);
      chunk.leafMeshes.push(leafInst);
      chunk.treeCount += count;
      chunk.group.add(barkInst, leafInst);
    }
  }

  /**
   * Injects organic GPU wind sway (whole-tree rolling breeze + outer leaf flutter)
   * plus distance-aware wind ALU skip (>1200m / flutter >700m) & smooth far-edge dissolve (5300–5920m)
   * cleanly at `#include <begin_vertex>`, preserving full compatibility with
   * `InstancedMesh`, `logarithmicDepthBuffer`, and `PCFSoftShadowMap`.
   */
  private attachWindShader(
    mat: THREE.Material,
    windAmp: number,
    flutterAmp: number,
    cacheKey: string,
    addSubsurfaceGlow = false
  ): void {
    mat.customProgramCacheKey = () => cacheKey;
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uTreeWindTime = this.windTimeUniform;
      shader.uniforms.uTreeCamPos = this.cameraPosUniform;
      shader.uniforms.uTreeCullEnabled = this.cullEnabledUniform;
      shader.uniforms.uWindAmp = { value: windAmp };
      shader.uniforms.uFlutterAmp = { value: flutterAmp };

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uTreeWindTime;
          uniform vec3 uTreeCamPos;
          uniform float uTreeCullEnabled;
          uniform float uWindAmp;
          uniform float uFlutterAmp;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vec3 treeAnchor = vec3(0.0);
          #ifdef USE_INSTANCING
            treeAnchor = instanceMatrix[3].xyz;
          #endif
          float treeCamDist = 0.0;
          if (uTreeCullEnabled > 0.5) {
            treeCamDist = length(treeAnchor - uTreeCamPos);
          }
          if (uTreeCullEnabled > 0.5 && treeCamDist > 5960.0) {
            transformed = vec3(0.0);
          } else {
            if (uTreeCullEnabled < 0.5 || treeCamDist < 1200.0) {
              float hBend = max(0.0, transformed.y);
              float bendWeight = pow(min(hBend * 0.14, 1.5), 1.45);
              float gustPhase = uTreeWindTime * 1.15 + dot(treeAnchor.xz, vec2(0.045, 0.032));
              float gust = sin(gustPhase) * 0.65 + sin(gustPhase * 2.13 + 1.4) * 0.35;
              transformed.x += gust * uWindAmp * bendWeight;
              transformed.z += cos(gustPhase * 0.87) * uWindAmp * 0.55 * bendWeight;
              if (uFlutterAmp > 0.0001 && (uTreeCullEnabled < 0.5 || treeCamDist < 700.0)) {
                float fPhase = uTreeWindTime * 2.9 + transformed.x * 2.4 + transformed.z * 2.1 + treeAnchor.x * 0.31;
                float fWeight = smoothstep(1.2, 4.5, hBend);
                transformed.x += sin(fPhase) * uFlutterAmp * fWeight;
                transformed.y += cos(fPhase * 1.27) * uFlutterAmp * 0.6 * fWeight;
                transformed.z += sin(fPhase * 0.93 + 1.1) * uFlutterAmp * fWeight;
              }
            }
            if (uTreeCullEnabled > 0.5 && treeCamDist > 5300.0) {
              float fadeScale = 1.0 - smoothstep(5300.0, 5920.0, treeCamDist);
              transformed *= fadeScale;
            }
          }`
        );

      if (addSubsurfaceGlow) {
        // Subtle sunlit foliage translucency lift proportional to direct sunlight (auto-zeroes at night!)
        shader.fragmentShader = shader.fragmentShader.replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          reflectedLight.directDiffuse += diffuseColor.rgb * reflectedLight.directDiffuse * 0.08;`
        );
      }
    };
  }

  /**
   * Updates wind animation and performs fast zero-allocation per-chunk distance culling
   * against the 4×4 spatial chunk bounding boxes when `cameraPos` is supplied:
   * - Skips chunk distance checks whenever camera moved < 2.0m
   * - Hides tree chunks whose nearest point is > 6,000m from `cameraPos`
   * - Disables bark `castShadow` beyond 1,400m and expensive alpha-tested leaf `castShadow` beyond 580m
   * - Skips wind uniform updates if all chunks are culled
   */
  public update(elapsedSec: number, cameraPos?: THREE.Vector3): void {
    if (!cameraPos) {
      if (this.cullEnabledUniform.value !== 0) {
        this.cullEnabledUniform.value = 0;
        this.lastUpdateCamPos.set(Infinity, Infinity, Infinity);
        this.anyChunkVisible = this.chunks.length > 0;
        for (let i = 0; i < this.chunks.length; i++) {
          const chunk = this.chunks[i];
          if (!chunk.visible) {
            chunk.visible = true;
            chunk.group.visible = true;
          }
          if (!chunk.barkShadow) {
            chunk.barkShadow = true;
            for (let m = 0; m < chunk.barkMeshes.length; m++) {
              chunk.barkMeshes[m].castShadow = true;
            }
          }
          if (!chunk.leafShadow) {
            chunk.leafShadow = true;
            for (let m = 0; m < chunk.leafMeshes.length; m++) {
              chunk.leafMeshes[m].castShadow = true;
            }
          }
        }
      }
      this.windTimeUniform.value = elapsedSec;
      return;
    }

    const wasCullDisabled = this.cullEnabledUniform.value === 0;
    const moveDistSq = cameraPos.distanceToSquared(this.lastUpdateCamPos);

    if (wasCullDisabled || moveDistSq >= TREE_UPDATE_MOVE_THRESHOLD_SQ) {
      this.lastUpdateCamPos.copy(cameraPos);
      this.cameraPosUniform.value.copy(cameraPos);
      this.cullEnabledUniform.value = 1;

      let anyVisible = false;
      for (let i = 0; i < this.chunks.length; i++) {
        const chunk = this.chunks[i];
        const dist = chunk.box.distanceToPoint(cameraPos);
        const shouldShow = dist <= TREE_CHUNK_CULL_DIST;

        if (chunk.visible !== shouldShow) {
          chunk.visible = shouldShow;
          chunk.group.visible = shouldShow;
        }

        const shouldBarkShadow = shouldShow && dist <= TREE_SHADOW_CULL_DIST;
        if (chunk.barkShadow !== shouldBarkShadow) {
          chunk.barkShadow = shouldBarkShadow;
          const bMeshes = chunk.barkMeshes;
          for (let m = 0; m < bMeshes.length; m++) {
            bMeshes[m].castShadow = shouldBarkShadow;
          }
        }

        const shouldLeafShadow = shouldShow && dist <= TREE_LEAF_SHADOW_CULL_DIST;
        if (chunk.leafShadow !== shouldLeafShadow) {
          chunk.leafShadow = shouldLeafShadow;
          const lMeshes = chunk.leafMeshes;
          for (let m = 0; m < lMeshes.length; m++) {
            lMeshes[m].castShadow = shouldLeafShadow;
          }
        }

        if (shouldShow) anyVisible = true;
      }
      this.anyChunkVisible = anyVisible;
    }

    // Only advance shared wind uniform while at least one chunk is visible
    if (this.anyChunkVisible) {
      this.windTimeUniform.value = elapsedSec;
    }
  }

  public getCullingStats(): {
    totalChunks: number;
    visibleChunks: number;
    shadowChunks: number;
    leafShadowChunks: number;
    totalTrees: number;
    visibleTrees: number;
  } {
    let visibleChunks = 0;
    let shadowChunks = 0;
    let leafShadowChunks = 0;
    let visibleTrees = 0;
    for (let i = 0; i < this.chunks.length; i++) {
      const c = this.chunks[i];
      if (c.visible) {
        visibleChunks++;
        visibleTrees += c.treeCount;
        if (c.barkShadow) shadowChunks++;
        if (c.leafShadow) leafShadowChunks++;
      }
    }
    return {
      totalChunks: this.chunks.length,
      visibleChunks,
      shadowChunks,
      leafShadowChunks,
      totalTrees: this.totalTreeCount,
      visibleTrees,
    };
  }
}
