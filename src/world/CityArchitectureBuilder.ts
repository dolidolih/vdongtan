import * as THREE from 'three';
import earcut from 'earcut';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type {
  BuildingRecord,
  HeroParcelDef,
  StoreSignRecord,
} from '../types/world';
import {
  getComplexLivery,
  getItaekjiLivery,
  isItaekjiBuilding,
  type ComplexLivery,
  type ItaekjiLivery,
} from './BrandPalettes';
import type { TerrainSystem } from './TerrainSampler';

export interface ExclusionBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

interface FaceRangeRecord {
  triStart: number;
  triEnd: number;
  building: BuildingRecord;
}

interface GeometryBuffers {
  pos: number[];
  norm: number[];
  uv: number[];
  col: number[];
  meta: number[];
  accent: number[];
  podium: number[];
  secondary: number[];
  tertiary: number[];
  style: number[];
  idx: number[];
  vOffset: number;
}

interface CrownSignAnchor {
  cx: number;
  cy: number;
  cz: number;
  nx: number;
  nz: number;
  halfW: number;
  halfH: number;
  brandMark: string;
}

interface HelipadAnchor {
  cx: number;
  cy: number;
  cz: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  halfSize: number;
}

/**
 * Detailed Dongtan Station Prugio (701동..710동) tower facade & crown registry.
 * Maps building dong labels to 강조측벽A (Deep British Green + Vertical Gold PRUGIO BI)
 * and 강조측벽B (Muted Green) orientations.
 */
interface HeroPrugioTowerSpec {
  dong: string;
  /** 'A' = S 7020-B50G + vertical gold PRUGIO BI; 'B' = S 6510-B50G + white numerals */
  accentType?: 'A' | 'B';
  /** Outward normal direction check for the accent shear wall */
  accentDir?: 'nw' | 'west' | 'east';
  /** Top offset in floors for vertical PRUGIO full logo (701 = -1F from 15F wing, 707 = -2F from 23F roof) */
  logoTopFloors?: number;
  /** Exact height of the wall hosting the BI (for 701동 15F NW wing = 43.5m) */
  logoWallTopM?: number;
  /** Rooftop elevator penthouse count: 1 or 2 */
  oktapCount: 1 | 2;
  /** Rooftop penthouse paint code: '1' white #edeff2, '2' grey #aeb1b7, '3' mid-grey #91949a */
  oktapColorCode: '1' | '2' | '3';
  /** Optional lower wing floor count for stepped silhouette */
  lowerWingFloors?: number;
  /** Double 1F lobby portals */
  twoPortals?: boolean;
}

const HERO_PRUGIO_SPECS: Record<string, HeroPrugioTowerSpec> = {
  '701': { dong: '701', accentType: 'A', accentDir: 'nw', logoTopFloors: 1.0, logoWallTopM: 43.5, oktapCount: 1, oktapColorCode: '1', lowerWingFloors: 15 },
  '702': { dong: '702', oktapCount: 1, oktapColorCode: '1', lowerWingFloors: 20 },
  '703': { dong: '703', accentType: 'B', accentDir: 'west', oktapCount: 1, oktapColorCode: '1', lowerWingFloors: 19 },
  '704': { dong: '704', oktapCount: 2, oktapColorCode: '2', lowerWingFloors: 19, twoPortals: true },
  '705': { dong: '705', oktapCount: 2, oktapColorCode: '3', lowerWingFloors: 23 },
  '706': { dong: '706', accentType: 'B', accentDir: 'east', oktapCount: 2, oktapColorCode: '2' },
  '707': { dong: '707', accentType: 'A', accentDir: 'east', logoTopFloors: 2.0, oktapCount: 2, oktapColorCode: '2' },
  '708': { dong: '708', oktapCount: 2, oktapColorCode: '1', twoPortals: true },
  '709': { dong: '709', accentType: 'B', accentDir: 'east', oktapCount: 2, oktapColorCode: '2', twoPortals: true },
  '710': { dong: '710', oktapCount: 2, oktapColorCode: '1', twoPortals: true },
};

function getHeroPrugioSpec(b: BuildingRecord): HeroPrugioTowerSpec | undefined {
  const isHeroName = Boolean(b.isHero || (b.complexName || b.name || '').includes('동탄역 푸르지오'));
  if (!isHeroName) return undefined;
  const key = (b.dongLabel || '').replace(/[^0-9]/g, '');
  return HERO_PRUGIO_SPECS[key];
}

function getHeroShearWallVariant(
  b: BuildingRecord,
  nx: number,
  nz: number
): { variant: 0 | 1 | 2; spec?: HeroPrugioTowerSpec } {
  const spec = getHeroPrugioSpec(b);
  if (!spec) return { variant: 0 };
  if (!spec.accentType || !spec.accentDir) return { variant: 0, spec };

  let matchesDir = false;
  if (spec.accentDir === 'nw') matchesDir = nx < -0.50 && nz < -0.50;
  else if (spec.accentDir === 'west') matchesDir = nx < -0.50 && nz < -0.50;
  else if (spec.accentDir === 'east') matchesDir = nx > 0.65;

  if (!matchesDir) return { variant: 0, spec };
  return { variant: spec.accentType === 'A' ? 1 : 2, spec };
}

function createProceduralMicroDetailTexture(): THREE.CanvasTexture {
  const SIZE = 512;
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;

  const hash2 = (x: number, y: number, seed: number): number => {
    let n = Math.imul(x & 511, 374761393) + Math.imul(y & 511, 668265263) + Math.imul(seed, 1442695041);
    n = (n ^ (n >>> 13)) >>> 0;
    n = Math.imul(n, 1274126177) >>> 0;
    return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
  };

  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const idx = (y * SIZE + x) * 4;
      const s1 = hash2(x, y, 1);
      const s2 = hash2(x >> 1, y >> 1, 2);
      const stucco = 0.55 * s1 + 0.45 * s2;

      const gFine = hash2(x, y, 7);
      const gMed = hash2(x >> 1, y >> 1, 13);
      const gCoarse = hash2(x >> 2, y >> 2, 19);
      const granite = Math.min(
        1,
        Math.max(0, 0.45 * gFine + 0.35 * gMed + 0.2 * gCoarse + (gFine > 0.88 ? 0.18 : 0) - (gFine < 0.12 ? 0.18 : 0))
      );

      const vCol = hash2(x >> 3, y >> 5, 29);
      const vFine = hash2(x >> 2, y >> 3, 37);
      const weather = 0.65 * vCol + 0.35 * vFine;

      const roof = 0.5 * hash2(x, y, 43) + 0.5 * hash2(x >> 2, y >> 2, 53);

      data[idx] = Math.round(stucco * 255);
      data[idx + 1] = Math.round(granite * 255);
      data[idx + 2] = Math.round(weather * 255);
      data[idx + 3] = Math.round(roof * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

const RESIDENTIAL_OCC_CURVE: ReadonlyArray<[number, number]> = [
  [0.0, 0.20],
  [1.5, 0.07],
  [5.0, 0.07],
  [6.25, 0.18],
  [7.5, 0.0],
  [17.25, 0.0],
  [17.5, 0.06],
  [18.0, 0.14],
  [18.5, 0.26],
  [19.5, 0.50],
  [20.5, 0.68],
  [21.0, 0.76],
  [22.0, 0.62],
  [23.0, 0.38],
  [24.0, 0.20],
];

const OFFICE_OCC_CURVE: ReadonlyArray<[number, number]> = [
  [0.0, 0.06],
  [5.5, 0.06],
  [7.5, 0.0],
  [17.25, 0.0],
  [17.5, 0.08],
  [18.0, 0.16],
  [18.5, 0.28],
  [19.25, 0.42],
  [20.0, 0.54],
  [21.0, 0.34],
  [22.0, 0.16],
  [23.0, 0.06],
  [24.0, 0.06],
];

const COMMERCIAL_OCC_CURVE: ReadonlyArray<[number, number]> = [
  [0.0, 0.16],
  [1.0, 0.08],
  [5.5, 0.08],
  [7.5, 0.0],
  [17.25, 0.0],
  [17.5, 0.14],
  [18.5, 0.48],
  [19.5, 0.78],
  [21.0, 0.78],
  [22.0, 0.55],
  [23.5, 0.22],
  [24.0, 0.16],
];

function evalHourlyCurve(hour: number, stops: ReadonlyArray<[number, number]>): number {
  const h = ((hour % 24) + 24) % 24;
  for (let i = 0; i < stops.length - 1; i++) {
    const [h0, v0] = stops[i];
    const [h1, v1] = stops[i + 1];
    if (h >= h0 && h <= h1) {
      const span = Math.max(1e-4, h1 - h0);
      return v0 + (v1 - v0) * ((h - h0) / span);
    }
  }
  return stops[0][1];
}

export class CityArchitectureBuilder {
  public readonly group = new THREE.Group();
  public readonly chunkMeshes: THREE.Mesh[] = [];
  private readonly chunkBounds: Array<{ mesh: THREE.Mesh; box: THREE.Box3 }> = [];
  private readonly tmpNearest = new THREE.Vector3();
  private readonly meshFaceLookup = new Map<THREE.Mesh, FaceRangeRecord[]>();
  private readonly buildingShaderUniforms: {
    uNightMix: { value: number };
    uResOcc: { value: number };
    uOffOcc: { value: number };
    uComOcc: { value: number };
    uTime: { value: number };
    uMicroDetailTex: { value: THREE.CanvasTexture };
  };
  private beaconMat?: THREE.MeshBasicMaterial;
  private signWallMat?: THREE.MeshBasicMaterial;
  private readonly beaconPositions: THREE.Vector3[] = [];
  private readonly crownSignAnchors: CrownSignAnchor[] = [];
  private readonly helipadAnchors: HelipadAnchor[] = [];
  private readonly signSpriteGroup = new THREE.Group();
  private readonly activeBuildings: BuildingRecord[];

  constructor(
    private readonly buildings: BuildingRecord[],
    private readonly heroParcels: HeroParcelDef[],
    private readonly signs: StoreSignRecord[],
    private readonly terrain: TerrainSystem,
    private readonly excludeBoxes: ExclusionBox[] = []
  ) {
    this.group.name = 'DongtanArchitecture';
    this.buildingShaderUniforms = {
      uNightMix: { value: 0.0 },
      uResOcc: { value: 0.0 },
      uOffOcc: { value: 0.0 },
      uComOcc: { value: 0.0 },
      uTime: { value: 0.0 },
      uMicroDetailTex: { value: createProceduralMicroDetailTexture() },
    };

    const overriddenBldIds = new Set<number>();
    for (const hp of this.heroParcels) {
      if (hp.glbOverrideUrl) {
        for (const id of hp.buildingIds) overriddenBldIds.add(id);
      }
    }

    this.activeBuildings = this.buildings.filter((b) => {
      if (overriddenBldIds.has(b.id)) return false;
      if (this.isExcludedPoint(b.cx, b.cz)) return false;
      return true;
    });

    this.buildChunkedBuildings();
    this.buildDongAndBrandSignage();
    this.buildRooftopHelipads();
    this.buildAviationBeacons();
    this.buildHeroExternalOverrideHook();
    this.buildKoreanSanggaSignboards();
  }

  private isExcludedPoint(x: number, z: number): boolean {
    for (const box of this.excludeBoxes) {
      if (x >= box.minX && x <= box.maxX && z >= box.minZ && z <= box.maxZ) {
        return true;
      }
    }
    return false;
  }

  public update(elapsedSec: number, nightMix: number, cameraPos: THREE.Vector3, currentHour = 16.5): void {
    this.buildingShaderUniforms.uTime.value = elapsedSec;
    this.buildingShaderUniforms.uNightMix.value = nightMix;
    this.buildingShaderUniforms.uResOcc.value = evalHourlyCurve(currentHour, RESIDENTIAL_OCC_CURVE);
    this.buildingShaderUniforms.uOffOcc.value = evalHourlyCurve(currentHour, OFFICE_OCC_CURVE);
    this.buildingShaderUniforms.uComOcc.value = evalHourlyCurve(currentHour, COMMERCIAL_OCC_CURVE);

    // Per-chunk shadow & full-horizon culling: keeps directional shadow pass tight (680m)
    // while keeping distant city architecture visible across the open 9,200m horizon (no distance blur!).
    const SHADOW_DIST_SQ = 680 * 680;
    const FAR_DIST_SQ = 9200 * 9200;
    for (let i = 0; i < this.chunkBounds.length; i++) {
      const entry = this.chunkBounds[i];
      entry.box.clampPoint(cameraPos, this.tmpNearest);
      const distSq = this.tmpNearest.distanceToSquared(cameraPos);
      entry.mesh.visible = distSq < FAR_DIST_SQ;
      entry.mesh.castShadow = distSq < SHADOW_DIST_SQ;
    }

    if (this.beaconMat) {
      const pulse = 0.52 + 0.48 * Math.sin(elapsedSec * 2.5);
      const vis = nightMix > 0.16;
      this.beaconMat.opacity = vis ? THREE.MathUtils.lerp(0.22, 0.96, nightMix) * pulse : 0.0;
    }

    if (this.signWallMat) {
      const bright = THREE.MathUtils.lerp(0.95, 1.16, nightMix);
      this.signWallMat.color.setRGB(
        bright,
        bright * THREE.MathUtils.lerp(1.0, 0.97, nightMix),
        bright * THREE.MathUtils.lerp(1.0, 0.91, nightMix)
      );
    }

    const SIGN_DIST_SQ = 3200 * 3200;
    for (const child of this.signSpriteGroup.children) {
      const distSq = child.position.distanceToSquared(cameraPos);
      child.visible = distSq < SIGN_DIST_SQ;
    }
  }

  public pickBuilding(raycaster: THREE.Raycaster): BuildingRecord | null {
    const hits = raycaster.intersectObjects(this.chunkMeshes, false);
    if (!hits.length) return null;
    const hit = hits[0];
    const mesh = hit.object as THREE.Mesh;
    const faceIdx = hit.faceIndex;
    if (faceIdx == null) return null;
    const ranges = this.meshFaceLookup.get(mesh);
    if (!ranges) return null;

    let lo = 0;
    let hi = ranges.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const r = ranges[mid];
      if (faceIdx < r.triStart) hi = mid - 1;
      else if (faceIdx >= r.triEnd) lo = mid + 1;
      else return r.building;
    }
    return null;
  }

  private createBuildingMaterial(): THREE.MeshStandardMaterial {
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.72,
      metalness: 0.08,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uNightMix = this.buildingShaderUniforms.uNightMix;
      shader.uniforms.uResOcc = this.buildingShaderUniforms.uResOcc;
      shader.uniforms.uOffOcc = this.buildingShaderUniforms.uOffOcc;
      shader.uniforms.uComOcc = this.buildingShaderUniforms.uComOcc;
      shader.uniforms.uTime = this.buildingShaderUniforms.uTime;
      shader.uniforms.uMicroDetailTex = this.buildingShaderUniforms.uMicroDetailTex;

      // aBldMeta.x roles:
      // 0  = flat roof / urethane waterproof deck
      // 1  = Korean apartment main facade (8 genuinely distinct facadePattern 0..7 geometries!)
      // 2  = Korean apartment side shear wall (측벽: uv.x normalized 0..1, Hero Prugio exact 20%/80% + 7 others)
      // 3  = Office / Techno Valley / Lotte Dept Store curtain wall
      // 4  = Sang-ga commercial storefront & school masonry facade
      // 5  = Architectural granite plinth, cornice, pilaster, vertical fin, 3D picture-frame rib, parapet
      // 6  = Brand accent painted architectural crown / eave / entrance canopy
      // 7  = Rear elevator/stairwell core shaft (배면 계단실 세로 연창)
      // 8  = 1F Lobby glass entrance foyer (공동현관 유리 자동문 로비)
      // 9  = Tilted rooftop solar PV photovoltaic panel
      // 10 = Rooftop mechanical penthouse / HVAC / refuge-floor acoustic louver screen
      // 11 = Illuminated brand rooftop crown & entrance canopy soffit LED strip
      // 12 = Ground-floor trimmed shrub hedge planter foliage
      // 13 = Curtain-wall architectural glass fin / glass balustrade rib
      // 14 = Standing-seam dark-zinc / architectural pitched roof plane (징크 경사지붕)
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec4 aBldMeta;
          attribute vec3 aAccentCol;
          attribute vec3 aPodiumCol;
          attribute vec3 aSecCol;
          attribute vec3 aTertCol;
          attribute vec4 aStyleMeta;
          varying vec2 vFacadeUv;
          varying vec4 vBldMeta;
          varying vec3 vAccentCol;
          varying vec3 vPodiumCol;
          varying vec3 vSecCol;
          varying vec3 vTertCol;
          varying vec4 vStyleMeta;
          varying vec3 vBldWorldPos;
          varying vec3 vBldWorldNorm;`
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
          vFacadeUv = uv;
          vBldMeta = aBldMeta;
          vAccentCol = aAccentCol;
          vPodiumCol = aPodiumCol;
          vSecCol = aSecCol;
          vTertCol = aTertCol;
          vStyleMeta = aStyleMeta;
          vBldWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vec3 _wn = mat3(modelMatrix) * objectNormal;
          vBldWorldNorm = length(_wn) > 1e-5 ? normalize(_wn) : vec3(0.0, 1.0, 0.0);`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uNightMix;
          uniform float uResOcc;
          uniform float uOffOcc;
          uniform float uComOcc;
          uniform float uTime;
          uniform sampler2D uMicroDetailTex;
          varying vec2 vFacadeUv;
          varying vec4 vBldMeta;
          varying vec3 vAccentCol;
          varying vec3 vPodiumCol;
          varying vec3 vSecCol;
          varying vec3 vTertCol;
          varying vec4 vStyleMeta;
          varying vec3 vBldWorldPos;
          varying vec3 vBldWorldNorm;

          float bHash(vec2 p) {
            p = fract(p * vec2(234.34, 435.345));
            p += dot(p, p + 34.23);
            return fract(p.x * p.y);
          }

          float aaRect(vec2 p, vec2 b0, vec2 b1, vec2 fw) {
            vec2 s0 = smoothstep(b0 - fw, b0 + fw, p);
            vec2 s1 = 1.0 - smoothstep(b1 - fw, b1 + fw, p);
            return s0.x * s0.y * s1.x * s1.y;
          }

          // Counteract ACESFilmicToneMapping + bright daylight sun/sky washout:
          // preserves crisp deep brand colors (British green, navy, teal) while keeping pastel beige/ochre/sandstone natural!
          vec3 boostArchChroma(vec3 linCol, float gMask, float nightMix) {
            float luma = dot(linCol, vec3(0.2126, 0.7152, 0.0722));
            float maxC = max(linCol.r, max(linCol.g, linCol.b));
            float minC = min(linCol.r, min(linCol.g, linCol.b));
            float chroma = (maxC - minC) / max(maxC, 0.001);
            float dayWeight = mix(1.0, 0.35, clamp(nightMix, 0.0, 1.0));
            float isOpaque = 1.0 - clamp(gMask, 0.0, 1.0);
            // Keep bright/pastel sandstone/cream/ochre/blush calm (no neon yellow/pink!) while boosting rich mid/deep brand colors
            float pastelFade = 1.0 - 0.65 * smoothstep(0.36, 0.70, luma);
            float satLift = 1.0 + (0.28 * pastelFade * smoothstep(0.06, 0.30, chroma)) * dayWeight * isOpaque;
            vec3 boosted = mix(vec3(luma), linCol, satLift);
            // Gentle midtone richness ONLY on deeper chromatic walls (never darken neutral grey or brighten neon pastels)
            float richMask = smoothstep(0.10, 0.34, chroma) * smoothstep(0.08, 0.22, luma) * (1.0 - smoothstep(0.45, 0.72, luma)) * dayWeight * isOpaque;
            boosted *= (1.0 - 0.06 * richMask);
            // Realistic Korean daylight bounce floor so shadowed/dark exterior walls never crush to pitch black
            float minDayLuma = 0.072 * dayWeight * isOpaque;
            if (luma < minDayLuma && luma > 0.001) {
              boosted += vec3(minDayLuma - luma) * 0.72;
            }
            return clamp(boosted, vec3(0.0), vec3(1.0));
          }

          vec3 samplePodiumSurface(
            vec3 basePodiumCol,
            float podiumMat,
            float uM,
            float vM,
            float closeFade,
            vec4 micro,
            out vec2 bumpGrad,
            out float roughOut
          ) {
            bumpGrad = vec2(0.0);
            roughOut = 0.78;
            vec3 col = basePodiumCol;

            if (podiumMat > 3.5) {
              // 4: Honed Dark Charcoal Basalt / Slate Ashlar (2022-2026 modern Dongtan 2 complexes)
              float rowIdx = floor(vM * 1.35);
              float sx = fract(uM * 0.65 + mod(rowIdx, 2.0) * 0.5);
              float sy = fract(vM * 1.35);
              float tileVar = (bHash(vec2(floor(uM * 0.65 + mod(rowIdx, 2.0) * 0.5), rowIdx)) - 0.5) * 0.06;
              float jointX = smoothstep(0.955, 0.992, sx) + (1.0 - smoothstep(0.008, 0.035, sx));
              float jointY = smoothstep(0.94, 0.99, sy);
              float joint = clamp(max(jointX, jointY), 0.0, 1.0) * closeFade;
              col = basePodiumCol * (0.94 + tileVar + (micro.b - 0.5) * 0.07);
              col = mix(col, vec3(0.03, 0.035, 0.042), joint * 0.65);
              bumpGrad = vec2(
                (smoothstep(0.94, 0.99, sx) - (1.0 - smoothstep(0.01, 0.05, sx))) * 0.35,
                smoothstep(0.92, 0.99, sy) * 0.40
              ) * closeFade;
              roughOut = 0.44;
            } else if (podiumMat > 2.5) {
              // 3: Lotte Dept Store crisp white vertical architectural louvers
              float lCycle = fract(uM * 2.2);
              float rib = smoothstep(0.15, 0.35, lCycle) * (1.0 - smoothstep(0.65, 0.85, lCycle));
              col = mix(basePodiumCol * 0.72, basePodiumCol * 1.06, rib);
              bumpGrad.x = (smoothstep(0.12, 0.25, lCycle) - smoothstep(0.72, 0.88, lCycle)) * 0.45 * closeFade;
              roughOut = 0.46;
            } else if (podiumMat > 1.5) {
              // 2: Warm Red-Clay Brick & Terracotta Street-Mall Podium (Lake Como / Aliceville / Terrace)
              float rowIdx = floor(vM * 4.5);
              float bx = fract(uM * 1.85 + mod(rowIdx, 2.0) * 0.5);
              float by = fract(vM * 4.5);
              float mortarX = smoothstep(0.90, 0.96, bx) + (1.0 - smoothstep(0.02, 0.06, bx));
              float mortarY = smoothstep(0.86, 0.94, by);
              float mortar = clamp(max(mortarX, mortarY), 0.0, 1.0) * closeFade;
              float brickTone = (bHash(vec2(floor(uM * 1.85 + mod(rowIdx, 2.0) * 0.5), rowIdx)) - 0.5) * 0.16;
              col = basePodiumCol * (1.0 + brickTone + (micro.g - 0.5) * 0.11);
              col = mix(col, vec3(0.24, 0.21, 0.18), mortar * 0.52);
              bumpGrad = vec2(
                (smoothstep(0.88, 0.96, bx) - (1.0 - smoothstep(0.02, 0.10, bx))),
                smoothstep(0.84, 0.95, by)
              ) * 0.38 * closeFade;
              roughOut = 0.84;
            } else {
              // 0: Modular Flamed Korean Granite Ashlar (버너구이 화강석 기단부) / 1: Polished Limestone
              float rowIdx = floor(vM * 1.60);
              float sx = fract(uM * 0.82 + mod(rowIdx, 2.0) * 0.5);
              float sy = fract(vM * 1.60);
              float tileVar = (bHash(vec2(floor(uM * 0.82 + mod(rowIdx, 2.0) * 0.5), rowIdx)) - 0.5) * 0.085;
              float jointX = smoothstep(0.94, 0.99, sx) + (1.0 - smoothstep(0.01, 0.045, sx));
              float jointY = smoothstep(0.92, 0.985, sy);
              float joint = clamp(max(jointX, jointY), 0.0, 1.0) * closeFade;
              float grainAmp = podiumMat > 0.5 ? 0.06 : 0.12;
              col = basePodiumCol * (1.0 + tileVar + (micro.g - 0.5) * grainAmp);
              col *= (1.0 - joint * 0.34);
              bumpGrad = vec2(
                (smoothstep(0.93, 0.99, sx) - (1.0 - smoothstep(0.01, 0.06, sx))) * 0.42,
                smoothstep(0.91, 0.985, sy) * 0.46
              ) * closeFade + vec2((micro.g - 0.5) * 0.14 * closeFade);
              roughOut = podiumMat > 0.5 ? 0.52 : 0.78;
            }
            return col;
          }

          vec3 traceKoreanRoomInterior(
            vec2 winUV,
            vec3 worldPos,
            vec3 wallNorm,
            float roomHash,
            bool isLivingRoom,
            float nightMix,
            float resOcc,
            out vec3 emissiveOut
          ) {
            vec3 N = normalize(vec3(wallNorm.x, 0.0, wallNorm.z) + vec3(1e-4, 0.0, 1e-5));
            vec3 T = vec3(-N.z, 0.0, N.x);
            vec3 vDelta = worldPos - cameraPosition;
            vec3 V = vDelta / max(length(vDelta), 1e-4);
            vec3 rd = vec3(dot(V, T), V.y, max(0.18, dot(V, -N)));

            float roomDepth = isLivingRoom ? 1.05 : 0.78;
            vec2 ro = winUV - 0.5;

            float tx = (rd.x > 0.0 ? (0.5 - ro.x) : (-0.5 - ro.x)) / (abs(rd.x) < 1e-4 ? 1e-4 : rd.x);
            float ty = (rd.y > 0.0 ? (0.5 - ro.y) : (-0.5 - ro.y)) / (abs(rd.y) < 1e-4 ? 1e-4 : rd.y);
            float tz = roomDepth / rd.z;

            float tHit = min(min(abs(tx), abs(ty)), tz);
            vec3 hit = vec3(ro.x + rd.x * tHit, ro.y + rd.y * tHit, rd.z * tHit);

            vec3 wallCol = mix(vec3(0.46, 0.43, 0.39), vec3(0.38, 0.41, 0.44), fract(roomHash * 3.7));
            vec3 floorCol = vec3(0.26, 0.16, 0.08);
            vec3 ceilCol = vec3(0.65, 0.64, 0.61);

            vec3 surf = wallCol;
            float lightFixture = 0.0;

            if (abs(tHit - abs(ty)) < 0.002) {
              if (rd.y > 0.0) {
                surf = ceilCol;
                float ledX = step(abs(hit.x), isLivingRoom ? 0.28 : 0.18);
                float ledZ = step(abs(hit.z - roomDepth * 0.46), 0.15);
                lightFixture = ledX * ledZ;
              } else {
                float plank = fract(hit.x * 10.0 + hit.z * 2.0) * 0.04;
                surf = floorCol + plank;
              }
            } else if (abs(tHit - tz) < 0.002) {
              if (hit.y < -0.10) {
                surf = isLivingRoom ? vec3(0.14, 0.15, 0.18) : vec3(0.24, 0.20, 0.18);
              } else if (isLivingRoom && abs(hit.x) < 0.26 && abs(hit.y - 0.08) < 0.16) {
                surf = vec3(0.04, 0.05, 0.07);
              }
            }

            float curtainW = 0.11 + 0.16 * fract(roomHash * 9.1);
            float hasCurtain = smoothstep(0.5 - curtainW, 0.52 - curtainW, abs(ro.x));
            surf = mix(surf, vec3(0.60, 0.58, 0.54), hasCurtain * 0.58);

            float ao = 1.0 - (hit.z / roomDepth) * 0.52;
            vec3 dayRoom = surf * ao * 0.18;

            float activeProb = isLivingRoom ? resOcc : resOcc * 0.68;
            float occFade = smoothstep(0.04, 0.28, nightMix);
            float isOccupied = step(1.0 - activeProb, roomHash) * occFade;
            vec3 kelvin = isLivingRoom
              ? mix(vec3(1.0, 0.78, 0.48), vec3(0.92, 0.95, 1.0), step(0.45, fract(roomHash * 17.3)))
              : vec3(1.0, 0.68, 0.36);

            emissiveOut = kelvin * isOccupied * (surf * ao * 1.65 + vec3(lightFixture * 1.45));
            return dayRoom;
          }`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          float role = vBldMeta.x;
          float totalH = max(3.0, vBldMeta.y);
          float floorH = max(2.6, vBldMeta.z);
          float seed = vBldMeta.w;
          float uM = vFacadeUv.x;
          float vM = vFacadeUv.y;

          float glassTintMode = floor(vStyleMeta.x * 0.5 + 0.001);
          float curtainLook = clamp(vStyleMeta.x - glassTintMode * 2.0, 0.0, 1.0);
          float podiumFloors = max(0.0, vStyleMeta.y);
          float facadePattern = floor(vStyleMeta.z * 0.1 + 0.001);
          float subVariant = floor(vStyleMeta.z - facadePattern * 10.0 + 0.5);
          float balconyMode = floor(vStyleMeta.w * 0.01 + 0.001);
          float remW = vStyleMeta.w - balconyMode * 100.0;
          float podiumMat = floor(remW * 0.1 + 0.001);
          float glassBal = clamp(remW - podiumMat * 10.0, 0.0, 1.0);
          float podiumH = floorH * podiumFloors;

          vec3 baseWall = diffuseColor.rgb;
          float distCam = length(cameraPosition - vBldWorldPos);
          float detailFade = 1.0;
          float closeFade = 1.0 - smoothstep(900.0, 2600.0, distCam);
          float occFade = smoothstep(0.04, 0.28, uNightMix);

          vec3 winGlow = vec3(0.0);
          float glassMask = 0.0;
          float metalMask = 0.0;
          float customRough = 0.74;
          vec2 localBump = vec2(0.0);

          // === FAST DISTANT LOD EARLY-OUT (> 3,800m, zero mid-range popping!) ===
          // Skips micro-detail texture fetches, 3D ray-box interior parallax & tangent normal perturbation
          // while preserving authentic complex wall/podium/brand accents and hourly nighttime skyline glow!
          if (distCam > 3800.0) {
            if (role < 0.5) {
              // Textured macro roof concrete / gravel slab grid dimmed naturally at night
              float mBayX = smoothstep(0.92, 0.99, fract(vBldWorldPos.x * 0.10));
              float mBayZ = smoothstep(0.92, 0.99, fract(vBldWorldPos.z * 0.10));
              float patchTone = (bHash(floor(vBldWorldPos.xz * 0.08)) - 0.5) * 0.12;
              baseWall = baseWall * (0.96 + patchTone - max(mBayX, mBayZ) * 0.12) * mix(1.0, 0.28, uNightMix);
              customRough = 0.88;
            } else if (role > 0.5 && role < 1.5 && vM > -0.2) {
              bool isPod = vM < podiumH;
              if (isPod) {
                baseWall = vPodiumCol;
              } else {
                // Blend subtle window-band darkening + brand vertical/crown accent so transition at 620m is seamless
                vec3 body = baseWall;
                if (facadePattern < 0.5) {
                  float uU = fract(uM / 16.4);
                  if (subVariant > 2.5) {
                    if (uU < 0.24) body = vAccentCol;
                    else if (uU >= 0.52 && uU < 0.78) body = vSecCol;
                    else if (uU >= 0.78 && uU < 0.88) body = vTertCol;
                  } else {
                    if (uU < 0.24) body = vSecCol;
                    else if (uU >= 0.52 && uU < 0.78) body = mix(baseWall, vSecCol, 0.36);
                    else if (uU >= 0.78 && uU < 0.88) body = vTertCol;
                  }
                } else if (facadePattern < 1.5) {
                  if (subVariant > 2.5) {
                    // Bright Champagne-Ivory Lotte Castle 49F & Officetel distant massing
                    body = mix(baseWall, vec3(0.26, 0.36, 0.48), 0.34);
                    glassMask = 0.55;
                    if (vM > totalH - floorH * 1.4) body = vAccentCol;
                  } else {
                    // Sleek silver-blue curtain-wall skyline (NEVER pitch-black!)
                    body = mix(max(vSecCol, vec3(0.14, 0.18, 0.23)), vec3(0.18, 0.28, 0.39), 0.52);
                    glassMask = 0.65;
                    if (vM > totalH - floorH * 1.4) body = vAccentCol;
                  }
                } else if (facadePattern < 2.5) {
                  body = subVariant < 0.5 ? mix(baseWall, vSecCol, 0.75) : mix(vSecCol, baseWall, 0.22);
                } else if (facadePattern < 3.5 && vM > totalH - floorH * 2.2) {
                  body = vAccentCol;
                } else if (facadePattern > 4.5 && facadePattern < 5.5) {
                  body = mix(baseWall, vSecCol, 0.35);
                } else if (facadePattern > 7.5 && facadePattern < 8.5) {
                  // Pattern 8: Vertical Ribbon & Continuous Highlight-Stripe distant massing
                  float uR = fract(uM / 12.0);
                  body = (uR > 0.38 && uR < 0.44) ? vTertCol : (uR >= 0.44 && uR < 0.88) ? mix(baseWall, vSecCol, 0.72) : baseWall;
                  if (vM > totalH - floorH * 1.4) body = vAccentCol;
                } else if (facadePattern > 8.5) {
                  // Pattern 9: Diagonal Geometric Art-Wall distant massing
                  float dFar = fract(uM * 0.035 + (vM / totalH) * 0.65);
                  body = dFar > 0.72 ? vAccentCol : dFar > 0.38 ? mix(baseWall, vSecCol, 0.85) : baseWall;
                } else if (vM > totalH - floorH * 1.4 && facadePattern < 6.5) {
                  body = vAccentCol;
                }
                // Authentic Korean South 통창 vs North 쪽창 even in distant LOD (>620m)!
                bool isNorthFar = vBldWorldNorm.z < -0.15 && (facadePattern < 0.5 || facadePattern > 1.5) && curtainLook < 0.85;
                float fYFar = fract(max(0.0, vM) / floorH);
                float winBand = isNorthFar
                  ? (smoothstep(0.46, 0.52, fYFar) * (1.0 - smoothstep(0.80, 0.85, fYFar)) * step(0.32, fract(uM / 6.8)) * step(fract(uM / 6.8), 0.72))
                  : (smoothstep(0.12, 0.20, fYFar) * (1.0 - smoothstep(0.84, 0.90, fYFar)));
                vec3 farGlassCol = mix(vec3(0.16, 0.25, 0.36), vec3(0.05, 0.07, 0.11), uNightMix);
                if (facadePattern > 0.5 && facadePattern < 1.5 && subVariant > 2.5) {
                  baseWall = mix(body, mix(vec3(0.24, 0.35, 0.48), vec3(0.06, 0.09, 0.13), uNightMix), winBand * 0.50);
                } else {
                  baseWall = mix(body, farGlassCol, winBand * (isNorthFar ? 0.48 : (0.50 + 0.22 * curtainLook)));
                }
                if (uResOcc > 0.005 && occFade > 0.01 && winBand > 0.2) {
                  float fIdx = floor(max(0.0, vM) / floorH);
                  float uIdx = floor(uM / 6.8);
                  float rH = bHash(vec2(uIdx + floor(seed * 71.0), fIdx + floor(seed * 43.0)));
                  float occ = step(1.0 - uResOcc * 0.82, rH) * occFade;
                  winGlow = mix(vec3(1.0, 0.76, 0.44), vec3(0.92, 0.95, 1.0), step(0.6, fract(rH * 11.3))) * occ * 0.75;
                }
              }
            } else if (role >= 1.5 && role < 2.5 && vM > -0.2) {
              if (vM < podiumH) {
                baseWall = vPodiumCol;
              } else if (facadePattern < 0.5) {
                // 3-zone shear wall: 0..0.18 white / 0.18..0.40 deep green or mid-grey / 0.40..1.0 green or light-mid grey
                float uS = clamp(uM, 0.0, 1.0);
                if (uS >= 0.18 && uS < 0.40) {
                  baseWall = subVariant > 0.5 ? vAccentCol : mix(baseWall, vSecCol, 0.54);
                } else if (uS >= 0.40) {
                  baseWall = subVariant > 1.5 ? vTertCol : subVariant > 0.5 ? vAccentCol : mix(baseWall, vSecCol, 0.36);
                }
              } else if (facadePattern > 2.5 && facadePattern < 3.5) {
                float uS = clamp(uM, 0.0, 1.0);
                float hN = clamp(vM / totalH, 0.0, 1.0);
                float dS = uS * 0.72 + hN * 0.85;
                baseWall = dS > 1.08 ? vAccentCol : dS > 0.68 ? vSecCol : baseWall;
              } else if (facadePattern > 8.5) {
                baseWall = vPodiumCol;
              } else if (vM > totalH - floorH * 1.6) {
                baseWall = vAccentCol;
              } else {
                baseWall = mix(baseWall, vSecCol, 0.30);
              }
            } else if (role >= 2.5 && role < 3.5 && vM > -0.2) {
              if (podiumMat > 2.5 && podiumMat < 3.5) {
                float bayC = fract(uM / 18.0);
                float isAtrium = step(0.18, bayC) * step(bayC, 0.54) * step(0.05, vM / totalH) * step(vM / totalH, 0.86);
                float isBand = smoothstep(0.55, 0.25, abs(vM - totalH * 0.37)) + smoothstep(0.55, 0.25, abs(vM - totalH * 0.82));
                baseWall = isBand > 0.3 ? vAccentCol : mix(baseWall, vec3(0.16, 0.24, 0.33), isAtrium * 0.78);
                glassMask = isAtrium > 0.5 ? 0.72 : 0.12;
                if (isAtrium > 0.5 && uComOcc > 0.005 && occFade > 0.01) {
                  winGlow = vec3(1.0, 0.86, 0.62) * (0.14 + 0.95 * uComOcc) * occFade;
                }
              } else {
                float fYOff = fract(max(0.0, vM) / floorH);
                float spandrel = step(fYOff, 0.24);
                vec3 offGlass = mix(vec3(0.06, 0.11, 0.17), vec3(0.02, 0.04, 0.08), uNightMix);
                baseWall = mix(offGlass, vSecCol * 1.15, spandrel * 0.82);
                glassMask = spandrel > 0.5 ? 0.15 : 0.78;
                if (uOffOcc > 0.005 && occFade > 0.01 && spandrel < 0.5) {
                  float fIdx = floor(max(0.0, vM) / floorH);
                  float floorHash = bHash(vec2(fIdx, floor(seed * 41.0)));
                  float lit = step(1.0 - uOffOcc, floorHash) * occFade;
                  winGlow = vec3(0.84, 0.92, 1.0) * lit * 0.90;
                }
              }
            } else if (role >= 7.5 && role < 8.5) {
              winGlow = vec3(1.0, 0.78, 0.44) * occFade * mix(0.22, 0.90, max(uResOcc, uComOcc));
            } else if (role >= 10.5 && role < 11.5) {
              winGlow = vTertCol * (0.08 + 1.25 * occFade * mix(0.35, 1.0, max(uResOcc, uComOcc)));
            } else if (role >= 14.5 && role < 15.5) {
              // Distant 이택지 상가주택: distinct brick/limestone/stucco massing + hourly 1F cafe glow
              if (vM < floorH * 1.05) {
                baseWall = mix(vSecCol, vec3(0.08, 0.09, 0.12), 0.55);
                winGlow = vTertCol * (0.06 + 0.95 * uComOcc) * occFade;
              } else {
                float fYIt = fract(max(0.0, vM) / floorH);
                float winB = smoothstep(0.20, 0.28, fYIt) * (1.0 - smoothstep(0.76, 0.84, fYIt));
                baseWall = mix(baseWall, vec3(0.07, 0.09, 0.12), winB * 0.36);
              }
            } else if (role >= 15.5) {
              // Distant 카림애비뉴 동탄 1차/2차: warm sandstone/terracotta massing + dark charcoal 1F band
              if (vM < floorH * 1.05) {
                baseWall = mix(vPodiumCol, vSecCol * 0.62, 0.48);
                winGlow = vTertCol * (0.06 + 0.85 * uComOcc) * occFade;
              } else {
                float fYK = fract(max(0.0, vM) / floorH);
                float winK = smoothstep(0.20, 0.26, fYK) * (1.0 - smoothstep(0.70, 0.76, fYK));
                baseWall = mix(baseWall, vSecCol * 0.48, winK * 0.42);
              }
            }
            diffuseColor.rgb = boostArchChroma(baseWall, glassMask, uNightMix);
          } else {
          // === FULL-DETAIL FOREGROUND & MIDGROUND PBR PATH (<= 3,800m) ===
          vec4 micro = texture2D(uMicroDetailTex, vec2(uM, vM) * 0.22);
          vec4 roofMicro = texture2D(uMicroDetailTex, vBldWorldPos.xz * 0.14);

          vec3 camDelta = cameraPosition - vBldWorldPos;
          vec3 viewDirW = camDelta / max(length(camDelta), 1e-4);
          float wnLen = length(vBldWorldNorm);
          vec3 safeNorm = wnLen > 1e-4 ? (vBldWorldNorm / wnLen) : vec3(0.0, 1.0, 0.0);
          float ndotv = clamp(abs(dot(safeNorm, viewDirW)), 0.0, 0.9995);
          float fresnel = pow(max(1.0 - ndotv, 1e-4), 3.2);
          vec3 daySkyLo = glassTintMode > 2.5
            ? vec3(0.12, 0.22, 0.32)
            : glassTintMode > 1.5
              ? vec3(0.11, 0.135, 0.165)
              : glassTintMode > 0.5
                ? vec3(0.075, 0.105, 0.145)
                : vec3(0.09, 0.16, 0.25);
          vec3 daySkyHi = glassTintMode > 2.5
            ? vec3(0.42, 0.56, 0.70)
            : glassTintMode > 1.5
              ? vec3(0.34, 0.39, 0.46)
              : glassTintMode > 0.5
                ? vec3(0.26, 0.34, 0.44)
                : vec3(0.34, 0.48, 0.64);
          vec3 daySkyRefl = mix(daySkyLo, daySkyHi, clamp(fresnel * 0.82 + 0.22, 0.0, 1.0));
          vec3 nightSkyRefl = vec3(0.015, 0.025, 0.045);
          vec3 skyReflCol = mix(daySkyRefl, nightSkyRefl, uNightMix);

          if (role < 0.5) {
            // === 0: WEATHERED ARCHITECTURAL ROOFTOP CONCRETE / URETHANE / BALLAST DECK ===
            // Realistic 2.5m concrete paver expansion joints + 10m bay drainage panels + aggregate grain!
            float slabX = smoothstep(0.93, 0.99, fract(vBldWorldPos.x * 0.40));
            float slabZ = smoothstep(0.93, 0.99, fract(vBldWorldPos.z * 0.40));
            float bayX = smoothstep(0.96, 0.995, fract(vBldWorldPos.x * 0.10));
            float bayZ = smoothstep(0.96, 0.995, fract(vBldWorldPos.z * 0.10));
            float slabTone = (bHash(floor(vBldWorldPos.xz * 0.20)) - 0.5) * 0.085;
            float drainBlotch = (bHash(floor(vBldWorldPos.xz * 0.06)) - 0.5) * 0.11;
            float seam = max(slabX, slabZ) * (0.09 + 0.07 * closeFade) + max(bayX, bayZ) * 0.12;
            // Subtle maintenance walkway concrete strip grid every 14m
            float walkStrip = step(0.90, fract(vBldWorldPos.x * 0.07)) * 0.08;
            baseWall = (baseWall * (0.94 + roofMicro.a * 0.14 + slabTone + drainBlotch - seam) + vec3(walkStrip * 0.35)) * mix(1.0, 0.28, uNightMix);
            customRough = 0.88;

          } else if (role < 1.5 && vM > -0.2) {
            // === 1: 8 GENUINELY DISTINCT DONGTAN 2 APARTMENT FACADE ARCHETYPES ===
            float floorIdx = floor(max(0.0, vM) / floorH);
            float fY = fract(max(0.0, vM) / floorH);
            bool isPodium = vM < podiumH;

            vec3 wallCol = baseWall * (0.965 + (micro.r - 0.5) * 0.06 * closeFade + (micro.b - 0.5) * 0.028);
            customRough = 0.76;

            if (isPodium) {
              vec2 pBump;
              float pRough;
              wallCol = samplePodiumSurface(vPodiumCol, podiumMat, uM, vM, closeFade, micro, pBump, pRough);
              localBump = pBump;
              customRough = pRough;
            }

            // Archetype-specific window bay geometry & color-blocking!
            float unitSpan = 13.6;
            float unitIdx = 0.0;
            float uUnit = 0.0;
            float bayLocalX = 0.5;
            float baySubId = 0.0;
            bool isLiving = false;
            float sillY = 0.24;
            float headY = 0.88;
            float winPadX = 0.08;
            float panes = 2.0;
            bool continuousSpandrel = false;
            bool noRailBars = false;
            bool woodSoffit = false;
            bool blackSash = false;

            if (facadePattern < 0.5) {
              // --- PATTERN 0: PRUGIO ---
              // Vertical alternating color-block columns from 4F to roof (NO green horizontal top band!):
              // [0.00..0.24] Dark Charcoal S 6500-N vertical window-stack column (패턴적용)
              // [0.24..0.52] Crisp Off-White S 1000-N vertical column
              // [0.52..0.78] Light-Mid Grey S 3000-N vertical bay column
              // [0.78..0.88] Narrow Muted British Green S 6510-B50G vertical accent spine!
              // [0.88..1.00] Crisp Off-White S 1000-N vertical frame return
              unitSpan = 16.4;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);

              bool isCharcoalCol = uUnit < 0.24;
              bool isWhiteCol1 = uUnit >= 0.24 && uUnit < 0.52;
              bool isGreyCol = uUnit >= 0.52 && uUnit < 0.78;
              bool isGreenSpine = uUnit >= 0.78 && uUnit < 0.88;

              if (!isPodium) {
                vec3 midGreyCol = subVariant > 2.5 ? vSecCol : mix(baseWall, vSecCol, 0.36);
                vec3 darkStackCol = subVariant > 2.5 ? vAccentCol : vSecCol;
                if (isCharcoalCol) {
                  wallCol = mix(wallCol, darkStackCol, 0.96);
                  continuousSpandrel = true;
                } else if (isGreyCol) {
                  wallCol = mix(wallCol, midGreyCol, 0.94);
                } else if (isGreenSpine) {
                  wallCol = mix(wallCol, vTertCol, 0.96);
                }
                // Crisp subtle white frame separator lines between color columns
                float colEdge = smoothstep(0.012, 0.0, abs(uUnit - 0.24)) + smoothstep(0.012, 0.0, abs(uUnit - 0.78)) + smoothstep(0.012, 0.0, abs(uUnit - 0.88));
                wallCol = mix(wallCol, baseWall, clamp(colEdge, 0.0, 1.0) * 0.82);
                // Crisp 1.0m white horizontal top parapet cap
                if (vM > totalH - 1.15) {
                  wallCol = baseWall;
                  continuousSpandrel = false;
                } else if (fY > 0.89) {
                  // Crisp thin white inter-floor slab dividers across ALL columns (incl. dark charcoal 패턴적용!)
                  wallCol = mix(wallCol, baseWall, isCharcoalCol ? 0.52 : 0.72);
                }
              }

              // 5 vertical bays inside 16.4m Prugio module
              if (isCharcoalCol) { bayLocalX = uUnit / 0.24; baySubId = 0.0; isLiving = true; panes = 3.0; }
              else if (isWhiteCol1) { bayLocalX = (uUnit - 0.24) / 0.28; baySubId = 1.0; isLiving = true; panes = 3.0; }
              else if (isGreyCol) { bayLocalX = (uUnit - 0.52) / 0.26; baySubId = 2.0; isLiving = false; panes = 2.0; }
              else if (isGreenSpine) { bayLocalX = (uUnit - 0.78) / 0.10; baySubId = 3.0; isLiving = false; panes = 1.0; }
              else { bayLocalX = (uUnit - 0.88) / 0.12; baySubId = 4.0; isLiving = false; panes = 1.0; }

              sillY = isLiving ? 0.14 : 0.24;
              headY = 0.88;
              winPadX = isGreenSpine ? 0.16 : 0.08;

            } else if (facadePattern < 1.5) {
              // --- PATTERN 1: DONGTAN STATION 40F-49F FULL CURTAIN-WALL TOWERS ---
              if (subVariant > 2.5) {
                // Bright Champagne-Ivory & Cool Blue-Silver Curtain Wall (동탄역 롯데캐슬 49F & 오피스텔 A·B동!)
                unitSpan = 4.2;
                unitIdx = floor(uM / unitSpan);
                uUnit = fract(uM / unitSpan);
                bayLocalX = uUnit;
                baySubId = mod(unitIdx, 4.0);
                isLiving = mod(unitIdx, 2.0) < 0.5;
                sillY = 0.13;
                headY = 0.89;
                winPadX = 0.095; // Crisp bright warm champagne-ivory vertical architectural piers!
                panes = 2.0;
                continuousSpandrel = true;
                noRailBars = true;
                blackSash = false;
                if (!isPodium) {
                  // Bright champagne-ivory piers + champagne-silver horizontal ribs (NO dark black-brown walls!)
                  wallCol = mix(baseWall, vSecCol, 0.22);
                  if (vM > totalH - floorH * 1.5) wallCol = mix(baseWall, vAccentCol, 0.82);
                }
              } else {
                // Dark Metallic Curtain-Wall Skyscrapers (디에트르/예미지/유림/파라곤)
                unitSpan = 2.9;
                unitIdx = floor(uM / unitSpan);
                uUnit = fract(uM / unitSpan);
                bayLocalX = uUnit;
                baySubId = mod(unitIdx, 4.0);
                isLiving = mod(unitIdx, 2.0) < 0.5;
                sillY = 0.10;
                headY = 0.90;
                winPadX = 0.055;
                panes = 2.0;
                continuousSpandrel = true;
                noRailBars = true;
                blackSash = true;
                if (!isPodium) {
                  wallCol = mix(wallCol, vSecCol, 0.75);
                  if (vM > totalH - floorH * 1.4) wallCol = mix(wallCol, vAccentCol, 0.92);
                }
              }

            } else if (facadePattern < 2.5) {
              // --- PATTERN 2: BANDO UBORA (2A Warm Terracotta Frame / 2B Dark Charcoal Tight-Slab Grid) ---
              if (subVariant < 0.5) {
                // 2A: warm terracotta bays framed in crisp bright white borders
                unitSpan = 12.8;
                unitIdx = floor(uM / unitSpan);
                uUnit = fract(uM / unitSpan);
                bool isWhiteFrame = uUnit < 0.11 || uUnit > 0.89 || vM > totalH - floorH * 0.95;
                if (!isPodium) {
                  wallCol = isWhiteFrame ? baseWall : mix(wallCol, vSecCol, 0.96); // Bold warm terracotta fill!
                }
                float innerU = clamp((uUnit - 0.11) / 0.78, 0.0, 1.0);
                float subBay = floor(innerU * 3.0);
                bayLocalX = fract(innerU * 3.0);
                baySubId = subBay;
                isLiving = subBay < 0.5 || subBay > 1.5;
                sillY = 0.22;
                headY = 0.86;
                winPadX = isWhiteFrame ? 1.0 : 0.11;
                panes = 2.0;
              } else {
                // 2B: tight white horizontal floor-slab bands slicing across charcoal window stacks
                unitSpan = 9.6;
                unitIdx = floor(uM / unitSpan);
                uUnit = fract(uM / unitSpan);
                float subBay = floor(uUnit * 3.0);
                bayLocalX = fract(uUnit * 3.0);
                baySubId = subBay;
                isLiving = subBay < 1.5;
                sillY = 0.16;
                headY = 0.82;
                winPadX = 0.07;
                panes = 2.0;
                blackSash = true;
                if (!isPodium) {
                  // Strong crisp white horizontal slab band at top 18% of every single floor
                  bool isDarkWing = mod(unitIdx, 3.0) < 2.0;
                  vec3 stackCol = isDarkWing ? vSecCol : vAccentCol;
                  wallCol = fY > 0.81 ? baseWall : mix(wallCol, stackCol, 0.95);
                }
              }

            } else if (facadePattern < 3.5) {
              // --- PATTERN 3: SIBEOM MODERN HORIZONTAL-RIBBON SLABS (더샵 2023 / 우남 / 한화 / 계룡) ---
              // Wide 3-bay panoramic horizontal window ribbons + crisp continuous horizontal white floor eyebrows + 2F top brand collar!
              unitSpan = 12.6;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              bool isWideCenter = uUnit >= 0.28 && uUnit < 0.74;
              bayLocalX = uUnit < 0.28 ? (uUnit / 0.28) : isWideCenter ? ((uUnit - 0.28) / 0.46) : ((uUnit - 0.74) / 0.26);
              baySubId = uUnit < 0.28 ? 0.0 : isWideCenter ? 1.0 : 2.0;
              isLiving = isWideCenter;
              sillY = 0.22;
              headY = 0.82;
              winPadX = 0.05;
              panes = isWideCenter ? 4.0 : 2.0;
              if (!isPodium) {
                // Strong horizontal ribbon emphasis: bright floor ribbon (0..0.22 & 0.82..1.0) vs dark horizontal window band
                if (fY >= 0.20 && fY <= 0.84) wallCol = mix(wallCol, vSecCol, 0.48);
                // Bold 2.2-floor top brand collar (Posco Prussian blue / Hanwha terracotta / Woonam slate / Gyeryong moss)
                if (vM > totalH - floorH * 2.2) {
                  wallCol = mix(wallCol, vAccentCol, 0.94);
                  customRough = 0.60;
                } else if (vM > totalH - floorH * 2.38) {
                  wallCol = mix(wallCol, vTertCol, 0.92);
                }
              }

            } else if (facadePattern < 4.5) {
              // --- PATTERN 4: LAKESIDE RED-BRICK PODIUM + WARM ESPRESSO TOWERS (린스트라우스 더레이크/더센트럴) ---
              unitSpan = 10.8;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              float subBay = floor(uUnit * 2.0);
              bayLocalX = fract(uUnit * 2.0);
              baySubId = subBay;
              isLiving = subBay < 0.5;
              sillY = isPodium ? 0.08 : 0.16;
              headY = isPodium ? 0.90 : 0.86;
              winPadX = isPodium ? 0.12 : 0.07;
              panes = isPodium ? 2.0 : 3.0;
              blackSash = true;
              if (!isPodium) {
                // Warm espresso-brown vertical framing piers & bronze top cornice
                bool isPier = uUnit < 0.08 || uUnit > 0.92 || abs(uUnit - 0.5) < 0.04;
                if (isPier) wallCol = mix(wallCol, vSecCol, 0.92);
                if (vM > totalH - floorH * 1.15) wallCol = mix(wallCol, vSecCol, 0.95);
              }

            } else if (facadePattern < 5.5) {
              // --- PATTERN 5: 2024-2026 CHIC 2-TONE GREY + BLACK SASH 입면분할창 (호반써밋 / 파크릭스 / 아이파크 / e편한세상) ---
              unitSpan = 11.4;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              float blockY = floor(floorIdx / 4.0);
              bool isDarkBlock = mod(unitIdx + blockY, 2.0) < 0.5;
              float subBay = floor(uUnit * 3.0);
              bayLocalX = fract(uUnit * 3.0);
              baySubId = subBay;
              isLiving = subBay < 1.5;
              sillY = 0.09; // Tall floor-to-ceiling 입면분할창!
              headY = 0.90;
              winPadX = 0.075;
              panes = 2.0;
              noRailBars = true; // Frameless glass 입면분할창 (no horizontal iron bars!)
              blackSash = true;
              if (!isPodium) {
                wallCol = isDarkBlock ? mix(wallCol, vSecCol, 0.62) : wallCol;
                if (vM > totalH - floorH * 1.1) wallCol = mix(wallCol, vAccentCol, 0.92);
              }

            } else if (facadePattern < 6.5) {
              // --- PATTERN 6: GALLERY ART-WALL HYBRID (힐스테이트 / 자이 / 롯데캐슬 알바트로스) ---
              // Double-floor paired vertical window groupings + decorative 6-floor horizontal stone belts!
              unitSpan = 13.6;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              bool isLiv = uUnit < 0.36;
              bool isMid = uUnit >= 0.36 && uUnit < 0.68;
              bayLocalX = isLiv ? (uUnit / 0.36) : isMid ? ((uUnit - 0.36) / 0.32) : ((uUnit - 0.68) / 0.32);
              baySubId = isLiv ? 0.0 : isMid ? 1.0 : 2.0;
              isLiving = isLiv;
              sillY = 0.16;
              headY = 0.87;
              winPadX = 0.085;
              panes = isLiv ? 3.0 : 2.0;
              if (!isPodium) {
                // Double-floor vertical spandrel pairing (connects even+odd floor windows into dramatic 2-story frames!)
                bool pairLink = (mod(floorIdx, 2.0) < 0.5 && fY > headY) || (mod(floorIdx, 2.0) >= 0.5 && fY < sillY);
                if (pairLink && bayLocalX > winPadX && bayLocalX < 1.0 - winPadX) {
                  wallCol = mix(wallCol, vSecCol, 0.88);
                }
                // Decorative stone belt every 6 floors
                if (mod(floorIdx, 6.0) < 0.5 && fY < 0.14) wallCol = mix(wallCol, vPodiumCol, 0.72);
                if (vM > totalH - floorH * 1.4) wallCol = mix(wallCol, vAccentCol, 0.94);
              }

            } else if (facadePattern < 7.5) {
              // --- PATTERN 7: LOW-RISE B-BLOCK TERRACE HOUSES & ECO-DENSITY (로렌하우스 / 테라스 / 부영 / LH) ---
              unitSpan = 10.4;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              float subBay = floor(uUnit * 2.0);
              bayLocalX = fract(uUnit * 2.0);
              baySubId = subBay;
              isLiving = subBay < 0.5;
              sillY = subVariant > 1.5 ? 0.10 : 0.14;
              headY = 0.86;
              winPadX = 0.09;
              panes = 3.0;
              woodSoffit = true; // Warm cedar-wood balcony ceiling soffits!
              if (!isPodium) {
                if (subVariant > 1.5) {
                  // 7C: Brick & Limestone Townhouse Terrace (B-block red/tan brick facade with crisp floor slabs!)
                  vec2 brBump;
                  float brRough;
                  wallCol = samplePodiumSurface(baseWall, 2.0, uM, vM, closeFade, micro, brBump, brRough);
                  localBump = brBump;
                  customRough = brRough;
                  if (fY > 0.86 || fY < 0.08) wallCol = mix(wallCol, vSecCol, 0.80);
                } else {
                  // Warm eco neutral wall with subtle horizontal masonry reveal
                  if (vM > totalH - floorH * 0.75) wallCol = mix(wallCol, vSecCol, 0.82);
                }
              }

            } else if (facadePattern < 8.5) {
              // --- PATTERN 8: VERTICAL RIBBON & CONTINUOUS HIGHLIGHT-STRIPE APARTMENTS ---
              // Alternating crisp vertical columns + continuous vertical highlight architectural spine running floor-to-roof!
              unitSpan = 12.0;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              bool isLeftRibbon = uUnit < 0.38;
              bool isAccentSpine = uUnit >= 0.38 && uUnit < 0.44;
              bool isRecessRibbon = uUnit >= 0.44 && uUnit < 0.88;
              if (!isPodium) {
                if (isAccentSpine) {
                  wallCol = mix(wallCol, vTertCol, 0.96);
                } else if (isRecessRibbon) {
                  wallCol = mix(wallCol, vSecCol, 0.84);
                }
                if (vM > totalH - floorH * 1.45) {
                  wallCol = mix(wallCol, vAccentCol, 0.94);
                }
              }
              if (isLeftRibbon) { bayLocalX = uUnit / 0.38; baySubId = 0.0; isLiving = true; panes = 3.0; winPadX = 0.075; }
              else if (isAccentSpine) { bayLocalX = 0.5; baySubId = 1.0; isLiving = false; panes = 1.0; winPadX = 1.0; }
              else if (isRecessRibbon) { bayLocalX = (uUnit - 0.44) / 0.44; baySubId = 2.0; isLiving = true; panes = 3.0; winPadX = 0.08; }
              else { bayLocalX = (uUnit - 0.88) / 0.12; baySubId = 3.0; isLiving = false; panes = 1.0; winPadX = 0.22; }
              sillY = isLiving ? 0.15 : 0.24;
              headY = 0.87;

            } else {
              // --- PATTERN 9: DIAGONAL / STEPPED GEOMETRIC ART-WALL REPAINT FACADE ---
              // Sweeping modern Korean repaint diagonal color-blocks + razor-sharp highlight diagonal stripe!
              unitSpan = 12.4;
              unitIdx = floor(uM / unitSpan);
              uUnit = fract(uM / unitSpan);
              float subBay = floor(uUnit * 3.0);
              bayLocalX = fract(uUnit * 3.0);
              baySubId = subBay;
              isLiving = subBay < 1.5;
              sillY = 0.16;
              headY = 0.86;
              winPadX = 0.08;
              panes = isLiving ? 3.0 : 2.0;
              if (!isPodium) {
                float hNormM = clamp(vM / totalH, 0.0, 1.0);
                float diagWave = fract(uM * 0.032 + hNormM * 0.68);
                if (diagWave > 0.72) {
                  wallCol = mix(wallCol, vAccentCol, 0.90);
                } else if (diagWave > 0.67) {
                  wallCol = mix(wallCol, vTertCol, 0.96);
                } else if (diagWave > 0.34) {
                  wallCol = mix(wallCol, vSecCol, 0.82);
                }
                if (vM > totalH - floorH * 1.25) wallCol = mix(wallCol, vAccentCol, 0.94);
              }
            }

            // Explicit per-complex balconyMode overrides (0=pattern default, 1=curtain_wall_flush, 2=black-sash 입면분할창, 3=deep cedar terrace)
            if (balconyMode > 0.5 && balconyMode < 1.5) {
              continuousSpandrel = true;
              noRailBars = true;
              sillY = min(sillY, 0.13);
            } else if (balconyMode > 1.5 && balconyMode < 2.5) {
              noRailBars = true;
              blackSash = true;
              sillY = min(sillY, 0.10);
            } else if (balconyMode > 2.5) {
              woodSoffit = true;
              sillY = min(sillY, 0.14);
            }

            // === TASK A: REAL KOREAN APARTMENT ORIENTATION (+Z = SOUTH 통창, -Z = NORTH 쪽창) ===
            // Applies to residential facades (NOT 360° full curtain-wall glass skyscrapers like Lotte Castle 49F!)
            bool isFullCurtainSkyscraper = (facadePattern > 0.5 && facadePattern < 1.5) && curtainLook >= 0.85;
            bool isNorthRear = (safeNorm.z < -0.15) && !isPodium && !isFullCurtainSkyscraper;
            bool isSouthFront = (safeNorm.z > 0.15) && !isPodium && !isFullCurtainSkyscraper;
            bool isNorthStairCore = false;
            bool isNorthAcBay = false;

            if (isSouthFront) {
              // South-facing (남향·남동향·남서향): Wide panoramic 3-bay/4-bay full-height balcony 통창!
              sillY = min(sillY, 0.10);
              headY = max(headY, 0.90);
              if (winPadX < 0.45) winPadX = min(winPadX, 0.072);
              panes = max(panes, isLiving ? 3.0 : 2.0);
            } else if (isNorthRear) {
              // North-facing (북향·북동향·북서향 배면): Solid concrete wall + compact upper-half 쪽창 + AC louver + vertical stairwell core!
              continuousSpandrel = false;
              noRailBars = true;
              bool isCoreSlot = (baySubId > 1.5 && baySubId < 2.5);
              bool isAcSlot = (!isCoreSlot) && (baySubId >= 0.9 && baySubId < 1.5) && mod(unitIdx, 2.0) < 0.5;
              if (isCoreSlot) {
                // Continuous vertical stairwell / elevator lobby window spanning floor-to-floor!
                isNorthStairCore = true;
                sillY = 0.06;
                headY = 0.94;
                winPadX = 0.34;
                panes = 1.0;
              } else if (isAcSlot) {
                // Compact grey aluminum outdoor-unit AC louver grille (실외기실 루버)
                isNorthAcBay = true;
                sillY = 0.24;
                headY = 0.78;
                winPadX = 0.26;
                panes = 1.0;
              } else {
                // Compact upper-half Korean rear 쪽창 (tall ~44% solid concrete lower wall, ~40% window height, narrow width!)
                sillY = 0.44;
                headY = 0.84;
                if (winPadX < 0.45) winPadX = max(winPadX, 0.26);
                panes = 2.0;
              }
            }

            // Continuous curtain-wall / dark-stack vertical spandrel glass between floors
            if (!isPodium && continuousSpandrel && vM < totalH - floorH * 0.8) {
              float inSpanX = step(winPadX, bayLocalX) * step(bayLocalX, 1.0 - winPadX);
              if (inSpanX > 0.5 && (fY < sillY || fY > headY)) {
                if (facadePattern < 0.5) {
                  // Hero Prugio S 6500-N painted charcoal inter-floor spandrel (calibrated so not crushed black!)
                  wallCol = mix(vSecCol, vec3(0.14, 0.145, 0.155), 0.22);
                  customRough = 0.64;
                } else if (subVariant > 2.5) {
                  // Lotte Castle bright champagne-silver metallic horizontal spandrel ribbon!
                  float spCenter = smoothstep(0.05, 0.12, fY) * (1.0 - smoothstep(0.88, 0.95, fY));
                  wallCol = mix(vSecCol, baseWall, 0.45 * (1.0 - spCenter));
                  metalMask = 0.28;
                  customRough = 0.40;
                } else {
                  // Station skyscraper reflective sky-blue/silver spandrel glass + brushed anodized transom (NO pitch-black!)
                  float transom = step(0.94, fY) + step(fY, 0.05);
                  if (transom > 0.5) {
                    wallCol = mix(vec3(0.20, 0.22, 0.25), max(vSecCol, vec3(0.18, 0.20, 0.23)) * 0.88, 0.6);
                    metalMask = 0.45;
                    customRough = 0.36;
                  } else {
                    vec3 spandrelBase = mix(max(vSecCol, vec3(0.12, 0.15, 0.19)), vec3(0.12, 0.20, 0.29), 0.55);
                    wallCol = mix(spandrelBase, skyReflCol, mix(0.56 + 0.34 * fresnel, 0.22, uNightMix));
                    glassMask = 0.84 * detailFade;
                    customRough = 0.14;
                  }
                }
              }
            }

            // Anti-aliased window aperture
            vec2 winFw = vec2(0.012, 0.015);
            float inWin = winPadX < 0.45 ? aaRect(vec2(bayLocalX, fY), vec2(winPadX, sillY), vec2(1.0 - winPadX, headY), winFw) : 0.0;

            // 1F alternating piloti recessed lobby bays (ground-mounted towers only!)
            if (floorIdx < 0.5 && isLiving && facadePattern != 4.0 && podiumH > 0.5) {
              wallCol *= 0.24;
              inWin = 0.0;
            }

            // Deep recessed balcony overhang lintel (warm cedar wood on Pattern 7 terrace houses!)
            float bevelTop = smoothstep(headY + 0.065, headY, fY) * step(headY - 0.06, fY) * step(winPadX - 0.02, bayLocalX) * step(bayLocalX, 1.0 - winPadX + 0.02);
            if (woodSoffit && bevelTop > 0.1) {
              wallCol = mix(wallCol, vec3(0.24, 0.14, 0.07), bevelTop * 0.82 * detailFade);
            } else {
              wallCol *= (1.0 - bevelTop * 0.42 * detailFade);
            }

            float winArea = inWin * detailFade;
            if (winArea > 0.02) {
              vec2 wUV = clamp(vec2(
                (bayLocalX - winPadX) / max(0.01, 1.0 - 2.0 * winPadX),
                (fY - sillY) / max(0.01, headY - sillY)
              ), 0.0, 1.0);

              bool isLouver = isNorthAcBay || ((facadePattern < 0.5 || facadePattern > 5.5) && (baySubId > 1.5) && (wUV.x > 0.74) && !isPodium && !isNorthStairCore);

              float paneFrac = fract(wUV.x * panes);
              float sashLine = step(0.91, paneFrac) + step(paneFrac, 0.065);
              float outerFrame = step(wUV.y, 0.055) + step(0.945, wUV.y) + step(wUV.x, 0.03) + step(0.97, wUV.x);
              // 입면분할창 horizontal mullion split at 34% height on South front / Pattern 5 / balconyMode == 2 (skip on North 쪽창!)
              float splitBar = (!isNorthRear && ((facadePattern > 4.5 && facadePattern < 5.5) || (balconyMode > 1.5 && balconyMode < 2.5)))
                ? (1.0 - smoothstep(0.015, 0.032, abs(wUV.y - 0.34)))
                : 0.0;

              float railY = isLiving ? 0.36 : 0.26;
              float handrailBar = noRailBars ? 0.0 : (1.0 - smoothstep(0.016, 0.034, abs(wUV.y - railY)));
              float metalPicket = noRailBars ? 0.0 : ((1.0 - glassBal) * step(wUV.y, railY) * (1.0 - smoothstep(0.04, 0.095, abs(fract(wUV.x * (isLiving ? 16.0 : 8.0)) - 0.5))));

              if (isLouver) {
                float slatPhase = fract(vM * 9.0);
                float slats = smoothstep(0.35, 0.55, slatPhase);
                wallCol = mix(vec3(0.14, 0.16, 0.18), vec3(0.28, 0.31, 0.34), slats);
                localBump.y = (slats - 0.5) * 0.80 * closeFade;
                metalMask = 0.32;
                customRough = 0.50;
              } else if (sashLine > 0.5 || outerFrame > 0.5 || splitBar > 0.5) {
                vec3 sashCol = blackSash
                  ? vec3(0.085, 0.095, 0.110)
                  : mix(vec3(0.18, 0.20, 0.23), max(vSecCol, vec3(0.16, 0.18, 0.20)) * 0.72, clamp(0.45 + curtainLook * 0.55, 0.0, 1.0));
                wallCol = mix(wallCol, sashCol, winArea);
                metalMask = 0.26 + curtainLook * 0.18;
                customRough = 0.44;
                localBump = vec2(0.0, (step(0.945, wUV.y) - step(wUV.y, 0.055)) * 0.42 * closeFade);
              } else if ((handrailBar > 0.5 || metalPicket > 0.5) && closeFade > 0.04) {
                wallCol = mix(wallCol, vec3(0.12, 0.14, 0.17), 0.88 * closeFade);
                metalMask = 0.45;
                customRough = 0.38;
              } else if (isNorthStairCore) {
                // Vertical stairwell / elevator core window: bright frosted sky-reflecting daytime glass, warm soft lobby glow at night
                glassMask = winArea * 0.82;
                customRough = 0.18;
                vec3 stairDay = mix(vec3(0.16, 0.22, 0.28), skyReflCol, 0.55 + 0.30 * fresnel);
                wallCol = mix(stairDay, vec3(0.12, 0.10, 0.08), uNightMix * 0.75);
                winGlow = vec3(1.0, 0.88, 0.66) * occFade * mix(0.22, 0.88, uResOcc);
              } else {
                glassMask = winArea;
                customRough = 0.15;
                float rHash = bHash(vec2(unitIdx * 4.0 + baySubId + floor(seed * 97.0), floorIdx + floor(seed * 53.0)));
                vec3 roomEmissive = vec3(0.0);
                vec3 interiorCol = vec3(0.10, 0.12, 0.14);
                if (distCam < 2000.0) {
                  interiorCol = traceKoreanRoomInterior(
                    wUV,
                    vBldWorldPos,
                    vBldWorldNorm,
                    rHash,
                    isLiving && !isNorthRear,
                    uNightMix,
                    uResOcc,
                    roomEmissive
                  );
                } else if (uResOcc > 0.005 && occFade > 0.01) {
                  float activeProb = isNorthRear ? uResOcc * 0.50 : (isLiving ? uResOcc : uResOcc * 0.68);
                  float isOcc = step(1.0 - activeProb, rHash) * occFade;
                  vec3 kelvin = isLiving
                    ? mix(vec3(1.0, 0.78, 0.48), vec3(0.92, 0.95, 1.0), step(0.45, fract(rHash * 17.3)))
                    : vec3(1.0, 0.68, 0.36);
                  roomEmissive = kelvin * isOcc * 0.95;
                }

                float recessAO = mix(0.62, 1.0, smoothstep(0.98, 0.62, wUV.y)) * mix(0.76, 1.0, smoothstep(0.0, 0.10, min(wUV.x, 1.0 - wUV.x)));
                float balTint = (!isNorthRear && isLiving && wUV.y < railY) ? mix(0.18, 0.42, glassBal) : 0.0;
                float reflMix = mix(clamp(0.54 + 0.36 * fresnel + balTint, 0.0, 0.92), 0.14 + 0.18 * fresnel, uNightMix);
                vec3 glassTint = mix(skyReflCol, vec3(0.14, 0.24, 0.34), balTint * 0.55);
                wallCol = mix(interiorCol, glassTint, reflMix) * mix(recessAO, 1.0, uNightMix * 0.55);
                winGlow = roomEmissive * (1.0 - balTint * 0.25);
              }
            }

            float slabLine = 1.0 - 0.15 * smoothstep(0.92, 0.99, fY) * detailFade;
            float podiumShadow = 1.0 - 0.22 * smoothstep(0.0, 1.1, max(0.0, podiumH - vM)) * smoothstep(1.4, 0.0, abs(vM - podiumH));
            float groundAO = mix(0.68, 1.0, smoothstep(0.0, 2.4, vM));
            baseWall = wallCol * slabLine * podiumShadow * groundAO;

          } else if (role < 2.5 && vM > -0.2) {
            // === 2: KOREAN APARTMENT SIDE SHEAR WALL (측벽, uM is exact normalized [0..1] across gable width!) ===
            bool isPodium = vM < podiumH;
            vec3 wallCol = baseWall * (0.965 + (micro.r - 0.5) * 0.06 * closeFade);
            customRough = 0.76;

            if (isPodium) {
              vec2 pBump;
              float pRough;
              wallCol = samplePodiumSurface(vPodiumCol, podiumMat, uM * 11.5, vM, closeFade, micro, pBump, pRough);
              localBump = pBump;
              customRough = pRough;
            } else {
              float uSide = clamp(uM, 0.0, 1.0);
              float hNorm = clamp(vM / totalH, 0.0, 1.0);

              if (facadePattern < 0.5) {
                // --- SIDEWALL 0: 3-ZONE PRUGIO SHEAR WALL ---
                // [0.00..0.18] S 1000-N crisp white edge
                // [0.18..0.40] Emphasized stripe (Deep British Green #225253 on A/B, Mid Grey S 4000-N on standard)
                // [0.40..1.00] Main panel (Deep Green #225253 on A, Muted Green #416b6f on B, Light-Mid Grey S 3000-N on standard)
                if (uSide >= 0.18 && uSide < 0.40) {
                  if (subVariant > 2.5) {
                    wallCol = mix(wallCol, vSecCol, 0.92);
                  } else if (subVariant > 0.5) {
                    wallCol = vAccentCol; // Both 강조측벽A & B use Deep British Green S 7020-B50G stripe!
                  } else {
                    wallCol = mix(baseWall, vSecCol, 0.54); // 일반측벽 middle band: S 4000-N mid neutral grey!
                  }
                } else if (uSide >= 0.40) {
                  if (subVariant > 2.5) {
                    wallCol = mix(wallCol, vSecCol, 0.86);
                  } else if (subVariant > 0.5 && subVariant < 1.5) {
                    wallCol = vAccentCol; // 강조측벽A: Deep British Green S 7020-B50G
                  } else if (subVariant > 1.5) {
                    wallCol = vTertCol;   // 강조측벽B: Muted British Green S 6510-B50G
                  } else {
                    wallCol = mix(baseWall, vSecCol, 0.36); // 일반측벽: Light-Mid Neutral Grey S 3000-N
                  }
                }
                if (vM > totalH - 1.15 && subVariant <= 2.5) {
                  wallCol = mix(wallCol, baseWall, 0.65);
                }
                // Crisp architectural formwork panel grid + exact vertical zone grooves (0.18, 0.40, 0.70)
                float pJointX = smoothstep(0.955, 0.992, fract(uSide * 6.0));
                float pJointY = smoothstep(0.94, 0.99, fract(max(0.0, vM) / floorH));
                wallCol *= (1.0 - max(pJointX, pJointY) * 0.11 * detailFade);
                float vSeam = smoothstep(0.014, 0.0, abs(uSide - 0.18)) + smoothstep(0.014, 0.0, abs(uSide - 0.40)) + smoothstep(0.012, 0.0, abs(uSide - 0.70)) * 0.65;
                wallCol *= (1.0 - clamp(vSeam, 0.0, 1.0) * 0.22 * detailFade);

              } else if (facadePattern < 1.5) {
                // --- SIDEWALL 1: TWO-TONE VERTICAL SPLIT + HIGHLIGHT DIVIDER + TOP CROWN ---
                if (uSide > 0.56) wallCol = mix(wallCol, vSecCol, 0.92);
                if (uSide > 0.49 && uSide <= 0.56) wallCol = mix(wallCol, vTertCol, 0.95);
                if (vM > totalH - floorH * 1.4) wallCol = mix(wallCol, vAccentCol, 0.94);

              } else if (facadePattern < 2.5) {
                // --- SIDEWALL 2: CENTERED VERTICAL STRIPE & GALLERY ART-WALL ---
                if (uSide > 0.28 && uSide < 0.72) wallCol = mix(wallCol, vSecCol, 0.86);
                if (uSide > 0.38 && uSide < 0.52) wallCol = mix(wallCol, vAccentCol, 0.95);
                if (uSide > 0.52 && uSide < 0.61 && hNorm > 0.25) wallCol = mix(wallCol, vTertCol, 0.95);
                if (vM > totalH - floorH * 1.4) wallCol = mix(wallCol, vAccentCol, 0.95);

              } else if (facadePattern < 3.5) {
                // --- SIDEWALL 3: DIAGONAL GEOMETRIC SLASH SUPERGRAPHIC (Modern Korean Repaint!) ---
                float dBand = uSide * 0.72 + hNorm * 0.85;
                if (dBand > 1.12) {
                  wallCol = mix(wallCol, vAccentCol, 0.94);
                } else if (dBand > 1.05) {
                  wallCol = mix(wallCol, vTertCol, 0.97);
                } else if (dBand > 0.66) {
                  wallCol = mix(wallCol, vSecCol, 0.88);
                }
                if (vM > totalH - floorH * 1.1) wallCol = mix(wallCol, vAccentCol, 0.95);

              } else if (facadePattern < 4.5) {
                // --- SIDEWALL 4: CHEVRON / UPPER L-FRAME GEOMETRIC WRAP ---
                bool inFrame = (uSide > 0.16 && uSide < 0.34 && hNorm > 0.22) || (hNorm > 0.76 && uSide > 0.16 && uSide < 0.86);
                bool inHairline = (abs(uSide - 0.35) < 0.025 && hNorm > 0.22 && hNorm <= 0.76) || (abs(hNorm - 0.75) < 0.022 && uSide > 0.34 && uSide < 0.86);
                if (uSide > 0.34 && uSide < 0.86 && hNorm <= 0.76) wallCol = mix(wallCol, vSecCol, 0.72);
                if (inFrame) wallCol = mix(wallCol, vAccentCol, 0.95);
                if (inHairline) wallCol = mix(wallCol, vTertCol, 0.96);

              } else if (facadePattern < 5.5) {
                // --- SIDEWALL 5: FRAMED INSET (Crisp outer border framing recessed center / Bando 2A/2B) ---
                if (subVariant > 0.5 && subVariant < 1.5) {
                  wallCol = mix(wallCol, vSecCol, 0.84);
                  if (fract(max(0.0, vM) / floorH) > 0.82) wallCol = mix(wallCol, baseWall, 0.75);
                } else {
                  if (uSide > 0.16 && uSide < 0.84) wallCol = mix(wallCol, vSecCol, 0.92);
                  if (abs(uSide - 0.16) < 0.02 || abs(uSide - 0.84) < 0.02) wallCol = mix(wallCol, vTertCol, 0.90);
                  if (vM > totalH - floorH * 1.2) wallCol = mix(wallCol, vAccentCol, 0.90);
                }

              } else if (facadePattern < 6.5) {
                // --- SIDEWALL 6: HORIZONTAL CROWN BAND (Sibeom / The Sharp / Hanwha / Woonam) ---
                if (uSide > 0.32 && uSide < 0.68) wallCol = mix(wallCol, vSecCol, 0.32);
                if (uSide > 0.44 && uSide < 0.56) wallCol = mix(wallCol, vAccentCol, 0.92);
                if (vM > totalH - floorH * 2.2) wallCol = mix(wallCol, vAccentCol, 0.95);
                else if (vM > totalH - floorH * 2.45) wallCol = mix(wallCol, vTertCol, 0.94);

              } else if (facadePattern < 7.5) {
                // --- SIDEWALL 7: 2024-2026 MINIMAL MONOCHROME (Hoban / IPark / Parkrix / Chic Repaints) ---
                if (uSide > 0.24 && uSide < 0.76) wallCol = mix(wallCol, vSecCol, 0.72);
                if (abs(uSide - 0.24) < 0.022 || abs(uSide - 0.76) < 0.022) wallCol = mix(wallCol, vAccentCol, 0.95);
                if (abs(uSide - 0.50) < 0.012) wallCol = mix(wallCol, vTertCol, 0.80);
                if (vM > totalH - floorH * 1.2) wallCol = mix(wallCol, vAccentCol, 0.95);

              } else if (facadePattern < 8.5) {
                // --- SIDEWALL 8: CORNER ACCENT PILASTERS & PINSTRIPES (Lotte Castle & Station Skyscrapers) ---
                if (subVariant > 2.5) {
                  // Bright Champagne-Ivory Lotte Castle side wall (ivory frame + light silver center + gold stripes!)
                  if (uSide > 0.20 && uSide < 0.80) wallCol = mix(baseWall, vSecCol, 0.55);
                  if ((uSide > 0.17 && uSide < 0.21) || (uSide > 0.79 && uSide < 0.83)) wallCol = vAccentCol;
                  if (vM > totalH - floorH * 1.5) wallCol = mix(baseWall, vAccentCol, 0.85);
                } else {
                  if ((uSide > 0.12 && uSide < 0.26) || (uSide > 0.74 && uSide < 0.88)) wallCol = mix(wallCol, vSecCol, 0.92);
                  if ((uSide > 0.26 && uSide < 0.305) || (uSide > 0.695 && uSide < 0.74)) wallCol = mix(wallCol, vTertCol, 0.96);
                  if (vM > totalH - floorH * 1.5) wallCol = mix(wallCol, vAccentCol, 0.95);
                }

              } else {
                // --- SIDEWALL 9: FULL-HEIGHT BRICK / LIMESTONE MASONRY GABLE (B-Block Terrace Houses) ---
                vec2 gBump;
                float gRough;
                float gableMat = podiumMat > 1.5 && podiumMat < 2.5 ? 2.0 : 1.0;
                wallCol = samplePodiumSurface(mix(baseWall, vPodiumCol, 0.35), gableMat, uM * 10.5, vM, closeFade, micro, gBump, gRough);
                localBump = gBump;
                customRough = gRough;
                if (uSide > 0.44 && uSide < 0.56) wallCol = mix(wallCol, vAccentCol, 0.25);
              }
            }

            float floorJoint = 1.0 - 0.065 * smoothstep(0.94, 0.99, fract(max(0.0, vM) / floorH)) * detailFade;
            float groundAO = mix(0.72, 1.0, smoothstep(0.0, 2.2, vM));
            baseWall = wallCol * floorJoint * groundAO;

          } else if (role < 3.5 && vM > -0.2) {
            // === 3: OFFICE / TECHNO VALLEY / LOTTE DEPT STORE CURTAIN WALL ===
            float fY = fract(max(0.0, vM) / floorH);
            float fX = fract(uM / 2.4);
            float floorIdx = floor(max(0.0, vM) / floorH);
            float bayIdx = floor(uM / 2.4);

            if (podiumMat > 2.5 && podiumMat < 3.5) {
              // Benoy + Haeahn Lotte Department Store Dongtan: sculpted ivory-white limestone louver panels
              // alternating with grand double/triple-height luxury showcase glass atrium portals!
              float bayCycle = fract(uM / 18.0);
              float isShowcaseAtrium = step(0.18, bayCycle) * step(bayCycle, 0.54) * step(0.05, vM / totalH) * step(vM / totalH, 0.86);
              float isGroundPortal = step(vM, floorH * 2.2) * step(0.06, bayCycle) * step(bayCycle, 0.94);
              float isTerraceBand = smoothstep(0.55, 0.25, abs(vM - totalH * 0.37)) + smoothstep(0.55, 0.25, abs(vM - totalH * 0.82));
              if (isTerraceBand > 0.3) {
                baseWall = vAccentCol;
                metalMask = 0.32;
                customRough = 0.42;
              } else if (isShowcaseAtrium > 0.5 || isGroundPortal > 0.5) {
                float mX = step(0.94, fract(uM * 0.45));
                float mY = step(0.92, fract(vM / floorH));
                if (mX + mY > 0.5) {
                  baseWall = vAccentCol * 0.75;
                  metalMask = 0.42;
                  customRough = 0.38;
                } else {
                  glassMask = 0.88 * detailFade;
                  customRough = 0.13;
                  baseWall = mix(vec3(0.07, 0.12, 0.18), skyReflCol * 1.1, 0.42 + 0.40 * fresnel);
                  winGlow = vec3(1.0, 0.86, 0.62) * (0.14 + 1.15 * uComOcc) * occFade;
                }
              } else {
                // Crisp matte ivory architectural vertical louvers over warm stone backing
                float lCycle = fract(uM * 1.65);
                float rib = smoothstep(0.12, 0.28, lCycle) * (1.0 - smoothstep(0.68, 0.84, lCycle));
                baseWall = mix(vSecCol * 0.82, baseWall * 1.02, rib);
                localBump.x = (smoothstep(0.10, 0.26, lCycle) - smoothstep(0.68, 0.86, lCycle)) * 0.52 * closeFade;
                customRough = 0.52;
              }
            } else if (step(fX, 0.075) + step(0.935, fX) + step(fY, 0.22) > 0.5) {
              // Crisp anodized silver-aluminum horizontal spandrel panels & vertical mullions (Techno Valley 지식산업센터)
              bool isSpandrel = fY < 0.22;
              vec3 frameBase = isSpandrel ? mix(baseWall * 0.72, vSecCol * 1.15, 0.45) : mix(vSecCol * 0.85, vec3(0.24, 0.28, 0.33), 0.5);
              baseWall = frameBase * (0.95 + (micro.b - 0.5) * 0.06);
              metalMask = isSpandrel ? 0.36 : 0.52;
              customRough = isSpandrel ? 0.40 : 0.34;
              localBump.y = isSpandrel ? 0.32 * closeFade : 0.0;
            } else {
              glassMask = 0.90 * detailFade;
              customRough = 0.13;
              // Subtle horizontal office blind & reflective low-E architectural blue-silver glass depth
              float blindShade = 0.86 + 0.14 * step(0.55, bHash(vec2(bayIdx, floorIdx + floor(seed * 19.0))));
              vec3 officeTint = mix(vec3(0.055, 0.105, 0.165) * blindShade, skyReflCol * 1.15, 0.46 + 0.44 * fresnel);
              baseWall = mix(officeTint, vec3(0.02, 0.035, 0.065), uNightMix * 0.75);
              float rH = bHash(vec2(floorIdx, floor(seed * 41.0)));
              float bayH = bHash(vec2(bayIdx + floor(seed * 19.0), floorIdx));
              float bandLit = step(1.0 - uOffOcc * 1.15, rH) * occFade * step(0.14, bayH);
              vec3 offKelvin = mix(vec3(0.82, 0.92, 1.0), vec3(1.0, 0.90, 0.74), step(0.65, fract(rH * 9.3)));
              winGlow = offKelvin * bandLit * 1.28;
            }

          } else if (role < 4.5 && vM > -0.2) {
            // === 4: KOREAN SANG-GA COMMERCIAL & SCHOOL FACADES ===
            float floorIdx = floor(max(0.0, vM) / floorH);
            float fY = fract(max(0.0, vM) / floorH);
            float fX = fract(uM / 4.2);
            float bayIdx = floor(uM / 4.2);
            vec3 wallCol = baseWall * (0.96 + (micro.g - 0.5) * 0.09 * closeFade);

            if (fX > 0.08 && fX < 0.92 && fY > 0.12 && fY < 0.79 && detailFade > 0.05) {
              glassMask = 0.78;
              customRough = 0.16;
              float sHash = bHash(vec2(bayIdx + floor(seed * 31.0), floorIdx));
              float lit = step(1.0 - uComOcc, sHash) * occFade;
              vec3 storeTint = mix(vec3(1.0, 0.88, 0.68), vec3(0.76, 0.92, 1.0), fract(sHash * 7.3));
              wallCol = mix(vec3(0.05, 0.07, 0.10), skyReflCol * 0.85, 0.35 + 0.40 * fresnel);
              winGlow = storeTint * lit * (floorIdx < 0.5 ? 1.65 : 1.10);
            } else if (fY >= 0.80 && fY < 0.96 && floorIdx < 3.5 && detailFade > 0.1) {
              float signH = bHash(vec2(bayIdx * 3.1, floorIdx + seed * 19.0));
              if (signH > 0.34) {
                vec3 signPalette = mix(
                  mix(vec3(0.07, 0.22, 0.52), vec3(0.08, 0.34, 0.22), step(0.33, fract(signH * 5.1))),
                  vec3(0.56, 0.12, 0.10),
                  step(0.72, fract(signH * 5.1))
                );
                wallCol = signPalette;
                customRough = 0.38;
                winGlow = signPalette * occFade * mix(0.28, 1.45, uComOcc);
              }
            }
            baseWall = wallCol * mix(0.78, 1.0, smoothstep(0.0, 1.8, vM));

          } else if (role < 5.5) {
            // === 5: ARCHITECTURAL GRANITE PLINTH, CORNICES, PILASTERS, 3D PICTURE-FRAME RIBS, PARAPETS ===
            if (vM < podiumH && vM >= -0.2 && totalH > 14.0) {
              vec2 pBump;
              float pRough;
              baseWall = samplePodiumSurface(baseWall, podiumMat, uM, vM, closeFade, micro, pBump, pRough);
              localBump = pBump;
              customRough = pRough;
            } else {
              baseWall = baseWall * (0.965 + (micro.r - 0.5) * 0.07 * closeFade);
              customRough = 0.74;
            }

          } else if (role < 6.5) {
            // === 6: BRAND ACCENT ARCHITECTURAL CROWN / EAVE / ENTRANCE CANOPY ===
            baseWall = baseWall * (0.94 + (micro.b - 0.5) * 0.06);
            metalMask = 0.16;
            customRough = 0.54;

          } else if (role < 7.5) {
            // === 7: REAR ELEVATOR / STAIRWELL CORE SHAFT ===
            float fY = fract(max(0.0, vM) / floorH);
            float normU = fract(uM / 4.4);
            bool inStripWin = normU > 0.30 && normU < 0.70 && fY > 0.14 && fY < 0.86 && vM > floorH * 0.9 && vM < totalH - 0.6;
            if (inStripWin && detailFade > 0.05) {
              glassMask = 0.72;
              customRough = 0.16;
              baseWall = mix(vec3(0.05, 0.08, 0.12), skyReflCol * 0.75, 0.38 + 0.35 * fresnel);
              winGlow = vec3(0.95, 0.86, 0.66) * occFade * mix(0.22, 0.90, uResOcc);
            } else {
              float slab = 1.0 - 0.07 * step(0.93, fY) * detailFade;
              baseWall = baseWall * (0.95 + (micro.r - 0.5) * 0.06 * closeFade) * slab;
            }

          } else if (role < 8.5) {
            // === 8: 1F APARTMENT LOBBY GLASS ENTRANCE FOYER ===
            float doorSplit = 1.0 - smoothstep(0.02, 0.04, abs(fract(uM * 0.55) - 0.5));
            if (doorSplit > 0.5) {
              baseWall = vec3(0.08, 0.08, 0.09);
              metalMask = 0.55;
              customRough = 0.34;
            } else {
              glassMask = 0.86;
              customRough = 0.14;
              baseWall = mix(vec3(0.10, 0.08, 0.06), skyReflCol * 0.65, 0.35 + 0.35 * fresnel);
              winGlow = vec3(1.0, 0.78, 0.44) * occFade * mix(0.30, 1.55, max(uResOcc, uComOcc));
            }

          } else if (role < 9.5) {
            // === 9: TILTED ROOFTOP SOLAR PV ARRAY ===
            glassMask = 0.92;
            customRough = 0.12;
            metalMask = 0.32;
            float cellX = smoothstep(0.90, 0.97, fract(uM * 2.4));
            float cellY = smoothstep(0.90, 0.97, fract(vM * 2.4));
            float busbar = smoothstep(0.95, 0.99, fract(uM * 12.0)) * 0.35;
            float grid = clamp(max(max(cellX, cellY), busbar), 0.0, 1.0) * closeFade;
            vec3 pvBase = mix(vec3(0.02, 0.04, 0.11), skyReflCol * 0.55, 0.25 + 0.45 * fresnel);
            baseWall = mix(pvBase, vec3(0.48, 0.55, 0.64), grid);

          } else if (role < 10.5) {
            // === 10: ROOFTOP MECHANICAL / HVAC / REFUGE-FLOOR LOUVER SCREEN ===
            float slat = smoothstep(0.32, 0.56, fract(vM * 6.5));
            baseWall = mix(baseWall * 0.55, baseWall * 1.06, slat);
            localBump.y = (slat - 0.5) * 0.70 * closeFade;
            metalMask = 0.36;
            customRough = 0.48;

          } else if (role < 11.5) {
            // === 11: ILLUMINATED BRAND ROOFTOP CROWN & CANOPY SOFFIT LED ===
            metalMask = 0.25;
            customRough = 0.36;
            float ledRamp = smoothstep(0.12, 0.58, uNightMix);
            winGlow = vTertCol * (0.10 + 1.45 * ledRamp);

          } else if (role < 12.5) {
            // === 12: GROUND-FLOOR SHRUB PLANTER FOLIAGE ===
            float leafN = texture2D(uMicroDetailTex, vBldWorldPos.xz * 0.85 + vec2(0.0, vM * 0.85)).g;
            baseWall = baseWall * (0.76 + leafN * 0.48);
            customRough = 0.92;

          } else if (role < 13.5) {
            // === 13: CURTAIN-WALL GLASS FIN / ARCHITECTURAL GLASS RIB ===
            glassMask = 0.90;
            customRough = 0.12;
            baseWall = mix(vec3(0.04, 0.08, 0.13), skyReflCol, 0.45 + 0.45 * fresnel);

          } else if (role < 14.5) {
            // === 14: STANDING-SEAM DARK-ZINC ARCHITECTURAL PITCHED ROOF (징크 경사지붕) ===
            float seam = smoothstep(0.90, 0.98, fract(uM * 1.65));
            baseWall = baseWall * (0.94 + (micro.b - 0.5) * 0.06 - seam * 0.24 * closeFade);
            metalMask = 0.38;
            customRough = 0.42;

          } else if (role < 15.5) {
            // === 15: DONGTAN 2 이택지 상가주택 (1F Cafe/Boutique Storefront + 2-4F Brick/Limestone/Stucco/Concrete) ===
            float itMat = facadePattern; // 0 적벽돌, 1 고벽돌, 2 청고벽돌, 3 라임스톤, 4 화이트스타코, 5 노출콘크리트+우드, 6 회색벽돌, 7 차콜스타코
            float itFloorH = floorH;
            float floorIdx = floor(max(0.0, vM) / itFloorH);
            float fY = fract(max(0.0, vM) / itFloorH);
            vec3 wallCol = baseWall;

            if (vM < itFloorH * 1.06) {
              // 1F Street-Level Cafe / Bakery / Boutique Storefront (근린생활시설)
              float bayU = fract(uM / 3.2);
              float bayId = floor(uM / 3.2);
              if (vM < 0.38) {
                vec2 pB; float pR;
                wallCol = samplePodiumSurface(vPodiumCol, 0.0, uM, vM, closeFade, micro, pB, pR);
                localBump = pB;
                customRough = pR;
              } else if (vM >= itFloorH * 0.84) {
                // Architectural 1F cafe signage fascia band (간판대)
                wallCol = mix(vSecCol, vAccentCol * 0.65, 0.25);
                customRough = 0.48;
                float inLetter = step(0.16, bayU) * step(bayU, 0.84) * step(itFloorH * 0.90, vM) * step(vM, itFloorH * 0.99);
                float hasSign = step(0.28, bHash(vec2(bayId, floor(seed * 53.0))));
                if (inLetter * hasSign > 0.5) {
                  wallCol = mix(wallCol, vTertCol, 0.72);
                  winGlow = vTertCol * occFade * mix(0.20, 1.35, uComOcc);
                }
              } else {
                // Tall dark-steel glazed cafe storefront windows + warm inviting interior glow
                bool isMullion = bayU < 0.07 || bayU > 0.93 || abs(bayU - 0.50) < 0.024;
                if (isMullion) {
                  wallCol = vSecCol;
                  metalMask = 0.46;
                  customRough = 0.38;
                } else {
                  glassMask = 0.86 * detailFade;
                  customRough = 0.14;
                  float sH = bHash(vec2(bayId + floor(seed * 37.0), 1.0));
                  float isOpen = step(1.0 - uComOcc, sH);
                  vec3 cafeWarm = mix(vec3(0.20, 0.15, 0.10), vTertCol * 0.38, isOpen);
                  wallCol = mix(cafeWarm, skyReflCol * 0.90, mix(0.42 + 0.36 * fresnel, 0.14, uNightMix));
                  winGlow = vTertCol * isOpen * occFade * 1.55;
                }
              }
            } else {
              // 2F-4F Residential Multi-Family Cladding (적벽돌/고벽돌/청고벽돌/라임스톤/스타코/노출콘크리트)
              if (itMat < 2.5 || (itMat > 5.5 && itMat < 6.5)) {
                vec2 brB; float brR;
                wallCol = samplePodiumSurface(baseWall, 2.0, uM, vM, closeFade, micro, brB, brR);
                localBump = brB;
                customRough = brR;
              } else if (itMat < 3.5) {
                vec2 lsB; float lsR;
                wallCol = samplePodiumSurface(baseWall, 1.0, uM, vM, closeFade, micro, lsB, lsR);
                localBump = lsB;
                customRough = lsR;
              } else if (itMat > 4.5 && itMat < 5.5) {
                // Board-formed exposed architectural concrete (노출콘크리트) + formwork seams
                float cX = smoothstep(0.95, 0.99, fract(uM * 0.56));
                float cY = smoothstep(0.93, 0.99, fract(vM * 1.12));
                float tieDot = step(0.93, 1.0 - length(fract(vec2(uM * 0.56, vM * 1.12)) - vec2(0.5)));
                wallCol = baseWall * (0.94 + (micro.b - 0.5) * 0.10 - max(cX, cY) * 0.18 * closeFade - tieDot * 0.25 * closeFade);
                customRough = 0.80;
              } else {
                // Crisp troweled Stuccoflex (스타코플렉스 화이트/차콜)
                wallCol = baseWall * (0.96 + (micro.r - 0.5) * 0.08 * closeFade);
                customRough = 0.78;
              }

              // Residential 2F-4F windows + precast lintels/sills + optional wood louver accent on exposed concrete
              float bayU = fract(uM / 3.4);
              float bayId = floor(uM / 3.4);
              bool isWoodLouver = (itMat > 4.5 && itMat < 5.5) && bayU > 0.78 && bayU < 0.94 && fY > 0.14 && fY < 0.86;
              bool isSillOrLintel = bayU > 0.12 && bayU < 0.86 && ((fY > 0.14 && fY <= 0.20) || (fY >= 0.80 && fY < 0.86));
              bool isWin = bayU > 0.16 && bayU < 0.82 && fY > 0.20 && fY < 0.80 && !isWoodLouver;

              if (isWoodLouver) {
                float slat = smoothstep(0.25, 0.55, fract(uM * 7.5));
                wallCol = mix(vAccentCol * 0.65, vAccentCol * 1.12, slat);
                customRough = 0.68;
              } else if (isSillOrLintel) {
                wallCol = vAccentCol;
                customRough = 0.66;
              } else if (isWin && detailFade > 0.05) {
                float wX = (bayU - 0.16) / 0.66;
                float wY = (fY - 0.20) / 0.60;
                bool isFrame = wX < 0.06 || wX > 0.94 || wY < 0.07 || wY > 0.93 || abs(wX - 0.50) < 0.032;
                if (isFrame) {
                  wallCol = vSecCol;
                  metalMask = 0.30;
                  customRough = 0.44;
                } else {
                  glassMask = 0.84 * detailFade;
                  customRough = 0.15;
                  float rH = bHash(vec2(bayId + floor(seed * 67.0), floorIdx + floor(seed * 29.0)));
                  float lit = step(1.0 - uResOcc * 0.82, rH) * occFade;
                  vec3 roomK = mix(vec3(1.0, 0.78, 0.48), vec3(0.94, 0.96, 1.0), step(0.55, fract(rH * 13.7)));
                  wallCol = mix(vec3(0.06, 0.07, 0.09), skyReflCol * 0.92, mix(0.45 + 0.38 * fresnel, 0.14, uNightMix));
                  winGlow = roomK * lit * 1.05;
                }
              }
              // Subtle floor slab shadow reveal
              wallCol *= (1.0 - 0.12 * smoothstep(0.92, 0.99, fY) * detailFade);
            }
            baseWall = wallCol * mix(0.76, 1.0, smoothstep(0.0, 1.6, vM));
          } else {
            // === 16: KARIM AVENUE DONGTAN 1/2 (카림애비뉴 동탄 1차/2차 European Street-Mall — Roadview C007 & C010) ===
            float floorIdx = floor(max(0.0, vM) / floorH);
            float fY = fract(max(0.0, vM) / floorH);
            float bayW = 4.6;
            float fX = fract(uM / bayW);
            float bayIdx = floor(uM / bayW);
            vec2 mBump;
            float mRough = 0.78;
            vec3 wallCol;
            if (floorIdx < 0.5) {
              // 1F stacked rustic natural fieldstone masonry piers + dark charcoal storefront glazing
              wallCol = samplePodiumSurface(vPodiumCol, 0.0, uM, vM, closeFade, micro, mBump, mRough);
              localBump = mBump;
              customRough = mRough;
              bool isPier = fX < 0.14 || fX > 0.86;
              bool isFascia = !isPier && fY >= 0.78 && fY < 0.91;
              bool isOpen = !isPier && fY > 0.06 && fY < 0.77;
              if (isOpen && detailFade > 0.05) {
                float wX = (fX - 0.14) / 0.72;
                float wY = (fY - 0.06) / 0.71;
                bool isMullion = wX < 0.05 || wX > 0.95 || wY < 0.05 || wY > 0.94 || abs(wX - 0.50) < 0.028 || abs(wY - 0.76) < 0.032;
                if (isMullion) {
                  wallCol = vSecCol;
                  metalMask = 0.24;
                  customRough = 0.44;
                } else {
                  glassMask = 0.52 * detailFade;
                  customRough = 0.19;
                  float sHash = bHash(vec2(bayIdx + floor(seed * 37.0), floorIdx + 3.0));
                  float lit = step(1.0 - uComOcc, sHash) * occFade;
                  vec3 cafeGlow = mix(vec3(1.0, 0.84, 0.56), vec3(0.96, 0.90, 0.78), fract(sHash * 7.1));
                  vec3 smokedInterior = mix(vec3(0.055, 0.052, 0.050), vec3(0.12, 0.10, 0.08), fract(sHash * 5.3) * 0.6);
                  wallCol = mix(smokedInterior, skyReflCol * 0.28, mix(0.20 + 0.18 * fresnel, 0.08, uNightMix));
                  winGlow = cafeGlow * lit * 1.45;
                }
              } else if (isFascia && detailFade > 0.08) {
                float sh = bHash(vec2(bayIdx * 2.7 + 1.3, seed * 23.0 + 1.0));
                wallCol = vSecCol * 1.06;
                customRough = 0.54;
                if (sh > 0.34) {
                  float pick = fract(sh * 5.7);
                  vec3 mutedSign = pick < 0.30
                    ? vec3(0.19, 0.20, 0.22)
                    : pick < 0.58
                      ? vec3(0.25, 0.29, 0.24)
                      : pick < 0.80
                        ? vec3(0.36, 0.30, 0.25)
                        : vec3(0.66, 0.62, 0.56);
                  float charMark = step(0.18, fX) * step(fX, 0.82) * step(0.81, fY) * step(fY, 0.88)
                    * step(0.42, bHash(vec2(floor(uM * 3.8), bayIdx + floorIdx * 11.0)));
                  wallCol = mix(mutedSign, pick < 0.80 ? vec3(0.84, 0.80, 0.72) : vec3(0.24, 0.22, 0.20), charMark * 0.55);
                  customRough = 0.48;
                  winGlow = mix(mutedSign, vec3(0.95, 0.86, 0.68), charMark * 0.45) * occFade * mix(0.22, 0.72, uComOcc);
                }
              }
            } else {
              // 2F+ warm cream-sandstone / dusty-terracotta / limestone-taupe masonry wall (C007 right foreground)
              wallCol = samplePodiumSurface(baseWall, 1.0, uM, vM, closeFade, micro, mBump, mRough);
              localBump = mBump;
              customRough = 0.80;
              bool isSolidPier = fX < 0.13 || fX > 0.87;
              bool isCornice = fY < 0.10 || fY > 0.92;
              bool isFascia = !isSolidPier && fY >= 0.76 && fY < 0.89;
              bool isOpen = !isSolidPier && fY >= 0.16 && fY < 0.74;
              if (isCornice) {
                wallCol = mix(baseWall, vAccentCol, 0.28) * (fY > 0.92 ? 0.88 : 1.03);
                customRough = 0.74;
              } else if (isOpen && detailFade > 0.05) {
                float wX = (fX - 0.13) / 0.74;
                float wY = (fY - 0.16) / 0.58;
                bool isMullion = wX < 0.055 || wX > 0.945 || wY < 0.06 || wY > 0.94 || abs(wX - 0.33) < 0.025 || abs(wX - 0.67) < 0.025;
                if (isMullion) {
                  wallCol = vSecCol;
                  metalMask = 0.26;
                  customRough = 0.42;
                } else {
                  glassMask = 0.50 * detailFade;
                  customRough = 0.18;
                  float sHash = bHash(vec2(bayIdx + floor(seed * 41.0), floorIdx + 9.0));
                  float lit = step(1.0 - uComOcc * 0.85, sHash) * occFade;
                  vec3 roomGlow = mix(vec3(1.0, 0.86, 0.62), vec3(0.92, 0.93, 0.96), step(0.62, fract(sHash * 9.3)));
                  wallCol = mix(vec3(0.058, 0.060, 0.064), skyReflCol * 0.32, mix(0.22 + 0.20 * fresnel, 0.08, uNightMix));
                  winGlow = roomGlow * lit * 0.95;
                }
              } else if (isFascia && detailFade > 0.08) {
                float sh = bHash(vec2(bayIdx * 3.1, floorIdx + seed * 19.0));
                if (sh > 0.46) {
                  float pick = fract(sh * 7.3);
                  vec3 mutedSign = pick < 0.34
                    ? vec3(0.22, 0.23, 0.24)
                    : pick < 0.66
                      ? vec3(0.28, 0.32, 0.27)
                      : vec3(0.40, 0.34, 0.29);
                  float charMark = step(0.20, fX) * step(fX, 0.80) * step(0.79, fY) * step(fY, 0.86)
                    * step(0.44, bHash(vec2(floor(uM * 3.6), bayIdx + floorIdx * 17.0)));
                  wallCol = mix(mutedSign, vec3(0.84, 0.81, 0.74), charMark * 0.52);
                  customRough = 0.50;
                  winGlow = mix(mutedSign, vec3(0.94, 0.85, 0.66), charMark * 0.40) * occFade * mix(0.20, 0.62, uComOcc);
                }
              }
            }
            baseWall = wallCol * mix(0.80, 1.0, smoothstep(0.0, 1.6, vM));
          }

          diffuseColor.rgb = boostArchChroma(baseWall, glassMask, uNightMix);
          }
          `
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
          roughnessFactor = mix(customRough, 0.16, glassMask);`
        )
        .replace(
          '#include <metalnessmap_fragment>',
          `#include <metalnessmap_fragment>
          metalnessFactor = clamp(max(metalMask, glassMask * 0.30), 0.0, 0.68);`
        )
        .replace(
          '#include <normal_fragment_maps>',
          `#include <normal_fragment_maps>
          if (abs(localBump.x) + abs(localBump.y) > 0.001) {
            float _nLen = length(vBldWorldNorm);
            vec3 wN = _nLen > 1e-4 ? (vBldWorldNorm / _nLen) : vec3(0.0, 1.0, 0.0);
            vec3 _wtRaw = vec3(-wN.z, 0.0, wN.x) + vec3(1e-4, 0.0, 1e-5);
            vec3 wT = _wtRaw / max(length(_wtRaw), 1e-4);
            vec3 wB = vec3(0.0, 1.0, 0.0);
            vec3 _vtRaw = (viewMatrix * vec4(wT, 0.0)).xyz;
            vec3 _vbRaw = (viewMatrix * vec4(wB, 0.0)).xyz;
            vec3 vT = _vtRaw / max(length(_vtRaw), 1e-4);
            vec3 vB = _vbRaw / max(length(_vbRaw), 1e-4);
            vec3 _pNorm = normal + vT * localBump.x * 0.35 + vB * localBump.y * 0.35;
            normal = _pNorm / max(length(_pNorm), 1e-4);
          }`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          if (vBldWorldNorm.y > 0.7 && (role < 0.5 || (role > 10.5 && role < 11.5))) {
            winGlow = vec3(0.0);
          }
          totalEmissiveRadiance += winGlow;`
        );
    };

    return mat;
  }

  private buildChunkedBuildings(): void {
    const CHUNK = 1000.0;
    const buckets = new Map<string, BuildingRecord[]>();

    for (const b of this.activeBuildings) {
      const key = `${Math.floor(b.cx / CHUNK)}_${Math.floor(b.cz / CHUNK)}`;
      let arr = buckets.get(key);
      if (!arr) {
        arr = [];
        buckets.set(key, arr);
      }
      arr.push(b);
    }

    const sharedMat = this.createBuildingMaterial();

    for (const [key, list] of buckets) {
      const buf: GeometryBuffers = {
        pos: [],
        norm: [],
        uv: [],
        col: [],
        meta: [],
        accent: [],
        podium: [],
        secondary: [],
        tertiary: [],
        style: [],
        idx: [],
        vOffset: 0,
      };
      const faceRanges: FaceRangeRecord[] = [];

      for (const b of list) {
        const triStart = buf.idx.length / 3;
        this.appendBuildingGeometry(b, buf);
        const triEnd = buf.idx.length / 3;
        if (triEnd > triStart) {
          faceRanges.push({ triStart, triEnd, building: b });
        }
      }

      if (!buf.idx.length) continue;

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(buf.pos, 3));
      geom.setAttribute('normal', new THREE.Float32BufferAttribute(buf.norm, 3));
      geom.setAttribute('uv', new THREE.Float32BufferAttribute(buf.uv, 2));
      geom.setAttribute('color', new THREE.Float32BufferAttribute(buf.col, 3));
      geom.setAttribute('aBldMeta', new THREE.Float32BufferAttribute(buf.meta, 4));
      geom.setAttribute('aAccentCol', new THREE.Float32BufferAttribute(buf.accent, 3));
      geom.setAttribute('aPodiumCol', new THREE.Float32BufferAttribute(buf.podium, 3));
      geom.setAttribute('aSecCol', new THREE.Float32BufferAttribute(buf.secondary, 3));
      geom.setAttribute('aTertCol', new THREE.Float32BufferAttribute(buf.tertiary, 3));
      geom.setAttribute('aStyleMeta', new THREE.Float32BufferAttribute(buf.style, 4));
      geom.setIndex(buf.idx);
      geom.computeBoundingSphere();
      geom.computeBoundingBox();

      const mesh = new THREE.Mesh(geom, sharedMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.name = `BuildingChunk_${key}`;

      this.chunkMeshes.push(mesh);
      if (geom.boundingBox) {
        this.chunkBounds.push({ mesh, box: geom.boundingBox.clone() });
      }
      this.meshFaceLookup.set(mesh, faceRanges);
      this.group.add(mesh);
    }
  }

  private appendBuildingGeometry(b: BuildingRecord, buf: GeometryBuffers): void {
    const rawRing = b.footprint;
    if (rawRing.length < 3) return;
    // Strip duplicate closing vertex (fp[0] == fp[-1]) so edge loops & earcut stay strictly clean
    const ring: [number, number][] =
      rawRing.length > 3 &&
      Math.hypot(rawRing[rawRing.length - 1][0] - rawRing[0][0], rawRing[rawRing.length - 1][1] - rawRing[0][1]) < 1e-3
        ? rawRing.slice(0, -1)
        : rawRing;
    const n = ring.length;
    if (n < 3) return;

    const livery: ComplexLivery = getComplexLivery(b);
    const heroSpec = getHeroPrugioSpec(b);
    const isHeroPrugio = Boolean(b.isHero || heroSpec);
    const fullName = `${b.complexName || ''} ${b.name || ''}`;
    const isLotteDept = fullName.includes('롯데백화점') || b.id === 1453;
    const isKarimMall =
      b.kind === 'sangga' &&
      (fullName.includes('카림애비뉴') ||
        fullName.includes('카림') ||
        (fullName.includes('반도') && (fullName.includes('7차') || fullName.includes('8차'))));
    const isFrontCastle =
      fullName.includes('프런트캐슬') ||
      b.id === 1454 ||
      (b.kind === 'sangga' && fullName.includes('롯데캐슬') && !isLotteDept);
    const isRivieraClubhouse = fullName.includes('리베라') || b.id === 3007;
    const groundAtCenter = this.terrain.getHeightAt(b.cx, b.cz);
    const isPodiumMounted = b.kind === 'apartment' && b.baseY - groundAtCenter > 4.0;

    const isItaekji = !isLotteDept && !isFrontCastle && isItaekjiBuilding(b);
    const itaekji: ItaekjiLivery | null = isItaekji
      ? getItaekjiLivery(b as BuildingRecord & { itaekjiStyle?: number; roofStyle?: string })
      : null;

    const wallC = new THREE.Color();
    const podiumC = new THREE.Color(livery.podiumColor);
    const accentC = new THREE.Color(livery.accentColor);
    const secondaryC = new THREE.Color(livery.secondaryColor);
    const tertiaryC = new THREE.Color(livery.tertiaryColor);
    const crownGlowC = new THREE.Color(livery.crownGlowColor);
    const roofC = new THREE.Color(livery.roofColor);

    let curtainLook = livery.curtainWallLook;
    let podiumFloors = isPodiumMounted ? 0.0 : Math.min(livery.podiumFloors, Math.max(1.0, b.floors * 0.42));
    let facadePattern = livery.facadePattern;
    const baseSubVariant = livery.subVariant;
    const isLotteTower = b.kind === 'apartment' && facadePattern === 1 && baseSubVariant === 3;
    let podiumMat = livery.podiumMaterial;
    const glassBal = livery.glassBalustrade;

    if (isLotteDept) {
      wallC.set('#e5e2db'); // Benoy warm ivory-white limestone & matte white louvers
      podiumC.set('#cfc9be');
      accentC.set('#9c8664'); // Champagne-bronze cantilevered terrace edges
      secondaryC.set('#d2ccc1');
      tertiaryC.set('#ffecc4');
      roofC.set('#d4ccc0'); // Warm travertine 더 테라스 plaza deck
      podiumMat = 3;
      curtainLook = 0.94;
      podiumFloors = 2.0;
    } else if (isKarimMall) {
      // Authentic European Karim Avenue (카림애비뉴 동탄 1차/2차) street-mall palette (Roadview C007 & C010!):
      // Warm dusty-terracotta/apricot sandstone (#d4b3a3), cream-sandstone (#dcd0c0), warm limestone-taupe (#c4b8aa),
      // rustic natural fieldstone 1F piers (#6e655d) & dark charcoal-steel frames (#3d4045).
      const kMod = b.id % 3;
      wallC.set(kMod === 0 ? '#d4b3a3' : kMod === 1 ? '#dcd0c0' : '#c4b8aa');
      podiumC.set('#6e655d'); // Stacked rustic natural fieldstone 1F pilasters
      accentC.set(kMod === 0 ? '#b88d7c' : '#8f7465'); // Muted dusty-terracotta gable / trim
      secondaryC.set('#3d4045'); // Dark-charcoal steel storefront frames & mullions
      tertiaryC.set('#ffe2aa'); // Warm cafe/retail interior glow
      roofC.set('#757069');
      podiumMat = 1;
      curtainLook = 0.16;
      podiumFloors = 1.0;
    } else if (isFrontCastle) {
      wallC.set('#dfd9cd'); // Bright warm champagne-ivory matching Lotte Castle towers
      podiumC.set('#c4baaa');
      accentC.set('#9c8664');
      secondaryC.set('#b8afa0');
      tertiaryC.set('#ffe4ad');
      roofC.set('#cfc7ba'); // Elevated resident sky-deck travertine courtyard
      podiumMat = 1;
      curtainLook = 0.72;
      podiumFloors = 1.0;
    } else if (itaekji) {
      wallC.set(itaekji.wallColor);
      podiumC.set(itaekji.plinthColor);
      accentC.set(itaekji.trimColor);
      secondaryC.set(itaekji.storefrontColor);
      tertiaryC.set(itaekji.signGlowColor);
      roofC.set(itaekji.roofDeckColor);
      facadePattern = itaekji.material;
      podiumFloors = 1.0;
      podiumMat = 0;
      curtainLook = 0.45;
    } else if (b.kind === 'apartment') {
      wallC.set(livery.wallColor);
    } else if (b.kind === 'office') {
      // 3 distinct Techno Valley Knowledge Industry Center architectural curtain-wall palettes!
      const offStyle = b.id % 3;
      wallC.set(offStyle === 0 ? '#cdd4dc' : offStyle === 1 ? '#b8c1cb' : '#cfc8be');
      podiumC.set(offStyle === 2 ? '#686158' : '#585e67');
      accentC.set(offStyle === 0 ? '#233f5e' : offStyle === 1 ? '#2c3947' : '#4a433b');
      secondaryC.set(offStyle === 0 ? '#5a636e' : offStyle === 1 ? '#454e59' : '#635c54');
      tertiaryC.set(offStyle === 2 ? '#ffe0b0' : '#a8c8e8');
      roofC.set(offStyle === 0 ? '#696d72' : offStyle === 1 ? '#485b54' : '#575b61');
      curtainLook = 0.95;
      podiumFloors = 2.0;
    } else if (b.kind === 'sangga') {
      wallC.set(b.id % 2 === 0 ? '#d2cec6' : '#c6cacf');
      podiumC.set('#63605a');
      accentC.set('#363d46');
      secondaryC.set('#4c5158');
      roofC.set(b.id % 2 === 0 ? '#67696d' : '#4e5f58');
      podiumFloors = 1.2;
    } else if (b.kind === 'school') {
      wallC.set('#d2ba9f');
      podiumC.set('#80533f');
      accentC.set('#6f3c2c');
      secondaryC.set('#61554c');
      roofC.set('#5c635f');
      podiumMat = 2;
      podiumFloors = 1.5;
    } else if (isRivieraClubhouse || b.kind === 'public') {
      // Warm sandstone/limestone & dark-bronze glass pavilion (리베라CC 클럽하우스 & public civic pavilions)
      wallC.set(isRivieraClubhouse ? '#d5cab6' : '#d6d1c6');
      podiumC.set('#8b7d69');
      accentC.set('#5e4b36');
      secondaryC.set('#4a4339');
      tertiaryC.set('#ffe4b2');
      roofC.set('#525860'); // Darker architectural slate roof
      podiumMat = 1;
      curtainLook = 0.88;
      podiumFloors = 1.0;
    } else if (b.kind === 'industrial') {
      wallC.set('#c5cbd2');
      podiumC.set('#5b6067');
      accentC.set('#39424d');
      secondaryC.set('#505862');
      tertiaryC.set('#b8d0e8');
      roofC.set('#585e66');
      podiumMat = 0;
      curtainLook = 0.78;
      podiumFloors = 1.0;
    } else {
      wallC.set(b.id % 3 === 0 ? '#d8d2c6' : b.id % 3 === 1 ? '#cfc9bc' : '#d2cec9');
      podiumC.set('#6e6860');
      accentC.set('#44484e');
      secondaryC.set('#55524d');
      roofC.set('#5c6168');
      podiumFloors = 1.0;
    }

    const glassTintMode = livery.glassTintMode ?? 0;
    const balconyMode = livery.balconyMode ?? 0;
    const clampedCurtain = Math.max(0, Math.min(0.995, curtainLook));
    const clampedGlassBal = Math.max(0, Math.min(0.995, glassBal));
    const packedCurtain = glassTintMode * 2.0 + clampedCurtain;
    const stylePacked = balconyMode * 100.0 + podiumMat * 10.0 + clampedGlassBal;
    const makeStyleVec = (pat: number, subV: number): [number, number, number, number] => [
      packedCurtain,
      podiumFloors,
      pat * 10.0 + subV,
      stylePacked,
    ];
    const baseStyleVec = makeStyleVec(facadePattern, baseSubVariant);

    // Resolve decoupled sidewall supergraphic (0..9) for role 2.0 shear walls!
    const legacySidewallMap: Record<number, number> = {
      0: 0, 1: 8, 2: 5, 3: 6, 4: 1, 5: 7, 6: 2, 7: 9, 8: 2, 9: 3,
    };
    const resolvedSidewall = livery.sidewallGraphic ?? (legacySidewallMap[facadePattern] ?? 2);
    const sideStyleSub =
      resolvedSidewall === 0 && !isHeroPrugio && livery.isStreetViewVerified ? 3 : baseSubVariant;
    const defaultSideStyleVec = makeStyleVec(resolvedSidewall, sideStyleSub);

    // Resolve decoupled 3D rooftop crown archetype (0..9)
    const effectiveCrown =
      livery.crownArchetype !== undefined
        ? livery.crownArchetype
        : facadePattern === 0
          ? 0
          : isLotteTower
            ? 2
            : facadePattern === 1
              ? 1
              : facadePattern === 2 && baseSubVariant === 0
                ? 7
                : facadePattern === 2
                  ? 0
                  : facadePattern === 3
                    ? 3
                    : facadePattern === 4
                      ? 4
                      : facadePattern === 5
                        ? 5
                        : facadePattern === 6
                          ? 6
                          : facadePattern === 8
                            ? 3
                            : facadePattern === 9
                              ? 5
                              : 8;

    const floorH =
      isLotteDept || isFrontCastle || isRivieraClubhouse || isKarimMall || b.kind === 'public'
        ? Math.max(3.2, b.height / Math.max(1, b.floors))
        : isItaekji
          ? Math.max(3.0, Math.min(3.8, b.height / Math.max(1, b.floors)))
          : b.kind === 'apartment'
            ? 2.92
            : b.kind === 'office'
              ? 3.8
              : 3.55;
    const seed = ((b.id * 2654435761) >>> 0) / 4294967296;
    const skirtDrop = isPodiumMounted ? 0.35 : 3.0;
    const skirtBottom = b.baseY - skirtDrop;
    const roofY = b.baseY + b.height;

    let signedArea = 0;
    const edgeLens: number[] = [];
    for (let i = 0; i < n; i++) {
      const p0 = ring[i];
      const p1 = ring[(i + 1) % n];
      signedArea += p0[0] * p1[1] - p1[0] * p0[1];
      edgeLens.push(Math.hypot(p1[0] - p0[0], p1[1] - p0[1]));
    }
    const sign = signedArea >= 0 ? 1 : -1;
    const maxEdge = Math.max(...edgeLens, 1);

    // Compute exact stepped-wing base roof height for Hero 동탄역 푸르지오 (701–705)
    const heroLowerY =
      isHeroPrugio && heroSpec?.lowerWingFloors && b.kind === 'apartment'
        ? Math.min(b.baseY + b.height, b.baseY + heroSpec.lowerWingFloors * floorH)
        : roofY;
    const useHeroStepped =
      Boolean(isHeroPrugio && heroSpec?.lowerWingFloors && b.kind === 'apartment' && roofY - heroLowerY > 3.0);
    const baseWallTopY = useHeroStepped ? heroLowerY : roofY;

    // 1. Main Building Walls
    let alongAccum = 0;
    let mainFrontEdge = -1;
    let mainFrontScore = -1e9;
    let mainRearEdge = -1;
    let mainRearScore = -1e9;
    const longFacadeEdges: number[] = [];
    const sideShearEdges: number[] = [];

    for (let i = 0; i < n; i++) {
      const p0 = ring[i];
      const p1 = ring[(i + 1) % n];
      const dx = p1[0] - p0[0];
      const dz = p1[1] - p0[1];
      const len = edgeLens[i];
      if (len < 0.25) continue;

      const nx = (dz / len) * sign;
      const nz = (-dx / len) * sign;

      if (b.kind === 'apartment' && len >= 13.0) {
        longFacadeEdges.push(i);
        const frontScore = len + nz * 8.0;
        const rearScore = len - nz * 8.0;
        if (frontScore > mainFrontScore) {
          mainFrontScore = frontScore;
          mainFrontEdge = i;
        }
        if (rearScore > mainRearScore && i !== mainFrontEdge) {
          mainRearScore = rearScore;
          mainRearEdge = i;
        }
      }

      let role = 5.0;
      let edgeStyleVec = baseStyleVec;
      if (isLotteDept) {
        role = 3.0;
      } else if (isItaekji) {
        role = 15.0;
      } else if (b.kind === 'apartment') {
        const isSideWall = len >= 4.5 && len < 14.5 && len < maxEdge * 0.60;
        role = isSideWall ? 2.0 : 1.0;
        if (isSideWall) {
          sideShearEdges.push(i);
          if (isHeroPrugio) {
            const { variant } = getHeroShearWallVariant(b, nx, nz);
            edgeStyleVec = makeStyleVec(0, variant);
          } else {
            edgeStyleVec = defaultSideStyleVec;
          }
        }
      } else if (isKarimMall) {
        role = 16.0;
      } else if (b.kind === 'office' || b.kind === 'public' || (b.kind === 'industrial' && b.floors >= 3)) {
        role = 3.0;
      } else if (b.kind === 'sangga' || b.kind === 'school' || b.kind === 'house' || b.kind === 'industrial') {
        role = 4.0;
      }

      // On side shear walls (role 2.0), pass exact normalized uv.x in [0..1] (with 0 on left when facing wall!)
      // Check if edge direction (dx, dz) aligns with viewer-right R = (nz, -nx):
      // R . (dx, dz) = nz*dx - nx*dz = -sign * len
      const u0 = role === 2.0 ? (sign > 0 ? 1.0 : 0.0) : alongAccum;
      const u1 = role === 2.0 ? (sign > 0 ? 0.0 : 1.0) : alongAccum + len;
      alongAccum += len;

        buf.pos.push(
          p0[0], skirtBottom, p0[1],
          p1[0], skirtBottom, p1[1],
          p1[0], baseWallTopY, p1[1],
          p0[0], baseWallTopY, p0[1]
        );
        for (let k = 0; k < 4; k++) {
          buf.norm.push(nx, 0, nz);
          buf.col.push(wallC.r, wallC.g, wallC.b);
          buf.meta.push(role, useHeroStepped ? baseWallTopY - b.baseY : b.height, floorH, seed);
          buf.accent.push(accentC.r, accentC.g, accentC.b);
          buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
          buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
          buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
          buf.style.push(edgeStyleVec[0], edgeStyleVec[1], edgeStyleVec[2], edgeStyleVec[3]);
        }
        buf.uv.push(u0, -skirtDrop, u1, -skirtDrop, u1, baseWallTopY - b.baseY, u0, baseWallTopY - b.baseY);

      if ((-dz * nx + dx * nz) > 0) {
        buf.idx.push(buf.vOffset, buf.vOffset + 1, buf.vOffset + 2, buf.vOffset, buf.vOffset + 2, buf.vOffset + 3);
      } else {
        buf.idx.push(buf.vOffset, buf.vOffset + 2, buf.vOffset + 1, buf.vOffset, buf.vOffset + 3, buf.vOffset + 2);
      }
      buf.vOffset += 4;
    }

    // 2. Flat Roof Waterproof Deck
    const flat: number[] = [];
    for (const pt of ring) flat.push(pt[0], pt[1]);
    const rTris = earcut(flat, undefined, 2);
    if (rTris.length > 0) {
      const rStart = buf.vOffset;
      const roofTint = b.kind === 'apartment' ? new THREE.Color('#4d5852') : roofC;
      for (const pt of ring) {
        buf.pos.push(pt[0], baseWallTopY, pt[1]);
        buf.norm.push(0, 1, 0);
        buf.uv.push(pt[0], pt[1]);
        buf.col.push(roofTint.r, roofTint.g, roofTint.b);
        buf.meta.push(0.0, useHeroStepped ? baseWallTopY - b.baseY : b.height, floorH, seed);
        buf.accent.push(accentC.r, accentC.g, accentC.b);
        buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
        buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
        buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
        buf.style.push(baseStyleVec[0], baseStyleVec[1], baseStyleVec[2], baseStyleVec[3]);
        buf.vOffset++;
      }
      for (let i = 0; i < rTris.length; i += 3) {
        const ia = rTris[i], ib = rTris[i + 1], ic = rTris[i + 2];
        const ax = ring[ia][0], az = ring[ia][1];
        const bx = ring[ib][0], bz = ring[ib][1];
        const cx = ring[ic][0], cz = ring[ic][1];
        if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
          buf.idx.push(rStart + ia, rStart + ib, rStart + ic);
        } else {
          buf.idx.push(rStart + ia, rStart + ic, rStart + ib);
        }
      }
    }

    const pushAlignedBox = (
      cx: number,
      y0: number,
      cz: number,
      tx: number,
      tz: number,
      nx: number,
      nz: number,
      halfW: number,
      height: number,
      halfD: number,
      boxCol: THREE.Color,
      role: number,
      tertOverride: THREE.Color = tertiaryC
    ) => {
      const cRing: [number, number][] = [
        [cx - tx * halfW - nx * halfD, cz - tz * halfW - nz * halfD],
        [cx + tx * halfW - nx * halfD, cz + tz * halfW - nz * halfD],
        [cx + tx * halfW + nx * halfD, cz + tz * halfW + nz * halfD],
        [cx - tx * halfW + nx * halfD, cz - tz * halfW + nz * halfD],
      ];
      this.appendSimpleExtrusion(
        cRing,
        y0,
        y0 + height,
        boxCol,
        boxCol,
        accentC,
        podiumC,
        secondaryC,
        tertOverride,
        baseStyleVec,
        role,
        b.height,
        floorH,
        seed,
        buf
      );
    };

    const offsetRingOut = (dist: number): [number, number][] =>
      ring.map(([px, pz]) => {
        const vx = px - b.cx;
        const vz = pz - b.cz;
        const l = Math.hypot(vx, vz) || 1;
        return [px + (vx / l) * dist, pz + (vz / l) * dist];
      });

    const polyArea = Math.abs(signedArea) * 0.5;

    const pointInRing = (px: number, pz: number): boolean => {
      let inside = false;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const xi = ring[i][0], zi = ring[i][1];
        const xj = ring[j][0], zj = ring[j][1];
        const intersect = (zi > pz) !== (zj > pz) && px < ((xj - xi) * (pz - zi)) / (zj - zi + 1e-12) + xi;
        if (intersect) inside = !inside;
      }
      return inside;
    };

    const isBoxInRing = (
      cx: number,
      cz: number,
      tx: number,
      tz: number,
      nx: number,
      nz: number,
      halfW: number,
      halfD: number
    ): boolean => {
      if (!pointInRing(cx, cz)) return false;
      const sxList = [-1, 1, 1, -1, 0, 0, -1, 1];
      const sdList = [-1, -1, 1, 1, -1, 1, 0, 0];
      for (let k = 0; k < 8; k++) {
        const x = cx + tx * (halfW * sxList[k]) + nx * (halfD * sdList[k]);
        const z = cz + tz * (halfW * sxList[k]) + nz * (halfD * sdList[k]);
        if (!pointInRing(x, z)) return false;
      }
      return true;
    };

    // Helper: Oriented bounding box (used ONLY for strictly rectangular small detached houses)
    const getOrientedBox = (edgeIdx: number) => {
      const p0 = ring[edgeIdx];
      const p1 = ring[(edgeIdx + 1) % n];
      const len = edgeLens[edgeIdx];
      const tx = (p1[0] - p0[0]) / len;
      const tz = (p1[1] - p0[1]) / len;
      const nx = tz * sign;
      const nz = -tx * sign;
      let minU = 1e9, maxU = -1e9, minV = 1e9, maxV = -1e9;
      for (const [px, pz] of ring) {
        const rx = px - b.cx, rz = pz - b.cz;
        const u = rx * tx + rz * tz;
        const v = rx * nx + rz * nz;
        if (u < minU) minU = u;
        if (u > maxU) maxU = u;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      return {
        tx, tz, nx, nz,
        cx: b.cx + tx * ((minU + maxU) * 0.5) + nx * ((minV + maxV) * 0.5),
        cz: b.cz + tz * ((minU + maxU) * 0.5) + nz * ((minV + maxV) * 0.5),
        halfW: (maxU - minU) * 0.5,
        halfD: (maxV - minV) * 0.5,
      };
    };

    // === 3. DISTINCT 3D ARCHITECTURAL RELIEF FOR ALL 1,749 APARTMENT TOWERS ===
    if (b.kind === 'apartment' && b.floors >= 5) {
      const podiumCorniceY = b.baseY + floorH * podiumFloors;
      const crownCorniceY = roofY - floorH * 1.25;
      const darkMetalC = new THREE.Color('#2d3138');
      const lightMetalC = new THREE.Color('#8e959e');
      const hvacC = new THREE.Color('#4c525a');
      const solarC = new THREE.Color('#0c1e3a');
      const zincRoofC = new THREE.Color('#343b44');
      const woodC = new THREE.Color('#7a5336');

      // A. Ground-Level Granite Plinth + Stepped Podium Cornice (or sleek metallic base collar on podium-mounted towers!)
      if (isPodiumMounted) {
        this.appendSimpleExtrusion(
          offsetRingOut(0.24),
          b.baseY - 0.15,
          b.baseY + 0.85,
          isLotteTower ? accentC : secondaryC,
          isLotteTower ? accentC : secondaryC,
          accentC,
          podiumC,
          secondaryC,
          tertiaryC,
          baseStyleVec,
          6.0,
          b.height,
          floorH,
          seed,
          buf
        );
      } else {
        this.appendSimpleExtrusion(
          offsetRingOut(0.24),
          skirtBottom,
          b.baseY + 0.65,
          podiumC,
          podiumC,
          accentC,
          podiumC,
          secondaryC,
          tertiaryC,
          baseStyleVec,
          5.0,
          b.height,
          floorH,
          seed,
          buf
        );
        this.appendSimpleExtrusion(
          offsetRingOut(0.42),
          podiumCorniceY,
          podiumCorniceY + 0.40,
          podiumC,
          podiumC,
          accentC,
          podiumC,
          secondaryC,
          tertiaryC,
          baseStyleVec,
          5.0,
          b.height,
          floorH,
          seed,
          buf
        );
      }

      // Pattern 4 (Lake Como / Aliceville): Protruding dark-bronze retail terrace cornice at 3.8F podium top
      if (facadePattern === 4 && !isPodiumMounted) {
        this.appendSimpleExtrusion(
          offsetRingOut(0.46),
          podiumCorniceY + 0.40,
          podiumCorniceY + 0.72,
          secondaryC,
          woodC,
          accentC,
          podiumC,
          secondaryC,
          tertiaryC,
          baseStyleVec,
          6.0,
          b.height,
          floorH,
          seed,
          buf
        );
      }

      // Pattern 1 & 2B: Mid-tower Refuge Floor Mechanical Belt (피난안전구역) on 34F+ skyscrapers
      if (b.floors >= 34 && b.height >= 64.0) {
        const refugeY = b.baseY + b.height * 0.52;
        const beltRing = offsetRingOut(0.32);
        const refugeEdgeCol = isLotteTower ? accentC : secondaryC;
        const refugeLouverCol = isLotteTower ? tertiaryC : darkMetalC;
        this.appendSimpleExtrusion(
          beltRing, refugeY - 0.25, refugeY + 0.22,
          refugeEdgeCol, refugeEdgeCol, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
        );
        this.appendSimpleExtrusion(
          offsetRingOut(0.14), refugeY + 0.22, refugeY + floorH * 0.82,
          refugeLouverCol, refugeLouverCol, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 10.0, b.height, floorH, seed, buf
        );
        this.appendSimpleExtrusion(
          beltRing, refugeY + floorH * 0.82, refugeY + floorH * 0.82 + 0.34,
          refugeEdgeCol, refugeEdgeCol, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
        );
      }

      // Pattern 6 (Hillstate / Xi / Lotte Classic): Decorative stone mid-tower belt course
      if (facadePattern === 6 && b.floors >= 14) {
        const midBeltY = b.baseY + Math.floor(b.floors * 0.55) * floorH;
        this.appendSimpleExtrusion(
          offsetRingOut(0.30), midBeltY, midBeltY + 0.34,
          podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
        );
      }

      // Upper Crown Cornice Belt (skipped on Pattern 0 — crisp flush vertical walls to flat parapet)
      if (facadePattern !== 0) {
        this.appendSimpleExtrusion(
          offsetRingOut(0.34),
          crownCorniceY,
          crownCorniceY + 0.38,
          facadePattern === 2 && baseSubVariant === 0 ? wallC : accentC,
          accentC,
          accentC,
          podiumC,
          secondaryC,
          tertiaryC,
          baseStyleVec,
          6.0,
          b.height,
          floorH,
          seed,
          buf
        );
      }

      // Helper: Push exact stepped upper wing mass for Hero 동탄역 푸르지오 (continuous uv.y & 3-zone shear walls!)
      const pushHeroUpperWing = (wRing: [number, number][], y0: number, y1: number) => {
        if (wRing.length < 3 || y1 - y0 < 1.0) return;
        let wArea = 0;
        for (let i = 0; i < wRing.length; i++) {
          const a = wRing[i], c = wRing[(i + 1) % wRing.length];
          wArea += a[0] * c[1] - c[0] * a[1];
        }
        const wSign = wArea >= 0 ? 1 : -1;
        const wRoofC = new THREE.Color('#4d5852');
        const darkR = new THREE.Color('#2d3138');
        let accU = 0;
        for (let i = 0; i < wRing.length; i++) {
          const pA = wRing[i], pB = wRing[(i + 1) % wRing.length];
          const dx = pB[0] - pA[0], dz = pB[1] - pA[1];
          const wl = Math.hypot(dx, dz);
          if (wl < 0.25) continue;
          const wnx = (dz / wl) * wSign, wnz = (-dx / wl) * wSign;
          const isSide = wl >= 4.5 && wl < 14.5;
          const wRole = isSide ? 2.0 : 1.0;
          let wStyle = baseStyleVec;
          if (isSide) {
            const { variant } = getHeroShearWallVariant(b, wnx, wnz);
            wStyle = makeStyleVec(0, variant);
          }
          const wu0 = isSide ? (wSign > 0 ? 1.0 : 0.0) : accU;
          const wu1 = isSide ? (wSign > 0 ? 0.0 : 1.0) : accU + wl;
          accU += wl;
          const v0 = buf.vOffset;
          buf.pos.push(pA[0], y0, pA[1], pB[0], y0, pB[1], pB[0], y1, pB[1], pA[0], y1, pA[1]);
          for (let k = 0; k < 4; k++) {
            buf.norm.push(wnx, 0, wnz);
            buf.col.push(wallC.r, wallC.g, wallC.b);
            buf.meta.push(wRole, y1 - b.baseY, floorH, seed);
            buf.accent.push(accentC.r, accentC.g, accentC.b);
            buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
            buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
            buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
            buf.style.push(wStyle[0], wStyle[1], wStyle[2], wStyle[3]);
          }
          buf.uv.push(wu0, y0 - b.baseY, wu1, y0 - b.baseY, wu1, y1 - b.baseY, wu0, y1 - b.baseY);
          if ((-dz * wnx + dx * wnz) > 0) buf.idx.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3);
          else buf.idx.push(v0, v0 + 2, v0 + 1, v0, v0 + 3, v0 + 2);
          buf.vOffset += 4;
          // Crisp 1.0m white top parapet cap + 1.15m open steel safety railing on upper stepped wing!
          const wtx = dx / wl, wtz = dz / wl;
          const wmx = (pA[0] + pB[0]) * 0.5 - wnx * 0.16;
          const wmz = (pA[1] + pB[1]) * 0.5 - wnz * 0.16;
          pushAlignedBox(wmx, y1, wmz, wtx, wtz, wnx, wnz, wl * 0.5, 0.90, 0.16, wallC, 5.0);
          pushAlignedBox(wmx, y1 + 0.90, wmz, wtx, wtz, wnx, wnz, wl * 0.5 + 0.02, 0.08, 0.20, darkR, 6.0);
          pushAlignedBox(wmx, y1 + 1.38, wmz, wtx, wtz, wnx, wnz, wl * 0.5, 0.06, 0.06, new THREE.Color('#aeb1b7'), 6.0);
          pushAlignedBox(wmx, y1 + 1.72, wmz, wtx, wtz, wnx, wnz, wl * 0.5, 0.06, 0.06, new THREE.Color('#aeb1b7'), 6.0);
        }
        // Upper wing flat roof cap
        const wFlat: number[] = [];
        for (const pt of wRing) wFlat.push(pt[0], pt[1]);
        const wTris = earcut(wFlat, undefined, 2);
        const rStart = buf.vOffset;
        for (const pt of wRing) {
          buf.pos.push(pt[0], y1, pt[1]);
          buf.norm.push(0, 1, 0);
          buf.uv.push(pt[0], pt[1]);
          buf.col.push(wRoofC.r, wRoofC.g, wRoofC.b);
          buf.meta.push(0.0, y1 - b.baseY, floorH, seed);
          buf.accent.push(accentC.r, accentC.g, accentC.b);
          buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
          buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
          buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
          buf.style.push(baseStyleVec[0], baseStyleVec[1], baseStyleVec[2], baseStyleVec[3]);
          buf.vOffset++;
        }
        for (let i = 0; i < wTris.length; i += 3) {
          const ia = wTris[i], ib = wTris[i + 1], ic = wTris[i + 2];
          const ax = wRing[ia][0], az = wRing[ia][1], bx = wRing[ib][0], bz = wRing[ib][1], cx = wRing[ic][0], cz = wRing[ic][1];
          if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) buf.idx.push(rStart + ia, rStart + ib, rStart + ic);
          else buf.idx.push(rStart + ia, rStart + ic, rStart + ib);
        }
      };

      // Build exact stepped upper wings for Hero 동탄역 푸르지오 (701, 702, 703, 704 U-saddle, 705)
      if (useHeroStepped && heroSpec) {
        if (heroSpec.dong === '704' && n >= 10) {
          // Iconic U-Shape Saddle: NW wing 23F, center bridge 19F, NE wing 24F!
          const p0 = ring[0], p1 = ring[1], p2 = ring[2], p3 = ring[3], p4 = ring[4];
          const nwCut0: [number, number] = [p0[0] + (p1[0] - p0[0]) * 0.54, p0[1] + (p1[1] - p0[1]) * 0.54];
          const nwCut4: [number, number] = [p4[0] + (p3[0] - p4[0]) * 0.54, p4[1] + (p3[1] - p4[1]) * 0.54];
          pushHeroUpperWing([nwCut0, p1, p2, p3, nwCut4], heroLowerY, b.baseY + 23 * floorH);
          pushHeroUpperWing([ring[5], ring[6], ring[7], ring[8]], heroLowerY, roofY);
        } else if ((heroSpec.dong === '701' || heroSpec.dong === '702' || heroSpec.dong === '703' || heroSpec.dong === '705') && n >= 8) {
          // Tall NE main core wing rising cleanly above stepped-down NW wing!
          pushHeroUpperWing([ring[4], ring[5], ring[6], ring[7]], heroLowerY, roofY);
        }
      }

      // B. Exact Polygon-Conforming Roof Perimeter Parapet Wall (+ slim open safety rail!)
      const parapetCol =
        facadePattern === 0 || (facadePattern === 2 && baseSubVariant === 0) || isLotteTower
          ? wallC
          : facadePattern === 3
            ? accentC
            : facadePattern === 7
              ? zincRoofC
              : roofC;
      const copingCol = isLotteTower ? accentC : darkMetalC;
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len < 1.6) continue;
        const p0 = ring[i];
        const p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len;
        const tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign;
        const nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.18;
        const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.18;
        const paraH = facadePattern === 0 ? 0.90 : facadePattern === 3 ? 1.24 : 1.08;
        pushAlignedBox(mx, baseWallTopY, mz, tx, tz, nx, nz, len * 0.5, paraH, 0.18, parapetCol, 5.0);
        if (facadePattern === 0 || facadePattern === 3 || facadePattern === 7) {
          pushAlignedBox(mx, baseWallTopY + paraH, mz, tx, tz, nx, nz, len * 0.5 + 0.02, 0.10, 0.22, copingCol, 6.0);
          pushAlignedBox(mx, baseWallTopY + paraH + 0.42, mz, tx, tz, nx, nz, len * 0.5, 0.07, 0.07, lightMetalC, 6.0);
          if (isHeroPrugio) {
            pushAlignedBox(mx, baseWallTopY + paraH + 0.85, mz, tx, tz, nx, nz, len * 0.5, 0.06, 0.06, lightMetalC, 6.0);
          }
        } else {
          pushAlignedBox(mx, baseWallTopY + paraH, mz, tx, tz, nx, nz, len * 0.5 + 0.04, 0.12, 0.24, copingCol, 6.0);
        }
      }

      // C. Archetype-Specific 3D Facade Relief on Long Facades!
      const upperStartY = isPodiumMounted ? b.baseY + 0.85 : podiumCorniceY + 0.40;
      const upperWallH = Math.max(2.0, roofY - upperStartY);

      for (const edgeIdx of longFacadeEdges) {
        const p0 = ring[edgeIdx];
        const p1 = ring[(edgeIdx + 1) % n];
        const len = edgeLens[edgeIdx];
        const tx = (p1[0] - p0[0]) / len;
        const tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign;
        const nz = -tx * sign;

        if (isLotteTower) {
          // Lotte Castle 49F & Officetel A/B: Bright champagne-ivory architectural vertical piers every 8.4m (matching real C11 photos!)
          const stepM = 8.4;
          const cnt = Math.floor(len / stepM);
          for (let f = 1; f <= cnt; f++) {
            const dAlong = f * stepM;
            if (dAlong > len - 1.8) break;
            pushAlignedBox(
              p0[0] + tx * dAlong + nx * 0.20, upperStartY, p0[1] + tz * dAlong + nz * 0.20,
              tx, tz, nx, nz, 0.22, upperWallH, 0.26, wallC, 5.0
            );
          }
        } else if (facadePattern === 1) {
          // Pattern 1 (Station Skyscrapers): Dense vertical metallic curtain-wall fins every ~6.4m + wrap-around corner glass fins!
          const stepM = 6.4;
          const cnt = Math.floor(len / stepM);
          for (let f = 1; f <= cnt; f++) {
            const dAlong = f * stepM;
            if (dAlong > len - 1.8) break;
            pushAlignedBox(
              p0[0] + tx * dAlong + nx * 0.26, upperStartY, p0[1] + tz * dAlong + nz * 0.26,
              tx, tz, nx, nz, 0.18, upperWallH, 0.34, secondaryC, 13.0
            );
          }
        } else if (facadePattern === 3) {
          // Pattern 3 (Sibeom Horizontal-Ribbon Slabs): 3D PROTRUDING HORIZONTAL BALCONY EYEBROW LEDGES every 3 floors!
          const mx = (p0[0] + p1[0]) * 0.5 + nx * 0.26;
          const mz = (p0[1] + p1[1]) * 0.5 + nz * 0.26;
          for (let fl = 4; fl < b.floors - 1; fl += 3) {
            const ly = b.baseY + fl * floorH;
            pushAlignedBox(mx, ly, mz, tx, tz, nx, nz, len * 0.49, 0.26, 0.36, wallC, 5.0);
          }
        } else if (facadePattern === 5) {
          // Pattern 5 (2024-2026 Hoban Summit / Parkrix / IPark): PROTRUDING 3D GEOMETRIC PICTURE-FRAME BOX RIBS (돌출 입면 프레임)!
          const bayW = 11.4;
          const numFrames = Math.max(1, Math.floor(len / bayW));
          for (let f = 0; f < numFrames; f++) {
            const startD = f * bayW + 0.6;
            const endD = Math.min(len - 0.6, (f + 1) * bayW - 0.6);
            if (endD - startD < 6.0) continue;
            const midD = (startD + endD) * 0.5;
            const hw = (endD - startD) * 0.5;
            // Alternate 4-floor clusters vertically to create sculptural modern staggered picture-frame boxes!
            const startFl = 4 + (f % 2) * 4;
            for (let fl = startFl; fl <= b.floors - 5; fl += 8) {
              const fy0 = b.baseY + fl * floorH;
              const fh = 4.0 * floorH;
              const fCol = f % 2 === 0 ? secondaryC : wallC;
              // Top & bottom projecting horizontal frame bars (+0.48m proud!)
              pushAlignedBox(p0[0] + tx * midD + nx * 0.32, fy0, p0[1] + tz * midD + nz * 0.32, tx, tz, nx, nz, hw, 0.34, 0.44, fCol, 5.0);
              pushAlignedBox(p0[0] + tx * midD + nx * 0.32, fy0 + fh, p0[1] + tz * midD + nz * 0.32, tx, tz, nx, nz, hw, 0.34, 0.44, fCol, 5.0);
              // Left & right projecting vertical frame bars
              pushAlignedBox(p0[0] + tx * startD + nx * 0.32, fy0, p0[1] + tz * startD + nz * 0.32, tx, tz, nx, nz, 0.24, fh + 0.34, 0.44, fCol, 5.0);
              pushAlignedBox(p0[0] + tx * endD + nx * 0.32, fy0, p0[1] + tz * endD + nz * 0.32, tx, tz, nx, nz, 0.24, fh + 0.34, 0.44, fCol, 5.0);
            }
          }
        } else if (facadePattern === 8) {
          // Pattern 8 (Vertical Ribbon & Highlight Spine): Slim projecting vertical architectural fins along the 12.0m ribbon rhythm!
          const stepM = 12.0;
          const cnt = Math.floor(len / stepM);
          for (let f = 1; f <= cnt; f++) {
            const dAlong = f * stepM;
            if (dAlong > len - 2.0) break;
            pushAlignedBox(
              p0[0] + tx * dAlong + nx * 0.22, upperStartY, p0[1] + tz * dAlong + nz * 0.22,
              tx, tz, nx, nz, 0.20, upperWallH, 0.28, tertiaryC, 5.0
            );
          }
        } else {
          // Patterns 0, 2, 4, 6, 7, 9: Vertical architectural pilasters dividing bays + podium piloti pilasters
          const bayStep = facadePattern === 0 ? 16.4 : 13.6;
          const numFins = Math.floor(len / bayStep);
          const finCol = facadePattern === 2 && baseSubVariant === 0 ? wallC : facadePattern === 0 ? wallC : secondaryC;
          for (let f = 1; f <= numFins; f++) {
            const dAlong = f * bayStep;
            if (dAlong > len - 2.4) break;
            const fx = p0[0] + tx * dAlong + nx * 0.18;
            const fz = p0[1] + tz * dAlong + nz * 0.18;
            pushAlignedBox(fx, upperStartY, fz, tx, tz, nx, nz, 0.22, upperWallH, 0.22, finCol, 5.0);
            if (!isPodiumMounted && podiumFloors > 0.2) {
              pushAlignedBox(fx, b.baseY - 0.5, fz, tx, tz, nx, nz, 0.34, floorH * podiumFloors + 0.5, 0.26, podiumC, 5.0);
            }
          }
        }
      }

      // D. Front Facade: 1F Lobby Entrance Portals, Curbed Planters & Archetype-Specific Rooftop Crown / Pitched Roof!
      if (mainFrontEdge >= 0) {
        const p0 = ring[mainFrontEdge];
        const p1 = ring[(mainFrontEdge + 1) % n];
        const len = edgeLens[mainFrontEdge];
        const tx = (p1[0] - p0[0]) / len;
        const tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign;
        const nz = -tx * sign;

        const numCores = isHeroPrugio && heroSpec?.twoPortals ? 2 : Math.max(1, Math.min(3, Math.round(len / 22.0)));
        const curbStoneC = new THREE.Color('#a6a096');
        const hedgeDarkC = new THREE.Color('#274726');
        const hedgeLightC = new THREE.Color('#396131');
        // Pattern 0 uses sleek dark charcoal architectural lobby portals
        const canopyCol = facadePattern === 0 ? secondaryC : facadePattern === 7 ? woodC : accentC;

        if (!isPodiumMounted) {
          for (let c = 0; c < numCores; c++) {
            const frac = (c + 0.5) / numCores;
            const lx = p0[0] + (p1[0] - p0[0]) * frac;
            const lz = p0[1] + (p1[1] - p0[1]) * frac;
            const groundH = this.terrain.getHeightAt(lx + nx * 1.6, lz + nz * 1.6);

            pushAlignedBox(lx + nx * 1.35, groundH - 0.35, lz + nz * 1.35, tx, tz, nx, nz, 3.15, 0.52, 1.55, curbStoneC, 5.0);
            pushAlignedBox(lx + nx * 1.45, groundH + 3.65, lz + nz * 1.45, tx, tz, nx, nz, 2.95, 0.44, 1.50, canopyCol, 6.0);
            pushAlignedBox(lx + nx * 1.35, groundH + 3.50, lz + nz * 1.35, tx, tz, nx, nz, 2.55, 0.15, 1.20, crownGlowC, 11.0, crownGlowC);
            pushAlignedBox(lx - tx * 2.35 + nx * 1.30, groundH - 0.25, lz - tz * 2.35 + nz * 1.30, tx, tz, nx, nz, 0.40, 3.90, 1.10, podiumC, 5.0);
            pushAlignedBox(lx + tx * 2.35 + nx * 1.30, groundH - 0.25, lz + tz * 2.35 + nz * 1.30, tx, tz, nx, nz, 0.40, 3.90, 1.10, podiumC, 5.0);
            pushAlignedBox(lx + nx * 0.55, groundH + 0.12, lz + nz * 0.55, tx, tz, nx, nz, 1.85, 3.30, 0.42, darkMetalC, 8.0);
          }

          // Raised Granite-Curbed Two-Tone Shrub Planters flanking lobby entrances
          if (len > 18.0) {
            const gx = (p0[0] + p1[0]) * 0.5 + nx * 1.15;
            const gz = (p0[1] + p1[1]) * 0.5 + nz * 1.15;
            for (const side of [-1, 1]) {
              const px = gx + tx * (len * 0.34 * side);
              const pz = gz + tz * (len * 0.34 * side);
              const gy = this.terrain.getHeightAt(px, pz);
              const hw = Math.min(5.0, len * 0.12);
              pushAlignedBox(px, gy - 0.22, pz, tx, tz, nx, nz, hw, 0.52, 0.88, curbStoneC, 5.0);
              pushAlignedBox(px, gy + 0.30, pz, tx, tz, nx, nz, hw * 0.92, 0.50, 0.72, hedgeDarkC, 12.0);
              pushAlignedBox(px, gy + 0.76, pz, tx, tz, nx, nz, hw * 0.76, 0.30, 0.50, hedgeLightC, 12.0);
            }
          }
        }

        // E. 100% POLYGON-CONFORMING MODERN KOREAN FLAT ROOFTOP ARCHITECTURE (ZERO OBB pitched/umbrella roofs!)
        // Every rooftop machine room, crown frame, pergola, solar rack & HVAC box is anchored along the actual wing
        // and strictly verified inside the concave footprint via isBoxInRing() so nothing ever floats in ㄱ/ㅅ/V/Y notches!
        const frameSpan = Math.min(18.0, len * 0.40);
        const fcx = (p0[0] + p1[0]) * 0.5 - nx * 1.65;
        const fcz = (p0[1] + p1[1]) * 0.5 - nz * 1.65;
        const wingInX = (p0[0] + p1[0]) * 0.5 - nx * 3.8;
        const wingInZ = (p0[1] + p1[1]) * 0.5 - nz * 3.8;
        let crownTopY = roofY + 3.6;
        let crownFrontOff = 0.0;

        if (isHeroPrugio && heroSpec) {
          // Rooftop Elevator Core Penthouses (+5.7m / ~2.0F, paint codes 1/2/3 + dark square vent louver)
          const oktapCol =
            heroSpec.oktapColorCode === '1'
              ? wallC // #edeff2 off-white
              : heroSpec.oktapColorCode === '3'
                ? new THREE.Color('#91949a') // S 4000-N mid-grey (705동)
                : roofC; // #aeb1b7 S 3000-N light-mid grey
          const oktapH = 5.7;
          const oktapW = Math.min(4.6, len * 0.15);
          const oktapD = 2.8;
          const offsets = heroSpec.oktapCount === 2 ? [-0.22, 0.22] : [0.0];
          for (let oi = 0; oi < offsets.length; oi++) {
            const ox = wingInX + tx * (len * offsets[oi]);
            const oz = wingInZ + tz * (len * offsets[oi]);
            if (!isBoxInRing(ox, oz, tx, tz, nx, nz, oktapW + 0.3, oktapD + 0.3)) continue;
            // 704동 twin 옥탑: Left = grey (2), Right = white (1)
            const curCol = heroSpec.dong === '704' ? (oi === 0 ? roofC : wallC) : oktapCol;
            pushAlignedBox(ox, roofY, oz, tx, tz, nx, nz, oktapW, oktapH, oktapD, curCol, 5.0);
            // White top coping + narrow dark charcoal corner vent louver
            pushAlignedBox(ox, roofY + oktapH, oz, tx, tz, nx, nz, oktapW + 0.16, 0.24, oktapD + 0.16, wallC, 6.0);
            pushAlignedBox(ox + tx * (oktapW * 0.55) + nx * (oktapD - 0.1), roofY + oktapH - 1.65, oz + tz * (oktapW * 0.55) + nz * (oktapD - 0.1), tx, tz, nx, nz, 0.85, 1.05, 0.22, secondaryC, 10.0);
            if (heroSpec.dong === '707' || heroSpec.dong === '709') {
              pushAlignedBox(ox - tx * (oktapW * 0.82), roofY, oz - tz * (oktapW * 0.82), tx, tz, nx, nz, 0.42, oktapH, oktapD + 0.06, secondaryC, 5.0);
            }
            crownTopY = roofY + oktapH + 0.24;
          }
        } else if (effectiveCrown === 0 && !(facadePattern === 2 && baseSubVariant === 1)) {
          // Crown 0 (Clean Flat 옥탑 — minimal modern rooftops): Rectangular elevator 옥탑 strictly inside wing!
          const mCol = b.id % 2 === 0 ? wallC : roofC;
          const mHalfW = Math.min(5.2, len * 0.16);
          if (isBoxInRing(wingInX, wingInZ, tx, tz, nx, nz, mHalfW + 0.35, 2.65)) {
            pushAlignedBox(wingInX, roofY, wingInZ, tx, tz, nx, nz, mHalfW, 3.6, 2.3, mCol, 5.0);
            pushAlignedBox(wingInX, roofY + 3.6, wingInZ, tx, tz, nx, nz, mHalfW + 0.2, 0.26, 2.5, secondaryC, 6.0);
            crownTopY = roofY + 3.86;
          }

        } else if (effectiveCrown === 2) {
          // Crown 2 (Champagne-Gold & Bright Ivory Stepped Crown — Lotte Castle 49F & luxury C-blocks!)
          const h1 = 3.2;
          const h2 = b.floors >= 40 ? 6.2 : 4.8;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, frameSpan * 0.50 + 0.5, 1.45)) {
            crownTopY = roofY + h2;
            crownFrontOff = 1.24;
            pushAlignedBox(fcx, roofY, fcz, tx, tz, nx, nz, frameSpan * 0.48, h1, 1.02, wallC, 5.0);
            pushAlignedBox(fcx, roofY + h1, fcz, tx, tz, nx, nz, frameSpan * 0.46, 0.48, 1.14, accentC, 6.0);
            pushAlignedBox(fcx, roofY + h1 + 0.48, fcz, tx, tz, nx, nz, frameSpan * 0.42, 0.24, 1.06, crownGlowC, 11.0, crownGlowC);
            pushAlignedBox(fcx, roofY + h1 + 0.72, fcz, tx, tz, nx, nz, frameSpan * 0.36, h2 - h1 - 0.72, 0.92, wallC, 5.0);
            pushAlignedBox(fcx, roofY + h2 - 0.38, fcz, tx, tz, nx, nz, frameSpan * 0.40, 0.38, 1.04, accentC, 6.0);
            for (const fPos of [-0.44, -0.18, 0.18, 0.44]) {
              pushAlignedBox(fcx + tx * (frameSpan * fPos), roofY, fcz + tz * (frameSpan * fPos), tx, tz, nx, nz, 0.32, h2, 1.16, accentC, 6.0);
            }
          }

        } else if (effectiveCrown === 1) {
          // Crown 1 (Tall Sculpted Illuminated Glass Sky-Crown — Station 40F-49F Skyscrapers!)
          const h1 = 3.6;
          const h2 = b.floors >= 40 ? 6.6 : 5.4;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, frameSpan * 0.50 + 0.5, 1.45)) {
            crownTopY = roofY + h2;
            crownFrontOff = 1.24;
            pushAlignedBox(fcx, roofY, fcz, tx, tz, nx, nz, frameSpan * 0.48, h1, 1.05, secondaryC, 13.0);
            pushAlignedBox(fcx, roofY + h1, fcz, tx, tz, nx, nz, frameSpan * 0.46, 0.50, 1.16, accentC, 6.0);
            pushAlignedBox(fcx, roofY + h1 + 0.50, fcz, tx, tz, nx, nz, frameSpan * 0.42, 0.26, 1.06, crownGlowC, 11.0, crownGlowC);
            pushAlignedBox(fcx, roofY + h1 + 0.76, fcz, tx, tz, nx, nz, frameSpan * 0.36, h2 - h1 - 0.76, 0.92, accentC, 6.0);
            for (const fPos of [-0.44, -0.18, 0.18, 0.44]) {
              pushAlignedBox(fcx + tx * (frameSpan * fPos), roofY, fcz + tz * (frameSpan * fPos), tx, tz, nx, nz, 0.34, h2, 1.20, accentC, 6.0);
            }
          }

        } else if (effectiveCrown === 7) {
          // Crown 7 (Stepped Sculptural White Parapet Peak — Bando 6.0 & stepped-parapet complexes!)
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, frameSpan * 0.46 + 0.4, 1.0)) {
            pushAlignedBox(fcx, roofY, fcz, tx, tz, nx, nz, frameSpan * 0.46, 2.5, 0.65, wallC, 5.0);
            pushAlignedBox(fcx, roofY + 2.5, fcz, tx, tz, nx, nz, frameSpan * 0.28, 1.4, 0.65, wallC, 5.0);
            pushAlignedBox(fcx, roofY + 3.9, fcz, tx, tz, nx, nz, frameSpan * 0.14, 1.0, 0.65, wallC, 5.0);
            crownTopY = roofY + 4.9;
          }

        } else if (effectiveCrown === 0) {
          // Clean 2-tier telescopic mechanical 옥탑 (Bando 7.0/8.0) strictly inside actual wing
          const pHalfW = Math.min(5.6, len * 0.20);
          if (isBoxInRing(wingInX, wingInZ, tx, tz, nx, nz, pHalfW + 0.35, 2.85)) {
            pushAlignedBox(wingInX, roofY, wingInZ, tx, tz, nx, nz, pHalfW, 2.6, 2.5, secondaryC, 10.0);
            pushAlignedBox(wingInX, roofY + 2.6, wingInZ, tx, tz, nx, nz, pHalfW * 0.68, 2.0, 1.8, wallC, 5.0);
            pushAlignedBox(wingInX, roofY + 4.6, wingInZ, tx, tz, nx, nz, pHalfW * 0.42, 1.2, 1.2, secondaryC, 6.0);
            crownTopY = roofY + 5.8;
          }

        } else if (effectiveCrown === 3) {
          // Crown 3 (Louvered Mechanical 옥탑 + Grounded Rooftop Pergola Frame — Sibeom / The Sharp / Yemiji!)
          const mHalfW = Math.min(5.4, len * 0.18);
          if (isBoxInRing(wingInX, wingInZ, tx, tz, nx, nz, mHalfW + 0.45, 2.85)) {
            pushAlignedBox(wingInX, roofY, wingInZ, tx, tz, nx, nz, mHalfW, 3.3, 2.4, secondaryC, 10.0);
            pushAlignedBox(wingInX, roofY + 3.3, wingInZ, tx, tz, nx, nz, mHalfW + 0.30, 0.42, 2.65, accentC, 6.0);
            crownTopY = roofY + 3.72;
          }
          // Strictly validate full beam footprint + legs grounded directly to roofY (zero overhang/floating!)
          const pHW = frameSpan * 0.40;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, pHW + 0.75, 1.25)) {
            pushAlignedBox(fcx - tx * (pHW - 0.38), roofY, fcz - tz * (pHW - 0.38), tx, tz, nx, nz, 0.38, 3.65, 0.65, accentC, 6.0);
            pushAlignedBox(fcx + tx * (pHW - 0.38), roofY, fcz + tz * (pHW - 0.38), tx, tz, nx, nz, 0.38, 3.65, 0.65, accentC, 6.0);
            pushAlignedBox(fcx, roofY + 3.60, fcz, tx, tz, nx, nz, pHW, 0.56, 0.76, accentC, 6.0);
            pushAlignedBox(fcx, roofY + 3.42, fcz, tx, tz, nx, nz, pHW * 0.90, 0.16, 0.64, crownGlowC, 11.0, crownGlowC);
            crownTopY = roofY + 4.16;
            crownFrontOff = 0.80;
          }

        } else if (effectiveCrown === 4) {
          // Crown 4 (Dark-Bronze & Cedar-Wood Rooftop Pergola — Lake Como / Lakeside Towers!)
          const pHW = frameSpan * 0.42;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, pHW + 0.70, 1.55)) {
            pushAlignedBox(fcx, roofY, fcz, tx, tz, nx, nz, pHW, 1.48, 1.08, secondaryC, 6.0);
            for (const px of [-0.88, -0.30, 0.30, 0.88]) {
              pushAlignedBox(fcx + tx * (pHW * px), roofY + 1.48, fcz + tz * (pHW * px), tx, tz, nx, nz, 0.22, 2.48, 0.22, secondaryC, 6.0);
            }
            pushAlignedBox(fcx, roofY + 3.90, fcz, tx, tz, nx, nz, pHW + 0.15, 0.38, 1.18, woodC, 6.0);
            pushAlignedBox(fcx, roofY + 3.72, fcz, tx, tz, nx, nz, pHW * 0.88, 0.15, 0.92, crownGlowC, 11.0, crownGlowC);
            crownTopY = roofY + 4.28;
            crownFrontOff = 1.24;
          }

        } else if (effectiveCrown === 5) {
          // Crown 5 (Grounded Steel Portal / Asymmetric Sky-Gate — Hoban / Parkrix / Paragon!)
          const hMain = 5.0;
          const gateHW = frameSpan * 0.44;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, gateHW + 0.75, 1.40)) {
            crownTopY = roofY + hMain;
            crownFrontOff = 1.08;
            // Solid left main tower pier + right supporting pier grounded straight to roofY (ZERO detached fins!)
            pushAlignedBox(fcx - tx * (gateHW - 0.65), roofY, fcz - tz * (gateHW - 0.65), tx, tz, nx, nz, 0.65, hMain, 0.88, accentC, 6.0);
            pushAlignedBox(fcx + tx * (gateHW - 0.45), roofY, fcz + tz * (gateHW - 0.45), tx, tz, nx, nz, 0.45, hMain - 0.80, 0.82, secondaryC, 6.0);
            pushAlignedBox(fcx, roofY + hMain - 0.80, fcz, tx, tz, nx, nz, gateHW, 0.80, 1.00, accentC, 6.0);
            pushAlignedBox(fcx + tx * (gateHW * 0.32), roofY + hMain - 1.55, fcz + tz * (gateHW * 0.32), tx, tz, nx, nz, gateHW * 0.56, 0.36, 0.86, secondaryC, 6.0);
            pushAlignedBox(fcx, roofY + hMain - 1.04, fcz, tx, tz, nx, nz, gateHW * 0.90, 0.20, 0.88, crownGlowC, 11.0, crownGlowC);
          }

        } else if (effectiveCrown === 6) {
          // Crown 6 (Classic Stepped Modern Crown Frieze — Hillstate / Xi / Lotte Classic!)
          const hBox = 4.4;
          const fHW = frameSpan * 0.44;
          if (isBoxInRing(fcx, fcz, tx, tz, nx, nz, fHW + 0.55, 1.40)) {
            crownTopY = roofY + hBox;
            crownFrontOff = 1.12;
            pushAlignedBox(fcx, roofY, fcz, tx, tz, nx, nz, fHW, 2.5, 1.02, secondaryC, 6.0);
            pushAlignedBox(fcx, roofY + 2.5, fcz, tx, tz, nx, nz, fHW * 0.84, 1.3, 0.95, accentC, 6.0);
            pushAlignedBox(fcx, roofY + 3.8, fcz, tx, tz, nx, nz, fHW * 0.92, 0.6, 1.06, accentC, 6.0);
            pushAlignedBox(fcx, roofY + 2.35, fcz, tx, tz, nx, nz, fHW * 0.96, 0.18, 1.06, crownGlowC, 11.0, crownGlowC);
          }

        } else {
          // Crown 8/9 (Eco-Density / LH / Terrace): Dark-zinc trimmed mechanical 옥탑 strictly inside wing
          const mHalfW = Math.min(4.8, len * 0.16);
          if (isBoxInRing(wingInX, wingInZ, tx, tz, nx, nz, mHalfW + 0.35, 2.60)) {
            pushAlignedBox(wingInX, roofY, wingInZ, tx, tz, nx, nz, mHalfW, 3.1, 2.2, wallC, 5.0);
            pushAlignedBox(wingInX, roofY + 3.1, wingInZ, tx, tz, nx, nz, mHalfW + 0.25, 0.34, 2.45, zincRoofC, 6.0);
            crownTopY = roofY + 3.44;
          }
        }

        // Front rooftop crown brand signage (for framed crown patterns 1, 3, 4, 5, 6 — Pattern 0 uses side-wall vertical BI)
        if (crownFrontOff > 0.1 && b.floors >= 15 && frameSpan >= 8.0) {
          this.crownSignAnchors.push({
            cx: fcx + nx * crownFrontOff,
            cy: crownTopY - 0.46,
            cz: fcz + nz * crownFrontOff,
            nx,
            nz,
            halfW: Math.min(5.0, frameSpan * 0.32),
            halfH: 0.82,
            brandMark: livery.brandMark,
          });
        }

        // F. Tilted 3D Solar PV Racks + HVAC & Vent Stacks strictly validated inside the concave roof polygon!
        if (len >= 18.0) {
          for (const side of [-1, 1]) {
            const sx = wingInX + tx * (len * 0.22 * side);
            const sz = wingInZ + tz * (len * 0.22 * side);
            if (isBoxInRing(sx, sz, tx, tz, nx, nz, 3.2, 1.55)) {
              this.appendTiltedSolarRack(
                sx, roofY + 0.12, sz, tx, tz, nx, nz, 3.2, 1.55,
                solarC, lightMetalC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
              );
            }
          }
          const hx = wingInX - nx * 1.4;
          const hz = wingInZ - nz * 1.4;
          if (isBoxInRing(hx, hz, tx, tz, nx, nz, 1.35, 0.95)) {
            pushAlignedBox(hx, roofY + 0.05, hz, tx, tz, nx, nz, 1.35, 1.35, 0.95, hvacC, 10.0);
          }
          const vx = hx + tx * 2.3;
          const vz = hz + tz * 2.3;
          if (pointInRing(vx, vz)) {
            pushAlignedBox(vx, roofY + 0.05, vz, tx, tz, nx, nz, 0.28, 1.65, 0.28, lightMetalC, 6.0);
            pushAlignedBox(vx, roofY + 1.68, vz, tx, tz, nx, nz, 0.42, 0.16, 0.42, darkMetalC, 6.0);
          }
        }

        // G. Aviation Warning Beacon on 20F+ towers (placed strictly on roof wing!)
        if (b.floors >= 20 && this.beaconPositions.length < 1100 && pointInRing(fcx, fcz)) {
          pushAlignedBox(fcx, crownTopY, fcz, tx, tz, nx, nz, 0.09, 1.6, 0.09, lightMetalC, 6.0);
          this.beaconPositions.push(new THREE.Vector3(fcx, crownTopY + 1.72, fcz));
        }
      }

      // H. Rear Facade: Projecting Elevator/Stairwell Core Shafts + Stepped Machine Room Penthouse (all verified inside polygon!)
      // NOTE: High-rise curtain-wall / mixed-use towers (P1 Lotte Castle/Dietre/Yemiji, P2B Bando 7/8, P4 Lynn, 30F+, podium-mounted)
      // have central interior cores — NEVER bolt protruding external white stairwell boxes onto them!
      const skipExternalRearCore =
        facadePattern === 1 ||
        (facadePattern === 2 && baseSubVariant === 1) ||
        facadePattern === 4 ||
        b.floors >= 30 ||
        isPodiumMounted;

      if (mainRearEdge >= 0 && mainRearEdge !== mainFrontEdge) {
        const p0 = ring[mainRearEdge];
        const p1 = ring[(mainRearEdge + 1) % n];
        const len = edgeLens[mainRearEdge];
        const tx = (p1[0] - p0[0]) / len;
        const tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign;
        const nz = -tx * sign;

        const numCores = isHeroPrugio && heroSpec?.twoPortals ? 2 : Math.max(1, Math.min(3, Math.round(len / 22.0)));
        for (let c = 0; c < numCores; c++) {
          const frac = (c + 0.5) / numCores;
          const cxCore = p0[0] + (p1[0] - p0[0]) * frac;
          const czCore = p0[1] + (p1[1] - p0[1]) * frac;
          if (!skipExternalRearCore) {
            pushAlignedBox(cxCore + nx * 0.55, skirtBottom, czCore + nz * 0.55, tx, tz, nx, nz, 2.25, b.height + 6.4, 1.05, wallC, 7.0);
          }
          const capCol = facadePattern === 0 || isLotteTower ? roofC : secondaryC;
          if (isBoxInRing(cxCore - nx * 1.4, czCore - nz * 1.4, tx, tz, nx, nz, 2.35, 1.85)) {
            pushAlignedBox(cxCore - nx * 1.4, roofY, czCore - nz * 1.4, tx, tz, nx, nz, 2.35, 3.2, 1.85, capCol, facadePattern === 0 || isLotteTower ? 5.0 : 10.0);
          }
        }
      } else if (pointInRing(b.cx, b.cz)) {
        const pRing1: [number, number][] = ring.map(([px, pz]) => [
          b.cx + (px - b.cx) * 0.42,
          b.cz + (pz - b.cz) * 0.42,
        ]);
        if (pRing1.every(([px, pz]) => pointInRing(px, pz))) {
          this.appendSimpleExtrusion(
            pRing1, roofY, roofY + 3.4,
            facadePattern === 0 ? roofC : secondaryC,
            facadePattern === 0 ? roofC : secondaryC,
            accentC, podiumC, secondaryC, tertiaryC, baseStyleVec,
            facadePattern === 0 ? 5.0 : 10.0, b.height, floorH, seed, buf
          );
        }
      }
    } else if (b.kind === 'apartment' && b.floors >= 2) {
      // === 3B. LOW-RISE B-BLOCK TERRACE HOUSES & TOWNHOUSES (2-4F, e.g. 동탄 레이크자이 더 테라스 / 로렌하우스 / 라피아노) ===
      const darkMetalC = new THREE.Color('#2d3138');
      const woodTerraceC = new THREE.Color('#8c6340');
      const hedgeTerraceC = new THREE.Color('#3b6832');
      const curbTerraceC = new THREE.Color('#c8c1b4');

      // 1F Stone / Brick Base Plinth + Cornice
      this.appendSimpleExtrusion(
        offsetRingOut(0.20),
        skirtBottom,
        b.baseY + 0.52,
        podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
      );
      this.appendSimpleExtrusion(
        offsetRingOut(0.28),
        b.baseY + floorH * 1.0,
        b.baseY + floorH * 1.0 + 0.28,
        podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
      );

      // Projecting 3D Terrace Balcony Slabs & Frameless Glass Balustrades on Long Facades (2F..top)!
      for (const edgeIdx of longFacadeEdges) {
        const p0 = ring[edgeIdx], p1 = ring[(edgeIdx + 1) % n];
        const len = edgeLens[edgeIdx];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 + nx * 0.28;
        const mz = (p0[1] + p1[1]) * 0.5 + nz * 0.28;
        for (let fl = 2; fl < b.floors; fl++) {
          const ly = b.baseY + fl * floorH;
          pushAlignedBox(mx, ly - 0.06, mz, tx, tz, nx, nz, len * 0.48, 0.22, 0.38, wallC, 5.0);
          pushAlignedBox(mx + nx * 0.28, ly + 0.16, mz + nz * 0.28, tx, tz, nx, nz, len * 0.47, 0.84, 0.07, wallC, 13.0);
          pushAlignedBox(mx + nx * 0.28, ly + 1.00, mz + nz * 0.28, tx, tz, nx, nz, len * 0.47, 0.07, 0.10, darkMetalC, 6.0);
        }
      }

      // Check strictly rectangular pitched zinc gable ONLY if explicitly requested via effectiveCrown === 9
      let longestIdx = 0;
      for (let i = 1; i < n; i++) if (edgeLens[i] > edgeLens[longestIdx]) longestIdx = i;
      const ob = getOrientedBox(longestIdx);
      const obbArea = Math.max(1e-3, 4.0 * ob.halfW * ob.halfD);
      const isTrulyRectTerrace = n <= 5 && polyArea / obbArea > 0.92 && edgeLens[longestIdx] >= 6.0;

      if (effectiveCrown === 9 && isTrulyRectTerrace) {
        this.appendPitchedRoof(
          ob.cx, roofY, ob.cz,
          ob.tx, ob.tz, ob.nx, ob.nz,
          ob.halfW + 0.22, ob.halfD + 0.22, Math.min(2.4, Math.max(1.3, ob.halfD * 0.34)),
          new THREE.Color('#343b44'), accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
        );
      } else {
        // Polygon-conforming flat rooftop private terrace parapet + glass rail + cedar deck & planter strictly inside ring!
        for (let i = 0; i < n; i++) {
          const len = edgeLens[i];
          if (len < 1.5) continue;
          const p0 = ring[i], p1 = ring[(i + 1) % n];
          const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
          const nx = tz * sign, nz = -tx * sign;
          const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.16;
          const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.16;
          pushAlignedBox(mx, roofY, mz, tx, tz, nx, nz, len * 0.5, 0.62, 0.16, roofC, 5.0);
          pushAlignedBox(mx, roofY + 0.62, mz, tx, tz, nx, nz, len * 0.5, 0.54, 0.07, wallC, 13.0);
          pushAlignedBox(mx, roofY + 1.16, mz, tx, tz, nx, nz, len * 0.5 + 0.02, 0.08, 0.12, darkMetalC, 6.0);
        }
        // Private rooftop terrace cedar deck + raised shrub planter + shade pergola strictly inside footprint!
        if (mainFrontEdge >= 0) {
          const p0 = ring[mainFrontEdge], p1 = ring[(mainFrontEdge + 1) % n];
          const len = edgeLens[mainFrontEdge];
          const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
          const nx = tz * sign, nz = -tx * sign;
          const rx = (p0[0] + p1[0]) * 0.5 - nx * 3.2;
          const rz = (p0[1] + p1[1]) * 0.5 - nz * 3.2;
          const deckHalfW = Math.min(5.0, len * 0.24);
          if (isBoxInRing(rx, rz, tx, tz, nx, nz, deckHalfW, 2.0)) {
            pushAlignedBox(rx, roofY + 0.02, rz, tx, tz, nx, nz, deckHalfW, 0.16, 1.85, woodTerraceC, 5.0);
            // Compact pergola frame + planter box on the rooftop terrace
            for (const sx of [-0.75, 0.75]) {
              for (const sd of [-0.70, 0.70]) {
                pushAlignedBox(
                  rx + tx * (deckHalfW * sx) + nx * (1.4 * sd), roofY + 0.18, rz + tz * (deckHalfW * sx) + nz * (1.4 * sd),
                  tx, tz, nx, nz, 0.10, 2.35, 0.10, darkMetalC, 6.0
                );
              }
            }
            pushAlignedBox(rx, roofY + 2.52, rz, tx, tz, nx, nz, deckHalfW * 0.85, 0.14, 1.55, woodTerraceC, 6.0);
            const px = rx + tx * (deckHalfW + 1.4);
            const pz = rz + tz * (deckHalfW + 1.4);
            if (isBoxInRing(px, pz, tx, tz, nx, nz, 1.2, 1.1)) {
              pushAlignedBox(px, roofY + 0.02, pz, tx, tz, nx, nz, 1.1, 0.42, 1.0, curbTerraceC, 5.0);
              pushAlignedBox(px, roofY + 0.42, pz, tx, tz, nx, nz, 0.95, 0.45, 0.85, hedgeTerraceC, 12.0);
            }
          }
        }
      }
    } else if (b.kind === 'office' && b.floors >= 4) {
      // === 4. HIGH-DETAIL KNOWLEDGE INDUSTRY CENTERS (지식산업센터) & OFFICE TOWERS ===
      // Concave-safe multi-zone rooftop architecture: louvered HVAC & cooling towers, sky-garden terrace,
      // parallel tilted solar PV arrays, crisp H helipads (16F+), and crisp curtain-wall vertical fins!
      const darkMetalC = new THREE.Color('#2d333c');
      const lightMetalC = new THREE.Color('#9ca4ae');
      const vrfWhiteC = new THREE.Color('#c8cdd3');
      const solarC = new THREE.Color('#0c1e3a');
      const deckWoodC = new THREE.Color('#7a5538');
      const curbStoneC = new THREE.Color('#9c978e');
      const gardenGreenC = new THREE.Color('#356132');
      const gardenBrightC = new THREE.Color('#47783e');

      // Double-height lobby cornice + crisp vertical corner/bay aluminum curtain-wall fins on tall 10F+ offices
      this.appendSimpleExtrusion(
        offsetRingOut(0.32),
        b.baseY + floorH * 1.85,
        b.baseY + floorH * 1.85 + 0.42,
        secondaryC, secondaryC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
      );

      let longestIdx = 0;
      for (let i = 1; i < n; i++) if (edgeLens[i] > edgeLens[longestIdx]) longestIdx = i;

      // Perimeter dark-metallic parapet wall + coping + open safety rail + crisp illuminated crown strip
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len < 1.8) continue;
        const p0 = ring[i], p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.22;
        const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.22;
        pushAlignedBox(mx, roofY, mz, tx, tz, nx, nz, len * 0.5, 1.25, 0.22, secondaryC, 6.0);
        pushAlignedBox(mx, roofY + 1.25, mz, tx, tz, nx, nz, len * 0.5 + 0.03, 0.12, 0.28, darkMetalC, 6.0);
        pushAlignedBox(mx, roofY + 1.62, mz, tx, tz, nx, nz, len * 0.5, 0.07, 0.07, lightMetalC, 6.0);
        // Slender perimeter crown LED accent strip ONLY along outer parapet face (never a solid slab covering the roof!)
        pushAlignedBox(mx + nx * 0.24, roofY + 0.98, mz + nz * 0.24, tx, tz, nx, nz, len * 0.49, 0.16, 0.05, tertiaryC, 11.0, tertiaryC);
        // Subtle vertical anodized aluminum fins on tall 10F+ Techno Valley towers
        if (b.floors >= 10 && len >= 14.0) {
          const finStep = 9.6;
          const cnt = Math.floor(len / finStep);
          for (let f = 1; f <= cnt; f++) {
            const dAlong = f * finStep;
            if (dAlong > len - 2.0) break;
            pushAlignedBox(
              p0[0] + tx * dAlong + nx * 0.16, b.baseY + floorH * 2.0, p0[1] + tz * dAlong + nz * 0.16,
              tx, tz, nx, nz, 0.16, Math.max(2.0, b.height - floorH * 2.0), 0.24, lightMetalC, 6.0
            );
          }
        }
      }

      // Concave-safe oriented grid slot finder: guarantees ALL rooftop features sit 100% INSIDE L/U/C-shaped footprints!
      const ob = getOrientedBox(longestIdx);
      const oTx = ob.tx, oTz = ob.tz, oNx = ob.nx, oNz = ob.nz;
      const usedSlots: Array<[number, number, number]> = []; // [x, z, clearRadius]
      const tryClaimSlot = (halfW: number, halfD: number, minSpacing: number, preferCenter: boolean): [number, number] | null => {
        const candidates: Array<{ x: number; z: number; d2: number }> = [];
        const stepU = Math.max(4.5, Math.min(8.0, ob.halfW * 0.35));
        const stepV = Math.max(4.5, Math.min(8.0, ob.halfD * 0.35));
        for (let u = -ob.halfW + halfW + 1.2; u <= ob.halfW - halfW - 1.2; u += stepU) {
          for (let v = -ob.halfD + halfD + 1.2; v <= ob.halfD - halfD - 1.2; v += stepV) {
            const px = ob.cx + oTx * u + oNx * v;
            const pz = ob.cz + oTz * u + oNz * v;
            if (!isBoxInRing(px, pz, oTx, oTz, oNx, oNz, halfW, halfD)) continue;
            let overlap = false;
            for (const [ux, uz, ur] of usedSlots) {
              if (Math.hypot(px - ux, pz - uz) < ur + minSpacing) {
                overlap = true;
                break;
              }
            }
            if (!overlap) candidates.push({ x: px, z: pz, d2: u * u + v * v });
          }
        }
        if (!candidates.length) return null;
        candidates.sort((a, c) => (preferCenter ? a.d2 - c.d2 : c.d2 - a.d2));
        const pick = candidates[0];
        usedSlots.push([pick.x, pick.z, Math.hypot(halfW, halfD) * 0.72]);
        return [pick.x, pick.z];
      };

      // 1. Louvered Mechanical Equipment Enclosure + Twin Cooling Towers (냉각탑) + Galvanized HVAC Ducts + VRF Condenser Row!
      const mechSlot = tryClaimSlot(4.6, 3.6, 1.5, true) ?? tryClaimSlot(3.2, 2.5, 1.0, true);
      if (mechSlot) {
        const [mx, mz] = mechSlot;
        const mW = 4.2, mD = 3.2;
        const isLarge = isBoxInRing(mx, mz, oTx, oTz, oNx, oNz, mW, mD);
        const hw = isLarge ? mW : 2.9;
        const hd = isLarge ? mD : 2.2;
        // Slatted louvered mechanical enclosure screen
        pushAlignedBox(mx, roofY, mz, oTx, oTz, oNx, oNz, hw, 3.4, hd, darkMetalC, 10.0);
        pushAlignedBox(mx, roofY + 3.4, mz, oTx, oTz, oNx, oNz, hw + 0.18, 0.28, hd + 0.18, secondaryC, 6.0);
        // Twin octagonal cooling towers (냉각탑) atop or flanking mechanical core
        for (const side of [-1, 1]) {
          const cxT = mx + oTx * (hw * 0.45 * side);
          const czT = mz + oTz * (hw * 0.45 * side);
          const octR = isLarge ? 1.15 : 0.85;
          const octRing: [number, number][] = [];
          for (let k = 0; k < 8; k++) {
            const ang = (k / 8) * Math.PI * 2;
            octRing.push([cxT + Math.cos(ang) * octR, czT + Math.sin(ang) * octR]);
          }
          this.appendSimpleExtrusion(
            octRing, roofY + 3.65, roofY + 5.15,
            lightMetalC, darkMetalC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 10.0, b.height, floorH, seed, buf
          );
        }
        // Horizontal galvanized HVAC duct & exhaust stack beside enclosure
        if (isBoxInRing(mx - oNx * (hd + 1.2), mz - oNz * (hd + 1.2), oTx, oTz, oNx, oNz, hw * 0.75, 0.65)) {
          pushAlignedBox(mx - oNx * (hd + 1.1), roofY + 0.35, mz - oNz * (hd + 1.1), oTx, oTz, oNx, oNz, hw * 0.72, 0.75, 0.55, lightMetalC, 6.0);
        }
        // Aviation warning beacon atop mechanical penthouse for 18F+ towers
        if (b.floors >= 18 && this.beaconPositions.length < 1100) {
          pushAlignedBox(mx, roofY + 3.68, mz, oTx, oTz, oNx, oNz, 0.10, 2.2, 0.10, lightMetalC, 6.0);
          this.beaconPositions.push(new THREE.Vector3(mx, roofY + 5.95, mz));
        }
      }

      // 2. Crisp Rooftop Helipad (헬리포트 H) on tall 16F+ Knowledge Industry Centers (like 금강펜테리움 IX타워 38F!)
      if (b.floors >= 16) {
        const heliSlot = tryClaimSlot(5.4, 5.4, 1.5, false) ?? tryClaimSlot(4.2, 4.2, 1.0, false);
        if (heliSlot) {
          const [hx, hz] = heliSlot;
          const hSize = isBoxInRing(hx, hz, oTx, oTz, oNx, oNz, 5.2, 5.2) ? 5.0 : 3.9;
          this.helipadAnchors.push({
            cx: hx,
            cy: roofY + 0.09,
            cz: hz,
            tx: oTx,
            tz: oTz,
            nx: oNx,
            nz: oNz,
            halfSize: hSize,
          });
        }
      }

      // 3. Rooftop Sky-Garden (옥상정원): Cedar Wood Deck + Granite-Curbed Emerald Planter Beds + Shade Pergola!
      const gardenSlot = tryClaimSlot(5.0, 3.4, 1.2, false) ?? tryClaimSlot(3.4, 2.4, 0.8, false);
      if (gardenSlot) {
        const [gx, gz] = gardenSlot;
        const bigG = isBoxInRing(gx, gz, oTx, oTz, oNx, oNz, 4.8, 3.2);
        const gw = bigG ? 4.6 : 3.2;
        const gd = bigG ? 3.0 : 2.2;
        // Warm cedar wood terrace deck
        pushAlignedBox(gx, roofY + 0.02, gz, oTx, oTz, oNx, oNz, gw, 0.18, gd, deckWoodC, 5.0);
        // Twin granite-curbed emerald lawn/shrub beds flanking the deck
        for (const side of [-1, 1]) {
          const bx = gx + oTx * (gw * 0.62 * side);
          const bz = gz + oTz * (gw * 0.62 * side);
          pushAlignedBox(bx, roofY + 0.18, bz, oTx, oTz, oNx, oNz, gw * 0.30, 0.42, gd * 0.82, curbStoneC, 5.0);
          pushAlignedBox(bx, roofY + 0.56, bz, oTx, oTz, oNx, oNz, gw * 0.25, 0.46, gd * 0.70, gardenGreenC, 12.0);
          pushAlignedBox(bx, roofY + 0.96, bz, oTx, oTz, oNx, oNz, gw * 0.18, 0.28, gd * 0.52, gardenBrightC, 12.0);
        }
        // Modern steel-and-cedar rooftop shade pergola over center deck
        for (const sx of [-1, 1]) {
          for (const sd of [-1, 1]) {
            pushAlignedBox(
              gx + oTx * (gw * 0.24 * sx) + oNx * (gd * 0.58 * sd), roofY + 0.18, gz + oTz * (gw * 0.24 * sx) + oNz * (gd * 0.58 * sd),
              oTx, oTz, oNx, oNz, 0.12, 2.65, 0.12, darkMetalC, 6.0
            );
          }
        }
        pushAlignedBox(gx, roofY + 2.80, gz, oTx, oTz, oNx, oNz, gw * 0.28, 0.18, gd * 0.68, deckWoodC, 6.0);
      }

      // 4. Organized Rows of Tilted 3D Solar PV Arrays (2-3 rows) + White VRF Condenser Units (실외기 열)!
      for (let r = 0; r < 2; r++) {
        const pvSlot = tryClaimSlot(4.0, 2.0, 1.0, false);
        if (!pvSlot) break;
        this.appendTiltedSolarRack(
          pvSlot[0], roofY + 0.10, pvSlot[1], oTx, oTz, oNx, oNz, 3.6, 1.75,
          solarC, lightMetalC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
        );
      }
      const vrfSlot = tryClaimSlot(3.8, 1.6, 0.8, false);
      if (vrfSlot) {
        const [vx, vz] = vrfSlot;
        for (let k = -2; k <= 2; k++) {
          pushAlignedBox(vx + oTx * (k * 1.35), roofY + 0.06, vz + oTz * (k * 1.35), oTx, oTz, oNx, oNz, 0.48, 1.35, 0.55, vrfWhiteC, 10.0);
        }
      }
    } else if (isLotteDept || isFrontCastle) {
      // === 4B. C11 LANDMARK PODIUMS: LOTTE DEPT STORE DONGTAN (8F + 더 테라스/샤롯데 가든) & FRONT CASTLE (3F Sky-Deck) ===
      const darkMetalC = new THREE.Color('#353940');
      const lightMetalC = new THREE.Color('#c8c3ba');
      const cedarDeckC = new THREE.Color('#946b47');
      const cedarPergolaC = new THREE.Color('#7f5838');
      const travertineCurbC = new THREE.Color('#cfc6b7');
      const lawnGreenC = new THREE.Color('#4a7a3a');
      const shrubDarkC = new THREE.Color('#355e2a');
      const shrubBrightC = new THREE.Color('#5a8f45');
      const trunkBrownC = new THREE.Color('#5b412e');
      const glassFrameC = new THREE.Color('#e6e2da');

      // Compute AABB of this podium & collect all overlapping sibling apartment towers (A동/B동 or 101-104동)
      let pMinX = 1e9, pMaxX = -1e9, pMinZ = 1e9, pMaxZ = -1e9;
      for (const [px, pz] of ring) {
        if (px < pMinX) pMinX = px;
        if (px > pMaxX) pMaxX = px;
        if (pz < pMinZ) pMinZ = pz;
        if (pz > pMaxZ) pMaxZ = pz;
      }
      const siblingTowerBoxes: Array<{ minX: number; maxX: number; minZ: number; maxZ: number }> = [];
      for (const other of this.activeBuildings) {
        if (other.id === b.id || other.kind !== 'apartment') continue;
        let oMinX = 1e9, oMaxX = -1e9, oMinZ = 1e9, oMaxZ = -1e9;
        for (const [ox, oz] of other.footprint) {
          if (ox < oMinX) oMinX = ox;
          if (ox > oMaxX) oMaxX = ox;
          if (oz < oMinZ) oMinZ = oz;
          if (oz > oMaxZ) oMaxZ = oz;
        }
        if (oMaxX >= pMinX - 2 && oMinX <= pMaxX + 2 && oMaxZ >= pMinZ - 2 && oMinZ <= pMaxZ + 2) {
          siblingTowerBoxes.push({ minX: oMinX, maxX: oMaxX, minZ: oMinZ, maxZ: oMaxZ });
        }
      }
      const isClearOfTowers = (
        cx: number,
        cz: number,
        tx: number,
        tz: number,
        nx: number,
        nz: number,
        halfW: number,
        halfD: number,
        pad = 3.2
      ): boolean => {
        const sxList = [0, -1, 1, 1, -1, 0, 0, -1, 1];
        const sdList = [0, -1, -1, 1, 1, -1, 1, 0, 0];
        for (const tb of siblingTowerBoxes) {
          for (let k = 0; k < 9; k++) {
            const px = cx + tx * (halfW * sxList[k]) + nx * (halfD * sdList[k]);
            const pz = cz + tz * (halfW * sxList[k]) + nz * (halfD * sdList[k]);
            if (px >= tb.minX - pad && px <= tb.maxX + pad && pz >= tb.minZ - pad && pz <= tb.maxZ + pad) {
              return false;
            }
          }
        }
        return true;
      };

      // Ground-level travertine plinth
      this.appendSimpleExtrusion(
        offsetRingOut(0.28),
        skirtBottom,
        b.baseY + 0.65,
        podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
      );

      if (isLotteDept) {
        // Cantilevered Horizontal Champagne-Bronze Terrace Bands at 3F (37%) & 7F (82%) with 3D glass balustrades!
        for (const frac of [0.37, 0.82]) {
          const bandY = b.baseY + b.height * frac;
          const outDist = frac > 0.6 ? 0.68 : 0.56;
          this.appendSimpleExtrusion(
            offsetRingOut(outDist),
            bandY - 0.10,
            bandY + 0.54,
            accentC, wallC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
          );
          for (let i = 0; i < n; i++) {
            const len = edgeLens[i];
            if (len < 3.0) continue;
            const p0 = ring[i], p1 = ring[(i + 1) % n];
            const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
            const nx = tz * sign, nz = -tx * sign;
            const mx = (p0[0] + p1[0]) * 0.5 + nx * (outDist * 0.72);
            const mz = (p0[1] + p1[1]) * 0.5 + nz * (outDist * 0.72);
            pushAlignedBox(mx, bandY + 0.54, mz, tx, tz, nx, nz, len * 0.49, 0.96, 0.08, glassFrameC, 13.0);
            pushAlignedBox(mx, bandY + 1.50, mz, tx, tz, nx, nz, len * 0.49, 0.08, 0.11, accentC, 6.0);
          }
        }
      } else {
        // Front Castle 3F Street-Mall champagne-bronze commercial eyebrow cornice
        const corniceY = b.baseY + Math.min(4.2, b.height * 0.38);
        this.appendSimpleExtrusion(
          offsetRingOut(0.42),
          corniceY,
          corniceY + 0.42,
          accentC, wallC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
        );
      }

      // Perimeter warm-limestone + frameless glass sky-terrace parapet (+ crown LED strip)
      let bestWestEdge = -1, bestWestLen = 0;
      let bestEastEdge = -1, bestEastLen = 0;
      let bestSouthEdge = -1, bestSouthLen = 0;
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len < 1.8) continue;
        const p0 = ring[i], p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.22;
        const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.22;
        pushAlignedBox(mx, roofY, mz, tx, tz, nx, nz, len * 0.5, 0.68, 0.22, wallC, 5.0);
        pushAlignedBox(mx, roofY + 0.68, mz, tx, tz, nx, nz, len * 0.5, 0.72, 0.08, glassFrameC, 13.0);
        pushAlignedBox(mx, roofY + 1.40, mz, tx, tz, nx, nz, len * 0.5 + 0.02, 0.09, 0.12, accentC, 6.0);
        if (isLotteDept && len >= 20.0) {
          if (nx < -0.55 && len > bestWestLen) { bestWestLen = len; bestWestEdge = i; }
          if (nx > 0.55 && len > bestEastLen) { bestEastLen = len; bestEastEdge = i; }
          if (nz > 0.55 && len > bestSouthLen) { bestSouthLen = len; bestSouthEdge = i; }
        }
      }
      this.appendSimpleExtrusion(
        offsetRingOut(0.18),
        roofY - 0.34,
        roofY - 0.10,
        crownGlowC, crownGlowC, accentC, podiumC, secondaryC, crownGlowC, baseStyleVec, 11.0, b.height, floorH, seed, buf
      );

      // Architectural `LOTTE DEPARTMENT STORE` wall signage on West (Station Plaza), East (동탄역로) & South facades!
      if (isLotteDept) {
        for (const eIdx of [bestWestEdge, bestEastEdge, bestSouthEdge]) {
          if (eIdx < 0) continue;
          const p0 = ring[eIdx], p1 = ring[(eIdx + 1) % n];
          const len = edgeLens[eIdx];
          const nx = ((p1[1] - p0[1]) / len) * sign;
          const nz = (-(p1[0] - p0[0]) / len) * sign;
          const mx = (p0[0] + p1[0]) * 0.5 + nx * 0.34;
          const mz = (p0[1] + p1[1]) * 0.5 + nz * 0.34;
          this.crownSignAnchors.push({
            cx: mx,
            cy: roofY - Math.min(3.2, b.height * 0.10),
            cz: mz,
            nx,
            nz,
            halfW: Math.min(13.5, len * 0.24),
            halfH: 1.65,
            brandMark: 'LOTTE DEPARTMENT STORE',
          });
        }
      }

      // Helper to push a sculpted 3D rooftop ornamental tree (trunk + 2 layered organic foliage crowns)
      const pushRooftopTree = (tx0: number, tz0: number, scale: number, ux: number, uz: number, vx: number, vz: number) => {
        pushAlignedBox(tx0, roofY + 0.52, tz0, ux, uz, vx, vz, 0.22 * scale, 1.85 * scale, 0.22 * scale, trunkBrownC, 5.0);
        pushAlignedBox(tx0, roofY + 2.05 * scale, tz0, ux, uz, vx, vz, 1.45 * scale, 1.35 * scale, 1.45 * scale, shrubDarkC, 12.0);
        pushAlignedBox(tx0, roofY + 3.05 * scale, tz0, ux, uz, vx, vz, 1.05 * scale, 1.05 * scale, 1.05 * scale, shrubBrightC, 12.0);
      };

      // Helper to push a modern white-steel & warm-cedar shade pergola (파고라)
      const pushRoofPergola = (
        px: number,
        pz: number,
        ux: number,
        uz: number,
        vx: number,
        vz: number,
        halfW: number,
        halfD: number
      ) => {
        pushAlignedBox(px, roofY + 0.02, pz, ux, uz, vx, vz, halfW + 1.2, 0.20, halfD + 1.0, cedarDeckC, 5.0);
        for (const sx of [-0.88, 0, 0.88]) {
          for (const sd of [-0.82, 0.82]) {
            pushAlignedBox(
              px + ux * (halfW * sx) + vx * (halfD * sd), roofY + 0.20, pz + uz * (halfW * sx) + vz * (halfD * sd),
              ux, uz, vx, vz, 0.16, 3.10, 0.16, glassFrameC, 6.0
            );
          }
        }
        // Perimeter pergola fascia + cedar louver slats + warm under-beam night LED
        pushAlignedBox(px, roofY + 3.26, pz, ux, uz, vx, vz, halfW + 0.35, 0.26, halfD + 0.35, glassFrameC, 6.0);
        for (let s = -3; s <= 3; s++) {
          pushAlignedBox(
            px + ux * (halfW * 0.27 * s), roofY + 3.14, pz + uz * (halfW * 0.27 * s),
            ux, uz, vx, vz, 0.24, 0.16, halfD + 0.15, cedarPergolaC, 6.0
          );
        }
        pushAlignedBox(px, roofY + 3.05, pz, ux, uz, vx, vz, halfW * 0.85, 0.10, halfD * 0.72, crownGlowC, 11.0, crownGlowC);
      };

      // Concave- & tower-safe slot claimer across the huge rooftop plaza!
      const oTx = 1.0, oTz = 0.0, oNx = 0.0, oNz = 1.0;
      const usedRoofSlots: Array<[number, number, number]> = [];
      const tryClaimPlazaSlot = (
        halfW: number,
        halfD: number,
        minGap: number,
        targetX: number,
        targetZ: number,
        step = 6.0
      ): [number, number] | null => {
        let best: { x: number; z: number; d2: number } | null = null;
        for (let px = pMinX + halfW + 4.5; px <= pMaxX - halfW - 4.5; px += step) {
          for (let pz = pMinZ + halfD + 4.5; pz <= pMaxZ - halfD - 4.5; pz += step) {
            if (!isBoxInRing(px, pz, oTx, oTz, oNx, oNz, halfW + 1.5, halfD + 1.5)) continue;
            if (!isClearOfTowers(px, pz, oTx, oTz, oNx, oNz, halfW, halfD, 3.5)) continue;
            let clash = false;
            const myR = Math.hypot(halfW, halfD) * 0.78;
            for (const [ux, uz, ur] of usedRoofSlots) {
              if (Math.hypot(px - ux, pz - uz) < ur + myR + minGap) {
                clash = true;
                break;
              }
            }
            if (clash) continue;
            const d2 = (px - targetX) * (px - targetX) + (pz - targetZ) * (pz - targetZ);
            if (!best || d2 < best.d2) best = { x: px, z: pz, d2 };
          }
        }
        if (!best) return null;
        usedRoofSlots.push([best.x, best.z, Math.hypot(halfW, halfD) * 0.78]);
        return [best.x, best.z];
      };

      if (isLotteDept) {
        // === BENOY `더 테라스` (THE TERRACE) & `샤롯데 가든` (CHARLOTTE GARDEN) ROOFTOP PARK ===
        const midX = (pMinX + pMaxX) * 0.5 + 16.0;
        const midZ = (pMinZ + pMaxZ) * 0.5;

        // 1. Two Grand Architectural Glass Atrium Skylight Domes (아트리움 천창) illuminating the central loop below!
        for (const [txT, tzT] of [[midX - 6.0, midZ - 14.0], [midX + 18.0, midZ + 18.0]]) {
          const skSlot = tryClaimPlazaSlot(9.0, 5.8, 3.0, txT, tzT, 5.0);
          if (!skSlot) continue;
          const [sx, sz] = skSlot;
          // Raised travertine atrium skylight base curb
          pushAlignedBox(sx, roofY + 0.02, sz, oTx, oTz, oNx, oNz, 9.2, 0.55, 6.0, travertineCurbC, 5.0);
          // Stepped reflective glass skylight dome (2-tier glass barrel with white structural steel ribs!)
          pushAlignedBox(sx, roofY + 0.55, sz, oTx, oTz, oNx, oNz, 8.6, 1.35, 5.4, glassFrameC, 13.0);
          pushAlignedBox(sx, roofY + 1.90, sz, oTx, oTz, oNx, oNz, 6.8, 0.95, 3.8, glassFrameC, 13.0);
          // Crisp architectural white-steel structural skylight ribs + warm skylight soffit glow
          for (const rx of [-6.0, -2.0, 2.0, 6.0]) {
            pushAlignedBox(sx + rx, roofY + 0.55, sz, oTx, oTz, oNx, oNz, 0.24, 2.38, 5.55, glassFrameC, 6.0);
          }
          pushAlignedBox(sx, roofY + 2.84, sz, oTx, oTz, oNx, oNz, 7.0, 0.16, 0.32, accentC, 6.0);
          pushAlignedBox(sx, roofY + 0.45, sz, oTx, oTz, oNx, oNz, 7.6, 0.14, 4.6, crownGlowC, 11.0, crownGlowC);
        }

        // 2. Two Signature White-Steel & Cedar Terrace Shade Pergolas (`더 테라스` 파고라)
        for (const [pxT, pzT] of [[midX + 26.0, midZ - 26.0], [midX - 18.0, midZ + 28.0]]) {
          const pgSlot = tryClaimPlazaSlot(7.2, 4.2, 2.5, pxT, pzT, 5.0);
          if (pgSlot) {
            pushRoofPergola(pgSlot[0], pgSlot[1], oTx, oTz, oNx, oNz, 6.2, 3.4);
          }
        }

        // 3. Broad Warm Cedar/Teak Wooden Deck Promenade Strips
        for (const [dxT, dzT] of [[midX + 10.0, midZ], [midX - 10.0, midZ + 4.0], [midX + 34.0, midZ + 4.0]]) {
          const dkSlot = tryClaimPlazaSlot(8.5, 4.6, 1.5, dxT, dzT, 5.0);
          if (dkSlot) {
            pushAlignedBox(dkSlot[0], roofY + 0.02, dkSlot[1], oTx, oTz, oNx, oNz, 8.2, 0.20, 4.4, cedarDeckC, 5.0);
          }
        }

        // 4. Nine Raised Travertine-Curbed Emerald Lawn, Shrub & Sculpted Rooftop Tree Islands (`샤롯데 가든`)!
        const gardenTargets: Array<[number, number]> = [
          [pMinX + 54, pMinZ + 22],
          [pMinX + 94, pMinZ + 20],
          [pMinX + 136, pMinZ + 24],
          [pMinX + 78, pMinZ + 56],
          [pMinX + 132, pMinZ + 60],
          [pMinX + 56, pMinZ + 96],
          [pMinX + 98, pMinZ + 98],
          [pMinX + 138, pMinZ + 96],
          [pMinX + 22, pMinZ + 104],
        ];
        for (let g = 0; g < gardenTargets.length; g++) {
          const [gxT, gzT] = gardenTargets[g];
          const gSlot = tryClaimPlazaSlot(6.4, 4.4, 1.5, gxT, gzT, 5.0) ?? tryClaimPlazaSlot(4.6, 3.4, 1.0, gxT, gzT, 4.5);
          if (!gSlot) continue;
          const [gx, gz] = gSlot;
          const big = isBoxInRing(gx, gz, oTx, oTz, oNx, oNz, 6.4, 4.4) && isClearOfTowers(gx, gz, oTx, oTz, oNx, oNz, 6.2, 4.2, 3.0);
          const gw = big ? 6.0 : 4.2;
          const gd = big ? 4.0 : 3.0;
          pushAlignedBox(gx, roofY + 0.02, gz, oTx, oTz, oNx, oNz, gw, 0.48, gd, travertineCurbC, 5.0);
          pushAlignedBox(gx, roofY + 0.48, gz, oTx, oTz, oNx, oNz, gw * 0.90, 0.34, gd * 0.86, lawnGreenC, 12.0);
          pushAlignedBox(gx - gw * 0.35, roofY + 0.78, gz + gd * 0.20, oTx, oTz, oNx, oNz, gw * 0.34, 0.48, gd * 0.42, shrubDarkC, 12.0);
          pushAlignedBox(gx + gw * 0.32, roofY + 0.78, gz - gd * 0.22, oTx, oTz, oNx, oNz, gw * 0.30, 0.38, gd * 0.38, shrubBrightC, 12.0);
          pushRooftopTree(gx - gw * 0.22, gz - gd * 0.14, big ? 1.15 : 0.90, oTx, oTz, oNx, oNz);
          if (big) {
            pushRooftopTree(gx + gw * 0.34, gz + gd * 0.24, 0.92, oTx, oTz, oNx, oNz);
          }
        }

        // 5. Compact Screened Mechanical Enclosure tucked discreetly at far NE corner
        const mSlot = tryClaimPlazaSlot(5.2, 4.0, 2.0, pMaxX - 14, pMinZ + 14, 5.0);
        if (mSlot) {
          pushAlignedBox(mSlot[0], roofY, mSlot[1], oTx, oTz, oNx, oNz, 4.8, 3.2, 3.6, lightMetalC, 10.0);
          pushAlignedBox(mSlot[0], roofY + 3.2, mSlot[1], oTx, oTz, oNx, oNz, 5.0, 0.26, 3.8, darkMetalC, 6.0);
        }
      } else {
        // === `동탄역 프런트캐슬` 3F ELEVATED RESIDENT SKY-DECK COURTYARD (between 101-104동!) ===
        const midX = (pMinX + pMaxX) * 0.5;
        const midZ = (pMinZ + pMaxZ) * 0.5;

        // 1. Two Resident Courtyard Shade Pergolas along central north-south spine
        for (const tzP of [midZ - 24, midZ + 24]) {
          const pgSlot = tryClaimPlazaSlot(6.2, 3.8, 2.0, midX, tzP, 4.5);
          if (pgSlot) {
            pushRoofPergola(pgSlot[0], pgSlot[1], oTx, oTz, oNx, oNz, 5.4, 3.0);
          }
        }

        // 2. Central Cedar-Wood Promenade Deck linking north & south courtyard gardens
        const deckSlot = tryClaimPlazaSlot(6.5, 5.5, 1.5, midX, midZ, 4.5);
        if (deckSlot) {
          pushAlignedBox(deckSlot[0], roofY + 0.02, deckSlot[1], oTx, oTz, oNx, oNz, 6.2, 0.20, 5.2, cedarDeckC, 5.0);
        }

        // 3. Six Travertine-Curbed Resident Courtyard Lawn, Shrub & Ornamental Tree Islands
        const courtTargets: Array<[number, number]> = [
          [midX, pMinZ + 14],
          [midX, pMaxZ - 14],
          [midX - 24, midZ],
          [midX + 24, midZ],
          [midX - 10, midZ - 12],
          [midX + 10, midZ + 12],
        ];
        for (const [cxT, czT] of courtTargets) {
          const gSlot = tryClaimPlazaSlot(5.4, 3.8, 1.2, cxT, czT, 4.0) ?? tryClaimPlazaSlot(3.8, 3.0, 1.0, cxT, czT, 3.5);
          if (!gSlot) continue;
          const [gx, gz] = gSlot;
          const gw = isBoxInRing(gx, gz, oTx, oTz, oNx, oNz, 5.2, 3.6) && isClearOfTowers(gx, gz, oTx, oTz, oNx, oNz, 5.2, 3.6, 3.0) ? 4.8 : 3.4;
          const gd = gw > 4.0 ? 3.4 : 2.6;
          pushAlignedBox(gx, roofY + 0.02, gz, oTx, oTz, oNx, oNz, gw, 0.44, gd, travertineCurbC, 5.0);
          pushAlignedBox(gx, roofY + 0.44, gz, oTx, oTz, oNx, oNz, gw * 0.88, 0.32, gd * 0.84, lawnGreenC, 12.0);
          pushAlignedBox(gx + gw * 0.25, roofY + 0.72, gz, oTx, oTz, oNx, oNz, gw * 0.35, 0.42, gd * 0.48, shrubDarkC, 12.0);
          pushRooftopTree(gx - gw * 0.22, gz, 0.95, oTx, oTz, oNx, oNz);
        }
      }
    } else if (isRivieraClubhouse) {
      // === 4C. RIVIERA C.C. GOLF CLUBHOUSE PAVILION (Warm Limestone/Glass + Cantilevered Bronze Eaves + 2F Terrace + Slate Roof) ===
      const darkBronzeC = new THREE.Color('#4a3e30');
      const slateParapetC = new THREE.Color('#464c54');
      const cedarC = new THREE.Color('#8c6340');
      const glassRailC = new THREE.Color('#d8d2c6');

      // 1F Warm limestone base plinth
      this.appendSimpleExtrusion(
        offsetRingOut(0.32), skirtBottom, b.baseY + 0.65,
        podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
      );
      // 2F Cantilevered panoramic golf-view terrace balcony ledge + frameless glass railing
      const terrace2Y = b.baseY + floorH * 1.02;
      this.appendSimpleExtrusion(
        offsetRingOut(0.72), terrace2Y - 0.08, terrace2Y + 0.34,
        accentC, wallC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
      );
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len < 2.2) continue;
        const p0 = ring[i], p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 + nx * 0.52;
        const mz = (p0[1] + p1[1]) * 0.5 + nz * 0.52;
        pushAlignedBox(mx, terrace2Y + 0.34, mz, tx, tz, nx, nz, len * 0.49, 0.92, 0.07, glassRailC, 13.0);
        pushAlignedBox(mx, terrace2Y + 1.26, mz, tx, tz, nx, nz, len * 0.49, 0.07, 0.10, darkBronzeC, 6.0);
      }
      // Grand Resort Cantilevered Dark-Bronze Roof Eave Canopy (+1.10m overhang) + Warm Soffit LED Strip
      this.appendSimpleExtrusion(
        offsetRingOut(1.10), roofY - 0.16, roofY + 0.44,
        darkBronzeC, slateParapetC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
      );
      this.appendSimpleExtrusion(
        offsetRingOut(0.75), roofY - 0.28, roofY - 0.14,
        tertiaryC, tertiaryC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 11.0, b.height, floorH, seed, buf
      );
      // Darker slate perimeter parapet + subtle timber terrace pergola & screened rooftop core strictly inside footprint
      let longestIdx = 0;
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len > edgeLens[longestIdx]) longestIdx = i;
        if (len < 1.8) continue;
        const p0 = ring[i], p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.22;
        const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.22;
        pushAlignedBox(mx, roofY + 0.44, mz, tx, tz, nx, nz, len * 0.5, 0.65, 0.22, slateParapetC, 5.0);
      }
      const ob = getOrientedBox(longestIdx);
      if (isBoxInRing(ob.cx, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, Math.min(6.0, ob.halfW * 0.45), Math.min(3.5, ob.halfD * 0.42))) {
        const pw = Math.min(5.5, ob.halfW * 0.42);
        const pd = Math.min(3.0, ob.halfD * 0.36);
        pushAlignedBox(ob.cx, roofY + 0.02, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, pw, 2.2, pd, slateParapetC, 10.0);
        pushAlignedBox(ob.cx, roofY + 2.22, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, pw + 0.3, 0.24, pd + 0.3, darkBronzeC, 6.0);
      }
      const deckX = ob.cx + ob.tx * (ob.halfW * 0.36);
      const deckZ = ob.cz + ob.tz * (ob.halfW * 0.36);
      if (isBoxInRing(deckX, deckZ, ob.tx, ob.tz, ob.nx, ob.nz, 4.2, 2.6)) {
        pushAlignedBox(deckX, roofY + 0.04, deckZ, ob.tx, ob.tz, ob.nx, ob.nz, 4.0, 0.16, 2.4, cedarC, 5.0);
      }
      // Architectural `RIVIERA C.C.` entrance fascia sign on the longest facade
      const lp0 = ring[longestIdx], lp1 = ring[(longestIdx + 1) % n];
      const lLen = edgeLens[longestIdx];
      if (lLen >= 12.0) {
        const lnx = ((lp1[1] - lp0[1]) / lLen) * sign;
        const lnz = (-(lp1[0] - lp0[0]) / lLen) * sign;
        this.crownSignAnchors.push({
          cx: (lp0[0] + lp1[0]) * 0.5 + lnx * 0.42,
          cy: roofY - 1.35,
          cz: (lp0[1] + lp1[1]) * 0.5 + lnz * 0.42,
          nx: lnx,
          nz: lnz,
          halfW: Math.min(6.5, lLen * 0.22),
          halfH: 0.95,
          brandMark: 'RIVIERA C.C.',
        });
      }
    } else if ((b.kind === 'sangga' || b.kind === 'school' || b.kind === 'public' || b.kind === 'industrial') && b.floors >= 2) {
      // === 5. COMMERCIAL SANG-GA & SCHOOLS: Perimeter Parapets + Compact Rooftop HVAC / Solar PV ===
      const darkMetalC = new THREE.Color('#2d333c');
      const lightMetalC = new THREE.Color('#959ea8');
      const vrfWhiteC = new THREE.Color('#c8cdd3');
      const solarC = new THREE.Color('#0c1e3a');
      const corniceY = b.baseY + floorH * 1.02;
      this.appendSimpleExtrusion(
        offsetRingOut(0.28), corniceY, corniceY + 0.34,
        secondaryC, secondaryC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 6.0, b.height, floorH, seed, buf
      );
      // True perimeter parapet curbs (exposing textured concrete/urethane roof deck inside!)
      for (let i = 0; i < n; i++) {
        const len = edgeLens[i];
        if (len < 1.5) continue;
        const p0 = ring[i], p1 = ring[(i + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.16;
        const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.16;
        pushAlignedBox(mx, roofY, mz, tx, tz, nx, nz, len * 0.5, 0.90, 0.16, wallC, 5.0);
        pushAlignedBox(mx, roofY + 0.90, mz, tx, tz, nx, nz, len * 0.5 + 0.02, 0.10, 0.20, darkMetalC, 6.0);
      }
      // Dedicated European `카림애비뉴 동탄 1차/2차` street-mall storefront awnings, stone pilasters & stepped gable parapets!
      if (isKarimMall) {
        const awnPalette = [new THREE.Color('#333835'), new THREE.Color('#523e38'), new THREE.Color('#2e3136')];
        for (let i = 0; i < n; i++) {
          const len = edgeLens[i];
          if (len < 7.0) continue;
          const p0 = ring[i], p1 = ring[(i + 1) % n];
          const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
          const nx = tz * sign, nz = -tx * sign;
          const mx = (p0[0] + p1[0]) * 0.5;
          const mz = (p0[1] + p1[1]) * 0.5;
          // Segmented per-bay muted matte European cafe awnings + subtle warm under-soffit night LED
          const pCnt = Math.max(1, Math.floor(len / 9.2));
          for (let k = 0; k < pCnt; k++) {
            const bayCenter = ((k + 0.5) / pCnt) * len;
            const halfSpan = Math.min(3.5, (len / pCnt) * 0.38);
            const awnCol = awnPalette[(b.id + k + i) % awnPalette.length];
            const bx = p0[0] + tx * bayCenter;
            const bz = p0[1] + tz * bayCenter;
            pushAlignedBox(bx + nx * 0.52, b.baseY + floorH * 0.86, bz + nz * 0.52, tx, tz, nx, nz, halfSpan, 0.22, 0.52, awnCol, 6.0);
            pushAlignedBox(bx + nx * 0.42, b.baseY + floorH * 0.79, bz + nz * 0.42, tx, tz, nx, nz, halfSpan * 0.90, 0.08, 0.36, tertiaryC, 11.0, tertiaryC);
            if (k > 0) {
              const pd = (k / pCnt) * len;
              pushAlignedBox(p0[0] + tx * pd + nx * 0.20, b.baseY, p0[1] + tz * pd + nz * 0.20, tx, tz, nx, nz, 0.42, Math.min(b.height, floorH * 2.05), 0.28, podiumC, 5.0);
            }
          }
          // Signature stepped European gable parapet accent on alternating facades
          if (len >= 12.0 && (i + b.id) % 2 === 0) {
            pushAlignedBox(mx - nx * 0.16, roofY + 0.90, mz - nz * 0.16, tx, tz, nx, nz, Math.min(4.8, len * 0.26), 1.05, 0.20, accentC, 5.0);
            pushAlignedBox(mx - nx * 0.16, roofY + 1.95, mz - nz * 0.16, tx, tz, nx, nz, Math.min(5.0, len * 0.28), 0.16, 0.26, darkMetalC, 6.0);
          }
        }
      }
      // Interior stair penthouse + VRF HVAC units + tilted solar PV on larger sangga/school roofs
      if (b.floors >= 3 && polyArea >= 180) {
        let longestIdx = 0;
        for (let i = 1; i < n; i++) if (edgeLens[i] > edgeLens[longestIdx]) longestIdx = i;
        const ob = getOrientedBox(longestIdx);
        const oTx = ob.tx, oTz = ob.tz, oNx = ob.nx, oNz = ob.nz;
        if (isBoxInRing(ob.cx, ob.cz, oTx, oTz, oNx, oNz, 2.6, 2.0)) {
          pushAlignedBox(ob.cx, roofY, ob.cz, oTx, oTz, oNx, oNz, 2.4, 2.8, 1.8, secondaryC, 10.0);
        }
        const px = ob.cx + oTx * 4.8;
        const pz = ob.cz + oTz * 4.8;
        if (polyArea >= 300 && isBoxInRing(px, pz, oTx, oTz, oNx, oNz, 2.8, 1.4)) {
          this.appendTiltedSolarRack(
            px, roofY + 0.10, pz, oTx, oTz, oNx, oNz, 2.6, 1.3,
            solarC, lightMetalC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
          );
        }
        const vx = ob.cx - oTx * 4.4;
        const vz = ob.cz - oTz * 4.4;
        if (isBoxInRing(vx, vz, oTx, oTz, oNx, oNz, 1.8, 0.8)) {
          for (const k of [-1, 0, 1]) {
            pushAlignedBox(vx + oTx * (k * 1.1), roofY + 0.05, vz + oTz * (k * 1.1), oTx, oTz, oNx, oNz, 0.42, 1.1, 0.48, vrfWhiteC, 10.0);
          }
        }
      }
    } else if (itaekji) {
      // === 6. DONGTAN 2 이택지 상가주택 (1F Cafe/Shop Awning + 2-4F Residential + Standing-Seam Zinc Attic Roof / Terrace) ===
      const zincC = new THREE.Color(itaekji.roofColor);
      const awningC = new THREE.Color(itaekji.awningColor);
      const darkSteelC = new THREE.Color(itaekji.storefrontColor);
      const cedarDeckC = new THREE.Color('#8c6340');
      const woodLouverC = new THREE.Color('#6b4a2e');

      // A. Ground Granite Plinth & Projecting 1F/2F Commercial Transition Cornice
      this.appendSimpleExtrusion(
        offsetRingOut(0.18), skirtBottom, b.baseY + 0.40,
        podiumC, podiumC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
      );
      if (b.floors >= 2) {
        const c1Y = b.baseY + floorH * 1.04;
        this.appendSimpleExtrusion(
          offsetRingOut(0.26), c1Y, c1Y + 0.24,
          accentC, accentC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
        );
      }

      // B. Find Longest Street-Fronting Edge (+ Corner Edge) for Cafe Awning, Glow Soffit & Upper Balcony Accents
      let longestIdx = 0;
      let secondIdx = -1;
      for (let i = 1; i < n; i++) if (edgeLens[i] > edgeLens[longestIdx]) longestIdx = i;
      for (let i = 0; i < n; i++) {
        if (i === longestIdx) continue;
        if (edgeLens[i] >= 7.5 && (secondIdx < 0 || edgeLens[i] > edgeLens[secondIdx])) {
          // Prefer roughly perpendicular street corner edge
          const pA0 = ring[longestIdx], pA1 = ring[(longestIdx + 1) % n];
          const pB0 = ring[i], pB1 = ring[(i + 1) % n];
          const dot = Math.abs(
            ((pA1[0] - pA0[0]) * (pB1[0] - pB0[0]) + (pA1[1] - pA0[1]) * (pB1[1] - pB0[1])) /
              Math.max(1e-3, edgeLens[longestIdx] * edgeLens[i])
          );
          if (dot < 0.35) secondIdx = i;
        }
      }

      const awningEdges = secondIdx >= 0 && b.id % 3 === 0 ? [longestIdx, secondIdx] : [longestIdx];
      for (const eIdx of awningEdges) {
        const len = edgeLens[eIdx];
        if (len < 5.2) continue;
        const p0 = ring[eIdx], p1 = ring[(eIdx + 1) % n];
        const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
        const nx = tz * sign, nz = -tx * sign;
        const mx = (p0[0] + p1[0]) * 0.5;
        const mz = (p0[1] + p1[1]) * 0.5;
        const awnY = b.baseY + floorH * 0.83;
        const awnHalfW = Math.min(len * 0.42, 5.2);
        // Projecting cafe fabric awning + sleek dark-steel fascia + warm night cafe glow strip
        pushAlignedBox(mx + nx * 0.56, awnY, mz + nz * 0.56, tx, tz, nx, nz, awnHalfW, 0.28, 0.58, awningC, 6.0);
        pushAlignedBox(mx + nx * 0.48, awnY - 0.10, mz + nz * 0.48, tx, tz, nx, nz, awnHalfW * 0.92, 0.10, 0.42, tertiaryC, 11.0, tertiaryC);

        // Upper-floor residential balcony rail on front edge (2F-4F) + vertical wood louvers on exposed concrete (mat 5)
        if (b.floors >= 2) {
          for (let fl = 2; fl < b.floors; fl++) {
            const by = b.baseY + fl * floorH;
            pushAlignedBox(mx + nx * 0.22, by, mz + nz * 0.22, tx, tz, nx, nz, Math.min(len * 0.28, 2.8), 0.18, 0.28, accentC, 5.0);
            pushAlignedBox(mx + nx * 0.42, by + 0.18, mz + nz * 0.42, tx, tz, nx, nz, Math.min(len * 0.27, 2.7), 0.78, 0.06, darkSteelC, 13.0);
            pushAlignedBox(mx + nx * 0.42, by + 0.96, mz + nz * 0.42, tx, tz, nx, nz, Math.min(len * 0.27, 2.7), 0.06, 0.08, darkSteelC, 6.0);
          }
          if (itaekji.material === 5) {
            const upperH = Math.max(2.0, b.height - floorH * 1.1);
            for (const side of [-0.36, 0.36]) {
              pushAlignedBox(
                mx + tx * (len * side) + nx * 0.16, b.baseY + floorH * 1.1, mz + tz * (len * side) + nz * 0.16,
                tx, tz, nx, nz, 0.32, upperH, 0.20, woodLouverC, 6.0
              );
            }
          }
        }
      }

      // C. Authentic Standing-Seam Zinc Attic Roof (다락방 징크 경사지붕) OR Rooftop Terrace (strictly polygon-safe!)
      const ob = getOrientedBox(longestIdx);
      const obbArea = Math.max(1e-3, 4.0 * ob.halfW * ob.halfD);
      const isTrulyRect = n <= 5 && polyArea / obbArea > 0.88 && edgeLens[longestIdx] >= 5.0;

      if (isTrulyRect && itaekji.roofStyle === 'gable_zinc') {
        this.appendPitchedRoof(
          ob.cx, roofY, ob.cz,
          ob.tx, ob.tz, ob.nx, ob.nz,
          ob.halfW + 0.26, ob.halfD + 0.26, Math.min(2.4, Math.max(1.4, ob.halfD * 0.38)),
          zincC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
        );
      } else if (isTrulyRect && itaekji.roofStyle === 'mono_zinc') {
        this.appendMonoPitchRoof(
          ob.cx, roofY, ob.cz,
          ob.tx, ob.tz, ob.nx, ob.nz,
          ob.halfW + 0.24, ob.halfD + 0.24, 0.45, Math.min(2.4, Math.max(1.5, ob.halfD * 0.36)),
          zincC, wallC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
        );
      } else if (isTrulyRect && itaekji.roofStyle === 'mansard_zinc') {
        // Inset dark-zinc 다락방 attic penthouse atop perimeter terrace parapet
        for (let i = 0; i < n; i++) {
          const len = edgeLens[i];
          if (len < 1.2) continue;
          const p0 = ring[i], p1 = ring[(i + 1) % n];
          const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
          const nx = tz * sign, nz = -tx * sign;
          pushAlignedBox((p0[0] + p1[0]) * 0.5 - nx * 0.14, roofY, (p0[1] + p1[1]) * 0.5 - nz * 0.14, tx, tz, nx, nz, len * 0.5, 0.72, 0.14, wallC, 5.0);
        }
        const mW = Math.max(2.0, ob.halfW * 0.72);
        const mD = Math.max(2.0, ob.halfD * 0.70);
        if (isBoxInRing(ob.cx, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, mW, mD)) {
          pushAlignedBox(ob.cx, roofY, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, mW, 2.25, mD, zincC, 14.0);
          pushAlignedBox(ob.cx, roofY + 2.25, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, mW + 0.18, 0.16, mD + 0.18, darkSteelC, 6.0);
        }
      } else {
        // Polygon-conforming modern rooftop terrace parapet + safety rail + compact 옥탑방 + cedar deck!
        for (let i = 0; i < n; i++) {
          const len = edgeLens[i];
          if (len < 1.2) continue;
          const p0 = ring[i], p1 = ring[(i + 1) % n];
          const tx = (p1[0] - p0[0]) / len, tz = (p1[1] - p0[1]) / len;
          const nx = tz * sign, nz = -tx * sign;
          const mx = (p0[0] + p1[0]) * 0.5 - nx * 0.14;
          const mz = (p0[1] + p1[1]) * 0.5 - nz * 0.14;
          pushAlignedBox(mx, roofY, mz, tx, tz, nx, nz, len * 0.5, 0.62, 0.14, wallC, 5.0);
          pushAlignedBox(mx, roofY + 0.62, mz, tx, tz, nx, nz, len * 0.5, 0.42, 0.06, darkSteelC, 13.0);
          pushAlignedBox(mx, roofY + 1.04, mz, tx, tz, nx, nz, len * 0.5 + 0.02, 0.06, 0.08, darkSteelC, 6.0);
        }
        if (isBoxInRing(ob.cx, ob.cz, ob.tx, ob.tz, ob.nx, ob.nz, Math.min(2.6, ob.halfW * 0.45), Math.min(2.2, ob.halfD * 0.42))) {
          const ow = Math.min(2.4, ob.halfW * 0.42);
          const od = Math.min(2.0, ob.halfD * 0.38);
          pushAlignedBox(ob.cx - ob.tx * (ob.halfW * 0.28), roofY, ob.cz - ob.tz * (ob.halfW * 0.28), ob.tx, ob.tz, ob.nx, ob.nz, ow, 2.2, od, zincC, 14.0);
          const dx = ob.cx + ob.tx * (ob.halfW * 0.28);
          const dz = ob.cz + ob.tz * (ob.halfW * 0.28);
          if (isBoxInRing(dx, dz, ob.tx, ob.tz, ob.nx, ob.nz, ow, od)) {
            pushAlignedBox(dx, roofY + 0.02, dz, ob.tx, ob.tz, ob.nx, ob.nz, ow, 0.14, od, cedarDeckC, 5.0);
          }
        }
      }
    } else if (b.kind === 'house') {
      // === 6. KOREAN RESIDENTIAL HOUSES: Pitched Dark-Zinc Roof STRICTLY on small truly rectangular detached houses (<=4F, n<=5, fill>0.92) ===
      let longestIdx = 0;
      for (let i = 1; i < n; i++) if (edgeLens[i] > edgeLens[longestIdx]) longestIdx = i;
      const ob = getOrientedBox(longestIdx);
      const obbArea = Math.max(1e-3, 4.0 * ob.halfW * ob.halfD);
      const isTrulyRectSmallHouse = b.floors <= 4 && n <= 5 && polyArea / obbArea > 0.92 && edgeLens[longestIdx] >= 5.0;
      if (b.id % 2 === 0 && isTrulyRectSmallHouse) {
        this.appendPitchedRoof(
          ob.cx, roofY, ob.cz,
          ob.tx, ob.tz, ob.nx, ob.nz,
          ob.halfW + 0.22, ob.halfD + 0.22, Math.min(2.2, Math.max(1.2, ob.halfD * 0.36)),
          new THREE.Color('#383e47'), accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, b.height, floorH, seed, buf
        );
      } else {
        this.appendSimpleExtrusion(
          offsetRingOut(0.18), roofY - 0.15, roofY + 0.55,
          secondaryC, secondaryC, accentC, podiumC, secondaryC, tertiaryC, baseStyleVec, 5.0, b.height, floorH, seed, buf
        );
      }
    }
  }

  /**
   * Appends a watertight 3D hipped/pitched architectural standing-seam zinc or cantilevered eave roof (12 triangles).
   */
  private appendPitchedRoof(
    cx: number,
    yBase: number,
    cz: number,
    tx: number,
    tz: number,
    nx: number,
    nz: number,
    halfW: number,
    halfD: number,
    ridgeH: number,
    roofCol: THREE.Color,
    accentC: THREE.Color,
    podiumC: THREE.Color,
    secondaryC: THREE.Color,
    tertiaryC: THREE.Color,
    styleVec: [number, number, number, number],
    totalH: number,
    floorH: number,
    seed: number,
    buf: GeometryBuffers
  ): void {
    const ridgeHalfW = Math.max(0.5, halfW - halfD * 0.65);
    const pFL: [number, number, number] = [cx - tx * halfW + nx * halfD, yBase, cz - tz * halfW + nz * halfD];
    const pFR: [number, number, number] = [cx + tx * halfW + nx * halfD, yBase, cz + tz * halfW + nz * halfD];
    const pBR: [number, number, number] = [cx + tx * halfW - nx * halfD, yBase, cz + tz * halfW - nz * halfD];
    const pBL: [number, number, number] = [cx - tx * halfW - nx * halfD, yBase, cz - tz * halfW - nz * halfD];
    const pRL: [number, number, number] = [cx - tx * ridgeHalfW, yBase + ridgeH, cz - tz * ridgeHalfW];
    const pRR: [number, number, number] = [cx + tx * ridgeHalfW, yBase + ridgeH, cz + tz * ridgeHalfW];

    const pushFace = (verts: [number, number, number][], uSpan: number, vSpan: number) => {
      const a = verts[0], b = verts[1], c = verts[2];
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      let fnx = e1y * e2z - e1z * e2y;
      let fny = e1z * e2x - e1x * e2z;
      let fnz = e1x * e2y - e1y * e2x;
      const fl = Math.hypot(fnx, fny, fnz) || 1;
      fnx /= fl; fny /= fl; fnz /= fl;
      // Flip if pointing downward
      const flip = fny < 0;
      if (flip) { fnx = -fnx; fny = -fny; fnz = -fnz; }

      const v0 = buf.vOffset;
      for (let k = 0; k < verts.length; k++) {
        buf.pos.push(verts[k][0], verts[k][1], verts[k][2]);
        buf.norm.push(fnx, fny, fnz);
        buf.col.push(roofCol.r, roofCol.g, roofCol.b);
        buf.meta.push(14.0, totalH, floorH, seed);
        buf.accent.push(accentC.r, accentC.g, accentC.b);
        buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
        buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
        buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
        buf.style.push(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
      }
      if (verts.length === 4) {
        buf.uv.push(0, 0, uSpan, 0, uSpan, vSpan, 0, vSpan);
        if (!flip) buf.idx.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3);
        else buf.idx.push(v0, v0 + 2, v0 + 1, v0, v0 + 3, v0 + 2);
      } else {
        buf.uv.push(0, 0, uSpan, 0, uSpan * 0.5, vSpan);
        if (!flip) buf.idx.push(v0, v0 + 1, v0 + 2);
        else buf.idx.push(v0, v0 + 2, v0 + 1);
      }
      buf.vOffset += verts.length;
    };

    const slopeLen = Math.hypot(halfD, ridgeH);
    pushFace([pFL, pFR, pRR, pRL], halfW * 2, slopeLen);
    pushFace([pBR, pBL, pRL, pRR], halfW * 2, slopeLen);
    pushFace([pFR, pBR, pRR], halfD * 2, slopeLen);
    pushFace([pBL, pFL, pRL], halfD * 2, slopeLen);
  }

  /**
   * Appends a watertight 3D single-slope (shed / mono-pitch) standing-seam dark-zinc attic roof
   * with matching masonry gable walls — iconic on Dongtan 2 이택지 상가주택!
   */
  private appendMonoPitchRoof(
    cx: number,
    yBase: number,
    cz: number,
    tx: number,
    tz: number,
    nx: number,
    nz: number,
    halfW: number,
    halfD: number,
    lowH: number,
    highH: number,
    roofCol: THREE.Color,
    gableCol: THREE.Color,
    accentC: THREE.Color,
    podiumC: THREE.Color,
    secondaryC: THREE.Color,
    tertiaryC: THREE.Color,
    styleVec: [number, number, number, number],
    totalH: number,
    floorH: number,
    seed: number,
    buf: GeometryBuffers
  ): void {
    const pFL0: [number, number, number] = [cx - tx * halfW + nx * halfD, yBase, cz - tz * halfW + nz * halfD];
    const pFR0: [number, number, number] = [cx + tx * halfW + nx * halfD, yBase, cz + tz * halfW + nz * halfD];
    const pBR0: [number, number, number] = [cx + tx * halfW - nx * halfD, yBase, cz + tz * halfW - nz * halfD];
    const pBL0: [number, number, number] = [cx - tx * halfW - nx * halfD, yBase, cz - tz * halfW - nz * halfD];

    const pFL1: [number, number, number] = [pFL0[0], yBase + highH, pFL0[2]];
    const pFR1: [number, number, number] = [pFR0[0], yBase + highH, pFR0[2]];
    const pBR1: [number, number, number] = [pBR0[0], yBase + lowH, pBR0[2]];
    const pBL1: [number, number, number] = [pBL0[0], yBase + lowH, pBL0[2]];

    const pushQuad = (
      verts: [number, number, number][],
      outHint: [number, number, number],
      col: THREE.Color,
      role: number,
      uSpan: number,
      vSpan: number
    ) => {
      const a = verts[0], b = verts[1], c = verts[2];
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      let fnx = e1y * e2z - e1z * e2y;
      let fny = e1z * e2x - e1x * e2z;
      let fnz = e1x * e2y - e1y * e2x;
      const fl = Math.hypot(fnx, fny, fnz) || 1;
      fnx /= fl; fny /= fl; fnz /= fl;
      const flip = fnx * outHint[0] + fny * outHint[1] + fnz * outHint[2] < 0;
      if (flip) { fnx = -fnx; fny = -fny; fnz = -fnz; }

      const v0 = buf.vOffset;
      for (let k = 0; k < 4; k++) {
        buf.pos.push(verts[k][0], verts[k][1], verts[k][2]);
        buf.norm.push(fnx, fny, fnz);
        buf.col.push(col.r, col.g, col.b);
        buf.meta.push(role, totalH, floorH, seed);
        buf.accent.push(accentC.r, accentC.g, accentC.b);
        buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
        buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
        buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
        buf.style.push(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
      }
      buf.uv.push(0, 0, uSpan, 0, uSpan, vSpan, 0, vSpan);
      if (!flip) buf.idx.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3);
      else buf.idx.push(v0, v0 + 2, v0 + 1, v0, v0 + 3, v0 + 2);
      buf.vOffset += 4;
    };

    const slopeLen = Math.hypot(halfD * 2, highH - lowH);
    pushQuad([pFL1, pFR1, pBR1, pBL1], [0, 1, 0], roofCol, 14.0, halfW * 2, slopeLen); // Sloped standing-seam zinc roof
    pushQuad([pFL0, pFR0, pFR1, pFL1], [nx, 0, nz], gableCol, 5.0, halfW * 2, highH); // High front clerestory wall
    pushQuad([pBR0, pBL0, pBL1, pBR1], [-nx, 0, -nz], gableCol, 5.0, halfW * 2, lowH); // Low rear eave wall
    pushQuad([pFR0, pBR0, pBR1, pFR1], [tx, 0, tz], gableCol, 5.0, halfD * 2, highH); // Right sloped gable wall
    pushQuad([pBL0, pFL0, pFL1, pBL1], [-tx, 0, -tz], gableCol, 5.0, halfD * 2, highH); // Left sloped gable wall
  }

  private appendTiltedSolarRack(
    cx: number,
    yBase: number,
    cz: number,
    tx: number,
    tz: number,
    nx: number,
    nz: number,
    halfW: number,
    halfD: number,
    solarCol: THREE.Color,
    frameCol: THREE.Color,
    accentC: THREE.Color,
    podiumC: THREE.Color,
    secondaryC: THREE.Color,
    tertiaryC: THREE.Color,
    styleVec: [number, number, number, number],
    totalH: number,
    floorH: number,
    seed: number,
    buf: GeometryBuffers
  ): void {
    const yLow = yBase + 0.32;
    const yHigh = yBase + 0.32 + halfD * 2.0 * 0.36;
    const thick = 0.08;

    for (const sx of [-0.82, 0.82]) {
      for (const sd of [-0.75, 0.75]) {
        const px = cx + tx * (halfW * sx) + nx * (halfD * sd);
        const pz = cz + tz * (halfW * sx) + nz * (halfD * sd);
        const legH = sd > 0 ? yLow - yBase : yHigh - yBase;
        const legRing: [number, number][] = [
          [px - 0.07, pz - 0.07],
          [px + 0.07, pz - 0.07],
          [px + 0.07, pz + 0.07],
          [px - 0.07, pz + 0.07],
        ];
        this.appendSimpleExtrusion(
          legRing, yBase, yBase + legH,
          frameCol, frameCol, accentC, podiumC, secondaryC, tertiaryC, styleVec, 6.0, totalH, floorH, seed, buf
        );
      }
    }

    const pFL: [number, number, number] = [cx - tx * halfW + nx * halfD, yLow + thick, cz - tz * halfW + nz * halfD];
    const pFR: [number, number, number] = [cx + tx * halfW + nx * halfD, yLow + thick, cz + tz * halfW + nz * halfD];
    const pBR: [number, number, number] = [cx + tx * halfW - nx * halfD, yHigh + thick, cz + tz * halfW - nz * halfD];
    const pBL: [number, number, number] = [cx - tx * halfW - nx * halfD, yHigh + thick, cz - tz * halfW - nz * halfD];

    const pnx = nx * 0.34;
    const pny = 0.94;
    const pnz = nz * 0.34;

    const v0 = buf.vOffset;
    buf.pos.push(...pFL, ...pFR, ...pBR, ...pBL);
    for (let k = 0; k < 4; k++) {
      buf.norm.push(pnx, pny, pnz);
      buf.col.push(solarCol.r, solarCol.g, solarCol.b);
      buf.meta.push(9.0, totalH, floorH, seed);
      buf.accent.push(accentC.r, accentC.g, accentC.b);
      buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
      buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
      buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
      buf.style.push(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
    }
    buf.uv.push(0, 0, halfW * 2, 0, halfW * 2, halfD * 2, 0, halfD * 2);

    const e1x = pFR[0] - pFL[0], e1y = pFR[1] - pFL[1], e1z = pFR[2] - pFL[2];
    const e2x = pBL[0] - pFL[0], e2y = pBL[1] - pFL[1], e2z = pBL[2] - pFL[2];
    const crx = e1y * e2z - e1z * e2y;
    const cry = e1z * e2x - e1x * e2z;
    const crz = e1x * e2y - e1y * e2x;
    if (crx * pnx + cry * pny + crz * pnz > 0) {
      buf.idx.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3);
    } else {
      buf.idx.push(v0, v0 + 2, v0 + 1, v0, v0 + 3, v0 + 2);
    }
    buf.vOffset += 4;
  }

  private appendSimpleExtrusion(
    ring: [number, number][],
    y0: number,
    y1: number,
    wallC: THREE.Color,
    roofC: THREE.Color,
    accentC: THREE.Color,
    podiumC: THREE.Color,
    secondaryC: THREE.Color,
    tertiaryC: THREE.Color,
    styleVec: [number, number, number, number],
    role: number,
    totalH: number,
    floorH: number,
    seed: number,
    buf: GeometryBuffers
  ): void {
    const n = ring.length;
    let signedArea = 0;
    for (let k = 0; k < n; k++) {
      signedArea += ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1];
    }
    const sign = signedArea >= 0 ? 1 : -1;

    for (let i = 0; i < n; i++) {
      const p0 = ring[i];
      const p1 = ring[(i + 1) % n];
      const dx = p1[0] - p0[0];
      const dz = p1[1] - p0[1];
      const len = Math.hypot(dx, dz);
      if (len < 0.08) continue;
      const nx = (dz / len) * sign;
      const nz = (-dx / len) * sign;

      buf.pos.push(
        p0[0], y0, p0[1],
        p1[0], y0, p1[1],
        p1[0], y1, p1[1],
        p0[0], y1, p0[1]
      );
      for (let k = 0; k < 4; k++) {
        buf.norm.push(nx, 0, nz);
        buf.col.push(wallC.r, wallC.g, wallC.b);
        buf.meta.push(role, totalH, floorH, seed);
        buf.accent.push(accentC.r, accentC.g, accentC.b);
        buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
        buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
        buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
        buf.style.push(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
      }
      buf.uv.push(0, 0, len, 0, len, y1 - y0, 0, y1 - y0);
      if ((-dz * nx + dx * nz) > 0) {
        buf.idx.push(buf.vOffset, buf.vOffset + 1, buf.vOffset + 2, buf.vOffset, buf.vOffset + 2, buf.vOffset + 3);
      } else {
        buf.idx.push(buf.vOffset, buf.vOffset + 2, buf.vOffset + 1, buf.vOffset, buf.vOffset + 3, buf.vOffset + 2);
      }
      buf.vOffset += 4;
    }

    const flat: number[] = [];
    for (const pt of ring) flat.push(pt[0], pt[1]);
    const tris = earcut(flat, undefined, 2);
    const rStart = buf.vOffset;
    const topRole = role > 8.5 && role < 9.5 ? 9.0 : role > 11.5 && role < 12.5 ? 12.0 : 0.0;
    for (const pt of ring) {
      buf.pos.push(pt[0], y1, pt[1]);
      buf.norm.push(0, 1, 0);
      buf.uv.push(pt[0], pt[1]);
      buf.col.push(roofC.r, roofC.g, roofC.b);
      buf.meta.push(topRole, totalH, floorH, seed);
      buf.accent.push(accentC.r, accentC.g, accentC.b);
      buf.podium.push(podiumC.r, podiumC.g, podiumC.b);
      buf.secondary.push(secondaryC.r, secondaryC.g, secondaryC.b);
      buf.tertiary.push(tertiaryC.r, tertiaryC.g, tertiaryC.b);
      buf.style.push(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
      buf.vOffset++;
    }
    for (let i = 0; i < tris.length; i += 3) {
      const ia = tris[i], ib = tris[i + 1], ic = tris[i + 2];
      const ax = ring[ia][0], az = ring[ia][1];
      const bx = ring[ib][0], bz = ring[ib][1];
      const cx = ring[ic][0], cz = ring[ic][1];
      if ((bx - ax) * (cz - az) - (bz - az) * (cx - ax) < 0) {
        buf.idx.push(rStart + ia, rStart + ib, rStart + ic);
      } else {
        buf.idx.push(rStart + ia, rStart + ic, rStart + ib);
      }
    }
  }

  /**
   * High-DPI Brand & `동` Numeral Signage Atlas:
   * - Pattern 0 `동탄역 푸르지오` (`701`–`710`):
   *   - Vertical Champagne Gold `P R U G I O` + Circular `Ø` Leaf Emblem (`701동` NW `-1F` & `707동` East `-2F` ONLY!)
   *   - Boxless clean architectural condensed numerals at BOTH Upper (`-4F`) and Lower (`5F`):
   *     white (`#eceef0`) on `강조측벽A/B` green walls, dark charcoal (`#4c4f54`) on `일반측벽` `S 3000-N` grey walls!
   * - All other Dongtan 2 complexes: crisp high-contrast brand wordmarks + exact real `동` numerals on BOTH opposite shear walls.
   */
  private buildDongAndBrandSignage(): void {
    const uniqueBrandSet = new Set<string>();

    for (const b of this.activeBuildings) {
      if (b.kind !== 'apartment' || b.floors < 3) continue;
      uniqueBrandSet.add(getComplexLivery(b).brandMark);
    }
    for (const c of this.crownSignAnchors) uniqueBrandSet.add(c.brandMark);

    const brandLabels = Array.from(uniqueBrandSet).sort();

    // Unified 2048 x 2048 high-DPI signage atlas supporting 112 unique Dongtan 2 brand wordmarks
    // + UNLIMITED unique 1-4 char dong numbers (101..9999, A/B/C/D)!
    // [y=0..512]    x=0..1536: 24 horizontal brand wordmarks (3x8 of 512x64)
    //               x=1536..1792: Vertical Champagne Gold PRUGIO Full Logo + Circular Leaf Emblem
    //               x=1792..2048: Clean boxless light & dark 701..710 numerals
    // [y=512..640]  x=0..1280: 10 razor-sharp 128x128 digit glyphs ('0'..'9')
    //               x=1280..1536: Sleek dark slate architectural backing plate (256x128)
    //               x=1536..2048: 4 letter glyphs ('A'..'D')
    // [y=640..2048] Overflow horizontal brand wordmarks (4x22 = 88 more slots -> 112 brands total!)
    const ATLAS_W = 2048;
    const ATLAS_H = 2048;
    const canvas = document.createElement('canvas');
    canvas.width = ATLAS_W;
    canvas.height = ATLAS_H;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, ATLAS_W, ATLAS_H);

    const rectToUV = (x: number, y: number, w: number, h: number): [number, number, number, number] => [
      x / ATLAS_W,
      1.0 - (y + h) / ATLAS_H,
      (x + w) / ATLAS_W,
      1.0 - y / ATLAS_H,
    ];

    // 1. Draw Horizontal Brand Wordmarks (up to 112 unique brands across all A/C/B complexes!)
    const brandUV = new Map<string, [number, number, number, number]>();
    brandLabels.slice(0, 112).forEach((mark, idx) => {
      let x = 0;
      let y = 0;
      if (idx < 24) {
        x = (idx % 3) * 512;
        y = Math.floor(idx / 3) * 64;
      } else {
        const j = idx - 24;
        x = (j % 4) * 512;
        y = 640 + Math.floor(j / 4) * 64;
      }

      const fontSize =
        mark.length > 18 ? 22 : mark.length > 12 ? 28 : mark.length > 8 ? 34 : mark.length > 5 ? 40 : 44;
      const isLotteStore = mark.includes('LOTTE DEPARTMENT');
      ctx.save();
      ctx.fillStyle = isLotteStore ? 'rgba(34, 31, 27, 0.84)' : 'rgba(22, 27, 34, 0.78)';
      ctx.fillRect(x + 14, y + 6, 512 - 28, 64 - 12);
      ctx.strokeStyle = isLotteStore ? 'rgba(218, 192, 142, 0.75)' : 'rgba(255, 255, 255, 0.36)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 16, y + 8, 512 - 32, 64 - 16);

      ctx.font = `800 ${fontSize}px "Pretendard", "Noto Sans KR", "Montserrat", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = isLotteStore ? '#f0dec0' : 'rgba(255, 255, 255, 0.98)';
      ctx.fillText(mark, x + 256, y + 33);
      ctx.restore();

      brandUV.set(mark, rectToUV(x, y, 512, 64));
    });

    // 2. Draw Slender Vertical Champagne Gold `P R U G I O` + Circular Leaf Emblem (tight 104x512 strip matching 1.91m x 14.4m)
    const vertPrugioUV = rectToUV(1536 + 76, 0, 104, 512);
    {
      const vx = 1536 + 128;
      ctx.save();
      ctx.font = '700 58px "Georgia", "Times New Roman", "Noto Serif KR", serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.shadowColor = 'rgba(12, 22, 24, 0.62)';
      ctx.shadowBlur = 4;
      ctx.shadowOffsetY = 2;
      ctx.fillStyle = '#c9a466';
      const letters = ['P', 'R', 'U', 'G', 'I', 'O'];
      letters.forEach((ch, i) => {
        ctx.fillText(ch, vx, 40 + i * 58);
      });
      const ey = 452;
      const er = 34;
      ctx.strokeStyle = '#c9a466';
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.arc(vx, ey, er, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(vx - er * 0.72, ey + er * 0.88);
      ctx.quadraticCurveTo(vx - 6, ey - 8, vx + er * 0.78, ey - er * 0.95);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Draw Clean Boxless Numerals 701..710 (Light for green 강조측벽, Dark for grey 일반측벽)
    const heroLightNumUV = new Map<string, [number, number, number, number]>();
    const heroDarkNumUV = new Map<string, [number, number, number, number]>();
    for (let i = 0; i < 10; i++) {
      const lbl = String(701 + i);
      const y = i * 51;
      ctx.save();
      ctx.font = '700 38px "Arial Narrow", "Roboto Condensed", "Pretendard", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.shadowColor = 'rgba(12, 22, 24, 0.55)';
      ctx.shadowBlur = 3;
      ctx.fillStyle = '#eceef0';
      ctx.fillText(lbl, 1792 + 64, y + 26);
      ctx.restore();
      heroLightNumUV.set(lbl, rectToUV(1792, y, 128, 51));

      ctx.save();
      ctx.font = '700 38px "Arial Narrow", "Roboto Condensed", "Pretendard", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#474a4f';
      ctx.fillText(lbl, 1920 + 64, y + 26);
      ctx.restore();
      heroDarkNumUV.set(lbl, rectToUV(1920, y, 128, 51));
    }

    // 4. Draw Razor-Sharp 128x128 Composite Glyphs ('0'..'9' + 'A'..'D') + Dark Architectural Backing Plate
    // Supports UNLIMITED unique sequential 1-4 digit & lettered Dongtan 2 dong numbers (101..9999, A동/B동) in 1 draw call!
    const glyphUV = new Map<string, [number, number, number, number]>();
    for (let d = 0; d < 10; d++) {
      const x = d * 128;
      const y = 512;
      ctx.save();
      ctx.font = '800 92px "Pretendard", "Noto Sans KR", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(255, 255, 255, 0.99)';
      ctx.fillText(String(d), x + 64, y + 66);
      ctx.restore();
      glyphUV.set(String(d), rectToUV(x + 12, y + 8, 104, 112));
    }
    const dongPlateUV = rectToUV(1280, 512, 256, 128);
    {
      ctx.save();
      ctx.fillStyle = 'rgba(24, 29, 36, 0.86)';
      ctx.fillRect(1280 + 8, 512 + 8, 256 - 16, 128 - 16);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)';
      ctx.lineWidth = 4;
      ctx.strokeRect(1280 + 12, 512 + 12, 256 - 24, 128 - 24);
      ctx.restore();
    }
    const extraLetters = ['A', 'B', 'C', 'D'];
    extraLetters.forEach((ch, idx) => {
      const x = 1536 + idx * 128;
      const y = 512;
      ctx.save();
      ctx.font = '800 92px "Pretendard", "Noto Sans KR", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(255, 255, 255, 0.99)';
      ctx.fillText(ch, x + 64, y + 66);
      ctx.restore();
      glyphUV.set(ch, rectToUV(x + 12, y + 8, 104, 112));
    });

    const atlasTex = new THREE.CanvasTexture(canvas);
    atlasTex.colorSpace = THREE.SRGBColorSpace;
    atlasTex.anisotropy = 8;

    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    const pushSignQuad = (
      cx: number,
      cy: number,
      cz: number,
      nx: number,
      nz: number,
      halfW: number,
      halfH: number,
      uvRect: [number, number, number, number]
    ) => {
      // Exact right-hand viewer screen-right vector R = Y x N = (nz, 0, -nx)
      const rx = nz;
      const rz = -nx;
      const [u0, v0, u1, v1] = uvRect;
      pos.push(
        cx - rx * halfW, cy - halfH, cz - rz * halfW,
        cx + rx * halfW, cy - halfH, cz + rz * halfW,
        cx + rx * halfW, cy + halfH, cz + rz * halfW,
        cx - rx * halfW, cy + halfH, cz - rz * halfW
      );
      uv.push(u0, v0, u1, v0, u1, v1, u0, v1);
      idx.push(vOff, vOff + 1, vOff + 2, vOff, vOff + 2, vOff + 3);
      vOff += 4;
    };

    const floorH = 2.92;

    for (const b of this.activeBuildings) {
      if (b.kind !== 'apartment' || b.floors < 3) continue;

      const livery = getComplexLivery(b);
      const heroSpec = getHeroPrugioSpec(b);
      const isHeroPrugio = Boolean(b.isHero || heroSpec);

      const ring = b.footprint;
      const n = ring.length;
      let signedArea = 0;
      for (let k = 0; k < n; k++) {
        signedArea += ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1];
      }
      const sign = signedArea >= 0 ? 1 : -1;

      interface ShearEdge {
        len: number;
        nx: number;
        nz: number;
        mx: number;
        mz: number;
      }
      const candidates: ShearEdge[] = [];
      for (let i = 0; i < n; i++) {
        const p0 = ring[i];
        const p1 = ring[(i + 1) % n];
        const dx = p1[0] - p0[0];
        const dz = p1[1] - p0[1];
        const len = Math.hypot(dx, dz);
        if (len >= 5.2 && len <= 16.5) {
          candidates.push({
            len,
            nx: (dz / len) * sign,
            nz: (-dx / len) * sign,
            mx: (p0[0] + p1[0]) * 0.5,
            mz: (p0[1] + p1[1]) * 0.5,
          });
        }
      }
      if (!candidates.length) {
        // Fallback for wide rectangular curtain-wall / officetel towers (e.g. Lotte Castle Officetel A/B)
        for (let i = 0; i < n; i++) {
          const p0 = ring[i];
          const p1 = ring[(i + 1) % n];
          const dx = p1[0] - p0[0];
          const dz = p1[1] - p0[1];
          const len = Math.hypot(dx, dz);
          if (len >= 5.2) {
            candidates.push({
              len,
              nx: (dz / len) * sign,
              nz: (-dx / len) * sign,
              mx: (p0[0] + p1[0]) * 0.5,
              mz: (p0[1] + p1[1]) * 0.5,
            });
          }
        }
      }
      if (!candidates.length) continue;

      candidates.sort((a, c) => {
        // Prefer full gable walls (7.6m..13.0m) over tiny 5-6m step notches
        const scoreA = a.len >= 7.6 && a.len <= 13.0 ? Math.abs(a.len - 9.5) : 20 + a.len;
        const scoreC = c.len >= 7.6 && c.len <= 13.0 ? Math.abs(c.len - 9.5) : 20 + c.len;
        return scoreA - scoreC;
      });
      const chosen: ShearEdge[] = [candidates[0]];
      for (let i = 1; i < candidates.length; i++) {
        // Allow both 180° opposite plate gables AND 90° perpendicular L-wing gables (e.g. Hero Prugio 701..710!)
        const dot = candidates[i].nx * chosen[0].nx + candidates[i].nz * chosen[0].nz;
        if (dot < 0.25) {
          chosen.push(candidates[i]);
          break;
        }
      }

      for (const e of chosen) {
        if (isHeroPrugio && heroSpec) {
          // Sidewall vertical BI placement
          // Center horizontally on the 80% colored panel (offset +0.10*len along viewer-right R = (nz, -nx))
          const rx = e.nz;
          const rz = -e.nx;
          const sx = e.mx + e.nx * 0.14 + rx * (e.len * 0.10);
          const sz = e.mz + e.nz * 0.14 + rz * (e.len * 0.10);

          const { variant } = getHeroShearWallVariant(b, e.nx, e.nz);
          const numUv = variant > 0 ? heroLightNumUV.get(heroSpec.dong) : heroDarkNumUV.get(heroSpec.dong);

          if (variant === 1) {
            // 강조측벽A (701동 NW 15F wing & 707동 East 23F gable ONLY):
            // Slender vertical champagne-gold PRUGIO BI (1.91m x 14.4m, 1:7.5 aspect, 1.6m from outer edge)
            const hostWallTopM = heroSpec.logoWallTopM ?? b.height;
            const topDrop = (heroSpec.logoTopFloors ?? 1.5) * floorH;
            const logoW = 1.95;
            const logoH = 14.4;
            const edgeOffset = Math.max(0.0, e.len * 0.5 - 1.6 - logoW * 0.5);
            const lx = e.mx + e.nx * 0.14 + rx * (heroSpec.dong === '701' ? -edgeOffset * 0.55 : edgeOffset);
            const lz = e.mz + e.nz * 0.14 + rz * (heroSpec.dong === '701' ? -edgeOffset * 0.55 : edgeOffset);
            const logoCy = b.baseY + hostWallTopM - topDrop - logoH * 0.5;
            pushSignQuad(lx, logoCy, lz, e.nx, e.nz, logoW * 0.5, logoH * 0.5, vertPrugioUV);
            if (numUv) {
              pushSignQuad(sx, b.baseY + 4.5 * floorH, sz, e.nx, e.nz, 2.1, 0.85, numUv);
            }
          } else if (numUv) {
            // 강조측벽B (703/706/709 white numerals) & 일반측벽 (702/704/705/708/710 dark charcoal numerals):
            // Dual Upper (-4F from host wing top!) & Lower (5F) crisp condensed architectural numerals!
            const upperHostM =
              heroSpec.lowerWingFloors && e.nx < -0.50 && e.nz < -0.50
                ? heroSpec.lowerWingFloors * floorH
                : b.height;
            pushSignQuad(sx, b.baseY + upperHostM - 4.0 * floorH, sz, e.nx, e.nz, 2.2, 0.90, numUv);
            pushSignQuad(sx, b.baseY + 4.5 * floorH, sz, e.nx, e.nz, 2.1, 0.85, numUv);
          }
        } else {
          // Standard Dongtan 2 complexes: brand wordmark near top + composite unlimited 1-4 char dong numeral (101..9999, A/B) below
          const bUv = brandUV.get(livery.brandMark);
          const alnum = (b.dongLabel || '').replace(/동/g, '').replace(/[^0-9A-Da-d]/g, '').toUpperCase().slice(0, 4);
          const sx = e.mx + e.nx * 0.14;
          const sz = e.mz + e.nz * 0.14;

          if (bUv && b.floors >= 7) {
            const halfW = Math.min(4.6, e.len * 0.44);
            const halfH = halfW * 0.19;
            pushSignQuad(sx, b.baseY + b.height - 2.15, sz, e.nx, e.nz, halfW, halfH, bUv);
          }
          if (alnum.length > 0) {
            const halfW = Math.min(b.floors <= 5 ? 1.85 : alnum.length === 1 ? 2.2 : 3.3, e.len * 0.34);
            const halfH = alnum.length === 1 ? halfW * 0.72 : halfW * 0.48;
            const cy = b.baseY + b.height * (b.floors <= 5 ? 0.72 : 0.77);
            // Backing plate
            pushSignQuad(sx, cy, sz, e.nx, e.nz, halfW, halfH, dongPlateUV);
            // Individual crisp 128x128 glyphs composited across the plate (zero unique-label limit!)
            const rx = e.nz;
            const rz = -e.nx;
            const innerW = halfW * (alnum.length === 1 ? 1.15 : 1.56);
            const cellW = innerW / alnum.length;
            const dHalfW = Math.min(cellW * 0.50, halfH * 0.56);
            const dHalfH = halfH * 0.62;
            const dSx = e.mx + e.nx * 0.16;
            const dSz = e.mz + e.nz * 0.16;
            for (let k = 0; k < alnum.length; k++) {
              const gUv = glyphUV.get(alnum[k]);
              if (!gUv) continue;
              const along = ((k + 0.5) / alnum.length - 0.5) * innerW;
              pushSignQuad(dSx + rx * along, cy, dSz + rz * along, e.nx, e.nz, dHalfW, dHalfH, gUv);
            }
          }
        }
      }
    }

    for (const anchor of this.crownSignAnchors) {
      const bUv = brandUV.get(anchor.brandMark);
      if (!bUv) continue;
      pushSignQuad(anchor.cx, anchor.cy, anchor.cz, anchor.nx, anchor.nz, anchor.halfW, anchor.halfH, bUv);
    }

    if (idx.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      geom.setIndex(idx);
      geom.computeVertexNormals();
      geom.computeBoundingSphere();

      this.signWallMat = new THREE.MeshBasicMaterial({
        map: atlasTex,
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
        side: THREE.DoubleSide,
      });

      const mesh = new THREE.Mesh(geom, this.signWallMat);
      mesh.name = 'DongWallAndBrandSignage';
      this.group.add(mesh);
    }
  }

  /**
   * Renders crisp high-DPI rooftop Helipad `H` landing pads on tall 16F+ Knowledge Industry Center
   * & office towers (e.g. 금강펜테리움 IX타워 38F) in a single batched draw call.
   */
  private buildRooftopHelipads(): void {
    if (!this.helipadAnchors.length) return;

    const S = 256;
    const canvas = document.createElement('canvas');
    canvas.width = S;
    canvas.height = S;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, S, S);

    // Octagonal dark asphalt-concrete helipad deck
    const r = S * 0.46;
    const c = S * 0.5;
    ctx.save();
    ctx.beginPath();
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * Math.PI * 2 + Math.PI / 8;
      const px = c + Math.cos(a) * r;
      const py = c + Math.sin(a) * r;
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = '#2d3238';
    ctx.fill();
    ctx.lineWidth = 8;
    ctx.strokeStyle = '#eab820'; // Safety yellow outer octagon
    ctx.stroke();

    // Inner white touchdown circle
    ctx.beginPath();
    ctx.arc(c, c, S * 0.31, 0, Math.PI * 2);
    ctx.lineWidth = 7;
    ctx.strokeStyle = '#eceef2';
    ctx.stroke();

    // Bold architectural H marking
    ctx.fillStyle = '#f2f4f7';
    ctx.font = '800 108px "Pretendard", "Arial", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('H', c, c + 5);
    ctx.restore();

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;

    const pos: number[] = [];
    const norm: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    let vOff = 0;

    for (const h of this.helipadAnchors) {
      const { cx, cy, cz, tx, tz, nx, nz, halfSize } = h;
      const p0: [number, number, number] = [cx - tx * halfSize - nx * halfSize, cy, cz - tz * halfSize - nz * halfSize];
      const p1: [number, number, number] = [cx + tx * halfSize - nx * halfSize, cy, cz + tz * halfSize - nz * halfSize];
      const p2: [number, number, number] = [cx + tx * halfSize + nx * halfSize, cy, cz + tz * halfSize + nz * halfSize];
      const p3: [number, number, number] = [cx - tx * halfSize + nx * halfSize, cy, cz - tz * halfSize + nz * halfSize];

      pos.push(...p0, ...p1, ...p2, ...p3);
      for (let k = 0; k < 4; k++) norm.push(0, 1, 0);
      uv.push(0, 0, 1, 0, 1, 1, 0, 1);

      // Ensure upward (+Y) winding
      const crossY = (p1[2] - p0[2]) * (p3[0] - p0[0]) - (p1[0] - p0[0]) * (p3[2] - p0[2]);
      if (crossY > 0) idx.push(vOff, vOff + 1, vOff + 2, vOff, vOff + 2, vOff + 3);
      else idx.push(vOff, vOff + 2, vOff + 1, vOff, vOff + 3, vOff + 2);
      vOff += 4;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geom.setIndex(idx);
    geom.computeBoundingSphere();

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.78,
      metalness: 0.08,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    mesh.name = 'RooftopHelipads';
    this.group.add(mesh);
  }

  private buildAviationBeacons(): void {
    if (!this.beaconPositions.length) return;
    const geom = new THREE.SphereGeometry(0.42, 8, 8);
    this.beaconMat = new THREE.MeshBasicMaterial({
      color: 0xff2a2a,
      transparent: true,
      opacity: 0.0,
    });
    const inst = new THREE.InstancedMesh(geom, this.beaconMat, this.beaconPositions.length);
    const dummy = new THREE.Object3D();
    this.beaconPositions.forEach((p, i) => {
      dummy.position.copy(p);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.name = 'RooftopAviationBeacons';
    this.group.add(inst);
  }

  private buildHeroExternalOverrideHook(): void {
    const hero = this.heroParcels[0];
    if (!hero?.glbOverrideUrl) return;

    const loader = new GLTFLoader();
    loader.load(
      hero.glbOverrideUrl,
      (gltf) => {
        const [hx, hz] = hero.center;
        gltf.scene.position.set(hx, this.terrain.getHeightAt(hx, hz), hz);
        gltf.scene.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            obj.castShadow = true;
            obj.receiveShadow = true;
          }
        });
        this.group.add(gltf.scene);
      },
      undefined,
      (err) => console.warn('[HeroOverride] Could not load external GLB:', err)
    );
  }

  private buildKoreanSanggaSignboards(): void {
    this.signSpriteGroup.name = 'KoreanStoreSigns';
    this.group.add(this.signSpriteGroup);

    const COLORS = ['#184a8c', '#1b6b4c', '#992626', '#242933', '#6b3078', '#b85a16'];
    const filteredSigns = this.signs.filter((s) => !this.isExcludedPoint(s.x, s.z));
    const limit = Math.min(220, filteredSigns.length);

    for (let i = 0; i < limit; i++) {
      const s = filteredSigns[i];
      const canvas = document.createElement('canvas');
      canvas.width = 256;
      canvas.height = 64;
      const ctx = canvas.getContext('2d')!;
      ctx.fillStyle = COLORS[i % COLORS.length];
      ctx.fillRect(2, 2, 252, 60);
      ctx.strokeStyle = 'rgba(255,255,255,0.75)';
      ctx.lineWidth = 3;
      ctx.strokeRect(4, 4, 248, 56);
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 24px "Pretendard", "Noto Sans KR", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(s.name.slice(0, 10), 128, 33);

      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false })
      );
      const gy = this.terrain.getHeightAt(s.x, s.z);
      sprite.position.set(s.x, gy + 5.5 + (i % 4) * 3.4, s.z);
      sprite.scale.set(5.4, 1.35, 1);
      this.signSpriteGroup.add(sprite);
    }
  }
}
