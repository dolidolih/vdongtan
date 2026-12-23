import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { BuildingRecord, TreePlacementRecord } from '../types/world';
import type { TerrainSystem } from './TerrainSampler';
import type { NightLightFieldUniforms } from './SkyAndLightingSystem';
import tramAndStationSpec from '../../docs/dongtan_tram_and_station_exits_spec.json';

interface StationEntranceSpec {
  id: string;
  exitNumber: string;
  labelKo: string;
  labelEn: string;
  system: string;
  status: string;
  opened: string;
  side: string;
  x: number;
  z: number;
  facingYaw: number;
  widthM: number;
  depthM: number;
  canopyHeightM: number;
  hasEscalator: boolean;
  hasElevator: boolean;
  destinationKo: string;
}

export interface MasterplanExcludeBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

/**
 * Exclusion zones passed to CityArchitectureBuilder so unbuilt low-rise placeholders
 * do not overlap the envisioned Dongtan Station Upper Park & West CBD Masterplan,
 * while keeping Lotte Dept Store, Lotte Castle, Yemiji, Linestraus, and all real
 * completed surrounding apartment complexes untouched.
 */
export const DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES: MasterplanExcludeBox[] = [
  { minX: 874, maxX: 988, minZ: -545, maxZ: 640 }, // Full 1.2km Gyeongbu Expressway Upper Park & Central Station Square
  { minX: 718, maxX: 874, minZ: -505, maxZ: 612 }, // West Broad Business Complex CBD Showcase Blocks
];

type CurtainWallTheme = 'blueSilver' | 'graphiteTeal' | 'champagneSilver';

interface CbdTowerSpec {
  name: string;
  x: number;
  z: number;
  podiumW: number;
  podiumD: number;
  podiumH: number;
  towerW: number;
  towerD: number;
  towerH: number;
  rotY: number;
  theme: CurtainWallTheme;
  crownStyle: 'slant' | 'stepped' | 'twinFin';
  hasSkyGarden: boolean;
  hasMediaFacade?: 'east' | 'southEast' | 'northEast';
  chamfered?: boolean;
}

interface ParkZoneSpec {
  id: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  isCentralPlaza?: boolean;
}

const PARK_ZONES: ParkZoneSpec[] = [
  { id: 'zone1_pine_maple', minX: 880, maxX: 980, minZ: -504, maxZ: -372 },
  { id: 'zone2_haneulmun', minX: 880, maxX: 980, minZ: -354, maxZ: -172 },
  { id: 'zone3_central_square', minX: 880, maxX: 983, minZ: -140, maxZ: 158, isCentralPlaza: true },
  { id: 'zone4_orchid', minX: 880, maxX: 980, minZ: 188, maxZ: 332 },
  { id: 'zone5_botanic', minX: 880, maxX: 980, minZ: 352, maxZ: 614 },
];

interface WestCbdParcel {
  id: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  mallZ: number;
}

/**
 * Exact road-safe West CBD parcels verified against public/world/dongtan2_world.json
 * (동탄기흥로 west <= 710, 동탄역5길/상부공원 east >= 875,
 *  cross-roads: 동탄치동천로 -512, 동탄역7길 -365, 동탄역원흥로 -156, 동탄오산로 +173, 동탄역2길 +341, 동탄청계로 +624).
 */
const WEST_CBD_PARCELS: WestCbdParcel[] = [
  { id: 'nvidia_north', minX: 724, maxX: 870, minZ: -498, maxZ: -378, mallZ: -438 }, // N1: NVIDIA Voyager
  { id: 'nvidia_south', minX: 724, maxX: 870, minZ: -348, maxZ: -188, mallZ: -268 }, // N2: NVIDIA Endeavor + Experience Pavilion
  { id: 'future_ai_main', minX: 724, maxX: 868, minZ: -136, maxZ: 150, mallZ: 15 },  // C1: Future AI & Semiconductor Center (68F) + Mega Convention
  { id: 'future_ai_annex', minX: 724, maxX: 868, minZ: 194, maxZ: 326, mallZ: 260 }, // C2: Convention Annex & Tech Galleria
  { id: 'sk_hynix_ring', minX: 724, maxX: 868, minZ: 358, maxZ: 476, mallZ: 417 },   // S1: SK hynix Apple-Park Ring + HBM Experience Hall
  { id: 'sk_hynix_bayview', minX: 724, maxX: 868, minZ: 492, maxZ: 612, mallZ: 552 },// S2: SK hynix Bay-View Canopy Campus
];

interface FootprintBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export class DongtanStationMasterplanBuilder {
  public readonly group = new THREE.Group();

  private readonly masterplanTrees: Array<TreePlacementRecord & { y?: number }> = [];
  private readonly cbdOccupiedBoxes: FootprintBox[] = [];
  private readonly clickableMeshes: THREE.Mesh[] = [];
  private readonly nightEmissiveMats: Array<{
    mat: THREE.MeshStandardMaterial;
    dayIntensity: number;
    nightIntensity: number;
    isOfficeWindow?: boolean;
  }> = [];
  private nightLightFieldRef: NightLightFieldUniforms | null = null;
  private readonly nightLightMats: THREE.MeshStandardMaterial[] = [];
  private readonly aviationBeacons: THREE.MeshStandardMaterial[] = [];
  private readonly animatedMediaTextures: THREE.CanvasTexture[] = [];
  private readonly rotatingSculptures: THREE.Object3D[] = [];
  private readonly fountainJets: Array<{
    mesh: THREE.Mesh;
    baseY: number;
    baseHeight: number;
    phase: number;
  }> = [];
  private readonly waterUniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.3).normalize() },
    uNightMix: { value: 0 },
  };
  private mediaTexture: THREE.CanvasTexture | null = null;
  private readonly shadowCasters: THREE.Mesh[] = [];
  private shadowsActive = true;

  // Shared materials
  private granitePromenadeMat!: THREE.MeshStandardMaterial;
  private graniteDarkBandMat!: THREE.MeshStandardMaterial;
  private graniteCurbMat!: THREE.MeshStandardMaterial;
  private lawnMat!: THREE.MeshStandardMaterial;
  private ovalLawnMat!: THREE.MeshStandardMaterial;
  private woodDeckMat!: THREE.MeshStandardMaterial;
  private whiteSteelMat!: THREE.MeshStandardMaterial;
  private titaniumSilverMat!: THREE.MeshStandardMaterial;
  private champagneBronzeMat!: THREE.MeshStandardMaterial;
  private darkSteelMat!: THREE.MeshStandardMaterial;
  private glassCanopyMat!: THREE.MeshPhysicalMaterial;
  private glassRailingMat!: THREE.MeshPhysicalMaterial;
  private whiteLouverMat!: THREE.MeshStandardMaterial;
  private limestoneMat!: THREE.MeshStandardMaterial;
  private shopfrontMat!: THREE.MeshStandardMaterial;
  private warmLedMat!: THREE.MeshStandardMaterial;
  private coolSkylightLedMat!: THREE.MeshStandardMaterial;
  private nvidiaGreenMat!: THREE.MeshStandardMaterial;
  private skRedMat!: THREE.MeshStandardMaterial;
  private skOrangeMat!: THREE.MeshStandardMaterial;
  private waferGoldMat!: THREE.MeshStandardMaterial;
  private shrubMatA!: THREE.MeshStandardMaterial;
  private shrubMatB!: THREE.MeshStandardMaterial;
  private curtainWallMats!: Record<CurtainWallTheme, THREE.MeshStandardMaterial>;
  private mediaFacadeMat!: THREE.MeshStandardMaterial;

  constructor(private readonly terrain: TerrainSystem) {
    this.group.name = 'DongtanStationMasterplan';
    this.initMaterials();
    this.buildUpperParkDecksAndPromenades();
    this.buildHaneulmunGateOfSky();
    this.buildDongtanStationSunkenPlazaAndWaveCanopy();
    this.buildAllDongtanStationEntrances();
    this.buildReflectingPoolsAndFountains();
    this.buildOrchidBridgeAndObservatory();
    this.buildCrossRoadSkybridges();
    this.buildParkPergolasBenchesAndLighting();
    this.buildWestCbdPlazasAndTowers();
    this.generateMasterplanTrees();
    this.batchStaticMeshes();
    this.group.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.castShadow) {
        this.shadowCasters.push(obj);
      }
    });
  }

  /** Wires the shared baked urban streetlight field onto Upper Park decks, promenades, lawns & plazas */
  public setNightLightField(uniforms: NightLightFieldUniforms): void {
    this.nightLightFieldRef = uniforms;
    const targets = [
      this.granitePromenadeMat,
      this.graniteDarkBandMat,
      this.graniteCurbMat,
      this.lawnMat,
      this.ovalLawnMat,
      this.woodDeckMat,
      this.limestoneMat,
    ];
    for (const mat of targets) {
      if (!mat || this.nightLightMats.includes(mat)) continue;
      this.nightLightMats.push(mat);
      const isParkFloor =
        mat === this.granitePromenadeMat ||
        mat === this.woodDeckMat ||
        mat === this.lawnMat ||
        mat === this.ovalLawnMat;
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uNightLightMap = uniforms.uNightLightMap;
        shader.uniforms.uNightLightBounds = uniforms.uNightLightBounds;
        shader.uniforms.uNightLightIntensity = uniforms.uNightLightIntensity;
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            '#include <common>\nvarying vec3 vMasterplanWorldPos;'
          )
          .replace(
            '#include <worldpos_vertex>',
            '#include <worldpos_vertex>\nvMasterplanWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;'
          );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
            uniform sampler2D uNightLightMap;
            uniform vec4 uNightLightBounds;
            uniform float uNightLightIntensity;
            varying vec3 vMasterplanWorldPos;`
          )
          .replace(
            '#include <emissivemap_fragment>',
            `#include <emissivemap_fragment>
            if (uNightLightIntensity > 0.001) {
              vec2 nUv = vec2(
                (vMasterplanWorldPos.x - uNightLightBounds.x) * uNightLightBounds.z,
                (vMasterplanWorldPos.z - uNightLightBounds.y) * uNightLightBounds.w
              );
              vec3 pool = texture2D(uNightLightMap, clamp(nUv, 0.001, 0.999)).rgb;
              vec3 spill =
                pool.r * vec3(1.0, 0.78, 0.46) * 0.45 +
                pool.g * vec3(1.0, 0.70, 0.36) * 0.42 +
                pool.b * vec3(0.86, 0.92, 1.0) * 0.28;
              ${isParkFloor ? 'spill += vec3(1.0, 0.76, 0.44) * 0.22;' : ''}
              totalEmissiveRadiance += spill * (diffuseColor.rgb + 0.10) * uNightLightIntensity;
            }`
          );
      };
      mat.customProgramCacheKey = () => (isParkFloor ? 'mp-nightfield-floor-v1' : 'mp-nightfield-v1');
      mat.needsUpdate = true;
    }
  }

  /**
   * Round 26 Performance Overhaul: Merge ~1,500+ static same-material meshes into < 45 batched
   * BufferGeometry draw calls while keeping animated water/fountains/sculptures live and
   * consolidating clickable landmark hitboxes so `pickLandmark()` remains 100% accurate.
   */
  private batchStaticMeshes(): void {
    this.group.updateMatrixWorld(true);

    const animatedRoots = new Set<THREE.Object3D>();
    for (const obj of this.rotatingSculptures) {
      obj.traverse((child) => animatedRoots.add(child));
    }
    for (const jet of this.fountainJets) {
      animatedRoots.add(jet.mesh);
    }

    const noShadowMats = new Set<THREE.Material>([
      this.glassRailingMat,
      this.graniteCurbMat,
      this.warmLedMat,
      this.coolSkylightLedMat,
      this.nvidiaGreenMat,
      this.skRedMat,
      this.skOrangeMat,
      this.lawnMat,
      this.ovalLawnMat,
      this.granitePromenadeMat,
    ]);

    interface BatchBucket {
      material: THREE.Material;
      castShadow: boolean;
      receiveShadow: boolean;
      renderOrder: number;
      geos: THREE.BufferGeometry[];
      hasUv: boolean;
    }

    const buckets = new Map<string, BatchBucket>();
    const landmarkBoxes = new Map<
      number,
      { record: BuildingRecord; box: THREE.Box3 }
    >();
    const meshesToRemove: THREE.Mesh[] = [];
    const tmpBox = new THREE.Box3();
    const tmpSize = new THREE.Vector3();

    this.group.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      if (animatedRoots.has(obj)) return;
      if (Array.isArray(obj.material)) return;
      const mat = obj.material as THREE.Material;
      if (!mat) return;
      // Preserve custom shader water planes untouched (animated uniforms & depth)
      if (mat instanceof THREE.ShaderMaterial) return;
      // Skip non-standard/line/instanced meshes
      if (obj instanceof THREE.InstancedMesh) return;

      const geo = obj.geometry;
      if (!geo || !geo.attributes.position) return;

      // Preserve clickable landmark record into consolidated invisible AABB proxy
      const lm = obj.userData?.landmarkBuilding as BuildingRecord | undefined;
      if (lm) {
        tmpBox.setFromObject(obj);
        if (!tmpBox.isEmpty()) {
          const existing = landmarkBoxes.get(lm.id);
          if (existing) existing.box.union(tmpBox);
          else landmarkBoxes.set(lm.id, { record: lm, box: tmpBox.clone() });
        }
      }

      // Trim expensive shadows from tiny micro-details (curbs, posts, rails, bollards, mullions)
      let wantCast = obj.castShadow && !noShadowMats.has(mat);
      if (wantCast) {
        tmpBox.setFromObject(obj);
        tmpBox.getSize(tmpSize);
        const maxDim = Math.max(tmpSize.x, tmpSize.y, tmpSize.z);
        const minDim = Math.min(tmpSize.x, tmpSize.y, tmpSize.z);
        if (maxDim < 2.4 || (minDim < 0.28 && maxDim < 8.5)) {
          wantCast = false;
        }
      }

      const wantRecv = obj.receiveShadow;
      const rOrder = obj.renderOrder;
      const hasUv = Boolean(geo.attributes.uv);
      const key = `${mat.uuid}|${wantCast ? 1 : 0}|${wantRecv ? 1 : 0}|${rOrder}`;

      // Build clean normalized world-space non-indexed geometry
      const cloned = geo.index ? geo.toNonIndexed() : geo.clone();
      cloned.applyMatrix4(obj.matrixWorld);
      if (!cloned.attributes.normal) {
        cloned.computeVertexNormals();
      }
      // Strip extraneous attributes that would cause mergeGeometries mismatch
      for (const attrName of Object.keys(cloned.attributes)) {
        if (attrName !== 'position' && attrName !== 'normal' && attrName !== 'uv') {
          cloned.deleteAttribute(attrName);
        }
      }

      let bucket = buckets.get(key);
      if (!bucket) {
        bucket = {
          material: mat,
          castShadow: wantCast,
          receiveShadow: wantRecv,
          renderOrder: rOrder,
          geos: [],
          hasUv,
        };
        buckets.set(key, bucket);
      } else {
        bucket.hasUv = bucket.hasUv || hasUv;
      }
      bucket.geos.push(cloned);
      meshesToRemove.push(obj);
    });

    // Remove merged source meshes from scene hierarchy
    for (const m of meshesToRemove) {
      m.parent?.remove(m);
    }

    const batchedGroup = new THREE.Group();
    batchedGroup.name = 'MasterplanStaticBatched';

    for (const [, bucket] of buckets) {
      if (!bucket.geos.length) continue;
      // Ensure uniform UV presence across all geometries in bucket
      for (const g of bucket.geos) {
        if (bucket.hasUv && !g.attributes.uv) {
          const count = g.attributes.position.count;
          g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
        } else if (!bucket.hasUv && g.attributes.uv) {
          g.deleteAttribute('uv');
        }
      }
      const merged = mergeGeometries(bucket.geos, false);
      for (const g of bucket.geos) g.dispose();
      if (!merged) continue;
      merged.computeBoundingSphere();

      const batchMesh = new THREE.Mesh(merged, bucket.material);
      batchMesh.castShadow = bucket.castShadow;
      batchMesh.receiveShadow = bucket.receiveShadow;
      batchMesh.renderOrder = bucket.renderOrder;
      batchedGroup.add(batchMesh);
    }

    this.group.add(batchedGroup);

    // Rebuild lightweight invisible raycast proxies for clickable landmarks & 9 station entrances
    this.clickableMeshes.length = 0;
    const proxyMat = new THREE.MeshBasicMaterial({ visible: false });
    const proxyGroup = new THREE.Group();
    proxyGroup.name = 'MasterplanLandmarkPickProxies';
    for (const [, entry] of landmarkBoxes) {
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      entry.box.getSize(size);
      entry.box.getCenter(center);
      const proxy = new THREE.Mesh(
        new THREE.BoxGeometry(Math.max(1, size.x), Math.max(1, size.y), Math.max(1, size.z)),
        proxyMat
      );
      proxy.position.copy(center);
      proxy.userData.landmarkBuilding = entry.record;
      proxy.updateMatrixWorld();
      proxyGroup.add(proxy);
      this.clickableMeshes.push(proxy);
    }
    this.group.add(proxyGroup);
  }

  /** Raycasts clickable masterplan landmarks (NVIDIA, Future AI Center, SK hynix) for the HUD Building Inspector */
  public pickLandmark(raycaster: THREE.Raycaster): BuildingRecord | null {
    if (!this.clickableMeshes.length) return null;
    const hits = raycaster.intersectObjects(this.clickableMeshes, false);
    for (const hit of hits) {
      const rec = hit.object.userData?.landmarkBuilding as BuildingRecord | undefined;
      if (rec) return rec;
    }
    return null;
  }

  private registerClickableLandmark(root: THREE.Object3D, record: BuildingRecord): void {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.userData.landmarkBuilding = record;
        this.clickableMeshes.push(obj);
      }
    });
  }

  /**
   * Returns ~380 curated Korean botanical tree placements for the Upper Park & West CBD plazas
   * (with exact sculpted park-deck `y` overrides) to be merged into HighQualityTrees in src/main.ts.
   */
  public getMasterplanTrees(): Array<TreePlacementRecord & { y?: number }> {
    return this.masterplanTrees;
  }

  private getUpperParkDeckOffset(x: number, z: number): number {
    for (const zone of PARK_ZONES) {
      if (x >= zone.minX && x <= zone.maxX && z >= zone.minZ && z <= zone.maxZ) {
        if (zone.isCentralPlaza) return 0.36;
        const u = (x - zone.minX) / (zone.maxX - zone.minX);
        const v = (z - zone.minZ) / (zone.maxZ - zone.minZ);
        const edgeU = Math.sin(u * Math.PI);
        const edgeV = Math.sin(v * Math.PI);
        const mound = edgeU * edgeV * (0.55 + 0.25 * Math.sin(z * 0.032 + x * 0.04));
        return 0.24 + mound;
      }
    }
    return 0.24;
  }

  /**
   * Returns true if a world point falls inside our new West CBD podiums or Central Sunken Plaza,
   * allowing src/main.ts to filter out pre-existing stray dataset trees that would clip buildings.
   */
  public isBlockedForDatasetTrees(x: number, z: number): boolean {
    // Filter stray trees on Upper Park deck & West CBD so our curated masterplan trees own the composition
    if (x >= 716 && x <= 986 && z >= -512 && z <= 620) {
      return true;
    }
    return false;
  }

  private evaluateOfficeOccupancy(hour: number): number {
    // Office / R&D schedule curve: sparse dusk start, peak at 20:00 (0.54), dims by 21:00 (0.34)
    const h = ((hour % 24) + 24) % 24;
    const pts: Array<[number, number]> = [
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
    for (let i = 0; i < pts.length - 1; i++) {
      const [h0, v0] = pts[i];
      const [h1, v1] = pts[i + 1];
      if (h >= h0 && h <= h1) {
        const t = (h - h0) / Math.max(1e-4, h1 - h0);
        return v0 + (v1 - v0) * t;
      }
    }
    return 0.06;
  }

  public update(
    elapsedSec: number,
    sunDir: THREE.Vector3,
    nightMix: number,
    cameraPos?: THREE.Vector3,
    currentHour = 16.5
  ): void {
    this.waterUniforms.uTime.value = elapsedSec;
    this.waterUniforms.uSunDir.value.copy(sunDir);
    this.waterUniforms.uNightMix.value = nightMix;

    // Distance LOD: keep Masterplan shadows & animations active far across the skyline
    let distToStation = 0;
    if (cameraPos) {
      const dx = cameraPos.x - 850;
      const dz = cameraPos.z - 40;
      distToStation = Math.hypot(dx, dz);
      const wantShadows = distToStation < 2800;
      if (wantShadows !== this.shadowsActive) {
        this.shadowsActive = wantShadows;
        for (const m of this.shadowCasters) {
          m.castShadow = wantShadows;
        }
      }
    }

    const offOcc = this.evaluateOfficeOccupancy(currentHour);
    const offScale = THREE.MathUtils.clamp(offOcc / 0.54, 0, 1);

    for (const item of this.nightEmissiveMats) {
      if (item.isOfficeWindow) {
        // Office curtain wall towers peak at 20:00 and dim noticeably at 21:00 and late night
        item.mat.emissiveIntensity = THREE.MathUtils.lerp(
          item.dayIntensity,
          item.nightIntensity,
          offScale
        );
      } else {
        item.mat.emissiveIntensity = THREE.MathUtils.lerp(
          item.dayIntensity,
          item.nightIntensity,
          nightMix
        );
      }
    }

    // Gentle animated fountain jets in Central Station Square (skip CPU work when very far away)
    if (distToStation < 3400) {
      for (const jet of this.fountainJets) {
        const wave = 0.68 + 0.32 * Math.sin(elapsedSec * 2.6 + jet.phase);
        jet.mesh.scale.y = wave;
        jet.mesh.position.y = jet.baseY + (jet.baseHeight * wave) * 0.5;
      }

      // Subtle media facade horizontal shimmer
      if (this.mediaTexture) {
        this.mediaTexture.offset.x = (elapsedSec * 0.025) % 1;
      }
      for (const mTex of this.animatedMediaTextures) {
        mTex.offset.x = (elapsedSec * 0.022) % 1;
      }
      for (let i = 0; i < this.rotatingSculptures.length; i++) {
        this.rotatingSculptures[i].rotation.y = elapsedSec * (0.28 + i * 0.08);
      }
    }

    // Blinking red rooftop aviation beacons on tall CBD landmarks
    const blink = Math.sin(elapsedSec * 3.1) > 0.25 ? 1.0 : 0.15;
    for (const beacon of this.aviationBeacons) {
      beacon.emissiveIntensity = THREE.MathUtils.lerp(0.6, 3.8, nightMix) * blink;
    }
  }

  private initMaterials(): void {
    const graniteTex = this.createGranitePaverTexture();
    const louverTex = this.createWhiteLouverTexture();
    this.mediaTexture = this.createMediaFacadeTexture();

    this.granitePromenadeMat = new THREE.MeshStandardMaterial({
      map: graniteTex,
      color: 0xffffff,
      roughness: 0.78,
      metalness: 0.05,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
    });

    this.graniteDarkBandMat = new THREE.MeshStandardMaterial({
      color: 0x67645e,
      roughness: 0.84,
      metalness: 0.05,
      polygonOffset: true,
      polygonOffsetFactor: -3.2,
      polygonOffsetUnits: -3.2,
    });

    this.graniteCurbMat = new THREE.MeshStandardMaterial({
      color: 0x99948b,
      roughness: 0.78,
      metalness: 0.04,
      polygonOffset: true,
      polygonOffsetFactor: -3.5,
      polygonOffsetUnits: -3.5,
    });

    this.lawnMat = new THREE.MeshStandardMaterial({
      color: 0x3b6932,
      roughness: 0.94,
      metalness: 0.0,
      polygonOffset: true,
      polygonOffsetFactor: -2.2,
      polygonOffsetUnits: -2.2,
    });

    this.ovalLawnMat = new THREE.MeshStandardMaterial({
      color: 0x3b6932,
      roughness: 0.94,
      metalness: 0.0,
      polygonOffset: true,
      polygonOffsetFactor: -4,
      polygonOffsetUnits: -4,
    });

    this.woodDeckMat = new THREE.MeshStandardMaterial({
      color: 0x8a5f3b,
      roughness: 0.76,
      metalness: 0.03,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -3.5,
      polygonOffsetUnits: -3.5,
    });

    this.whiteSteelMat = new THREE.MeshStandardMaterial({
      color: 0xc8c6c0,
      roughness: 0.42,
      metalness: 0.36,
      side: THREE.DoubleSide,
    });

    this.titaniumSilverMat = new THREE.MeshStandardMaterial({
      color: 0xc8d0d8,
      roughness: 0.28,
      metalness: 0.72,
    });

    this.champagneBronzeMat = new THREE.MeshStandardMaterial({
      color: 0xb29872,
      roughness: 0.34,
      metalness: 0.65,
    });

    this.darkSteelMat = new THREE.MeshStandardMaterial({
      color: 0x2c323a,
      roughness: 0.46,
      metalness: 0.52,
    });

    this.glassCanopyMat = new THREE.MeshPhysicalMaterial({
      color: 0x6ea4c4,
      roughness: 0.16,
      metalness: 0.24,
      transmission: 0.22,
      transparent: true,
      opacity: 0.56,
      side: THREE.DoubleSide,
    });

    this.glassRailingMat = new THREE.MeshPhysicalMaterial({
      color: 0x7eaac4,
      roughness: 0.12,
      metalness: 0.14,
      transparent: true,
      opacity: 0.44,
      side: THREE.DoubleSide,
    });

    this.whiteLouverMat = new THREE.MeshStandardMaterial({
      map: louverTex,
      color: 0xd8dce0,
      roughness: 0.52,
      metalness: 0.16,
    });

    this.limestoneMat = new THREE.MeshStandardMaterial({
      color: 0xb0a89b,
      roughness: 0.76,
      metalness: 0.04,
    });

    this.shopfrontMat = new THREE.MeshStandardMaterial({
      color: 0x283e50,
      emissive: 0xffd79b,
      emissiveIntensity: 0.08,
      roughness: 0.2,
      metalness: 0.45,
    });
    this.nightEmissiveMats.push({
      mat: this.shopfrontMat,
      dayIntensity: 0.08,
      nightIntensity: 1.35,
    });

    this.warmLedMat = new THREE.MeshStandardMaterial({
      color: 0xe8d9be,
      emissive: 0xffc878,
      emissiveIntensity: 0.12,
      roughness: 0.28,
    });
    this.nightEmissiveMats.push({
      mat: this.warmLedMat,
      dayIntensity: 0.12,
      nightIntensity: 2.1,
    });

    this.coolSkylightLedMat = new THREE.MeshStandardMaterial({
      color: 0x3b5870,
      emissive: 0x88ccff,
      emissiveIntensity: 0.08,
      roughness: 0.22,
      metalness: 0.35,
    });
    this.nightEmissiveMats.push({
      mat: this.coolSkylightLedMat,
      dayIntensity: 0.08,
      nightIntensity: 1.75,
    });

    // Iconic Brand Luminous Architectural Accents
    this.nvidiaGreenMat = new THREE.MeshStandardMaterial({
      color: 0x76b900,
      emissive: 0x76b900,
      emissiveIntensity: 0.36,
      roughness: 0.28,
      metalness: 0.22,
    });
    this.nightEmissiveMats.push({
      mat: this.nvidiaGreenMat,
      dayIntensity: 0.36,
      nightIntensity: 2.1,
    });

    this.skRedMat = new THREE.MeshStandardMaterial({
      color: 0xea002c,
      emissive: 0xea002c,
      emissiveIntensity: 0.32,
      roughness: 0.3,
      metalness: 0.25,
    });
    this.nightEmissiveMats.push({
      mat: this.skRedMat,
      dayIntensity: 0.32,
      nightIntensity: 1.95,
    });

    this.skOrangeMat = new THREE.MeshStandardMaterial({
      color: 0xf47725,
      emissive: 0xf47725,
      emissiveIntensity: 0.3,
      roughness: 0.3,
      metalness: 0.25,
    });
    this.nightEmissiveMats.push({
      mat: this.skOrangeMat,
      dayIntensity: 0.3,
      nightIntensity: 1.85,
    });

    const waferTex = this.createSiliconWaferTexture();
    this.waferGoldMat = new THREE.MeshStandardMaterial({
      map: waferTex,
      emissiveMap: waferTex,
      emissive: 0xffc864,
      emissiveIntensity: 0.22,
      roughness: 0.16,
      metalness: 0.88,
      side: THREE.DoubleSide,
    });
    this.nightEmissiveMats.push({
      mat: this.waferGoldMat,
      dayIntensity: 0.18,
      nightIntensity: 0.85,
    });

    this.shrubMatA = new THREE.MeshStandardMaterial({
      color: 0x3b6336,
      roughness: 0.9,
      metalness: 0.0,
    });

    this.shrubMatB = new THREE.MeshStandardMaterial({
      color: 0x527a44,
      roughness: 0.88,
      metalness: 0.0,
    });

    this.mediaFacadeMat = new THREE.MeshStandardMaterial({
      map: this.mediaTexture,
      emissiveMap: this.mediaTexture,
      emissive: 0xffffff,
      emissiveIntensity: 0.72,
      roughness: 0.22,
      metalness: 0.1,
    });
    this.nightEmissiveMats.push({
      mat: this.mediaFacadeMat,
      dayIntensity: 0.65,
      nightIntensity: 1.75,
    });

    this.curtainWallMats = {
      blueSilver: this.createCurtainWallMaterial('#466882', '#c8ced4', '#2e4960'),
      graphiteTeal: this.createCurtainWallMaterial('#324a5c', '#a9b3be', '#223544'),
      champagneSilver: this.createCurtainWallMaterial('#5b6a78', '#c8b496', '#3a4652'),
    };
  }

  private createGranitePaverTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d')!;

    // Rich mid-tone flamed granite grout base (prevents daytime overexposure blowout)
    ctx.fillStyle = '#6c6861';
    ctx.fillRect(0, 0, 512, 512);

    const cols = 8;
    const rows = 16;
    const cw = 512 / cols;
    const ch = 512 / rows;

    for (let r = 0; r < rows; r++) {
      const xShift = (r % 2) * (cw * 0.5);
      for (let c = -1; c <= cols; c++) {
        const shade = 152 + (((r * 17 + c * 31) & 15) - 8);
        ctx.fillStyle = `rgb(${shade + 4}, ${shade + 1}, ${shade - 5})`;
        ctx.fillRect(c * cw + xShift + 2.0, r * ch + 2.0, cw - 4, ch - 4);
      }
    }

    // Subtle dark architectural band stripe
    ctx.fillStyle = 'rgba(78, 74, 69, 0.42)';
    ctx.fillRect(0, 240, 512, 32);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  private createWhiteLouverTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#bfc6ce';
    ctx.fillRect(0, 0, 256, 256);

    for (let x = 0; x < 256; x += 8) {
      ctx.fillStyle = '#d6dce2';
      ctx.fillRect(x, 0, 4, 256);
      ctx.fillStyle = '#8b95a1';
      ctx.fillRect(x + 4, 0, 2, 256);
      ctx.fillStyle = '#586370';
      ctx.fillRect(x + 6, 0, 2, 256);
    }

    // Subtle floor slab horizontal shadow band
    ctx.fillStyle = 'rgba(48, 58, 70, 0.42)';
    ctx.fillRect(0, 122, 256, 12);
    ctx.fillRect(0, 244, 256, 12);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  private createCurtainWallMaterial(
    glassHex: string,
    mullionHex: string,
    spandrelHex: string
  ): THREE.MeshStandardMaterial {
    const w = 512;
    const h = 512;

    const albedoCanvas = document.createElement('canvas');
    albedoCanvas.width = w;
    albedoCanvas.height = h;
    const actx = albedoCanvas.getContext('2d')!;

    const emissiveCanvas = document.createElement('canvas');
    emissiveCanvas.width = w;
    emissiveCanvas.height = h;
    const ectx = emissiveCanvas.getContext('2d')!;

    actx.fillStyle = glassHex;
    actx.fillRect(0, 0, w, h);

    ectx.fillStyle = '#000000';
    ectx.fillRect(0, 0, w, h);

    const cols = 8;
    const rows = 8;
    const cw = w / cols;
    const ch = h / rows;

    for (let r = 0; r < rows; r++) {
      const y = r * ch;
      // Spandrel structural floor band (bottom 26% of each floor)
      actx.fillStyle = spandrelHex;
      actx.fillRect(0, y + ch * 0.74, w, ch * 0.26);

      // Glass sky gradient per floor
      const grad = actx.createLinearGradient(0, y, 0, y + ch * 0.74);
      grad.addColorStop(0, 'rgba(205, 228, 246, 0.24)');
      grad.addColorStop(0.55, 'rgba(255, 255, 255, 0.04)');
      grad.addColorStop(1, 'rgba(18, 28, 38, 0.22)');
      actx.fillStyle = grad;
      actx.fillRect(0, y, w, ch * 0.74);

      for (let c = 0; c < cols; c++) {
        const x = c * cw;
        // Subtle window pane reflection variance
        const seed = Math.sin(r * 19.13 + c * 41.7 + glassHex.charCodeAt(1)) * 43758.5453;
        const frac = seed - Math.floor(seed);

        if (frac > 0.52) {
          const warm = frac > 0.80 ? '#ffd89a' : frac > 0.64 ? '#ffebca' : '#cfe6ff';
          const alpha = 0.35 + (frac - 0.52) * 1.15;
          ectx.fillStyle = warm;
          ectx.globalAlpha = Math.min(0.92, alpha);
          ectx.fillRect(x + 4, y + 4, cw - 8, ch * 0.66);
          ectx.globalAlpha = 1;
        }
      }

      // Crisp horizontal aluminum transom
      actx.fillStyle = mullionHex;
      actx.fillRect(0, y, w, 3);
      actx.fillRect(0, y + ch * 0.74, w, 2);
    }

    // Crisp vertical aluminum mullions
    actx.fillStyle = mullionHex;
    for (let c = 0; c <= cols; c++) {
      actx.fillRect(c * cw - 1.5, 0, 3, h);
    }

    const albedoTex = new THREE.CanvasTexture(albedoCanvas);
    albedoTex.wrapS = THREE.RepeatWrapping;
    albedoTex.wrapT = THREE.RepeatWrapping;
    albedoTex.colorSpace = THREE.SRGBColorSpace;
    albedoTex.anisotropy = 8;

    const emissiveTex = new THREE.CanvasTexture(emissiveCanvas);
    emissiveTex.wrapS = THREE.RepeatWrapping;
    emissiveTex.wrapT = THREE.RepeatWrapping;
    emissiveTex.colorSpace = THREE.SRGBColorSpace;

    const mat = new THREE.MeshStandardMaterial({
      map: albedoTex,
      emissiveMap: emissiveTex,
      emissive: 0xffffff,
      emissiveIntensity: 0.08,
      roughness: 0.16,
      metalness: 0.62,
    });
    this.nightEmissiveMats.push({
      mat,
      dayIntensity: 0.04,
      nightIntensity: 1.05,
      isOfficeWindow: true,
    });
    return mat;
  }

  private createMediaFacadeTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;

    const bg = ctx.createLinearGradient(0, 0, 512, 256);
    bg.addColorStop(0, '#0a1c36');
    bg.addColorStop(0.5, '#123a63');
    bg.addColorStop(1, '#0e2847');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 512, 256);

    // Sweeping luminous digital ribbons
    for (let i = 0; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 45 + i * 32);
      ctx.bezierCurveTo(160, 10 + i * 28, 340, 210 - i * 18, 512, 65 + i * 26);
      ctx.strokeStyle = i % 2 === 0 ? 'rgba(56, 189, 248, 0.55)' : 'rgba(250, 204, 120, 0.50)';
      ctx.lineWidth = 6 - i * 0.5;
      ctx.stroke();
    }

    // Crisp architectural typography
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 36px "Noto Sans KR", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('DONGTAN STATION', 256, 114);

    ctx.fillStyle = '#7dd3fc';
    ctx.font = '600 22px "Noto Sans KR", sans-serif';
    ctx.fillText('동탄역 광역비즈니스콤플렉스 · SRT · GTX-A', 256, 156);

    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.lineWidth = 2;
    ctx.strokeRect(14, 14, 484, 228);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  private createStationSignTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#1b2636';
    ctx.fillRect(0, 0, 512, 128);

    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(0, 0, 14, 128);
    ctx.fillStyle = '#c4ad89';
    ctx.fillRect(14, 0, 6, 128);

    ctx.fillStyle = '#ffffff';
    ctx.font = '700 44px "Noto Sans KR", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('동탄역', 42, 66);

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 22px "Noto Sans KR", sans-serif';
    ctx.fillText('DONGTAN STATION  |  SRT · GTX-A', 42, 102);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  /** Helper: creates a terrain-conforming subdivided rectangular surface with optional organic height offset */
  private buildTerrainPatch(
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
    segX: number,
    segZ: number,
    yOffsetFn: (x: number, z: number, u: number, v: number) => number,
    mat: THREE.Material,
    uvScale = 0.08
  ): THREE.Mesh {
    const w = maxX - minX;
    const d = maxZ - minZ;
    const geom = new THREE.PlaneGeometry(w, d, segX, segZ);
    geom.rotateX(-Math.PI / 2);

    const pos = geom.attributes.position as THREE.BufferAttribute;
    const uv = geom.attributes.uv as THREE.BufferAttribute;
    const cx = (minX + maxX) * 0.5;
    const cz = (minZ + maxZ) * 0.5;

    for (let i = 0; i < pos.count; i++) {
      const lx = pos.getX(i);
      const lz = pos.getZ(i);
      const wx = cx + lx;
      const wz = cz + lz;
      const u = (wx - minX) / w;
      const v = (wz - minZ) / d;
      const wy = this.terrain.getHeightAt(wx, wz) + yOffsetFn(wx, wz, u, v);
      pos.setXYZ(i, wx, wy, wz);
      uv.setXY(i, wx * uvScale, wz * uvScale);
    }

    geom.computeVertexNormals();
    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    return mesh;
  }

  /** Helper: terrain-conforming curved ribbon promenade along a centerline function x(z) */
  private buildCurvedPromenadeRibbon(
    zStart: number,
    zEnd: number,
    steps: number,
    halfWidth: number,
    xCenterFn: (z: number) => number,
    yOffset: number,
    mat: THREE.Material,
    addGraniteCurbs = true
  ): void {
    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    const curbPos: number[] = [];
    const curbIdx: number[] = [];
    let cOff = 0;

    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const z = zStart + (zEnd - zStart) * t;
      const xc = xCenterFn(z);
      const zNext = z + (zEnd > zStart ? 1.0 : -1.0);
      const dx = xCenterFn(zNext) - xc;
      const dz = zNext - z;
      const len = Math.hypot(dx, dz) || 1;
      // Perpendicular normal in XZ
      const nx = -dz / len;
      const nz = dx / len;

      const lx = xc - nx * halfWidth;
      const lz = z - nz * halfWidth;
      const rx = xc + nx * halfWidth;
      const rz = z + nz * halfWidth;

      const ly = this.terrain.getHeightAt(lx, lz) + this.getUpperParkDeckOffset(lx, lz) + yOffset;
      const ry = this.terrain.getHeightAt(rx, rz) + this.getUpperParkDeckOffset(rx, rz) + yOffset;

      pos.push(lx, ly, lz, rx, ry, rz);
      uv.push(0, t * Math.abs(zEnd - zStart) * 0.08, 1, t * Math.abs(zEnd - zStart) * 0.08);

      if (i < steps) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        idx.push(a, b, c, b, d, c);
      }

      if (addGraniteCurbs && i < steps) {
        const z2 = zStart + (zEnd - zStart) * ((i + 1) / steps);
        const xc2 = xCenterFn(z2);
        for (const side of [-1, 1]) {
          const sx0 = xc + side * nx * (halfWidth + 0.18);
          const sz0 = z + side * nz * (halfWidth + 0.18);
          const sx1 = xc2 + side * nx * (halfWidth + 0.18);
          const sz1 = z2 + side * nz * (halfWidth + 0.18);
          const sy0 = this.terrain.getHeightAt(sx0, sz0) + this.getUpperParkDeckOffset(sx0, sz0) + yOffset + 0.12;
          const sy1 = this.terrain.getHeightAt(sx1, sz1) + this.getUpperParkDeckOffset(sx1, sz1) + yOffset + 0.12;
          const cw = 0.24;
          curbPos.push(
            sx0 - nx * cw, sy0, sz0 - nz * cw,
            sx0 + nx * cw, sy0, sz0 + nz * cw,
            sx1 - nx * cw, sy1, sz1 - nz * cw,
            sx1 + nx * cw, sy1, sz1 + nz * cw
          );
          curbIdx.push(cOff, cOff + 1, cOff + 2, cOff + 1, cOff + 3, cOff + 2);
          cOff += 4;
        }
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geom.setIndex(idx);
    geom.computeVertexNormals();
    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    mesh.renderOrder = 2;
    this.group.add(mesh);

    if (addGraniteCurbs && curbIdx.length > 0) {
      const cGeom = new THREE.BufferGeometry();
      cGeom.setAttribute('position', new THREE.Float32BufferAttribute(curbPos, 3));
      cGeom.setIndex(curbIdx);
      cGeom.computeVertexNormals();
      const cMesh = new THREE.Mesh(cGeom, this.graniteCurbMat);
      cMesh.receiveShadow = true;
      this.group.add(cMesh);
    }
  }

  /**
   * 1. Sculpted 1.2km Dongtan Station Highway Upper Park Decks, Lawn Mounds & Sweeping Granite Promenades
   */
  private buildUpperParkDecksAndPromenades(): void {
    const parkGroup = new THREE.Group();
    parkGroup.name = 'UpperParkDecks';

    for (const zone of PARK_ZONES) {
      const segX = zone.isCentralPlaza ? 16 : 10;
      const segZ = Math.max(12, Math.round((zone.maxZ - zone.minZ) / 10));

      // Sculpted park deck surface: lush landscaped park berms in Zones 1/2/4/5,
      // grand pale-granite urban square base in Zone 3 (Central Station Square)
      const deckMat = zone.isCentralPlaza ? this.granitePromenadeMat : this.lawnMat;
      const deck = this.buildTerrainPatch(
        zone.minX,
        zone.maxX,
        zone.minZ,
        zone.maxZ,
        segX,
        segZ,
        (x, z) => this.getUpperParkDeckOffset(x, z),
        deckMat,
        zone.isCentralPlaza ? 0.09 : 0.05
      );
      deck.renderOrder = zone.isCentralPlaza ? 2 : 1;
      parkGroup.add(deck);

      // Clean granite retaining wall curb framing all 4 edges of each Upper Park deck
      this.addParkDeckRetainingBorder(parkGroup, zone);

      // Sweeping curved main granite promenade weaving through each zone
      if (!zone.isCentralPlaza) {
        const cxMid = (zone.minX + zone.maxX) * 0.5;
        this.buildCurvedPromenadeRibbon(
          zone.minZ + 3,
          zone.maxZ - 3,
          Math.max(16, Math.round((zone.maxZ - zone.minZ) / 7)),
          5.2,
          (z) => cxMid + Math.sin(z * 0.018) * 14.5,
          0.22,
          this.granitePromenadeMat,
          true
        );

        // Secondary slender garden walking trail weaving on the opposite side
        this.buildCurvedPromenadeRibbon(
          zone.minZ + 8,
          zone.maxZ - 8,
          Math.max(14, Math.round((zone.maxZ - zone.minZ) / 9)),
          2.6,
          (z) => cxMid - Math.sin(z * 0.018 + 0.5) * 18.0,
          0.20,
          this.graniteDarkBandMat,
          false
        );
      }
    }

    // Zone 3: Grand Central Event Lawn (Sculpted Oval Emerald Lawn + Curved Timber Stadium Steps!)
    this.buildCentralEventLawnAndAmphitheater(parkGroup);

    // Zone 3: Sweeping East-West & North-South Granite Accent Bands connecting West CBD to Dongtan Station
    for (const zBand of [-115, -52, 8, 72, 134]) {
      const band = this.buildTerrainPatch(
        878,
        984,
        zBand - 4.5,
        zBand + 4.5,
        12,
        2,
        () => 0.41,
        this.graniteDarkBandMat,
        0.12
      );
      band.renderOrder = 2;
      parkGroup.add(band);
    }

    this.group.add(parkGroup);
  }

  private addParkDeckRetainingBorder(parent: THREE.Group, zone: ParkZoneSpec): void {
    const borders: Array<[number, number, number, number]> = [
      [zone.minX, zone.minZ, zone.minX, zone.maxZ],
      [zone.maxX, zone.minZ, zone.maxX, zone.maxZ],
      [zone.minX, zone.minZ, zone.maxX, zone.minZ],
      [zone.minX, zone.maxZ, zone.maxX, zone.maxZ],
    ];

    for (const [x0, z0, x1, z1] of borders) {
      const dist = Math.hypot(x1 - x0, z1 - z0);
      const segs = Math.max(4, Math.ceil(dist / 22));
      for (let i = 0; i < segs; i++) {
        const t0 = i / segs;
        const t1 = (i + 1) / segs;
        const ax = x0 + (x1 - x0) * t0;
        const az = z0 + (z1 - z0) * t0;
        const bx = x0 + (x1 - x0) * t1;
        const bz = z0 + (z1 - z0) * t1;
        const mx = (ax + bx) * 0.5;
        const mz = (az + bz) * 0.5;
        const segLen = Math.hypot(bx - ax, bz - az);
        const my = this.terrain.getHeightAt(mx, mz);

        const curb = new THREE.Mesh(
          new THREE.BoxGeometry(segLen + 0.2, 0.95, 0.85),
          this.graniteCurbMat
        );
        curb.position.set(mx, my + 0.06, mz);
        curb.rotation.y = -Math.atan2(bz - az, bx - ax);
        curb.receiveShadow = true;
        curb.castShadow = true;
        parent.add(curb);
      }
    }
  }

  private buildCentralEventLawnAndAmphitheater(parent: THREE.Group): void {
    const cx = 911;
    const cz = 14;
    const rx = 26;
    const rz = 56;
    const radialSegs = 40;
    const ringSegs = 6;

    // Sculpted emerald event lawn oval conforming smoothly to terrain
    const pos: number[] = [];
    const idx: number[] = [];
    for (let r = 0; r <= ringSegs; r++) {
      const rf = r / ringSegs;
      const dome = Math.cos(rf * Math.PI * 0.5) * 0.65;
      for (let s = 0; s < radialSegs; s++) {
        const a = (s / radialSegs) * Math.PI * 2;
        const wx = cx + Math.cos(a) * rx * rf;
        const wz = cz + Math.sin(a) * rz * rf;
        const wy = this.terrain.getHeightAt(wx, wz) + 0.48 + dome;
        pos.push(wx, wy, wz);
      }
    }

    for (let r = 0; r < ringSegs; r++) {
      for (let s = 0; s < radialSegs; s++) {
        const sNext = (s + 1) % radialSegs;
        const a = r * radialSegs + s;
        const b = r * radialSegs + sNext;
        const c = (r + 1) * radialSegs + s;
        const d = (r + 1) * radialSegs + sNext;
        idx.push(a, b, c, b, d, c);
      }
    }

    const lawnGeom = new THREE.BufferGeometry();
    lawnGeom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    lawnGeom.setIndex(idx);
    lawnGeom.computeVertexNormals();
    const lawnMesh = new THREE.Mesh(lawnGeom, this.ovalLawnMat);
    lawnMesh.receiveShadow = true;
    lawnMesh.renderOrder = 3;
    parent.add(lawnMesh);

    // Curved tiered granite & teak stadium seating amphitheater along the West arc of the Event Lawn
    for (let tier = 0; tier < 3; tier++) {
      const stepCount = 18;
      for (let i = 0; i < stepCount; i++) {
        const a = Math.PI * 0.66 + (i / (stepCount - 1)) * (Math.PI * 0.68);
        const radiusScale = 1.04 + tier * 0.075;
        const wx = cx + Math.cos(a) * rx * radiusScale;
        const wz = cz + Math.sin(a) * rz * radiusScale;
        const wy = this.terrain.getHeightAt(wx, wz) + 0.36 + tier * 0.48;

        const base = new THREE.Mesh(
          new THREE.BoxGeometry(1.75, 0.45 + tier * 0.35, 5.4),
          this.graniteCurbMat
        );
        base.position.set(wx, wy, wz);
        base.rotation.y = Math.atan2(Math.cos(a) * rx, -Math.sin(a) * rz);
        base.castShadow = true;
        base.receiveShadow = true;
        parent.add(base);

        const seat = new THREE.Mesh(
          new THREE.BoxGeometry(1.45, 0.1, 5.2),
          this.woodDeckMat
        );
        seat.position.set(wx, wy + (0.45 + tier * 0.35) * 0.5 + 0.05, wz);
        seat.rotation.y = base.rotation.y;
        seat.receiveShadow = true;
        parent.add(seat);
      }
    }
  }

  /**
   * 2. Iconic Landmark: `하늘문` (The Gate of Sky) in Zone 2 (z ≈ -248)
   * Monumental sweeping parabolic twin-arch architectural gateway framing the northern approach to Dongtan Station.
   */
  private buildHaneulmunGateOfSky(): void {
    const cx = 917;
    const cz = -248;
    const baseY = this.terrain.getHeightAt(cx, cz) + this.getUpperParkDeckOffset(cx, cz) + 0.12;

    const gateGroup = new THREE.Group();
    gateGroup.name = 'HaneulmunGateOfSky';

    // Circular pale-granite ceremonial plaza beneath 하늘문
    const plaza = new THREE.Mesh(
      new THREE.CylinderGeometry(23, 24.5, 0.85, 36),
      this.granitePromenadeMat
    );
    plaza.position.set(cx, baseY - 0.15, cz);
    plaza.receiveShadow = true;
    gateGroup.add(plaza);

    // Sculpted sweeping twin parabolic arch ribs (span 34m, height 17.5m)
    const span = 34;
    const height = 17.5;
    for (const zOff of [-4.2, 0, 4.2]) {
      const archPts: THREE.Vector3[] = [];
      const steps = 28;
      for (let i = 0; i <= steps; i++) {
        const u = (i / steps) * 2 - 1; // -1..1
        const ax = cx + u * (span * 0.5);
        const ay = baseY + (1 - u * u) * height;
        // Graceful forward sweep at the crown
        const az = cz + zOff + (1 - u * u) * (zOff === 0 ? -3.2 : 1.6);
        archPts.push(new THREE.Vector3(ax, ay, az));
      }
      const curve = new THREE.CatmullRomCurve3(archPts);
      const radius = zOff === 0 ? 1.35 : 0.88;
      const tubeGeom = new THREE.TubeGeometry(curve, 44, radius, 12, false);
      const rib = new THREE.Mesh(
        tubeGeom,
        zOff === 0 ? this.whiteSteelMat : this.champagneBronzeMat
      );
      rib.castShadow = true;
      rib.receiveShadow = true;
      gateGroup.add(rib);

      // Underside warm architectural LED strip along the main central arch
      if (zOff === 0) {
        const ledPts = archPts.map((p) => new THREE.Vector3(p.x, p.y - 1.15, p.z));
        const ledCurve = new THREE.CatmullRomCurve3(ledPts);
        const ledStrip = new THREE.Mesh(
          new THREE.TubeGeometry(ledCurve, 36, 0.22, 8, false),
          this.warmLedMat
        );
        gateGroup.add(ledStrip);
      }
    }

    // Transverse louver canopy fins connecting the 3 sweeping arches overhead
    for (let i = 4; i <= 24; i += 2) {
      const u = (i / 28) * 2 - 1;
      const ax = cx + u * (span * 0.5);
      const ay = baseY + (1 - u * u) * height;
      const strut = new THREE.Mesh(
        new THREE.BoxGeometry(0.45, 0.55, 9.6),
        this.whiteSteelMat
      );
      strut.position.set(ax, ay, cz);
      strut.rotation.z = Math.atan(-2 * u * height / (span * 0.5));
      strut.castShadow = true;
      gateGroup.add(strut);
    }

    // Anchoring granite plinth piers at both arch bases
    for (const side of [-1, 1]) {
      const pier = new THREE.Mesh(
        new THREE.BoxGeometry(5.2, 3.2, 11.5),
        this.graniteCurbMat
      );
      pier.position.set(cx + side * (span * 0.5), baseY + 0.6, cz);
      pier.castShadow = true;
      pier.receiveShadow = true;
      gateGroup.add(pier);
    }

    this.group.add(gateGroup);
  }

  /**
   * 3. Iconic Landmark: Dongtan Station SRT/GTX-A Sunken Transfer Plaza & Sculptural Wave Canopy
   * Situated along the East edge of Central Station Square (x ∈ [946, 982], z ∈ [-48, +84]) facing Lotte Dept Store & Lotte Castle.
   */
  private buildDongtanStationSunkenPlazaAndWaveCanopy(): void {
    const stationGroup = new THREE.Group();
    stationGroup.name = 'DongtanStationSunkenPlazaAndCanopy';

    const cx = 964;
    const cz = 18;
    const baseY = this.terrain.getHeightAt(cx, cz) + 0.28;

    // 1. Recessed / Terraced Granite Amphitheater Frame around the Sunken Skylight Well
    const wellW = 24;
    const wellD = 88;
    const outerFrame = new THREE.Mesh(
      new THREE.BoxGeometry(wellW + 8, 2.2, wellD + 10),
      this.graniteCurbMat
    );
    outerFrame.position.set(cx, baseY - 0.85, cz);
    outerFrame.receiveShadow = true;
    stationGroup.add(outerFrame);

    // Glowing sunken skylight floor well representing the sunlit underground SRT/GTX transfer concourse below
    const skylightWell = new THREE.Mesh(
      new THREE.PlaneGeometry(wellW - 2, wellD - 4),
      this.coolSkylightLedMat
    );
    skylightWell.rotation.x = -Math.PI / 2;
    skylightWell.position.set(cx, baseY + 0.28, cz);
    stationGroup.add(skylightWell);

    // Terraced granite amphitheater stairs descending toward the station skylight along the West side
    for (let step = 0; step < 5; step++) {
      const stair = new THREE.Mesh(
        new THREE.BoxGeometry(1.4, 0.34, wellD - 10 - step * 3),
        step % 2 === 0 ? this.granitePromenadeMat : this.woodDeckMat
      );
      stair.position.set(
        cx - wellW * 0.5 + 1.2 + step * 1.15,
        baseY + 0.95 - step * 0.16,
        cz
      );
      stair.receiveShadow = true;
      stationGroup.add(stair);
    }

    // Perimeter frameless glass safety balustrades + champagne handrail around sunken plaza
    const railPositions: Array<[number, number, number, number]> = [
      [cx - wellW * 0.5 - 0.3, cz, 0.12, wellD],
      [cx + wellW * 0.5 + 0.3, cz, 0.12, wellD],
      [cx, cz - wellD * 0.5 - 0.3, wellW, 0.12],
      [cx, cz + wellD * 0.5 + 0.3, wellW, 0.12],
    ];
    for (const [rx, rz, rw, rd] of railPositions) {
      const ry = this.terrain.getHeightAt(rx, rz) + 0.9;
      const rail = new THREE.Mesh(
        new THREE.BoxGeometry(rw, 1.25, rd),
        this.glassRailingMat
      );
      rail.position.set(rx, ry, rz);
      stationGroup.add(rail);
    }

    // 2. Iconic Sculptural White Diagrid Steel & Glass Wave Canopy (`동탄역 광역환승센터 캐노피`)
    const canopyW = 28;
    const canopyD = 96;
    const canopySegX = 12;
    const canopySegZ = 32;
    const canopyGeom = new THREE.PlaneGeometry(canopyW, canopyD, canopySegX, canopySegZ);
    canopyGeom.rotateX(-Math.PI / 2);

    const cPos = canopyGeom.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < cPos.count; i++) {
      const lx = cPos.getX(i);
      const lz = cPos.getZ(i);
      const wx = cx + lx;
      const wz = cz + lz;
      const u = lx / (canopyW * 0.5); // -1..1
      const v = lz / (canopyD * 0.5); // -1..1
      // Soaring sculptural wing-wave silhouette peaking at +11.5m along the center and curling up at edges
      const waveY =
        8.6 +
        2.6 * Math.cos(v * Math.PI * 1.5) +
        1.8 * (1 - u * u) +
        0.9 * Math.abs(u) * Math.sin(v * Math.PI);
      cPos.setXYZ(i, wx, this.terrain.getHeightAt(wx, wz) + waveY, wz);
    }
    canopyGeom.computeVertexNormals();

    const canopyGlass = new THREE.Mesh(canopyGeom, this.glassCanopyMat);
    canopyGlass.castShadow = true;
    stationGroup.add(canopyGlass);

    // Sculptural white structural steel wave ribs + tapered Y-columns supporting the canopy
    const ribCount = 11;
    for (let r = 0; r < ribCount; r++) {
      const v = (r / (ribCount - 1)) * 2 - 1;
      const wz = cz + v * (canopyD * 0.48);
      const ribPts: THREE.Vector3[] = [];
      for (let s = 0; s <= 12; s++) {
        const u = (s / 12) * 2 - 1;
        const wx = cx + u * (canopyW * 0.5);
        const wy =
          this.terrain.getHeightAt(wx, wz) +
          8.45 +
          2.6 * Math.cos(v * Math.PI * 1.5) +
          1.8 * (1 - u * u) +
          0.9 * Math.abs(u) * Math.sin(v * Math.PI);
        ribPts.push(new THREE.Vector3(wx, wy, wz));
      }
      const ribCurve = new THREE.CatmullRomCurve3(ribPts);
      const ribMesh = new THREE.Mesh(
        new THREE.TubeGeometry(ribCurve, 20, 0.34, 8, false),
        this.whiteSteelMat
      );
      ribMesh.castShadow = true;
      stationGroup.add(ribMesh);

      // Tapered architectural Y-columns on every 2nd rib
      if (r % 2 === 0) {
        for (const side of [-1, 1]) {
          const colX = cx + side * (canopyW * 0.36);
          const colBaseY = this.terrain.getHeightAt(colX, wz) + 0.25;
          const colTopY =
            colBaseY +
            8.3 +
            2.6 * Math.cos(v * Math.PI * 1.5) +
            1.1;
          const colH = colTopY - colBaseY;
          const col = new THREE.Mesh(
            new THREE.CylinderGeometry(0.45, 0.65, colH, 10),
            this.whiteSteelMat
          );
          col.position.set(colX, colBaseY + colH * 0.5, wz);
          col.castShadow = true;
          stationGroup.add(col);
        }
      }
    }

    // Monumental Illuminated Dongtan Station Architectural Signage Pylons (North & South entrances)
    const signTex = this.createStationSignTexture();
    const signFaceMat = new THREE.MeshStandardMaterial({
      map: signTex,
      emissiveMap: signTex,
      emissive: 0xffffff,
      emissiveIntensity: 0.45,
      roughness: 0.28,
    });
    this.nightEmissiveMats.push({
      mat: signFaceMat,
      dayIntensity: 0.38,
      nightIntensity: 1.55,
    });

    for (const sz of [cz - 72, cz + 52]) {
      const sy = this.terrain.getHeightAt(cx, sz) + 0.28;
      const pylon = new THREE.Mesh(
        new THREE.BoxGeometry(11.5, 3.6, 1.2),
        this.darkSteelMat
      );
      pylon.position.set(cx, sy + 2.4, sz);
      pylon.castShadow = true;
      stationGroup.add(pylon);

      const signFront = new THREE.Mesh(new THREE.PlaneGeometry(10.8, 2.7), signFaceMat);
      signFront.position.set(cx, sy + 2.4, sz + 0.63);
      stationGroup.add(signFront);

      const signBack = new THREE.Mesh(new THREE.PlaneGeometry(10.8, 2.7), signFaceMat);
      signBack.position.set(cx, sy + 2.4, sz - 0.63);
      signBack.rotation.y = Math.PI;
      stationGroup.add(signBack);
    }

    this.group.add(stationGroup);
  }

  private createStationEntranceSignTexture(ent: StationEntranceSpec): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 1024;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;

    const isIndong = ent.id.startsWith('indong-');
    const isMasterplan = ent.status === 'masterplan';
    const primaryAccent = isIndong ? '#2563EB' : isMasterplan ? '#0E7490' : '#8B1E4E';
    const secondaryAccent = isIndong ? '#0D9488' : '#7C3A7A';

    // Dark anodized architectural fascia background
    const bg = ctx.createLinearGradient(0, 0, 1024, 0);
    bg.addColorStop(0, '#0E1520');
    bg.addColorStop(0.65, '#131C2B');
    bg.addColorStop(1, '#0E1520');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 1024, 256);

    // Top dual-line color bar (GTX-A + SRT or Indong + Tram)
    ctx.fillStyle = primaryAccent;
    ctx.fillRect(0, 0, 512, 18);
    ctx.fillStyle = secondaryAccent;
    ctx.fillRect(512, 0, 512, 18);
    ctx.fillStyle = 'rgba(255,255,255,0.12)';
    ctx.fillRect(0, 238, 1024, 18);

    // Exit number badge on left (yellow circle for official Korean metro exit style)
    const shortBadge = ent.exitNumber.replace('(예정)', '');
    const cx = 112;
    const cy = 128;
    ctx.beginPath();
    ctx.arc(cx, cy, 72, 0, Math.PI * 2);
    ctx.fillStyle = isIndong ? '#E0F2FE' : isMasterplan ? '#CCFBF1' : '#FACC15';
    ctx.fill();
    ctx.lineWidth = 8;
    ctx.strokeStyle = primaryAccent;
    ctx.stroke();

    ctx.fillStyle = '#0F172A';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `800 ${shortBadge.length >= 3 ? 46 : shortBadge.length === 2 ? 56 : 74}px "Noto Sans KR", sans-serif`;
    ctx.fillText(shortBadge, cx, cy + (ent.exitNumber.includes('예정') ? -8 : 2));
    if (ent.exitNumber.includes('예정')) {
      ctx.fillStyle = '#1D4ED8';
      ctx.font = '700 22px "Noto Sans KR", sans-serif';
      ctx.fillText('예정', cx, cy + 40);
    }

    // Line pills row
    ctx.textAlign = 'left';
    let pillX = 216;
    const pills: Array<{ text: string; color: string }> = isIndong
      ? [
          { text: '인동선 117', color: '#2563EB' },
          ...(ent.id === 'indong-north-hub' ? [{ text: '트램 2호선', color: '#00A39A' }] : []),
          { text: '예정', color: '#B45309' },
        ]
      : isMasterplan
        ? [
            { text: 'GTX-A', color: '#7C3A7A' },
            { text: 'SRT', color: '#8B1E4E' },
            { text: '상부공원 직결', color: '#0E7490' },
          ]
        : [
            { text: 'GTX-A', color: '#7C3A7A' },
            { text: 'SRT', color: '#8B1E4E' },
          ];
    for (const p of pills) {
      ctx.font = '700 24px "Noto Sans KR", sans-serif';
      const tw = ctx.measureText(p.text).width + 26;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.roundRect(pillX, 38, tw, 36, 18);
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.textBaseline = 'middle';
      ctx.fillText(p.text, pillX + 13, 57);
      pillX += tw + 12;
    }

    // Main Korean entrance title
    ctx.fillStyle = '#F8FAFC';
    ctx.font = '800 50px "Noto Sans KR", sans-serif';
    ctx.fillText(ent.labelKo, 216, 126);

    // English & destination subtitle
    ctx.fillStyle = '#94A3B8';
    ctx.font = '600 24px "Noto Sans KR", sans-serif';
    const destShort =
      ent.destinationKo.length > 42
        ? `${ent.destinationKo.slice(0, 42)}…`
        : ent.destinationKo;
    ctx.fillText(destShort, 216, 186);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private createExitTotemTexture(ent: StationEntranceSpec): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 512;
    const ctx = canvas.getContext('2d')!;
    const isIndong = ent.id.startsWith('indong-');
    const accent = isIndong ? '#2563EB' : ent.status === 'masterplan' ? '#0E7490' : '#8B1E4E';

    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, 256, 512);
    ctx.fillStyle = accent;
    ctx.fillRect(0, 0, 256, 20);
    ctx.fillRect(0, 492, 256, 20);

    const badge = ent.exitNumber.replace('(예정)', '');
    ctx.beginPath();
    ctx.arc(128, 128, 72, 0, Math.PI * 2);
    ctx.fillStyle = isIndong ? '#E0F2FE' : ent.status === 'masterplan' ? '#CCFBF1' : '#FACC15';
    ctx.fill();
    ctx.lineWidth = 8;
    ctx.strokeStyle = accent;
    ctx.stroke();

    ctx.fillStyle = '#0F172A';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `800 ${badge.length >= 3 ? 46 : badge.length === 2 ? 56 : 78}px "Noto Sans KR", sans-serif`;
    ctx.fillText(badge, 128, 128);

    ctx.fillStyle = '#F8FAFC';
    ctx.font = '800 34px "Noto Sans KR", sans-serif';
    ctx.fillText('동탄역', 128, 256);

    ctx.fillStyle = '#CBD5E1';
    ctx.font = '600 22px "Noto Sans KR", sans-serif';
    ctx.fillText(isIndong ? '인동선 117(예정)' : 'GTX-A · SRT', 128, 304);

    ctx.fillStyle = isIndong ? '#60A5FA' : '#F472B6';
    ctx.font = '700 20px "Noto Sans KR", sans-serif';
    ctx.fillText(ent.exitNumber.includes('예정') ? '출입구 예정' : '출구 · EXIT', 128, 356);

    // Down arrow cue toward concourse
    ctx.fillStyle = '#94A3B8';
    ctx.font = '700 44px sans-serif';
    ctx.fillText('↓', 128, 430);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  /**
   * Round 19: Build ALL 9 Dongtan Station Entrances from docs/dongtan_tram_and_station_exits_spec.json:
   *  - Operational SRT / GTX-A Exits 1–4 + Lotte Dept. Store B2 Link + Upper Park Central Gate
   *  - Planned Indong Line (117정거장) Exits 5(예정), 6(예정) & North Transfer Pavilion I-1(예정)
   * Features cantilevered glass-and-steel canopies, descending escalators & stairs,
   * glass elevator towers, illuminated exit signage & totems, and clickable HUD records.
   */
  private buildAllDongtanStationEntrances(): void {
    const rawEntrances = (tramAndStationSpec.stationExits?.entrances ?? []) as StationEntranceSpec[];
    if (!rawEntrances.length) return;

    const entrancesRoot = new THREE.Group();
    entrancesRoot.name = 'DongtanStationAllEntrances';

    const gtxAccentMat = new THREE.MeshStandardMaterial({
      color: 0x7c3a7a,
      emissive: 0x7c3a7a,
      emissiveIntensity: 0.45,
      roughness: 0.3,
      metalness: 0.4,
    });
    const srtAccentMat = new THREE.MeshStandardMaterial({
      color: 0x8b1e4e,
      emissive: 0x8b1e4e,
      emissiveIntensity: 0.42,
      roughness: 0.3,
      metalness: 0.4,
    });
    const indongAccentMat = new THREE.MeshStandardMaterial({
      color: 0x2563eb,
      emissive: 0x2563eb,
      emissiveIntensity: 0.55,
      roughness: 0.28,
      metalness: 0.4,
    });
    const concourseGlowMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      emissive: 0xfff3dc,
      emissiveIntensity: 0.55,
      roughness: 0.4,
    });
    const darkWellMat = new THREE.MeshStandardMaterial({
      color: 0x111827,
      roughness: 0.85,
      metalness: 0.1,
    });
    const stainlessMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.28,
      metalness: 0.88,
    });

    this.nightEmissiveMats.push(
      { mat: gtxAccentMat, dayIntensity: 0.28, nightIntensity: 1.55 },
      { mat: srtAccentMat, dayIntensity: 0.26, nightIntensity: 1.45 },
      { mat: indongAccentMat, dayIntensity: 0.35, nightIntensity: 1.75 },
      { mat: concourseGlowMat, dayIntensity: 0.38, nightIntensity: 1.9 }
    );

    for (const raw of rawEntrances) {
      // Shift Exit 4 cleanly 10m north of the South Reflecting Pool (z ∈ [96, 140]) to avoid water overlap
      const z = raw.id === 'exit-4' ? 86.0 : raw.z;
      const x = raw.x;
      const baseY = this.terrain.getHeightAt(x, z) + 0.24;
      const w = raw.widthM;
      const d = raw.depthM;
      const h = raw.canopyHeightM;
      const isIndong = raw.id.startsWith('indong-');
      const accentMat = isIndong ? indongAccentMat : gtxAccentMat;
      const secondaryAccentMat = isIndong ? indongAccentMat : srtAccentMat;

      const entGroup = new THREE.Group();
      entGroup.name = `DongtanStation_${raw.id}`;
      entGroup.position.set(x, baseY, z);
      entGroup.rotation.y = raw.facingYaw;

      // 1. Granite perimeter apron & recessed underground stairwell shaft (local +Z faces outward street entry)
      const apron = new THREE.Mesh(
        new THREE.BoxGeometry(w + 2.8, 0.38, d + 2.6),
        this.granitePromenadeMat
      );
      apron.position.set(0, -0.08, 0);
      apron.receiveShadow = true;
      entGroup.add(apron);

      // Dark stairwell opening floor & recessed glowing inner concourse wall
      const wellW = w - 1.4;
      const wellD = d - 2.6;
      const wellFloor = new THREE.Mesh(
        new THREE.BoxGeometry(wellW, 0.16, wellD),
        darkWellMat
      );
      wellFloor.position.set(0, 0.12, -0.2);
      entGroup.add(wellFloor);

      // Glowing concourse portal light strip at back (-Z) representing the descending underground hall
      const portalGlow = new THREE.Mesh(
        new THREE.BoxGeometry(wellW - 0.6, 2.2, 0.28),
        concourseGlowMat
      );
      portalGlow.position.set(0, 1.15, -wellD * 0.5 + 0.18);
      entGroup.add(portalGlow);

      // 2. Descending dual escalators + central stepped granite staircase
      const stairSteps = 9;
      for (let s = 0; s < stairSteps; s++) {
        const t = s / (stairSteps - 1);
        const tread = new THREE.Mesh(
          new THREE.BoxGeometry(wellW * 0.42, 0.22, wellD * 0.085),
          s % 2 === 0 ? this.graniteCurbMat : this.granitePromenadeMat
        );
        tread.position.set(
          0,
          0.32 - t * 0.22,
          wellD * 0.42 - t * (wellD * 0.78)
        );
        tread.receiveShadow = true;
        entGroup.add(tread);
      }

      if (raw.hasEscalator) {
        const escLen = wellD * 0.8;
        for (const side of [-1, 1]) {
          // Brushed stainless escalator side balustrade
          const rail = new THREE.Mesh(
            new THREE.BoxGeometry(0.18, 0.92, escLen),
            stainlessMat
          );
          rail.position.set(side * (wellW * 0.34), 0.58, -0.15);
          rail.rotation.x = 0.08;
          entGroup.add(rail);

          // Escalator dark step deck
          const escDeck = new THREE.Mesh(
            new THREE.BoxGeometry(1.05, 0.28, escLen),
            this.darkSteelMat
          );
          escDeck.position.set(side * (wellW * 0.41), 0.28, -0.15);
          escDeck.rotation.x = 0.08;
          entGroup.add(escDeck);
        }
      }

      // 3. Frameless side glass enclosure walls + white/graphite portal ribs
      const ribCount = 4;
      for (let r = 0; r < ribCount; r++) {
        const rz = -d * 0.45 + (r / (ribCount - 1)) * (d * 0.9);
        for (const side of [-1, 1]) {
          const col = new THREE.Mesh(
            new THREE.BoxGeometry(0.36, h, 0.44),
            this.darkSteelMat
          );
          col.position.set(side * (w * 0.48), h * 0.5, rz);
          col.castShadow = true;
          entGroup.add(col);
        }
        // Overhead steel cross-beam
        const beam = new THREE.Mesh(
          new THREE.BoxGeometry(w + 0.6, 0.32, 0.42),
          this.darkSteelMat
        );
        beam.position.set(0, h - 0.16, rz);
        beam.castShadow = true;
        entGroup.add(beam);
      }

      // Side & back laminated safety glass panels
      for (const side of [-1, 1]) {
        const sideGlass = new THREE.Mesh(
          new THREE.BoxGeometry(0.12, h - 0.35, d - 0.8),
          this.glassRailingMat
        );
        sideGlass.position.set(side * (w * 0.48), (h - 0.25) * 0.5 + 0.15, 0);
        entGroup.add(sideGlass);
      }
      const backGlass = new THREE.Mesh(
        new THREE.BoxGeometry(w - 0.2, h - 0.35, 0.14),
        this.glassRailingMat
      );
      backGlass.position.set(0, (h - 0.25) * 0.5 + 0.15, -d * 0.46);
      entGroup.add(backGlass);

      // 4. Sculptural Cantilevered Glass & Architectural Steel Canopy Roof
      const roofOverhangW = w + 2.2;
      const roofOverhangD = d + 3.4;
      const roofFrame = new THREE.Mesh(
        new THREE.BoxGeometry(roofOverhangW, 0.38, roofOverhangD),
        this.darkSteelMat
      );
      roofFrame.position.set(0, h + 0.19, 1.0);
      roofFrame.castShadow = true;
      roofFrame.receiveShadow = true;
      entGroup.add(roofFrame);

      // Sunlit glass skylight strip crowning the canopy roof
      const skylightGlass = new THREE.Mesh(
        new THREE.BoxGeometry(roofOverhangW - 1.4, 0.14, roofOverhangD - 1.6),
        this.glassCanopyMat
      );
      skylightGlass.position.set(0, h + 0.42, 1.0);
      entGroup.add(skylightGlass);

      // Warm underside linear LED soffit glow for inviting night entry
      const soffitGlow = new THREE.Mesh(
        new THREE.BoxGeometry(w - 1.2, 0.08, roofOverhangD - 2.2),
        concourseGlowMat
      );
      soffitGlow.position.set(0, h - 0.02, 1.0);
      entGroup.add(soffitGlow);

      // Crisp line-identity LED accent bars wrapping the cantilevered roof fascia
      const frontAccent = new THREE.Mesh(
        new THREE.BoxGeometry(roofOverhangW * 0.5, 0.14, 0.12),
        accentMat
      );
      frontAccent.position.set(-roofOverhangW * 0.25, h + 0.32, 1.0 + roofOverhangD * 0.5 + 0.05);
      entGroup.add(frontAccent);

      const frontAccent2 = new THREE.Mesh(
        new THREE.BoxGeometry(roofOverhangW * 0.5, 0.14, 0.12),
        secondaryAccentMat
      );
      frontAccent2.position.set(roofOverhangW * 0.25, h + 0.32, 1.0 + roofOverhangD * 0.5 + 0.05);
      entGroup.add(frontAccent2);

      // 5. High-res illuminated Korean Entrance Portal Signboard (front & rear readable)
      const signTex = this.createStationEntranceSignTexture(raw);
      const signMat = new THREE.MeshStandardMaterial({
        map: signTex,
        emissiveMap: signTex,
        emissive: 0xffffff,
        emissiveIntensity: 0.55,
        roughness: 0.25,
      });
      this.nightEmissiveMats.push({
        mat: signMat,
        dayIntensity: 0.42,
        nightIntensity: 1.75,
      });
      const signW = Math.min(roofOverhangW - 0.6, 10.6);
      const signH = signW * 0.25;
      const signZ = 1.0 + roofOverhangD * 0.5;
      const signBox = new THREE.Mesh(
        new THREE.BoxGeometry(signW + 0.2, signH + 0.2, 0.34),
        this.darkSteelMat
      );
      signBox.position.set(0, h + 0.45 + signH * 0.45, signZ - 0.12);
      signBox.castShadow = true;
      entGroup.add(signBox);

      const signFront = new THREE.Mesh(new THREE.PlaneGeometry(signW, signH), signMat);
      signFront.position.set(0, h + 0.45 + signH * 0.45, signZ + 0.07);
      entGroup.add(signFront);

      const signBack = new THREE.Mesh(new THREE.PlaneGeometry(signW, signH), signMat);
      signBack.position.set(0, h + 0.45 + signH * 0.45, signZ - 0.31);
      signBack.rotation.y = Math.PI;
      entGroup.add(signBack);

      // 6. Glass Elevator Tower beside entrance
      if (raw.hasElevator) {
        const elW = 2.9;
        const elH = h + 2.4;
        const elX = w * 0.5 + 2.3;
        const elZ = -d * 0.18;

        const elGlass = new THREE.Mesh(
          new THREE.BoxGeometry(elW, elH, elW),
          this.glassRailingMat
        );
        elGlass.position.set(elX, elH * 0.5, elZ);
        entGroup.add(elGlass);

        // Corner steel mullions
        for (const mx of [-1, 1]) {
          for (const mz of [-1, 1]) {
            const mullion = new THREE.Mesh(
              new THREE.BoxGeometry(0.18, elH + 0.2, 0.18),
              this.whiteSteelMat
            );
            mullion.position.set(elX + mx * (elW * 0.5), elH * 0.5, elZ + mz * (elW * 0.5));
            mullion.castShadow = true;
            entGroup.add(mullion);
          }
        }
        // Elevator cap & lit interior cab hint
        const elCap = new THREE.Mesh(
          new THREE.BoxGeometry(elW + 0.5, 0.36, elW + 0.5),
          accentMat
        );
        elCap.position.set(elX, elH + 0.18, elZ);
        entGroup.add(elCap);

        const elCab = new THREE.Mesh(
          new THREE.BoxGeometry(elW - 0.7, 2.3, elW - 0.7),
          concourseGlowMat
        );
        elCab.position.set(elX, 1.35, elZ);
        entGroup.add(elCab);
      }

      // 7. Freestanding illuminated Exit Totem Pylon outside street threshold
      const totemTex = this.createExitTotemTexture(raw);
      const totemMat = new THREE.MeshStandardMaterial({
        map: totemTex,
        emissiveMap: totemTex,
        emissive: 0xffffff,
        emissiveIntensity: 0.5,
        roughness: 0.25,
      });
      this.nightEmissiveMats.push({
        mat: totemMat,
        dayIntensity: 0.38,
        nightIntensity: 1.65,
      });
      const totemX = -(w * 0.5 + 1.15);
      const totemZ = d * 0.5 + 1.6;
      const totemBody = new THREE.Mesh(
        new THREE.BoxGeometry(1.15, 3.3, 0.34),
        this.darkSteelMat
      );
      totemBody.position.set(totemX, 1.65, totemZ);
      totemBody.castShadow = true;
      entGroup.add(totemBody);

      const totemFaceF = new THREE.Mesh(new THREE.PlaneGeometry(1.05, 2.95), totemMat);
      totemFaceF.position.set(totemX, 1.68, totemZ + 0.18);
      entGroup.add(totemFaceF);

      const totemFaceB = new THREE.Mesh(new THREE.PlaneGeometry(1.05, 2.95), totemMat);
      totemFaceB.position.set(totemX, 1.68, totemZ - 0.18);
      totemFaceB.rotation.y = Math.PI;
      entGroup.add(totemFaceB);

      // Register clickable Building Inspector metadata
      const statusLabel =
        raw.status === 'operational'
          ? `운영중 (${raw.opened} 개통)`
          : raw.status === 'planned_construction'
            ? `예정 (${raw.opened})`
            : '마스터플랜 예정';
      this.registerClickableLandmark(entGroup, {
        id: 99000 + rawEntrances.indexOf(raw),
        cx: x,
        cz: z,
        baseY,
        height: h + 2.4,
        floors: 1,
        kind: 'public',
        brandId: isIndong ? 'samsung' : 'lotte',
        name: raw.labelKo,
        dongLabel: `${raw.system} · ${statusLabel}`,
        district: raw.destinationKo,
        isHero: true,
        footprint: [
          [x - w * 0.5, z - d * 0.5],
          [x + w * 0.5, z - d * 0.5],
          [x + w * 0.5, z + d * 0.5],
          [x - w * 0.5, z + d * 0.5],
        ],
      });

      entrancesRoot.add(entGroup);
    }

    this.group.add(entrancesRoot);
  }

  /**
   * 4. Linear Reflecting Water Mirrors & Animated Illuminated Plaza Fountains in Central Station Square
   */
  private buildReflectingPoolsAndFountains(): void {
    const waterShaderMat = new THREE.ShaderMaterial({
      uniforms: this.waterUniforms,
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform float uNightMix;
        varying vec3 vWorldPos;
        void main() {
          float w1 = sin(vWorldPos.x * 0.85 + uTime * 1.9) * cos(vWorldPos.z * 0.75 - uTime * 1.4);
          float w2 = sin((vWorldPos.x - vWorldPos.z) * 1.4 + uTime * 2.5);
          vec3 n = normalize(vec3((w1 + w2 * 0.5) * 0.045, 1.0, (w1 - w2 * 0.5) * 0.045));
          vec3 toCam = cameraPosition - vWorldPos;
          vec3 viewDir = toCam / max(length(toCam), 1e-4);
          float ndotv = clamp(dot(viewDir, n), 0.0, 0.9995);
          float fresnel = pow(max(1.0 - ndotv, 1e-4), 3.0);

          vec3 deepCol = mix(vec3(0.09, 0.21, 0.28), vec3(0.03, 0.07, 0.12), uNightMix);
          vec3 skyRefl = mix(vec3(0.55, 0.74, 0.88), vec3(0.16, 0.24, 0.36), uNightMix);
          vec3 col = mix(deepCol, skyRefl, clamp(fresnel * 0.85 + 0.12, 0.0, 1.0));

          vec3 halfSum = uSunDir + viewDir;
          vec3 halfV = halfSum / max(length(halfSum), 1e-4);
          float ndoth = clamp(dot(n, halfV), 0.0, 1.0);
          float spec = ndoth > 0.001 ? pow(ndoth, 96.0) * (1.0 - uNightMix * 0.65) : 0.0;
          col += vec3(1.0, 0.96, 0.88) * min(spec * 1.1, 4.0);

          // Subtle night fountain aqua glow
          col += vec3(0.12, 0.38, 0.48) * uNightMix * 0.35;
          gl_FragColor = vec4(col, 0.92);
        }
      `,
      transparent: true,
    });

    const jetMat = new THREE.MeshStandardMaterial({
      color: 0xe6f7ff,
      emissive: 0x7dd3fc,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.76,
      roughness: 0.15,
    });
    this.nightEmissiveMats.push({
      mat: jetMat,
      dayIntensity: 0.28,
      nightIntensity: 1.75,
    });

    const pools = [
      { cx: 916, cz: -95, w: 34, d: 46 },
      { cx: 916, cz: 118, w: 34, d: 44 },
    ];

    const jetGeom = new THREE.CylinderGeometry(0.12, 0.34, 1.0, 8);

    for (const p of pools) {
      // Sample highest corner to make a dead-level architectural infinity basin whose dark-basalt skirt
      // reaches cleanly into the sloped terrain below (zero floating corners!)
      const hNW = this.terrain.getHeightAt(p.cx - p.w * 0.5, p.cz - p.d * 0.5);
      const hNE = this.terrain.getHeightAt(p.cx + p.w * 0.5, p.cz - p.d * 0.5);
      const hSW = this.terrain.getHeightAt(p.cx - p.w * 0.5, p.cz + p.d * 0.5);
      const hSE = this.terrain.getHeightAt(p.cx + p.w * 0.5, p.cz + p.d * 0.5);
      const maxH = Math.max(hNW, hNE, hSW, hSE);
      const minH = Math.min(hNW, hNE, hSW, hSE);
      const topY = maxH + 0.58;
      const skirtH = Math.max(1.4, topY - minH + 1.2);

      // Dark basalt stepped architectural basin
      const basin = new THREE.Mesh(
        new THREE.BoxGeometry(p.w + 1.8, skirtH, p.d + 1.8),
        this.darkSteelMat
      );
      basin.position.set(p.cx, topY - skirtH * 0.5, p.cz);
      basin.receiveShadow = true;
      basin.castShadow = true;
      this.group.add(basin);

      // Pale granite coping rim
      const rim = new THREE.Mesh(
        new THREE.BoxGeometry(p.w + 2.3, 0.16, p.d + 2.3),
        this.graniteCurbMat
      );
      rim.position.set(p.cx, topY - 0.06, p.cz);
      rim.receiveShadow = true;
      this.group.add(rim);

      // Level shimmering reflecting water mirror surface
      const water = new THREE.Mesh(new THREE.PlaneGeometry(p.w, p.d), waterShaderMat);
      water.rotation.x = -Math.PI / 2;
      water.position.set(p.cx, topY + 0.04, p.cz);
      this.group.add(water);

      // Rhythmic row of 12 animated illuminated water fountain jets per pool
      for (let j = 0; j < 12; j++) {
        const col = j % 2;
        const row = Math.floor(j / 2);
        const jx = p.cx + (col === 0 ? -5.5 : 5.5);
        const jz = p.cz - p.d * 0.36 + (row / 5) * (p.d * 0.72);
        const baseHeight = 2.6 + (row % 3) * 0.75;
        const jet = new THREE.Mesh(jetGeom, jetMat);
        jet.position.set(jx, topY + baseHeight * 0.5, jz);
        jet.scale.y = baseHeight;
        this.group.add(jet);
        this.fountainJets.push({
          mesh: jet,
          baseY: topY + 0.05,
          baseHeight,
          phase: j * 0.65 + p.cz * 0.03,
        });
      }
    }
  }

  /**
   * 5. Iconic Landmarks: `오키드 브릿지` (Orchid Bridge) & `난초전망대` (Orchid Observatory Pavilion)
   * Sinuous S-curved elevated white/teak sculptural pedestrian skybridge spanning cleanly over 동탄오산로 (z ≈ +173)
   * into the sculptural Orchid Observatory Pavilion in Zone 4!
   */
  private buildOrchidBridgeAndObservatory(): void {
    const orchidGroup = new THREE.Group();
    orchidGroup.name = 'OrchidBridgeAndObservatory';

    // Determine exact clearance height above 동탄오산로 (z ≈ 173)
    const roadY = Math.max(
      this.terrain.getHeightAt(905, 173),
      this.terrain.getHeightAt(920, 173),
      this.terrain.getHeightAt(935, 173)
    );
    const bridgeCrestY = roadY + 6.4;

    // Smooth S-curved centerline spanning from Zone 3 (z=132) over 동탄오산로 (z=173) to Zone 4 (z=226)
    const bridgePts: THREE.Vector3[] = [];
    const spanSteps = 32;
    const z0 = 132;
    const z1 = 228;
    for (let i = 0; i <= spanSteps; i++) {
      const t = i / spanSteps;
      const z = z0 + (z1 - z0) * t;
      // Fluid Korean orchid S-curve in X
      const x = 918 + Math.sin(t * Math.PI * 2) * 9.5;
      const groundY = this.terrain.getHeightAt(x, z) + 0.35;
      // Smooth bell-curve arch peaking over z ≈ 173 (t ≈ 0.43)
      const archEnv = Math.sin(Math.pow(t, 0.88) * Math.PI);
      const y = THREE.MathUtils.lerp(groundY, bridgeCrestY, Math.pow(archEnv, 0.72));
      bridgePts.push(new THREE.Vector3(x, y, z));
    }

    this.buildSculpturalFootbridgeFromPath(orchidGroup, bridgePts, 3.8, true);

    // Sculptural Orchid Observatory Pavilion (`난초전망대`) at (918, 278)
    const ox = 918;
    const oz = 278;
    const oy = this.terrain.getHeightAt(ox, oz) + this.getUpperParkDeckOffset(ox, oz) + 0.14;

    // Circular terraced stone base plaza
    const basePlaza = new THREE.Mesh(
      new THREE.CylinderGeometry(17.5, 19, 1.2, 32),
      this.granitePromenadeMat
    );
    basePlaza.position.set(ox, oy - 0.1, oz);
    basePlaza.receiveShadow = true;
    orchidGroup.add(basePlaza);

    // Central sculptural core & spiral ramp columns supporting the elevated overlook deck (+7.5m)
    const core = new THREE.Mesh(
      new THREE.CylinderGeometry(2.4, 3.2, 11.8, 16),
      this.whiteSteelMat
    );
    core.position.set(ox, oy + 5.9, oz);
    core.castShadow = true;
    orchidGroup.add(core);

    // Cantilevered circular teak & glass overlook deck at +7.5m
    const deckY = oy + 7.5;
    const overlookDeck = new THREE.Mesh(
      new THREE.CylinderGeometry(11.2, 9.6, 0.75, 28),
      this.whiteSteelMat
    );
    overlookDeck.position.set(ox, deckY, oz);
    overlookDeck.castShadow = true;
    overlookDeck.receiveShadow = true;
    orchidGroup.add(overlookDeck);

    const overlookTimber = new THREE.Mesh(
      new THREE.CylinderGeometry(10.6, 10.6, 0.14, 28),
      this.woodDeckMat
    );
    overlookTimber.position.set(ox, deckY + 0.42, oz);
    overlookTimber.receiveShadow = true;
    orchidGroup.add(overlookTimber);

    const overlookGlassRail = new THREE.Mesh(
      new THREE.CylinderGeometry(10.8, 10.8, 1.25, 28, 1, true),
      this.glassRailingMat
    );
    overlookGlassRail.position.set(ox, deckY + 1.05, oz);
    orchidGroup.add(overlookGlassRail);

    // Glowing architectural handrail ring
    const ledRing = new THREE.Mesh(
      new THREE.TorusGeometry(10.85, 0.14, 8, 40),
      this.warmLedMat
    );
    ledRing.rotation.x = Math.PI / 2;
    ledRing.position.set(ox, deckY + 0.35, oz);
    orchidGroup.add(ledRing);

    // Spiral approach ramp wrapping gracefully around the observatory up to deckY
    const spiralPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i++) {
      const t = i / 24;
      const a = -Math.PI * 0.4 + t * Math.PI * 1.55;
      const r = THREE.MathUtils.lerp(15.2, 10.6, t);
      spiralPts.push(new THREE.Vector3(ox + Math.cos(a) * r, oy + 0.45 + t * 7.1, oz + Math.sin(a) * r));
    }
    this.buildSculpturalFootbridgeFromPath(orchidGroup, spiralPts, 1.7, false);

    // Soaring sculpted white & champagne-bronze Orchid Petal Canopy Roof (+12.4m)
    for (let p = 0; p < 5; p++) {
      const a = (p / 5) * Math.PI * 2;
      const petalGroup = new THREE.Group();
      petalGroup.position.set(ox, oy + 11.6, oz);
      petalGroup.rotation.y = a;

      // Sculpted curved petal wing
      const petal = new THREE.Mesh(
        new THREE.CylinderGeometry(0.4, 5.2, 13.5, 10, 1, false, 0, Math.PI),
        this.whiteSteelMat
      );
      petal.rotation.z = Math.PI * 0.42;
      petal.rotation.y = Math.PI * 0.5;
      petal.position.set(6.2, 1.3, 0);
      petal.scale.set(0.32, 1.0, 0.72);
      petal.castShadow = true;
      petalGroup.add(petal);

      // Champagne bronze structural rib supporting each petal
      const fin = new THREE.Mesh(
        new THREE.BoxGeometry(10.5, 0.35, 0.38),
        this.champagneBronzeMat
      );
      fin.position.set(5.4, 0.4, 0);
      fin.rotation.z = 0.22;
      petalGroup.add(fin);

      orchidGroup.add(petalGroup);
    }

    this.group.add(orchidGroup);
  }

  /**
   * 6. Two Additional Sleek Pedestrian Skybridges spanning North (`동탄역로` z=-156) & South (`5번 횡단도로` z=+341)
   */
  private buildCrossRoadSkybridges(): void {
    const skyGroup = new THREE.Group();
    skyGroup.name = 'UpperParkCrossRoadSkybridges';

    const crossings = [
      { zCenter: -156, xCenter: 917, halfSpan: 34 }, // Connects 하늘문 Zone 2 ↔ Central Station Square Zone 3
      { zCenter: 341, xCenter: 917, halfSpan: 34 },  // Connects 난초전망대 Zone 4 ↔ Botanic Avenue Zone 5
    ];

    for (const c of crossings) {
      const roadY = this.terrain.getHeightAt(c.xCenter, c.zCenter);
      const crestY = roadY + 6.1;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 24; i++) {
        const t = i / 24;
        const z = c.zCenter - c.halfSpan + t * (c.halfSpan * 2);
        const x = c.xCenter + Math.sin(t * Math.PI) * 3.5;
        const gy = this.terrain.getHeightAt(x, z) + 0.35;
        const y = THREE.MathUtils.lerp(gy, crestY, Math.pow(Math.sin(t * Math.PI), 0.75));
        pts.push(new THREE.Vector3(x, y, z));
      }
      this.buildSculpturalFootbridgeFromPath(skyGroup, pts, 3.1, true);
    }

    this.group.add(skyGroup);
  }

  private buildSculpturalFootbridgeFromPath(
    parent: THREE.Group,
    pts: THREE.Vector3[],
    halfWidth: number,
    withOverheadArches: boolean
  ): void {
    const curve = new THREE.CatmullRomCurve3(pts);
    const segs = Math.max(24, pts.length * 2);

    const deckPos: number[] = [];
    const deckIdx: number[] = [];
    const bellyPos: number[] = [];
    const bellyIdx: number[] = [];
    const railPos: number[] = [];
    const railIdx: number[] = [];
    const ledLeftPts: THREE.Vector3[] = [];
    const ledRightPts: THREE.Vector3[] = [];

    const up = new THREE.Vector3(0, 1, 0);
    const tangent = new THREE.Vector3();
    const right = new THREE.Vector3();

    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const p = curve.getPoint(t);
      curve.getTangent(t, tangent).normalize();
      right.crossVectors(tangent, up).normalize();

      const lx = p.x - right.x * halfWidth;
      const lz = p.z - right.z * halfWidth;
      const rx = p.x + right.x * halfWidth;
      const rz = p.z + right.z * halfWidth;

      // Teak walking deck top
      deckPos.push(lx, p.y, lz, rx, p.y, rz);

      // Sculpted white structural steel underside belly
      bellyPos.push(
        lx, p.y - 0.12, lz,
        p.x, p.y - 1.05, p.z,
        rx, p.y - 0.12, rz
      );

      // Frameless glass guardrails (left & right)
      railPos.push(
        lx, p.y, lz,
        lx, p.y + 1.25, lz,
        rx, p.y, rz,
        rx, p.y + 1.25, rz
      );

      if (i % 2 === 0) {
        ledLeftPts.push(new THREE.Vector3(lx, p.y + 0.18, lz));
        ledRightPts.push(new THREE.Vector3(rx, p.y + 0.18, rz));
      }

      if (i < segs) {
        const a = i * 2;
        deckIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);

        const b = i * 3;
        bellyIdx.push(b, b + 1, b + 3, b + 1, b + 4, b + 3);
        bellyIdx.push(b + 1, b + 2, b + 4, b + 2, b + 5, b + 4);

        const r = i * 4;
        // Left rail
        railIdx.push(r, r + 4, r + 1, r + 1, r + 4, r + 5);
        // Right rail
        railIdx.push(r + 2, r + 3, r + 6, r + 3, r + 7, r + 6);
      }

      // Pier columns where bridge is elevated > 2.2m (avoiding center roadway clearance!)
      if (withOverheadArches && (i === Math.round(segs * 0.25) || i === Math.round(segs * 0.75))) {
        const gy = this.terrain.getHeightAt(p.x, p.z);
        const pierH = p.y - gy - 0.8;
        if (pierH > 1.2) {
          const pier = new THREE.Mesh(
            new THREE.CylinderGeometry(0.55, 0.82, pierH, 10),
            this.whiteSteelMat
          );
          pier.position.set(p.x, gy + pierH * 0.5, p.z);
          pier.castShadow = true;
          parent.add(pier);
        }
      }
    }

    const deckGeom = new THREE.BufferGeometry();
    deckGeom.setAttribute('position', new THREE.Float32BufferAttribute(deckPos, 3));
    deckGeom.setIndex(deckIdx);
    deckGeom.computeVertexNormals();
    const deckMesh = new THREE.Mesh(deckGeom, this.woodDeckMat);
    deckMesh.receiveShadow = true;
    deckMesh.castShadow = true;
    parent.add(deckMesh);

    const bellyGeom = new THREE.BufferGeometry();
    bellyGeom.setAttribute('position', new THREE.Float32BufferAttribute(bellyPos, 3));
    bellyGeom.setIndex(bellyIdx);
    bellyGeom.computeVertexNormals();
    const bellyMesh = new THREE.Mesh(bellyGeom, this.whiteSteelMat);
    bellyMesh.castShadow = true;
    parent.add(bellyMesh);

    const railGeom = new THREE.BufferGeometry();
    railGeom.setAttribute('position', new THREE.Float32BufferAttribute(railPos, 3));
    railGeom.setIndex(railIdx);
    railGeom.computeVertexNormals();
    parent.add(new THREE.Mesh(railGeom, this.glassRailingMat));

    // Recessed warm 3000K handrail LED strips
    for (const sidePts of [ledLeftPts, ledRightPts]) {
      if (sidePts.length >= 2) {
        const ledCurve = new THREE.CatmullRomCurve3(sidePts);
        parent.add(
          new THREE.Mesh(new THREE.TubeGeometry(ledCurve, 24, 0.1, 6, false), this.warmLedMat)
        );
      }
    }

    // Graceful sculpted curved overhead orchid-rib arches spanning the central section
    if (withOverheadArches) {
      const archCount = 5;
      for (let a = 0; a < archCount; a++) {
        const t = 0.28 + (a / (archCount - 1)) * 0.44;
        const p = curve.getPoint(t);
        curve.getTangent(t, tangent).normalize();
        right.crossVectors(tangent, up).normalize();

        const archH = 4.2 + Math.sin((a / (archCount - 1)) * Math.PI) * 1.9;
        const archPts: THREE.Vector3[] = [];
        for (let k = 0; k <= 12; k++) {
          const u = (k / 12) * 2 - 1;
          const pt = p
            .clone()
            .addScaledVector(right, u * (halfWidth + 0.25))
            .addScaledVector(tangent, (1 - u * u) * 1.4);
          pt.y += (1 - u * u) * archH;
          archPts.push(pt);
        }
        const archMesh = new THREE.Mesh(
          new THREE.TubeGeometry(new THREE.CatmullRomCurve3(archPts), 18, 0.26, 8, false),
          a % 2 === 0 ? this.whiteSteelMat : this.champagneBronzeMat
        );
        archMesh.castShadow = true;
        parent.add(archMesh);
      }
    }
  }

  /**
   * 7. Architectural Pergolas, Curved Timber/Stone Benches, Raised Shrub Planters & Night Landscape Lighting
   */
  private buildParkPergolasBenchesAndLighting(): void {
    const furnishGroup = new THREE.Group();
    furnishGroup.name = 'UpperParkFurnishingsAndLighting';

    // Architectural Timber & Dark-Steel Shade Pergolas along the 1.2km Upper Park
    const pergolas = [
      { x: 904, z: -435, yaw: 0.12 },
      { x: 930, z: -310, yaw: -0.08 },
      { x: 892, z: -82, yaw: 0 },
      { x: 892, z: 108, yaw: 0 },
      { x: 936, z: 235, yaw: 0.15 },
      { x: 904, z: 430, yaw: -0.05 },
      { x: 930, z: 530, yaw: 0.08 },
    ];

    for (const pg of pergolas) {
      const py = this.terrain.getHeightAt(pg.x, pg.z) + this.getUpperParkDeckOffset(pg.x, pg.z) + 0.08;
      const g = new THREE.Group();
      g.position.set(pg.x, py, pg.z);
      g.rotation.y = pg.yaw;

      // Deck plinth
      const plinth = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.38, 5.2), this.woodDeckMat);
      plinth.position.y = 0.19;
      plinth.receiveShadow = true;
      g.add(plinth);

      // 4 dark-steel posts
      for (const sx of [-4.1, 4.1]) {
        for (const sz of [-2.1, 2.1]) {
          const post = new THREE.Mesh(new THREE.BoxGeometry(0.26, 3.6, 0.26), this.darkSteelMat);
          post.position.set(sx, 1.9, sz);
          post.castShadow = true;
          g.add(post);
        }
      }

      // Perimeter canopy frame + warm timber louver slats
      const frame = new THREE.Mesh(new THREE.BoxGeometry(9.6, 0.28, 5.6), this.darkSteelMat);
      frame.position.y = 3.7;
      frame.castShadow = true;
      g.add(frame);

      for (let slat = -4.0; slat <= 4.0; slat += 0.72) {
        const beam = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.18, 5.2), this.woodDeckMat);
        beam.position.set(slat, 3.66, 0);
        g.add(beam);
      }

      // Integrated wooden bench inside pergola
      const bench = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.45, 0.75), this.woodDeckMat);
      bench.position.set(0, 0.55, -1.3);
      g.add(bench);

      furnishGroup.add(g);
    }

    // Instanced Modern Curved Stone/Timber Benches & Warm 3000K Landscape Light Masts / Bollards
    const lampPositions: Array<{ x: number; z: number; tall: boolean }> = [];
    const benchPositions: Array<{ x: number; z: number; yaw: number }> = [];

    for (const zone of PARK_ZONES) {
      const zStep = zone.isCentralPlaza ? 26 : 36;
      for (let z = zone.minZ + 16; z <= zone.maxZ - 16; z += zStep) {
        const cx = zone.isCentralPlaza ? 916 : (zone.minX + zone.maxX) * 0.5 + Math.sin(z * 0.018) * 14.5;
        lampPositions.push({ x: cx - 7.2, z, tall: true });
        lampPositions.push({ x: cx + 7.2, z: z + 10, tall: true });
        lampPositions.push({ x: cx - 5.6, z: z + 13, tall: false });
        lampPositions.push({ x: cx + 5.6, z: z - 6, tall: false });

        benchPositions.push({ x: cx - 6.6, z: z + 6, yaw: Math.PI * 0.5 });
        benchPositions.push({ x: cx + 6.6, z: z - 8, yaw: -Math.PI * 0.5 });
      }
    }

    // Also line the West CBD perimeter sidewalks with warm architectural lamps
    for (const blk of WEST_CBD_PARCELS) {
      for (let z = blk.minZ + 18; z <= blk.maxZ - 18; z += 30) {
        lampPositions.push({ x: blk.minX + 3, z, tall: true });
        lampPositions.push({ x: blk.maxX - 3, z, tall: true });
        lampPositions.push({ x: blk.maxX - 5, z: z + 12, tall: false });
      }
    }

    const tallLamps = lampPositions.filter((l) => l.tall);
    const bollards = lampPositions.filter((l) => !l.tall);

    const poleInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.11, 0.16, 4.6, 8),
      this.darkSteelMat,
      tallLamps.length
    );
    const headInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.42, 0.28, 0.34, 10),
      this.warmLedMat,
      tallLamps.length
    );
    const dummy = new THREE.Object3D();

    tallLamps.forEach((l, i) => {
      const y = this.terrain.getHeightAt(l.x, l.z) + this.getUpperParkDeckOffset(l.x, l.z) + 0.08;
      dummy.position.set(l.x, y + 2.3, l.z);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      poleInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(l.x, y + 4.72, l.z);
      dummy.updateMatrix();
      headInst.setMatrixAt(i, dummy.matrix);
    });
    furnishGroup.add(poleInst, headInst);

    const bollardBaseInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.13, 0.15, 0.85, 8),
      this.darkSteelMat,
      bollards.length
    );
    const bollardGlowInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.135, 0.135, 0.24, 8),
      this.warmLedMat,
      bollards.length
    );
    bollards.forEach((b, i) => {
      const y = this.terrain.getHeightAt(b.x, b.z) + this.getUpperParkDeckOffset(b.x, b.z) + 0.08;
      dummy.position.set(b.x, y + 0.42, b.z);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      bollardBaseInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(b.x, y + 0.72, b.z);
      dummy.updateMatrix();
      bollardGlowInst.setMatrixAt(i, dummy.matrix);
    });
    furnishGroup.add(bollardBaseInst, bollardGlowInst);

    // Instanced Granite + Wood Park Benches
    const benchStoneInst = new THREE.InstancedMesh(
      new THREE.BoxGeometry(2.6, 0.42, 0.72),
      this.graniteCurbMat,
      benchPositions.length
    );
    const benchTopInst = new THREE.InstancedMesh(
      new THREE.BoxGeometry(2.48, 0.1, 0.64),
      this.woodDeckMat,
      benchPositions.length
    );
    benchPositions.forEach((b, i) => {
      const y = this.terrain.getHeightAt(b.x, b.z) + this.getUpperParkDeckOffset(b.x, b.z) + 0.08;
      dummy.position.set(b.x, y + 0.21, b.z);
      dummy.rotation.set(0, b.yaw, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      benchStoneInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(b.x, y + 0.46, b.z);
      dummy.updateMatrix();
      benchTopInst.setMatrixAt(i, dummy.matrix);
    });
    furnishGroup.add(benchStoneInst, benchTopInst);

    this.group.add(furnishGroup);
  }

  /**
   * 8. West Dongtan Station Dream-Vision CBD Masterplan (`광역비즈니스콤플렉스 핵심 랜드마크 3대 거점`)
   *  - North 2 Blocks (`동탄치동천로`~`동탄역7길`~`동탄역원흥로`): NVIDIA R&D 센터 (Voyager/Endeavor + AI 체험·홍보관)
   *  - Center CBD Superblock (`동탄역원흥로`~`동탄오산로`~`동탄역2길`): 미래 AI & 반도체 센터 (68F/285m 최고층 + COEX형 컨벤션/판매시설)
   *  - South 2 Blocks (`동탄역2길`~`동탄청계로`): SK hynix R&D 센터 (Apple Park 링 + Google Bay View 캐노피 + HBM 체험·홍보관)
   */
  private buildWestCbdPlazasAndTowers(): void {
    const cbdGroup = new THREE.Group();
    cbdGroup.name = 'DongtanCentralCommercialDistrict';

    // Crisp flamed-granite urban plazas across all 6 road-safe West CBD parcels
    for (const blk of WEST_CBD_PARCELS) {
      const plaza = this.buildTerrainPatch(
        blk.minX,
        blk.maxX,
        blk.minZ,
        blk.maxZ,
        10,
        Math.max(10, Math.round((blk.maxZ - blk.minZ) / 14)),
        () => 0.28,
        this.granitePromenadeMat,
        0.1
      );
      plaza.renderOrder = 2;
      cbdGroup.add(plaza);
    }

    this.buildNvidiaRdCampus(cbdGroup);
    this.buildFutureAiSemiconductorCenter(cbdGroup);
    this.buildSkHynixRdCampus(cbdGroup);

    this.group.add(cbdGroup);
  }

  private addOccupiedBox(minX: number, maxX: number, minZ: number, maxZ: number): void {
    this.cbdOccupiedBoxes.push({ minX, maxX, minZ, maxZ });
  }

  private createSiliconWaferTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d')!;

    const grad = ctx.createRadialGradient(256, 256, 18, 256, 256, 252);
    grad.addColorStop(0, '#ffe89c');
    grad.addColorStop(0.35, '#d4a64a');
    grad.addColorStop(0.65, '#8cb8d8');
    grad.addColorStop(0.88, '#c89238');
    grad.addColorStop(1, '#584830');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 512);

    // Semiconductor die grid pattern
    ctx.strokeStyle = 'rgba(255, 248, 220, 0.58)';
    ctx.lineWidth = 1.5;
    for (let i = 0; i <= 512; i += 24) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, 512);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(512, i);
      ctx.stroke();
    }

    // Subtle sub-die iridescent shimmer squares
    for (let y = 2; y < 512; y += 24) {
      for (let x = 2; x < 512; x += 24) {
        const v = (x * 13 + y * 29) % 5;
        ctx.fillStyle =
          v === 0
            ? 'rgba(110, 220, 255, 0.25)'
            : v === 2
              ? 'rgba(255, 210, 120, 0.25)'
              : 'rgba(255, 130, 90, 0.16)';
        ctx.fillRect(x + 2, y + 2, 18, 18);
      }
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  private createBrandedSignMaterial(
    title: string,
    subtitle: string,
    accentHex: string,
    bgHex = '#141a22'
  ): THREE.MeshStandardMaterial {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = bgHex;
    ctx.fillRect(0, 0, 512, 128);

    ctx.fillStyle = accentHex;
    ctx.fillRect(0, 0, 16, 128);
    ctx.fillRect(0, 118, 512, 10);

    ctx.fillStyle = '#ffffff';
    ctx.font = '800 36px "Noto Sans KR", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(title, 34, 62);

    ctx.fillStyle = '#d4dce6';
    ctx.font = '600 20px "Noto Sans KR", sans-serif';
    ctx.fillText(subtitle, 34, 98);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissiveMap: tex,
      emissive: 0xffffff,
      emissiveIntensity: 0.42,
      roughness: 0.26,
      metalness: 0.15,
    });
    this.nightEmissiveMats.push({
      mat,
      dayIntensity: 0.36,
      nightIntensity: 1.65,
    });
    return mat;
  }

  private createBrandedMediaMaterial(
    headline: string,
    subline: string,
    accentA: string,
    accentB: string,
    bgA: string,
    bgB: string
  ): THREE.MeshStandardMaterial {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;

    const bg = ctx.createLinearGradient(0, 0, 512, 256);
    bg.addColorStop(0, bgA);
    bg.addColorStop(0.5, bgB);
    bg.addColorStop(1, bgA);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 512, 256);

    // Sweeping 3D wave light ribbons
    for (let i = 0; i < 7; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 28 + i * 32);
      ctx.bezierCurveTo(150, 5 + i * 24, 355, 230 - i * 20, 512, 54 + i * 26);
      ctx.strokeStyle = i % 2 === 0 ? accentA : accentB;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 7 - i * 0.5;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    ctx.fillStyle = '#ffffff';
    ctx.font = '800 34px "Noto Sans KR", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(headline, 256, 118);

    ctx.fillStyle = accentA;
    ctx.font = '700 21px "Noto Sans KR", sans-serif';
    ctx.fillText(subline, 256, 160);

    ctx.strokeStyle = accentA;
    ctx.lineWidth = 4;
    ctx.strokeRect(10, 10, 492, 236);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    this.animatedMediaTextures.push(tex);

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissiveMap: tex,
      emissive: 0xffffff,
      emissiveIntensity: 0.68,
      roughness: 0.2,
      metalness: 0.12,
    });
    this.nightEmissiveMats.push({
      mat,
      dayIntensity: 0.62,
      nightIntensity: 1.75,
    });
    return mat;
  }

  private sampleFootprintBaseY(cx: number, cz: number, w: number, d: number): {
    baseY: number;
    foundationDepth: number;
  } {
    const hw = w * 0.5;
    const hd = d * 0.5;
    const ys = [
      this.terrain.getHeightAt(cx - hw, cz - hd),
      this.terrain.getHeightAt(cx + hw, cz - hd),
      this.terrain.getHeightAt(cx - hw, cz + hd),
      this.terrain.getHeightAt(cx + hw, cz + hd),
      this.terrain.getHeightAt(cx, cz),
    ];
    const baseY = Math.max(...ys) + 0.18;
    const minY = Math.min(...ys);
    return { baseY, foundationDepth: Math.max(2.8, baseY - minY + 2.4) };
  }

  /** Creates a sculpted geodesic / faceted triangular skylight space-frame roof (NVIDIA Voyager / Endeavor style) */
  private buildGeodesicFacetedRoof(
    parent: THREE.Group,
    cx: number,
    topY: number,
    cz: number,
    w: number,
    d: number,
    peakH: number,
    accentMat: THREE.Material
  ): void {
    const cols = 6;
    const rows = 5;
    const geom = new THREE.PlaneGeometry(w, d, cols, rows);
    geom.rotateX(-Math.PI / 2);
    const pos = geom.attributes.position as THREE.BufferAttribute;

    for (let i = 0; i < pos.count; i++) {
      const lx = pos.getX(i);
      const lz = pos.getZ(i);
      const u = lx / (w * 0.5); // -1..1
      const v = lz / (d * 0.5); // -1..1
      const env = Math.max(0, 1 - Math.max(Math.abs(u), Math.abs(v)) * 0.92);
      const facetWave =
        Math.abs(Math.sin((u + 1.1) * Math.PI * 1.5)) * 0.55 +
        Math.abs(Math.cos((v + 0.7) * Math.PI * 1.25)) * 0.45;
      pos.setY(i, env * peakH * (0.45 + 0.65 * facetWave));
    }

    const nonIndexed = geom.toNonIndexed();
    nonIndexed.computeVertexNormals();

    const glassRoof = new THREE.Mesh(nonIndexed, this.glassCanopyMat);
    glassRoof.position.set(cx, topY + 0.15, cz);
    glassRoof.castShadow = true;
    parent.add(glassRoof);

    // Crisp faceted brushed-aluminum geodesic wireframe exoskeleton ribs
    const wireGeom = new THREE.WireframeGeometry(nonIndexed);
    const wireMat = new THREE.LineBasicMaterial({ color: 0xe2e8ee });
    const wire = new THREE.LineSegments(wireGeom, wireMat);
    wire.position.set(cx, topY + 0.24, cz);
    parent.add(wire);

    // Sculpted overhanging perimeter fascia + glowing brand accent edge strip
    const fascia = new THREE.Mesh(
      new THREE.BoxGeometry(w + 4.4, 1.35, d + 4.4),
      this.whiteSteelMat
    );
    fascia.position.set(cx, topY - 0.1, cz);
    fascia.castShadow = true;
    parent.add(fascia);

    const glowRim = new THREE.Mesh(
      new THREE.BoxGeometry(w + 4.7, 0.36, d + 4.7),
      accentMat
    );
    glowRim.position.set(cx, topY - 0.72, cz);
    parent.add(glowRim);
  }

  /** Creates a billowing Google Bay View dragonscale-ribbed skylight canopy shell */
  private buildDragonscaleWaveCanopy(
    parent: THREE.Group,
    cx: number,
    topY: number,
    cz: number,
    w: number,
    d: number,
    waveH: number,
    accentMat: THREE.Material
  ): void {
    const geom = new THREE.PlaneGeometry(w + 5, d + 5, 16, 14);
    geom.rotateX(-Math.PI / 2);
    const pos = geom.attributes.position as THREE.BufferAttribute;

    for (let i = 0; i < pos.count; i++) {
      const lx = pos.getX(i);
      const lz = pos.getZ(i);
      const u = lx / ((w + 5) * 0.5);
      const v = lz / ((d + 5) * 0.5);
      const dome = Math.cos(u * Math.PI * 0.48) * Math.cos(v * Math.PI * 0.48);
      const scales = 0.22 * Math.sin(u * Math.PI * 3.0) * Math.cos(v * Math.PI * 2.5);
      pos.setY(i, Math.max(0, dome) * waveH + scales * waveH * 0.35);
    }
    geom.computeVertexNormals();

    const canopy = new THREE.Mesh(geom, this.whiteSteelMat);
    canopy.position.set(cx, topY, cz);
    canopy.castShadow = true;
    canopy.receiveShadow = true;
    parent.add(canopy);

    // Translucent clerestory skylight glass band wrapping underneath the billowing canopy rim
    const clerestory = new THREE.Mesh(
      new THREE.BoxGeometry(w + 1.2, 2.2, d + 1.2),
      this.glassCanopyMat
    );
    clerestory.position.set(cx, topY - 0.9, cz);
    parent.add(clerestory);

    const accentTrim = new THREE.Mesh(
      new THREE.BoxGeometry(w + 5.2, 0.32, d + 5.2),
      accentMat
    );
    accentTrim.position.set(cx, topY - 0.15, cz);
    parent.add(accentTrim);
  }

  /** Builds a sleek enclosed elevated glass skybridge linking two campus parcels cleanly over a cross-road */
  private buildElevatedGlassSkybridge(
    parent: THREE.Group,
    x: number,
    z0: number,
    z1: number,
    clearH: number,
    width: number,
    height: number,
    accentMat: THREE.Material
  ): void {
    const midZ = (z0 + z1) * 0.5;
    const len = Math.abs(z1 - z0);
    const roadY = Math.max(
      this.terrain.getHeightAt(x, z0),
      this.terrain.getHeightAt(x, midZ),
      this.terrain.getHeightAt(x, z1)
    );
    const deckY = roadY + clearH;

    // Sculpted white structural belly slab
    const floorSlab = new THREE.Mesh(
      new THREE.BoxGeometry(width + 0.8, 1.05, len),
      this.whiteSteelMat
    );
    floorSlab.position.set(x, deckY, midZ);
    floorSlab.castShadow = true;
    parent.add(floorSlab);

    // Glowing underside architectural accent ribbon
    const ledRibbon = new THREE.Mesh(
      new THREE.BoxGeometry(width + 1.0, 0.28, len),
      accentMat
    );
    ledRibbon.position.set(x, deckY - 0.58, midZ);
    parent.add(ledRibbon);

    // Full-height clear architectural glass tube
    const glassBody = new THREE.Mesh(
      new THREE.BoxGeometry(width, height, len),
      this.glassCanopyMat
    );
    glassBody.position.set(x, deckY + 0.52 + height * 0.5, midZ);
    parent.add(glassBody);

    // Sleek overhanging roof canopy
    const roofSlab = new THREE.Mesh(
      new THREE.BoxGeometry(width + 1.4, 0.72, len + 1.2),
      this.whiteSteelMat
    );
    roofSlab.position.set(x, deckY + 0.52 + height + 0.36, midZ);
    roofSlab.castShadow = true;
    parent.add(roofSlab);

    // Repeating diagonal white steel structural truss frames
    const ribCount = Math.max(5, Math.round(len / 9));
    for (let i = 0; i <= ribCount; i++) {
      const rz = z0 + (z1 - z0) * (i / ribCount);
      for (const sx of [-1, 1]) {
        const rib = new THREE.Mesh(
          new THREE.BoxGeometry(0.32, height + 1.1, 0.42),
          this.titaniumSilverMat
        );
        rib.position.set(x + sx * (width * 0.5 + 0.12), deckY + 0.52 + height * 0.5, rz);
        rib.rotation.x = i % 2 === 0 ? 0.24 : -0.24;
        parent.add(rib);
      }
    }
  }

  /** Builds a curved cylindrical COEX-style 3D corner LED media billboard */
  private buildCurvedCornerMediaScreen(
    parent: THREE.Group,
    cx: number,
    cy: number,
    cz: number,
    radius: number,
    height: number,
    thetaStart: number,
    thetaLength: number,
    mat: THREE.Material
  ): void {
    const backGeom = new THREE.CylinderGeometry(
      radius - 0.45,
      radius - 0.45,
      height + 1.2,
      20,
      1,
      true,
      thetaStart,
      thetaLength
    );
    const back = new THREE.Mesh(backGeom, this.darkSteelMat);
    back.position.set(cx, cy, cz);
    parent.add(back);

    const screenGeom = new THREE.CylinderGeometry(
      radius,
      radius,
      height,
      24,
      1,
      true,
      thetaStart,
      thetaLength
    );
    const screen = new THREE.Mesh(screenGeom, mat);
    screen.position.set(cx, cy, cz);
    parent.add(screen);

    // Top & bottom brushed titanium frame rings
    for (const dy of [-height * 0.5 - 0.3, height * 0.5 + 0.3]) {
      const trim = new THREE.Mesh(
        new THREE.CylinderGeometry(radius + 0.15, radius + 0.15, 0.55, 24, 1, true, thetaStart, thetaLength),
        this.titaniumSilverMat
      );
      trim.position.set(cx, cy + dy, cz);
      parent.add(trim);
    }
  }

  /**
   * LANDMARK 1: NVIDIA R&D 센터 (North Two Large Blocks: 동탄치동천로 ~ 동탄역7길 ~ 동탄역원흥로)
   * Voyager & Endeavor-inspired faceted triangular skylight campus + angled skybridge + public AI Experience Pavilion
   */
  private buildNvidiaRdCampus(parent: THREE.Group): void {
    const campus = new THREE.Group();
    campus.name = 'NvidiaRdCenterCampus';

    const nvidiaSignMat = this.createBrandedSignMaterial(
      'NVIDIA R&D CENTER',
      '엔비디아 코리아 AI · GPU 연구개발 캠퍼스',
      '#76b900',
      '#121612'
    );
    const nvidiaMediaMat = this.createBrandedMediaMaterial(
      'NVIDIA AI EXPERIENCE',
      'GPU · OMNIVERSE · DIGITAL TWIN SHOWCASE',
      '#76b900',
      '#38bdf8',
      '#0b140d',
      '#16291a'
    );

    const nvidiaCampusMeta: BuildingRecord = {
      id: 900101,
      cx: 797,
      cz: -350,
      baseY: this.terrain.getHeightAt(797, -350),
      height: 38,
      floors: 8,
      kind: 'office',
      brandId: 'prugio',
      name: 'NVIDIA R&D 센터 (Voyager · Endeavor 캠퍼스)',
      dongLabel: '엔비디아 AI·GPU 연구캠퍼스',
      district: '동탄역 광역비즈니스콤플렉스 북측',
      footprint: [
        [724, -498],
        [870, -498],
        [870, -188],
        [724, -188],
      ],
    };

    // --- BLOCK N1: NVIDIA Voyager Sculptural Geodesic Campus (7F / 34m) ---
    {
      const cx = 796;
      const cz = -438;
      const w = 114;
      const d = 88;
      const h = 30;
      this.addOccupiedBox(cx - w * 0.5, cx + w * 0.5, cz - d * 0.5, cz + d * 0.5);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, w, d);

      const n1 = new THREE.Group();
      n1.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 4, foundationDepth, d + 4),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      plinth.receiveShadow = true;
      n1.add(plinth);

      // Double-height clear glass lobby ground floor
      const groundLobby = new THREE.Mesh(
        new THREE.BoxGeometry(w - 5, 7.2, d - 5),
        this.shopfrontMat
      );
      groundLobby.position.y = 3.6;
      n1.add(groundLobby);

      // Chamfered sleek glass campus body (2F–7F)
      const bodyGeom = this.createTowerShaftGeometry(w, h - 6.5, d, true);
      const body = new THREE.Mesh(bodyGeom, this.curtainWallMats.graphiteTeal);
      body.position.y = 6.5 + (h - 6.5) * 0.5;
      body.castShadow = true;
      body.receiveShadow = true;
      n1.add(body);

      // Sweeping cantilevered curved white aluminum solar louvers wrapping floors 2F–6F
      for (const ly of [10.5, 16.5, 22.5, 28.0]) {
        const louverRing = new THREE.Mesh(
          new THREE.BoxGeometry(w + 3.2, 0.95, d + 3.2),
          this.whiteLouverMat
        );
        louverRing.position.y = ly;
        louverRing.castShadow = true;
        n1.add(louverRing);
      }

      // Signature Geodesic Faceted Triangular Skylight Roof + luminous NVIDIA Green rim
      this.buildGeodesicFacetedRoof(n1, 0, h, 0, w, d, 8.5, this.nvidiaGreenMat);

      // Lush rooftop terrace garden pocket on East setback
      const roofGarden = new THREE.Mesh(
        new THREE.BoxGeometry(22, 0.65, 58),
        this.shrubMatB
      );
      roofGarden.position.set(w * 0.36, h + 0.35, 0);
      n1.add(roofGarden);

      // Bold NVIDIA R&D CENTER signage on East (Upper Park) & West (동탄기흥로) facades
      for (const side of [-1, 1]) {
        const sign = new THREE.Mesh(new THREE.PlaneGeometry(34, 8.2), nvidiaSignMat);
        sign.position.set(side * (w * 0.5 + 1.75), h - 3.6, 0);
        sign.rotation.y = side > 0 ? Math.PI * 0.5 : -Math.PI * 0.5;
        n1.add(sign);
      }

      this.registerClickableLandmark(n1, nvidiaCampusMeta);
      campus.add(n1);
    }

    // --- BLOCK N2: NVIDIA Endeavor Main R&D Hall (8F / 38m) ---
    {
      const cx = 774;
      const cz = -268;
      const w = 86;
      const d = 126;
      const h = 34;
      this.addOccupiedBox(cx - w * 0.5, cx + w * 0.5, cz - d * 0.5, cz + d * 0.5);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, w, d);

      const n2 = new THREE.Group();
      n2.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 3.5, foundationDepth, d + 3.5),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      n2.add(plinth);

      // Ground lobby & recessed entry colonnade
      const lobby = new THREE.Mesh(
        new THREE.BoxGeometry(w - 4, 7.6, d - 4),
        this.shopfrontMat
      );
      lobby.position.y = 3.8;
      n2.add(lobby);

      // Sculpted chamfered main hall
      const shaft = new THREE.Mesh(
        this.createTowerShaftGeometry(w, h - 7, d, true),
        this.curtainWallMats.blueSilver
      );
      shaft.position.y = 7 + (h - 7) * 0.5;
      shaft.castShadow = true;
      shaft.receiveShadow = true;
      n2.add(shaft);

      // Sweeping white horizontal architectural louver blades
      for (const ly of [11.5, 17.5, 23.5, 29.5]) {
        const blade = new THREE.Mesh(
          new THREE.BoxGeometry(w + 2.8, 0.9, d + 2.8),
          this.whiteSteelMat
        );
        blade.position.y = ly;
        blade.castShadow = true;
        n2.add(blade);
      }

      // Luminous NVIDIA Green vertical corner architectural fins
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const fin = new THREE.Mesh(
            new THREE.BoxGeometry(0.9, h + 1.5, 0.9),
            this.nvidiaGreenMat
          );
          fin.position.set(sx * (w * 0.44), h * 0.5 + 0.5, sz * (d * 0.46));
          n2.add(fin);
        }
      }

      // Faceted triangular geodesic roof + green courtyard roof garden
      this.buildGeodesicFacetedRoof(n2, 0, h, 0, w, d, 9.5, this.nvidiaGreenMat);

      // Signage facing West (동탄기흥로) & South (동탄역원흥로)
      const signW = new THREE.Mesh(new THREE.PlaneGeometry(38, 8.8), nvidiaSignMat);
      signW.position.set(-w * 0.5 - 1.55, h - 4.2, 0);
      signW.rotation.y = -Math.PI * 0.5;
      n2.add(signW);

      const signS = new THREE.Mesh(new THREE.PlaneGeometry(34, 8.0), nvidiaSignMat);
      signS.position.set(0, h - 4.2, d * 0.5 + 1.55);
      n2.add(signS);

      this.registerClickableLandmark(n2, nvidiaCampusMeta);
      campus.add(n2);
    }

    // --- Iconic Angled Glass Skybridge spanning 동탄역7길 (z = -365) linking N1 & N2 ---
    const nvidiaBridge = new THREE.Group();
    this.buildElevatedGlassSkybridge(nvidiaBridge, 786, -396, -328, 12.2, 9.2, 5.2, this.nvidiaGreenMat);
    this.registerClickableLandmark(nvidiaBridge, nvidiaCampusMeta);
    campus.add(nvidiaBridge);

    // --- Public Experience / Exhibition Pavilion: NVIDIA AI 체험·홍보관 (East Plaza facing Upper Park & 하늘문) ---
    {
      const cx = 843;
      const cz = -268;
      const w = 36;
      const d = 72;
      const h = 13.5;
      this.addOccupiedBox(820, 868, -338, -196);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, w, d);

      const pav = new THREE.Group();
      pav.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 3, foundationDepth, d + 3),
        this.graniteCurbMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      pav.add(plinth);

      // Cantilevered all-glass public showcase hall
      const glassHall = new THREE.Mesh(
        new THREE.BoxGeometry(w - 2, h - 1.6, d - 4),
        this.shopfrontMat
      );
      glassHall.position.y = (h - 1.6) * 0.5;
      glassHall.castShadow = true;
      pav.add(glassHall);

      // Sweeping cantilevered sculptural white aluminum roof deck (+6m east overhang toward Upper Park!)
      const cantRoof = new THREE.Mesh(
        new THREE.BoxGeometry(w + 8, 1.8, d + 6),
        this.whiteSteelMat
      );
      cantRoof.position.set(2.5, h, 0);
      cantRoof.castShadow = true;
      pav.add(cantRoof);

      const roofGlow = new THREE.Mesh(
        new THREE.BoxGeometry(w + 8.3, 0.38, d + 6.3),
        this.nvidiaGreenMat
      );
      roofGlow.position.set(2.5, h - 0.95, 0);
      pav.add(roofGlow);

      // Glowing NVIDIA AI Experience digital media facade facing East (Upper Park & 하늘문!)
      const mediaPanel = new THREE.Mesh(new THREE.PlaneGeometry(46, 9.2), nvidiaMediaMat);
      mediaPanel.position.set(w * 0.5 + 0.6, h * 0.54, 0);
      mediaPanel.rotation.y = Math.PI * 0.5;
      pav.add(mediaPanel);

      // Sunken amphitheater plaza steps on South side of Pavilion (cz = -212)
      for (let s = 0; s < 4; s++) {
        const step = new THREE.Mesh(
          new THREE.BoxGeometry(30 - s * 2.2, 0.42, 2.2),
          s % 2 === 0 ? this.granitePromenadeMat : this.woodDeckMat
        );
        step.position.set(0, 0.25 + s * 0.34, d * 0.5 + 6 + s * 2.3);
        step.receiveShadow = true;
        pav.add(step);
      }

      // Reflecting Pool + Iconic Rotating Luminous Green Crystalline Neural-Prism Public Art Sculpture (North Plaza)
      const poolBasin = new THREE.Mesh(
        new THREE.CylinderGeometry(12.5, 13.5, 1.2, 32),
        this.darkSteelMat
      );
      poolBasin.position.set(0, 0.25, -d * 0.5 - 16);
      pav.add(poolBasin);

      const poolWater = new THREE.Mesh(
        new THREE.CylinderGeometry(11.6, 11.6, 0.14, 32),
        this.coolSkylightLedMat
      );
      poolWater.position.set(0, 0.86, -d * 0.5 - 16);
      pav.add(poolWater);

      const sculpture = new THREE.Group();
      sculpture.position.set(0, 6.2, -d * 0.5 - 16);
      const outerOct = new THREE.Mesh(
        new THREE.OctahedronGeometry(4.4, 0),
        this.glassCanopyMat
      );
      const innerOct = new THREE.Mesh(
        new THREE.OctahedronGeometry(2.5, 0),
        this.nvidiaGreenMat
      );
      const ringA = new THREE.Mesh(
        new THREE.TorusGeometry(5.2, 0.18, 8, 32),
        this.titaniumSilverMat
      );
      ringA.rotation.x = Math.PI * 0.35;
      sculpture.add(outerOct, innerOct, ringA);
      this.rotatingSculptures.push(sculpture);
      pav.add(sculpture);

      this.registerClickableLandmark(pav, {
        id: 900102,
        cx,
        cz,
        baseY,
        height: 15,
        floors: 3,
        kind: 'public',
        brandId: 'prugio',
        name: 'NVIDIA AI 체험·홍보관 (일반 개방 전시관)',
        dongLabel: 'AI Experience Pavilion',
        district: '동탄역 광역비즈니스콤플렉스 북측',
        footprint: [
          [cx - 18, cz - 36],
          [cx + 18, cz - 36],
          [cx + 18, cz + 36],
          [cx - 18, cz + 36],
        ],
      });
      campus.add(pav);
    }

    parent.add(campus);
  }

  /**
   * LANDMARK 2: 미래 AI & 반도체 센터 (Center CBD Superblock: 동탄역원흥로 ~ 동탄오산로 ~ 동탄역2길)
   *  - Tallest Supertall in Dongtan 2 (68F / 285m crystalline diagrid tower) + 42F / 172m AI Hub Tower
   *  - 1F–4F (24m) COEX/KOEX-style Mega Electronics & Semiconductor Convention Center + Luxury Retail + Curved 3D LED Screens
   *  - Block C2 Convention Annex & Tech Galleria linked by elevated glass skybridge over 동탄오산로
   */
  private buildFutureAiSemiconductorCenter(parent: THREE.Group): void {
    const centerGroup = new THREE.Group();
    centerGroup.name = 'FutureAiAndSemiconductorCenter';

    const centerSignMat = this.createBrandedSignMaterial(
      'FUTURE AI & SEMICONDUCTOR',
      '미래 AI · 반도체 센터  |  DONGTAN 68F LANDMARK',
      '#38bdf8',
      '#0c1828'
    );
    const coexMediaMat = this.createBrandedMediaMaterial(
      'FUTURE AI & SEMICONDUCTOR EXPO',
      'DONGTAN KOEX  ·  AI · HBM · 2nm FOUNDRY · ROBOTICS',
      '#38bdf8',
      '#fbbf24',
      '#091426',
      '#14335c'
    );
    const retailMediaMat = this.createBrandedMediaMaterial(
      'DONGTAN TECH GALLERIA',
      '전자 · 반도체 컨벤션 센터 & 플래그십 리테일 몰',
      '#60a5fa',
      '#34d399',
      '#0f172a',
      '#1e3a5f'
    );

    const supertallMeta: BuildingRecord = {
      id: 900201,
      cx: 794,
      cz: -62,
      baseY: this.terrain.getHeightAt(794, -62),
      height: 285,
      floors: 68,
      kind: 'office',
      brandId: 'lotte',
      name: '미래 AI & 반도체 센터 (68F 최고층 랜드마크)',
      dongLabel: '동탄2 최고층 285m 타워',
      district: '동탄역 중심상업지구 핵심블록 (GTX-A 3·4번 출구)',
      footprint: [
        [734, -126],
        [860, -126],
        [860, 2],
        [734, 2],
      ],
    };

    const conventionMeta: BuildingRecord = {
      id: 900202,
      cx: 797,
      cz: 14,
      baseY: this.terrain.getHeightAt(797, 14),
      height: 28,
      floors: 4,
      kind: 'sangga',
      brandId: 'lotte',
      name: '동탄 전자·반도체 컨벤션 센터 & 판매시설 (1F–4F)',
      dongLabel: 'COEX형 대형 전시·리테일 복합몰',
      district: '동탄역 중심상업지구 (GTX-A 3·4번 출구 직결)',
      footprint: [
        [734, -126],
        [860, -126],
        [860, 140],
        [734, 140],
      ],
    };

    // --- 1F–4F (24m) COEX/KOEX Mega Electronics & Semiconductor Convention Center Podium (North + South Wings) ---
    const wings = [
      { cx: 797, cz: -62, w: 126, d: 126, h: 24 }, // North Mega Exhibition Wing (z: -125..+1)
      { cx: 797, cz: 84, w: 126, d: 112, h: 24 },  // South Mega Exhibition Wing (z: +28..+140)
    ];

    const c1BaseY = Math.max(
      this.terrain.getHeightAt(797, -62),
      this.terrain.getHeightAt(797, 14),
      this.terrain.getHeightAt(797, 84)
    ) + 0.2;

    for (const wg of wings) {
      this.addOccupiedBox(wg.cx - wg.w * 0.5, wg.cx + wg.w * 0.5, wg.cz - wg.d * 0.5, wg.cz + wg.d * 0.5);
      const { foundationDepth } = this.sampleFootprintBaseY(wg.cx, wg.cz, wg.w, wg.d);
      const wGroup = new THREE.Group();
      wGroup.position.set(wg.cx, c1BaseY, wg.cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w + 2, foundationDepth, wg.d + 2),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      plinth.receiveShadow = true;
      wGroup.add(plinth);

      // 1F–2F Double-Height Glazed Luxury Retail Storefronts (`판매시설`)
      const retailGlass = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w - 1.2, 10.5, wg.d - 1.2),
        this.shopfrontMat
      );
      retailGlass.position.y = 5.25;
      wGroup.add(retailGlass);

      // Crisp architectural colonnade piers framing 1F–2F storefronts
      for (const sx of [-1, 1]) {
        for (let z = -wg.d * 0.45; z <= wg.d * 0.45; z += 14) {
          const pier = new THREE.Mesh(
            new THREE.BoxGeometry(1.4, 10.8, 1.4),
            this.titaniumSilverMat
          );
          pier.position.set(sx * (wg.w * 0.5 - 0.5), 5.4, z);
          wGroup.add(pier);
        }
      }

      // 3F–4F Convention Exhibition Hall clad in sculptural white architectural louvers & glazed ribbons
      const hallUpper = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w, wg.h - 10.2, wg.d),
        this.whiteLouverMat
      );
      hallUpper.position.y = 10.2 + (wg.h - 10.2) * 0.5;
      hallUpper.castShadow = true;
      hallUpper.receiveShadow = true;
      wGroup.add(hallUpper);

      // Glowing horizontal convention fascia band
      const band = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w + 0.9, 0.55, wg.d + 0.9),
        this.coolSkylightLedMat
      );
      band.position.y = 10.4;
      wGroup.add(band);

      // 4F Rooftop Landscaped Terrace Park (`더테라스` style) + perimeter glass rail
      const terraceTurf = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w - 4, 0.45, wg.d - 4),
        this.shrubMatB
      );
      terraceTurf.position.y = wg.h + 0.22;
      terraceTurf.receiveShadow = true;
      wGroup.add(terraceTurf);

      const terraceRail = new THREE.Mesh(
        new THREE.BoxGeometry(wg.w - 0.6, 1.35, wg.d - 0.6),
        this.glassRailingMat
      );
      terraceRail.position.y = wg.h + 0.8;
      wGroup.add(terraceRail);

      // Sculptural undulating wave-roof skylight canopy crowning the East convention exhibition hall front
      const waveCanopy = new THREE.Mesh(
        new THREE.CylinderGeometry(16, 16, wg.d - 12, 20, 1, true, 0, Math.PI),
        this.glassCanopyMat
      );
      waveCanopy.rotation.x = Math.PI * 0.5;
      waveCanopy.scale.set(0.9, 1.0, 0.38);
      waveCanopy.position.set(wg.w * 0.28, wg.h + 0.4, 0);
      wGroup.add(waveCanopy);

      this.registerClickableLandmark(wGroup, conventionMeta);
      centerGroup.add(wGroup);
    }

    // --- Grand Vaulted Glass Exhibition Atrium & Overhead Sky-Galleria spanning the open Civic Promenade (z: +1..+28) ---
    {
      const atriumGroup = new THREE.Group();
      atriumGroup.position.set(797, c1BaseY, 14.5);

      // Open civic pedestrian passage at 1F (clear height 9m!) with vaulted glass & aluminum wave roof from 9m..29m
      const galleriaFloor = new THREE.Mesh(
        new THREE.BoxGeometry(118, 1.1, 29),
        this.whiteSteelMat
      );
      galleriaFloor.position.y = 9.8;
      galleriaFloor.castShadow = true;
      atriumGroup.add(galleriaFloor);

      const vaultedRoof = new THREE.Mesh(
        new THREE.CylinderGeometry(15.5, 15.5, 128, 22, 1, true, 0, Math.PI),
        this.glassCanopyMat
      );
      vaultedRoof.rotation.z = Math.PI * 0.5;
      vaultedRoof.scale.set(1.0, 1.0, 0.72);
      vaultedRoof.position.y = 22.5;
      atriumGroup.add(vaultedRoof);

      // Sculpted silver arch ribs framing the grand Dongtan Station-facing atrium portal!
      for (let x = -60; x <= 60; x += 12) {
        const arch = new THREE.Mesh(
          new THREE.TorusGeometry(15.5, 0.45, 8, 28, Math.PI),
          this.titaniumSilverMat
        );
        arch.rotation.y = Math.PI * 0.5;
        arch.position.set(x, 22.5, 0);
        arch.scale.set(1.0, 0.72, 1.0);
        atriumGroup.add(arch);
      }

      // Grand backlit East Atrium Portal Signage facing GTX-A 동탄역 Exits 3-4!
      const portalSign = new THREE.Mesh(new THREE.PlaneGeometry(34, 7.6), centerSignMat);
      portalSign.position.set(64.5, 16.5, 0);
      portalSign.rotation.y = Math.PI * 0.5;
      atriumGroup.add(portalSign);

      this.registerClickableLandmark(atriumGroup, conventionMeta);
      centerGroup.add(atriumGroup);
    }

    // --- TWO GIANT COEX-STYLE CURVED CORNER 3D LED MEDIA SCREENS facing Dongtan Station Plaza! ---
    const mediaGroup = new THREE.Group();
    // NE Corner wrapping East + North toward Dongtan Station & Lotte Dept Store
    this.buildCurvedCornerMediaScreen(
      mediaGroup,
      850,
      c1BaseY + 15.5,
      -114,
      12.5,
      14.5,
      Math.PI * 0.5,
      Math.PI * 0.58,
      coexMediaMat
    );
    // SE Corner wrapping East + South toward Dongtan Station Square & Lotte Castle
    this.buildCurvedCornerMediaScreen(
      mediaGroup,
      850,
      c1BaseY + 15.5,
      128,
      12.5,
      14.5,
      -Math.PI * 0.08,
      Math.PI * 0.58,
      coexMediaMat
    );
    this.registerClickableLandmark(mediaGroup, conventionMeta);
    centerGroup.add(mediaGroup);

    // --- TALLEST SUPERTALL LANDMARK IN DONGTAN 2: 미래 AI & 반도체 센터 메인타워 (68F / 285m!) ---
    {
      const tx = 794;
      const tz = -62;
      const tower = new THREE.Group();
      tower.position.set(tx, c1BaseY, tz);

      // 3 tapering crystalline chamfered tiers: 24m -> 126m -> 216m -> 264m + soaring 21m illuminated observatory crown (285m!)
      const tiers = [
        { y0: 24, h: 102, w: 50, d: 50, mat: this.curtainWallMats.blueSilver },
        { y0: 132, h: 84, w: 42, d: 42, mat: this.curtainWallMats.blueSilver },
        { y0: 222, h: 42, w: 34, d: 34, mat: this.curtainWallMats.graphiteTeal },
      ];

      for (const tier of tiers) {
        const shaft = new THREE.Mesh(
          this.createTowerShaftGeometry(tier.w, tier.h, tier.d, true),
          tier.mat
        );
        shaft.position.y = tier.y0 + tier.h * 0.5;
        shaft.castShadow = true;
        shaft.receiveShadow = true;
        tower.add(shaft);

        // Sweeping brushed titanium-silver vertical aerodynamic corner fins
        for (const sx of [-1, 1]) {
          for (const sz of [-1, 1]) {
            const fin = new THREE.Mesh(
              new THREE.BoxGeometry(1.25, tier.h + 4, 1.25),
              this.titaniumSilverMat
            );
            fin.position.set(sx * (tier.w * 0.44), tier.y0 + tier.h * 0.5 + 1.5, sz * (tier.d * 0.44));
            tower.add(fin);
          }
        }

        // Exterior crystalline diagrid structural cross-braces on East & West hero facades
        const bandStep = 24;
        for (let by = tier.y0 + 12; by < tier.y0 + tier.h - 6; by += bandStep) {
          const ring = new THREE.Mesh(
            new THREE.BoxGeometry(tier.w + 0.9, 0.75, tier.d + 0.9),
            this.titaniumSilverMat
          );
          ring.position.y = by;
          tower.add(ring);
        }
      }

      // Dual Illuminated Green Sky-Garden Setbacks (28F @ 126m & 50F @ 216m)
      for (const sg of [
        { y: 126, w: 47, d: 47 },
        { y: 216, w: 39, d: 39 },
      ]) {
        const atrium = new THREE.Mesh(
          new THREE.BoxGeometry(sg.w * 0.78, 6.0, sg.d * 0.78),
          this.shopfrontMat
        );
        atrium.position.y = sg.y + 3.0;
        tower.add(atrium);

        const garden = new THREE.Mesh(
          new THREE.BoxGeometry(sg.w, 1.0, sg.d),
          this.shrubMatB
        );
        garden.position.y = sg.y + 0.5;
        tower.add(garden);

        const halo = new THREE.Mesh(
          new THREE.BoxGeometry(sg.w + 1.0, 0.65, sg.d + 1.0),
          this.coolSkylightLedMat
        );
        halo.position.y = sg.y + 5.7;
        tower.add(halo);
      }

      // Soaring Illuminated Crystalline Architectural Observatory Crown (264m..285m)
      const crownBase = 264;
      const crownGlass = new THREE.Mesh(
        this.createTowerShaftGeometry(30, 17, 30, true),
        this.glassCanopyMat
      );
      crownGlass.position.y = crownBase + 8.5;
      tower.add(crownGlass);

      // Sweeping diagonal titanium blade spire frames rising cleanly to 285m
      for (const sx of [-1, 1]) {
        const blade = new THREE.Mesh(
          new THREE.BoxGeometry(1.8, 22, 32),
          this.titaniumSilverMat
        );
        blade.position.set(sx * 15.2, crownBase + 10.5, 0);
        blade.rotation.z = sx * -0.06;
        blade.castShadow = true;
        tower.add(blade);

        const ledEdge = new THREE.Mesh(
          new THREE.BoxGeometry(0.65, 22.4, 0.85),
          this.coolSkylightLedMat
        );
        ledEdge.position.set(sx * 15.6, crownBase + 10.8, 15.6);
        tower.add(ledEdge);
      }

      // Glowing observatory halo ring at 281m
      const obsRing = new THREE.Mesh(
        new THREE.BoxGeometry(33, 0.9, 33),
        this.warmLedMat
      );
      obsRing.position.y = 281;
      tower.add(obsRing);

      // Prominent Crown Signage on East (Dongtan Station) & West (동탄기흥로)
      for (const side of [-1, 1]) {
        const crownSign = new THREE.Mesh(new THREE.PlaneGeometry(26, 6.2), centerSignMat);
        crownSign.position.set(side * 17.5, 256, 0);
        crownSign.rotation.y = side > 0 ? Math.PI * 0.5 : -Math.PI * 0.5;
        tower.add(crownSign);
      }

      // Twin Red Aviation Beacons at 285m peak
      const beaconMat = new THREE.MeshStandardMaterial({
        color: 0xff2b2b,
        emissive: 0xff1e1e,
        emissiveIntensity: 1.8,
      });
      this.aviationBeacons.push(beaconMat);
      for (const sz of [-10, 10]) {
        const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.28, 7, 6), this.darkSteelMat);
        mast.position.set(0, 284, sz);
        tower.add(mast);
        const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.68, 8, 8), beaconMat);
        bulb.position.set(0, 287.8, sz);
        tower.add(bulb);
      }

      this.registerClickableLandmark(tower, supertallMeta);
      centerGroup.add(tower);
    }

    // --- Harmonious Secondary AI Innovation Hub Tower (42F / 172m) on South Convention Wing ---
    {
      const sx = 794;
      const sz = 84;
      const hub = new THREE.Group();
      hub.position.set(sx, c1BaseY, sz);

      const lower = new THREE.Mesh(
        this.createTowerShaftGeometry(38, 76, 38, true),
        this.curtainWallMats.graphiteTeal
      );
      lower.position.y = 24 + 38;
      lower.castShadow = true;
      hub.add(lower);

      // Mid-height Sky-Garden (100m..105m)
      const sgDeck = new THREE.Mesh(new THREE.BoxGeometry(36, 1.0, 36), this.shrubMatB);
      sgDeck.position.y = 100.5;
      hub.add(sgDeck);
      const sgCore = new THREE.Mesh(new THREE.BoxGeometry(28, 5.0, 28), this.shopfrontMat);
      sgCore.position.y = 102.5;
      hub.add(sgCore);
      const sgLed = new THREE.Mesh(new THREE.BoxGeometry(37, 0.55, 37), this.warmLedMat);
      sgLed.position.y = 104.8;
      hub.add(sgLed);

      const upper = new THREE.Mesh(
        this.createTowerShaftGeometry(33, 55, 33, true),
        this.curtainWallMats.champagneSilver
      );
      upper.position.y = 105 + 27.5;
      upper.castShadow = true;
      hub.add(upper);

      // Slanted crystalline crown rising to 172m
      const crown = new THREE.Mesh(
        this.createTowerShaftGeometry(31, 13, 31, true),
        this.curtainWallMats.blueSilver
      );
      crown.position.y = 165;
      crown.rotation.z = -0.16;
      hub.add(crown);
      const crownLed = new THREE.Mesh(new THREE.BoxGeometry(32.5, 0.6, 32.5), this.coolSkylightLedMat);
      crownLed.position.y = 171.5;
      crownLed.rotation.z = -0.16;
      hub.add(crownLed);

      this.registerClickableLandmark(hub, {
        id: 900203,
        cx: sx,
        cz: sz,
        baseY: c1BaseY,
        height: 172,
        floors: 42,
        kind: 'office',
        brandId: 'lotte',
        name: '미래 AI & 반도체 이노베이션 허브 타워 (42F)',
        dongLabel: 'AI·반도체 연구·오피스 동',
        district: '동탄역 중심상업지구',
        footprint: [
          [sx - 19, sz - 19],
          [sx + 19, sz - 19],
          [sx + 19, sz + 19],
          [sx - 19, sz + 19],
        ],
      });
      centerGroup.add(hub);
    }

    // --- BLOCK C2: 미래 반도체 컨벤션 별관 & 테크 갤러리아 (4F / 22m, z: +194..+326) + Skybridge over 동탄오산로 ---
    {
      const cx = 796;
      const cz = 260;
      const w = 120;
      const d = 108;
      const h = 21;
      this.addOccupiedBox(cx - w * 0.5, cx + w * 0.5, cz - d * 0.5, cz + d * 0.5);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, w, d);

      const c2 = new THREE.Group();
      c2.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 2, foundationDepth, d + 2),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      c2.add(plinth);

      const retail = new THREE.Mesh(new THREE.BoxGeometry(w - 1.5, 9.5, d - 1.5), this.shopfrontMat);
      retail.position.y = 4.75;
      c2.add(retail);

      const upper = new THREE.Mesh(new THREE.BoxGeometry(w, h - 9.2, d), this.whiteLouverMat);
      upper.position.y = 9.2 + (h - 9.2) * 0.5;
      upper.castShadow = true;
      upper.receiveShadow = true;
      c2.add(upper);

      // Wave roof skylight pavilion + terraced rooftop sky-garden
      this.buildDragonscaleWaveCanopy(c2, 0, h + 0.5, 0, w - 8, d - 12, 6.2, this.coolSkylightLedMat);

      const garden = new THREE.Mesh(new THREE.BoxGeometry(w - 4, 0.4, d - 4), this.shrubMatB);
      garden.position.y = h + 0.2;
      c2.add(garden);

      // Corner Curved 3D Media Screen overlooking 오키드 브릿지 & 난초전망대!
      this.buildCurvedCornerMediaScreen(
        c2,
        w * 0.5 - 9,
        13.5,
        -d * 0.5 + 9,
        11.2,
        11.5,
        Math.PI * 0.5,
        Math.PI * 0.55,
        retailMediaMat
      );

      this.registerClickableLandmark(c2, {
        id: 900204,
        cx,
        cz,
        baseY,
        height: 27,
        floors: 4,
        kind: 'sangga',
        brandId: 'lotte',
        name: '미래 반도체 컨벤션 별관 & 테크 갤러리아',
        dongLabel: '전시·컨벤션 별관 · 리테일 몰',
        district: '동탄역 중심상업지구 남측 (오키드 브릿지 인근)',
        footprint: [
          [cx - 60, cz - 54],
          [cx + 60, cz - 54],
          [cx + 60, cz + 54],
          [cx - 60, cz + 54],
        ],
      });
      centerGroup.add(c2);

      // Enclosed Glass Convention Skybridge cleanly spanning 동탄오산로 (z = +173) linking C1 & C2
      const convBridge = new THREE.Group();
      this.buildElevatedGlassSkybridge(convBridge, 804, 138, 208, 10.8, 10.5, 5.4, this.coolSkylightLedMat);
      this.registerClickableLandmark(convBridge, conventionMeta);
      centerGroup.add(convBridge);
    }

    parent.add(centerGroup);
  }

  /**
   * LANDMARK 3: SK hynix R&D 센터 (South Two Large Blocks: 동탄역2길 ~ 동탄청계로)
   *  - Block S1: Apple Park–inspired 96m Curvilinear Glass Ring + Lush Central Courtyard + Public HBM Experience Hall & Golden Silicon Wafer Sculpture
   *  - Block S2: Google Bay View–inspired Undulating Dragonscale Canopy R&D Campus
   *  - Elevated Curved Glass Skybridge linking S1 & S2
   */
  private buildSkHynixRdCampus(parent: THREE.Group): void {
    const hynixGroup = new THREE.Group();
    hynixGroup.name = 'SkHynixRdCenterCampus';

    const hynixSignMat = this.createBrandedSignMaterial(
      'SK hynix R&D CENTER',
      'SK하이닉스 HBM · 차세대 반도체 연구개발 캠퍼스',
      '#ea002c',
      '#181214'
    );
    const hynixMediaMat = this.createBrandedMediaMaterial(
      'SK hynix HBM EXPERIENCE',
      'AI MEMORY · HBM4 · NEXT-GEN SEMICONDUCTOR HALL',
      '#f47725',
      '#ea002c',
      '#1a0d12',
      '#36151c'
    );

    const hynixCampusMeta: BuildingRecord = {
      id: 900301,
      cx: 794,
      cz: 485,
      baseY: this.terrain.getHeightAt(794, 485),
      height: 36,
      floors: 8,
      kind: 'office',
      brandId: 'hillstate',
      name: 'SK hynix R&D 센터 (HBM 반도체 연구캠퍼스)',
      dongLabel: '링 파빌리온 · 베이뷰 캠퍼스',
      district: '동탄역 광역비즈니스콤플렉스 남측',
      footprint: [
        [724, 358],
        [868, 358],
        [868, 612],
        [724, 612],
      ],
    };

    // --- BLOCK S1: Apple Park–Inspired Iconic Curvilinear Glass Ring (7F / 31m) ---
    {
      const cx = 778;
      const cz = 417;
      const outerR = 47;
      const innerR = 23;
      const ringH = 29;
      this.addOccupiedBox(cx - outerR - 3, cx + outerR + 3, cz - outerR - 3, cz + outerR + 3);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, outerR * 2, outerR * 2);

      const ringRoot = new THREE.Group();
      ringRoot.position.set(cx, baseY, cz);

      // Solid circular foundation skirt reaching cleanly into sloped terrain
      const baseRingShape = new THREE.Shape();
      baseRingShape.absarc(0, 0, outerR + 2.5, 0, Math.PI * 2, false);
      const plinth = new THREE.Mesh(
        new THREE.CylinderGeometry(outerR + 2.5, outerR + 3.2, foundationDepth, 48),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      plinth.receiveShadow = true;
      ringRoot.add(plinth);

      // True hollow toroidal ring extruded with inner central courtyard hole!
      const ringShape = new THREE.Shape();
      ringShape.absarc(0, 0, outerR, 0, Math.PI * 2, false);
      const hole = new THREE.Path();
      hole.absarc(0, 0, innerR, 0, Math.PI * 2, true);
      ringShape.holes.push(hole);

      const ringBodyGeom = new THREE.ExtrudeGeometry(ringShape, {
        depth: ringH,
        bevelEnabled: false,
        curveSegments: 48,
      });
      ringBodyGeom.rotateX(-Math.PI / 2);

      // Clean cylindrical UV mapping around the glass ring
      const pos = ringBodyGeom.attributes.position as THREE.BufferAttribute;
      const uv = ringBodyGeom.attributes.uv as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i++) {
        const angle = Math.atan2(pos.getZ(i), pos.getX(i));
        uv.setXY(i, (angle / (Math.PI * 2)) * 18.0, pos.getY(i) / 28.0);
      }

      const ringMesh = new THREE.Mesh(ringBodyGeom, this.curtainWallMats.champagneSilver);
      ringMesh.castShadow = true;
      ringMesh.receiveShadow = true;
      ringRoot.add(ringMesh);

      // 4 Iconic Apple-Park Horizontal Cantilevered Bright White/Silver Solar-Shading Louver Fins
      const finShape = new THREE.Shape();
      finShape.absarc(0, 0, outerR + 3.4, 0, Math.PI * 2, false);
      const finHole = new THREE.Path();
      finHole.absarc(0, 0, innerR - 2.2, 0, Math.PI * 2, true);
      finShape.holes.push(finHole);

      const finGeom = new THREE.ExtrudeGeometry(finShape, {
        depth: 0.72,
        bevelEnabled: false,
        curveSegments: 48,
      });
      finGeom.rotateX(-Math.PI / 2);

      for (const fy of [6.5, 13.5, 20.5, 28.6]) {
        const fin = new THREE.Mesh(finGeom, this.whiteSteelMat);
        fin.position.y = fy;
        fin.castShadow = true;
        fin.receiveShadow = true;
        ringRoot.add(fin);
      }

      // Luminous SK Red (#ea002c) & SK Orange (#f47725) signature architectural ring accents
      const redRibbon = new THREE.Mesh(
        new THREE.TorusGeometry(outerR + 3.45, 0.24, 8, 64),
        this.skRedMat
      );
      redRibbon.rotation.x = Math.PI / 2;
      redRibbon.position.y = 28.9;
      ringRoot.add(redRibbon);

      const orangeRibbon = new THREE.Mesh(
        new THREE.TorusGeometry(outerR + 3.45, 0.18, 8, 64),
        this.skOrangeMat
      );
      orangeRibbon.rotation.x = Math.PI / 2;
      orangeRibbon.position.y = 6.8;
      ringRoot.add(orangeRibbon);

      // Lush Central Courtyard Oasis inside the Ring (emerald lawn + circular reflecting water mirror!)
      const courtLawn = new THREE.Mesh(
        new THREE.CylinderGeometry(innerR + 0.5, innerR + 0.5, 0.5, 36),
        this.lawnMat
      );
      courtLawn.position.y = 0.25;
      courtLawn.receiveShadow = true;
      ringRoot.add(courtLawn);

      const courtBasin = new THREE.Mesh(
        new THREE.CylinderGeometry(9.5, 10.2, 0.75, 28),
        this.darkSteelMat
      );
      courtBasin.position.y = 0.45;
      ringRoot.add(courtBasin);

      const courtWater = new THREE.Mesh(
        new THREE.CylinderGeometry(8.8, 8.8, 0.12, 28),
        this.coolSkylightLedMat
      );
      courtWater.position.y = 0.85;
      ringRoot.add(courtWater);

      // Bold SK hynix R&D CENTER signage facing West (동탄기흥로)
      const signW = new THREE.Mesh(new THREE.PlaneGeometry(32, 7.8), hynixSignMat);
      signW.position.set(-outerR - 3.6, 24.5, 0);
      signW.rotation.y = -Math.PI * 0.5;
      ringRoot.add(signW);

      this.registerClickableLandmark(ringRoot, hynixCampusMeta);
      hynixGroup.add(ringRoot);
    }

    // --- Public Experience Hall: SK hynix HBM & Future Tech Experience Hall + Golden Silicon Wafer Sculpture ---
    {
      const cx = 847;
      const cz = 428;
      const w = 30;
      const d = 66;
      const h = 13;
      this.addOccupiedBox(828, 868, 362, 472);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, w, d);

      const hall = new THREE.Group();
      hall.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 2.5, foundationDepth, d + 2.5),
        this.graniteCurbMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      hall.add(plinth);

      // Cantilevered all-glass curved-edge public tech exhibition pavilion
      const glassPav = new THREE.Mesh(
        this.createTowerShaftGeometry(w - 2, h - 1.5, d - 4, true),
        this.shopfrontMat
      );
      glassPav.position.y = (h - 1.5) * 0.5;
      glassPav.castShadow = true;
      hall.add(glassPav);

      // Sweeping cantilevered white architectural wing roof + SK Orange/Red fascia rim
      const wingRoof = new THREE.Mesh(
        new THREE.BoxGeometry(w + 7, 1.6, d + 6),
        this.whiteSteelMat
      );
      wingRoof.position.set(2.2, h, 0);
      wingRoof.castShadow = true;
      hall.add(wingRoof);

      const wingAccent = new THREE.Mesh(
        new THREE.BoxGeometry(w + 7.4, 0.34, d + 6.4),
        this.skOrangeMat
      );
      wingAccent.position.set(2.2, h - 0.85, 0);
      hall.add(wingAccent);

      // Glowing SK hynix HBM digital showcase media screen facing East onto Upper Park!
      const media = new THREE.Mesh(new THREE.PlaneGeometry(42, 8.6), hynixMediaMat);
      media.position.set(w * 0.5 + 0.65, h * 0.54, 0);
      media.rotation.y = Math.PI * 0.5;
      hall.add(media);

      // Iconic Gleaming Golden/Iridescent Silicon Wafer Sculpture (`실리콘 웨이퍼 조형물`, 10.5m diameter!)
      const waferZ = -d * 0.5 - 16;
      const waferPool = new THREE.Mesh(
        new THREE.CylinderGeometry(11.2, 12.0, 1.1, 32),
        this.darkSteelMat
      );
      waferPool.position.set(0, 0.25, waferZ);
      hall.add(waferPool);

      const waferWater = new THREE.Mesh(
        new THREE.CylinderGeometry(10.4, 10.4, 0.14, 32),
        this.coolSkylightLedMat
      );
      waferWater.position.set(0, 0.84, waferZ);
      hall.add(waferWater);

      // Tilted gleaming 10.5m semiconductor wafer disc with titanium support cradle
      const waferPedestal = new THREE.Mesh(
        new THREE.CylinderGeometry(1.4, 2.2, 4.2, 16),
        this.titaniumSilverMat
      );
      waferPedestal.position.set(0, 2.6, waferZ);
      hall.add(waferPedestal);

      const waferSpin = new THREE.Group();
      waferSpin.position.set(0, 7.6, waferZ);
      const waferDisc = new THREE.Mesh(
        new THREE.CylinderGeometry(5.3, 5.3, 0.38, 48),
        this.waferGoldMat
      );
      waferDisc.rotation.z = Math.PI * 0.36;
      waferDisc.castShadow = true;
      const waferRim = new THREE.Mesh(
        new THREE.TorusGeometry(5.35, 0.2, 10, 48),
        this.skOrangeMat
      );
      waferRim.rotation.y = Math.PI * 0.5;
      waferRim.rotation.x = Math.PI * 0.14;
      waferSpin.add(waferDisc, waferRim);
      this.rotatingSculptures.push(waferSpin);
      hall.add(waferSpin);

      this.registerClickableLandmark(hall, {
        id: 900302,
        cx,
        cz,
        baseY,
        height: 15,
        floors: 3,
        kind: 'public',
        brandId: 'hillstate',
        name: 'SK hynix HBM 체험·홍보관 (일반 개방 전시관)',
        dongLabel: 'HBM & Future Tech Hall',
        district: '동탄역 광역비즈니스콤플렉스 남측',
        footprint: [
          [cx - 15, cz - 33],
          [cx + 15, cz - 33],
          [cx + 15, cz + 33],
          [cx - 15, cz + 33],
        ],
      });
      hynixGroup.add(hall);
    }

    // --- BLOCK S2: Google Bay View–Inspired Undulating Dragonscale Canopy R&D Campus (7–8F / 36m) ---
    {
      const cx = 796;
      const cz = 552;
      const totalW = 122;
      const totalD = 94;
      this.addOccupiedBox(cx - totalW * 0.5, cx + totalW * 0.5, cz - totalD * 0.5, cz + totalD * 0.5);
      const { baseY, foundationDepth } = this.sampleFootprintBaseY(cx, cz, totalW, totalD);

      const s2 = new THREE.Group();
      s2.position.set(cx, baseY, cz);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(totalW + 3, foundationDepth, totalD + 3),
        this.limestoneMat
      );
      plinth.position.y = -foundationDepth * 0.5;
      plinth.receiveShadow = true;
      s2.add(plinth);

      // 3 Interconnected Sculptural Billowing Canopy Pavilions (Google Bay View style!)
      const bays = [
        { ox: -36, oz: -6, w: 48, d: 78, h: 28, waveH: 7.5, accent: this.skRedMat },
        { ox: 0, oz: 6, w: 50, d: 82, h: 31, waveH: 8.8, accent: this.skOrangeMat },
        { ox: 36, oz: -6, w: 48, d: 78, h: 28, waveH: 7.5, accent: this.skRedMat },
      ];

      for (const b of bays) {
        const lobby = new THREE.Mesh(
          new THREE.BoxGeometry(b.w - 3, 7.2, b.d - 3),
          this.shopfrontMat
        );
        lobby.position.set(b.ox, 3.6, b.oz);
        s2.add(lobby);

        const body = new THREE.Mesh(
          this.createTowerShaftGeometry(b.w, b.h - 6.8, b.d, true),
          this.curtainWallMats.champagneSilver
        );
        body.position.set(b.ox, 6.8 + (b.h - 6.8) * 0.5, b.oz);
        body.castShadow = true;
        body.receiveShadow = true;
        s2.add(body);

        // Horizontal bright white solar louver bands
        for (const ly of [12, 19, 25.5]) {
          const band = new THREE.Mesh(
            new THREE.BoxGeometry(b.w + 2.4, 0.85, b.d + 2.4),
            this.whiteSteelMat
          );
          band.position.set(b.ox, ly, b.oz);
          s2.add(band);
        }

        // Billowing Dragonscale Canopy Roof Shell
        this.buildDragonscaleWaveCanopy(s2, b.ox, b.h, b.oz, b.w, b.d, b.waveH, b.accent);
      }

      // SK hynix Signage on East (Upper Park) & South (동탄청계로)
      const signE = new THREE.Mesh(new THREE.PlaneGeometry(34, 8.0), hynixSignMat);
      signE.position.set(totalW * 0.5 + 1.5, 22, -6);
      signE.rotation.y = Math.PI * 0.5;
      s2.add(signE);

      const signS = new THREE.Mesh(new THREE.PlaneGeometry(38, 8.4), hynixSignMat);
      signS.position.set(0, 24, totalD * 0.5 + 2.2);
      s2.add(signS);

      this.registerClickableLandmark(s2, hynixCampusMeta);
      hynixGroup.add(s2);
    }

    // --- Elevated Curved Glass Skybridge uniting S1 (Ring) & S2 (Bay View Canopy) across z = +484 ---
    const hynixBridge = new THREE.Group();
    this.buildElevatedGlassSkybridge(hynixBridge, 786, 462, 512, 11.4, 9.4, 5.2, this.skOrangeMat);
    this.registerClickableLandmark(hynixBridge, hynixCampusMeta);
    hynixGroup.add(hynixBridge);

    parent.add(hynixGroup);
  }

  /** Creates either a sleek rectilinear box or a chamfered octagonal prism with proper UV tiling */
  private createTowerShaftGeometry(
    w: number,
    h: number,
    d: number,
    chamfered: boolean
  ): THREE.BufferGeometry {
    if (!chamfered) {
      const geom = new THREE.BoxGeometry(w, h, d);
      this.scaleBoxUVs(geom, w, h, d);
      return geom;
    }

    const hw = w * 0.5;
    const hd = d * 0.5;
    const c = Math.min(w, d) * 0.16;
    const shape = new THREE.Shape();
    shape.moveTo(-hw + c, -hd);
    shape.lineTo(hw - c, -hd);
    shape.lineTo(hw, -hd + c);
    shape.lineTo(hw, hd - c);
    shape.lineTo(hw - c, hd);
    shape.lineTo(-hw + c, hd);
    shape.lineTo(-hw, hd - c);
    shape.lineTo(-hw, -hd + c);
    shape.closePath();

    const geom = new THREE.ExtrudeGeometry(shape, {
      depth: h,
      bevelEnabled: false,
      curveSegments: 1,
    });
    geom.rotateX(-Math.PI / 2);
    geom.translate(0, -h * 0.5, 0);

    // Scale UVs cleanly so curtain-wall floor height is ~3.8m per floor
    const uv = geom.attributes.uv as THREE.BufferAttribute;
    const pos = geom.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const px = pos.getX(i);
      const py = pos.getY(i);
      const pz = pos.getZ(i);
      uv.setXY(i, (px + pz) / 22.0, (py + h * 0.5) / 30.4);
    }
    return geom;
  }

  private scaleBoxUVs(geom: THREE.BoxGeometry, w: number, h: number, d: number): void {
    const uv = geom.attributes.uv as THREE.BufferAttribute;
    const norm = geom.attributes.normal as THREE.BufferAttribute;
    for (let i = 0; i < uv.count; i++) {
      const nx = Math.abs(norm.getX(i));
      const ny = Math.abs(norm.getY(i));
      const u = uv.getX(i);
      const v = uv.getY(i);
      if (ny > 0.5) {
        uv.setXY(i, u * (w / 24), v * (d / 24));
      } else if (nx > 0.5) {
        uv.setXY(i, u * (d / 22), v * (h / 30.4));
      } else {
        uv.setXY(i, u * (w / 22), v * (h / 30.4));
      }
    }
  }

  private isInsideAnyCbdPodium(x: number, z: number, margin = 3.5): boolean {
    for (const b of this.cbdOccupiedBoxes) {
      if (
        x >= b.minX - margin &&
        x <= b.maxX + margin &&
        z >= b.minZ - margin &&
        z <= b.maxZ + margin
      ) {
        return true;
      }
    }
    return false;
  }

  /**
   * 9. Curated Masterplan Botanical Tree Placements across all 5 Upper Park Zones & West CBD Campuses
   * Species match HighQualityTrees: 0=Zelkova, 1=Korean Red Pine, 2=Ginkgo, 3=Cherry Blossom, 4=Maple, 5=Metasequoia
   */
  private generateMasterplanTrees(): void {
    const addTree = (x: number, z: number, species: number, scale = 1.0, bypassCbdCheck = false) => {
      if (!bypassCbdCheck && this.isInsideAnyCbdPodium(x, z, 4.5)) return;
      const deckYOffset = this.getUpperParkDeckOffset(x, z);
      this.masterplanTrees.push({
        x,
        z,
        species,
        scale,
        y: this.terrain.getHeightAt(x, z) + deckYOffset,
      });
    };

    const seeded = (seed: number) => {
      const v = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
      return v - Math.floor(v);
    };

    // Zone 1 (z: -500..-376): 소나무숲 & 단풍나무숲 (Sculpted Korean Red Pines + Maples)
    for (let z = -494; z <= -382; z += 13) {
      const promX = 930 + Math.sin(z * 0.018) * 14.5;
      for (const offset of [-32, -16, 16, 32]) {
        const tx = promX + offset;
        if (tx < 884 || tx > 974) continue;
        const r = seeded(tx * 1.3 + z * 2.1);
        const sp = r < 0.62 ? 1 : 4; // Pine & Maple
        addTree(tx + (r - 0.5) * 3.5, z + (r - 0.5) * 3.5, sp, 0.95 + r * 0.42);
      }
    }

    // Zone 2 (z: -350..-178): 봄꽃정원 & 하늘문 (Cherry Blossom groves framing 하늘문)
    for (let z = -346; z <= -180; z += 14) {
      if (Math.abs(z - -248) < 23) continue; // Keep 하늘문 ceremonial plaza open!
      const promX = 930 + Math.sin(z * 0.018) * 14.5;
      for (const offset of [-30, -14, 14, 30]) {
        const tx = promX + offset;
        if (tx < 884 || tx > 974) continue;
        const r = seeded(tx * 2.7 + z * 1.7);
        const sp = r < 0.68 ? 3 : 0; // Cherry Blossom & Zelkova
        addTree(tx + (r - 0.5) * 3.0, z + (r - 0.5) * 3.0, sp, 0.9 + r * 0.36);
      }
    }

    // Zone 3 (z: -136..+154): Central Station Square perimeter sculptural Zelkova & Pine avenues
    for (let z = -132; z <= 148; z += 18) {
      const r = seeded(z * 3.1);
      addTree(884.5, z, z % 36 === 0 ? 1 : 0, 1.05 + r * 0.3);
      if (z <= -64 || z >= 104) {
        addTree(944, z, r < 0.5 ? 1 : 0, 1.0 + r * 0.28);
        addTree(974, z, 2, 0.95 + r * 0.25);
      }
    }

    // Zone 4 (z: +194..+328): Orchid Bridge & Observatory (Cherry Blossoms, Maples & Pines)
    for (let z = 198; z <= 324; z += 14) {
      if (Math.hypot(918 - 918, z - 278) < 22) continue;
      for (const tx of [887, 898, 944, 960, 972]) {
        const r = seeded(tx * 1.9 + z * 2.3);
        const sp = r < 0.45 ? 3 : r < 0.8 ? 4 : 1;
        addTree(tx + (r - 0.5) * 2.8, z + (r - 0.5) * 2.8, sp, 0.92 + r * 0.38);
      }
    }

    // Zone 5 (z: +358..+608): 단풍정원 & 보타닉 에비뉴 (Double-row Ginkgo, Maple & Metasequoia Avenue!)
    for (let z = 362; z <= 604; z += 14) {
      const promX = 930 + Math.sin(z * 0.018) * 14.5;
      for (const offset of [-32, -14, 14, 32]) {
        const tx = promX + offset;
        if (tx < 884 || tx > 974) continue;
        const r = seeded(tx * 2.1 + z * 1.3);
        const sp = Math.abs(offset) < 16 ? 2 : r < 0.55 ? 4 : 5;
        addTree(tx, z, sp, 1.0 + r * 0.4);
      }
    }

    // West CBD Perimeter Boulevard Trees + Lush Campus Courtyards (strictly clear of buildings!)
    for (const blk of WEST_CBD_PARCELS) {
      // Western boulevard edge along 동탄기흥로
      for (let z = blk.minZ + 12; z <= blk.maxZ - 12; z += 22) {
        addTree(blk.minX + 3.5, z, 2, 0.95);
        addTree(blk.maxX - 3.5, z, 0, 0.92);
      }
      // Open landscaped greenway between SK hynix Ring & Bay View Canopy (z ≈ 484)
      if (blk.id === 'sk_hynix_ring') {
        for (let x = 734; x <= 860; x += 18) {
          if (Math.abs(x - 786) < 12) continue; // Keep skybridge clear
          addTree(x, 484, x % 36 === 0 ? 4 : 1, 0.95);
        }
      }
    }

    // Lush Korean Pines & Maples planted INSIDE the SK hynix Apple-Park Ring Central Courtyard!
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2;
      const r = 15.5;
      addTree(778 + Math.cos(a) * r, 417 + Math.sin(a) * r, i % 2 === 0 ? 1 : 4, 0.92, true);
    }
  }
}
