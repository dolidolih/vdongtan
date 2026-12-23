/// <reference types="vite/client" />
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import type { WorldDataset } from './types/world';
import { TerrainSystem } from './world/TerrainSampler';
import { RoadAndWaterBuilder } from './world/RoadAndWaterBuilder';
import { DanjiLandscapeBuilder } from './world/DanjiLandscapeBuilder';
import { HighQualityTrees } from './world/HighQualityTrees';
import { TerrainGrasslandSystem } from './world/TerrainGrasslandSystem';
import {
  DongtanStationMasterplanBuilder,
  DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES,
} from './world/DongtanStationMasterplanBuilder';
import { CityArchitectureBuilder } from './world/CityArchitectureBuilder';
import { AmbientTrafficSystem } from './world/AmbientTrafficSystem';
import { DongtanTramSystem } from './world/DongtanTramSystem';
import { SkyAndLightingSystem } from './world/SkyAndLightingSystem';
import { DistanceBlurPass } from './world/DistanceBlurPass';
import { StreamingPhysicsWorld } from './physics/StreamingPhysicsWorld';
import { LocomotionManager, detectMobileDevice } from './controllers/LocomotionManager';
import { HudController } from './ui/HudController';

function setLoadingProgress(pct: number, text: string): void {
  const bar = document.getElementById('loading-bar');
  const status = document.getElementById('loading-status');
  if (bar) bar.style.width = `${pct}%`;
  if (status) status.textContent = text;
}

function isExcludedByMasterplan(cx: number, cz: number): boolean {
  for (const box of DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES) {
    if (cx >= box.minX && cx <= box.maxX && cz >= box.minZ && cz <= box.maxZ) {
      return true;
    }
  }
  return false;
}

function applyMaxAnisotropy(scene: THREE.Scene, maxAniso: number): void {
  const visited = new Set<THREE.Texture>();
  const bump = (tex: THREE.Texture | null | undefined) => {
    if (!tex || visited.has(tex)) return;
    visited.add(tex);
    if (tex.anisotropy < maxAniso) {
      tex.anisotropy = maxAniso;
      tex.needsUpdate = true;
    }
  };
  scene.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of mats) {
      if (!m) continue;
      const std = m as THREE.MeshStandardMaterial;
      bump(std.map);
      bump(std.normalMap);
      bump(std.roughnessMap);
      bump(std.emissiveMap);
      bump(std.bumpMap);
    }
  });
}

function computeAdaptivePixelRatio(isMobile: boolean): number {
  const vw = Math.max(1, window.innerWidth);
  const vh = Math.max(1, window.innerHeight);
  const budget = isMobile ? 1_850_000 : 3_600_000;
  return Math.min(window.devicePixelRatio || 1, 2.0, Math.sqrt(budget / (vw * vh)));
}

function createComposerTarget(width: number, height: number): THREE.WebGLRenderTarget {
  const safeW = Math.max(64, width);
  const safeH = Math.max(64, height);
  const depthTex = new THREE.DepthTexture(safeW, safeH, THREE.UnsignedIntType);
  depthTex.format = THREE.DepthFormat;
  depthTex.minFilter = THREE.NearestFilter;
  depthTex.magFilter = THREE.NearestFilter;

  return new THREE.WebGLRenderTarget(safeW, safeH, {
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    samples: 0,
    depthBuffer: true,
    stencilBuffer: false,
    depthTexture: depthTex,
  });
}

async function bootstrap(): Promise<void> {
  const container = document.getElementById('canvas-root')!;
  const isMobile = detectMobileDevice();

  // Hardware Early-Z enabled (logarithmicDepthBuffer: false) with tight near/far ratio!
  const renderer = new THREE.WebGLRenderer({
    antialias: false, // Unified post-grade pass performs fast luma-aware FXAA-lite
    powerPreference: 'high-performance',
    logarithmicDepthBuffer: false,
  });
  let pixelRatio = computeAdaptivePixelRatio(isMobile);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false; // Event-driven shadow baking (0 rebuilds when idle!)
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.info.autoReset = false; // Capture true full-frame 3D scene drawCalls & triangles
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.78;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    55,
    window.innerWidth / window.innerHeight,
    0.8,
    9500
  );

  // 1. Load compiled Dongtan 2 geospatial + graded/carved DEM + tunnels + bridges + danji dataset
  setLoadingProgress(18, '동탄2신도시 정밀 공간·하천·교량·터널·단지 데이터 (24.0 km²) 로딩 중...');
  const dataset: WorldDataset = await fetch(
    `${import.meta.env.BASE_URL}world/dongtan2_world.json`
  ).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status} loading dongtan2_world.json`);
    return r.json();
  });

  // 2. Initialize Rapier3D physics & high-res carved/graded 3D PBR terrain
  setLoadingProgress(32, '고해상도 3D 지형 DEM 및 Rapier3D 물리 엔진 초기화 중...');
  const terrain = new TerrainSystem(dataset);
  scene.add(terrain.mesh);

  const physicsBuildings = dataset.buildings.filter(
    (b) => !isExcludedByMasterplan(b.cx, b.cz)
  );
  const physics = await StreamingPhysicsWorld.create(physicsBuildings, terrain);

  // 3. Build carved waterways, 3D tunnels, bridges, signals, bus shelters & roads
  setLoadingProgress(48, '경부동탄터널·동부대로 방음터널·하천 교량·신호등 및 도로망 구축 중...');
  await new Promise((r) => setTimeout(r, 16));
  const roadsAndWater = new RoadAndWaterBuilder(
    dataset.waterAndZones,
    dataset.roads,
    dataset.crosswalks ?? [],
    terrain,
    dataset.tunnels ?? [],
    dataset.infrastructure
  );
  scene.add(roadsAndWater.group);

  // 4. Build Korean Apartment Danji Inner Landscapes & C-block rooftop sky-gardens
  setLoadingProgress(62, '아파트 단지 내 디자인 보행로·화단 마운딩·옥상 정원 구축 중...');
  await new Promise((r) => setTimeout(r, 16));
  const danjiLandscape = new DanjiLandscapeBuilder(
    dataset.danjiWalkways ?? [],
    dataset.danjiFacilities ?? [],
    [],
    dataset.lamps ?? [],
    terrain,
    dataset
  );
  scene.add(danjiLandscape.group);

  // 5. Build Batched Dongtan Station 1.2km Upper Park & West Central Commercial District
  setLoadingProgress(74, '동탄역 경부고속도로 상부공원 및 중심상업지구(배칭 최적화) 구축 중...');
  await new Promise((r) => setTimeout(r, 16));
  const stationMasterplan = new DongtanStationMasterplanBuilder(terrain);
  scene.add(stationMasterplan.group);

  // 6. Build 6-Species Photorealistic Korean Botanical Trees
  setLoadingProgress(84, '6종 18개 고품질 한국 수목(느티·소나무·은행·벚·단풍·메타세쿼이아) 식재 중...');
  await new Promise((r) => setTimeout(r, 16));
  const mergedTrees = [
    ...(dataset.trees ?? []).filter(
      (t) => !stationMasterplan.isBlockedForDatasetTrees(t.x, t.z)
    ),
    ...stationMasterplan.getMasterplanTrees(),
  ];
  const highQualityTrees = new HighQualityTrees(mergedTrees, terrain, dataset.waterAndZones);
  scene.add(highQualityTrees.group);

  // 6b. Build Living Korean Grassland, Wildflowers, Riparian Reeds & Bush Clumps
  setLoadingProgress(88, '공원·하천변 억새·들풀·자연 관목 풀숲 식재 중...');
  await new Promise((r) => setTimeout(r, 16));
  const grassland = new TerrainGrasslandSystem(
    dataset,
    terrain,
    DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES
  );
  scene.add(grassland.group);

  // 7. Build Dongtan 2 Real-Palette 3D Architecture
  setLoadingProgress(92, '동탄2 실사 외관 도색·8종 입면·커튼월룩·옥탑·측벽 사인 건축물 구축 중...');
  await new Promise((r) => setTimeout(r, 16));
  const cityArch = new CityArchitectureBuilder(
    dataset.buildings,
    dataset.heroParcels,
    dataset.signs,
    terrain,
    DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES
  );
  scene.add(cityArch.group);

  // 8. Dongtan Tram (Line 1 & Line 2, 20 stations, 18 live 5-module trams) + Traffic + Lighting
  setLoadingProgress(95, '동탄트램 1·2호선 궤도·20개 정류장 및 5모듈 무가선 저상트램 배치 중...');
  await new Promise((r) => setTimeout(r, 16));
  const tramSystem = new DongtanTramSystem(terrain, roadsAndWater, dataset.tunnels ?? []);
  scene.add(tramSystem.group);

  setLoadingProgress(97, '교통류·SSAO·이벤트 기반 그림자·시네마틱 후처리 설정 중...');
  const traffic = new AmbientTrafficSystem(roadsAndWater.trafficSplines);
  scene.add(traffic.group);

  const skyLighting = new SkyAndLightingSystem(scene, renderer, isMobile, dataset);
  terrain.setNightLightField?.(skyLighting.nightLightUniforms);
  roadsAndWater.setNightLightField?.(skyLighting.nightLightUniforms);
  danjiLandscape.setNightLightField?.(skyLighting.nightLightUniforms);
  stationMasterplan.setNightLightField(skyLighting.nightLightUniforms);

  const locomotion = new LocomotionManager(
    camera,
    renderer.domElement,
    scene,
    physics,
    terrain
  );

  // Sync mobile CSS layout flag on startup and viewport resize
  const syncMobileLayout = () => {
    document.body.classList.toggle('is-mobile', detectMobileDevice());
  };
  syncMobileLayout();

  // Apply crisp anisotropic filtering across all scene textures
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  applyMaxAnisotropy(scene, maxAniso);

  // Default initial spawn: Dongtan Station postcard view
  const stnSpawnX = 945;
  const stnSpawnZ = 790;
  const stnGroundY = terrain.getHeightAt(stnSpawnX, stnSpawnZ);
  locomotion.setCameraPose(stnSpawnX, stnGroundY + 210, stnSpawnZ, 0.0, -0.22);

  // Sync adaptive camera.near before first frame for optimal 24-bit depth precision
  const syncAdaptiveNear = () => {
    const camGround = terrain.getHeightAt(camera.position.x, camera.position.z);
    const altAboveGround = Math.max(0, camera.position.y - camGround);
    const targetNear = THREE.MathUtils.clamp(altAboveGround * 0.085, 0.8, 30.0);
    if (Math.abs(targetNear - camera.near) > 0.08) {
      camera.near = targetNear;
      camera.updateProjectionMatrix();
    }
  };
  syncAdaptiveNear();

  // Single-sample HDR render target WITH attached hardware DepthTexture (ZERO duplicate scene render!)
  let renderW = Math.max(64, Math.floor(window.innerWidth * pixelRatio));
  let renderH = Math.max(64, Math.floor(window.innerHeight * pixelRatio));
  let composerTarget = createComposerTarget(renderW, renderH);
  const composer = new EffectComposer(renderer, composerTarget);
  // CRITICAL: prevent EffectComposer.clone() from sharing depthTexture across renderTarget1 & renderTarget2
  // (which triggers GL_INVALID_OPERATION framebuffer feedback loop inside DistanceBlurPass!)
  composer.renderTarget2.depthTexture = null;
  composer.setPixelRatio(pixelRatio);
  composer.setSize(window.innerWidth, window.innerHeight);

  composer.addPass(new RenderPass(scene, camera));

  const distanceBlurPass = new DistanceBlurPass(
    scene,
    camera,
    renderW,
    renderH,
    9500,
    9500,
    composerTarget.depthTexture,
    isMobile
  );
  composer.addPass(distanceBlurPass);

  // Gated night bloom: disabled during daytime to save 10 full GPU passes!
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.05,
    0.55,
    1.3
  );
  bloomPass.enabled = false;
  composer.addPass(bloomPass);

  composer.addPass(new OutputPass());

  let currentHour = 16.5;
  let shadowUpdates = 0;
  let moveShadowFrameCounter = 0;
  let lastShadowFocus = new THREE.Vector3(NaN, NaN, NaN);
  const focusPos = new THREE.Vector3();

  // Rolling FPS tracker for getRenderInfo()
  let smoothedFps = 60;

  const scheduleShadowBake = (): void => {
    renderer.shadowMap.needsUpdate = true;
    shadowUpdates++;
  };

  const applyTimeOfDay = (hour: number): void => {
    currentHour = hour;
    locomotion.getFocusPosition(focusPos);
    skyLighting.setTimeOfDay(currentHour, focusPos);
    const nightMix = skyLighting.nightMix;
    scene.environmentIntensity = THREE.MathUtils.lerp(0.32, 0.24, nightMix);
    renderer.toneMappingExposure = THREE.MathUtils.lerp(0.78, 0.90, nightMix);
    bloomPass.enabled = nightMix > 0.08;
    bloomPass.threshold = THREE.MathUtils.lerp(1.25, 1.12, nightMix);
    bloomPass.strength = THREE.MathUtils.lerp(0.06, 0.24, nightMix);
    distanceBlurPass.setNightMix(nightMix);
    locomotion.setNightHeadlights(nightMix);
    scheduleShadowBake();
    skyLighting.consumeShadowDirty();
  };

  let hud!: HudController;

  const applyBlur = (enabled: boolean, startM?: number, endM?: number): void => {
    distanceBlurPass.setParams(enabled, startM, endM);
    hud?.syncBlurUI(distanceBlurPass.blurEnabled, distanceBlurPass.blurStart);
  };

  hud = new HudController(
    dataset,
    locomotion,
    applyTimeOfDay,
    () => physics.activeChunkCount,
    (enabled, startM, endM) => distanceBlurPass.setParams(enabled, startM, endM)
  );

  applyTimeOfDay(currentHour);
  hud.syncBlurUI(distanceBlurPass.blurEnabled, distanceBlurPass.blurStart);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downX = 0;
  let downY = 0;

  renderer.domElement.addEventListener('pointerdown', (e) => {
    downX = e.clientX;
    downY = e.clientY;
  });

  renderer.domElement.addEventListener('pointerup', (e) => {
    if (e.button !== 0) return;
    if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
    if (document.pointerLockElement === renderer.domElement) return;

    pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
    pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    const bld =
      stationMasterplan.pickLandmark(raycaster) ??
      tramSystem.pickStation(raycaster) ??
      cityArch.pickBuilding(raycaster);
    hud.showBuildingInspector(bld);
  });

  renderer.domElement.addEventListener('dblclick', (e) => {
    if (locomotion.isMobile) return;
    if (document.pointerLockElement === renderer.domElement) return;
    locomotion.glideToScreenPoint(e.clientX, e.clientY);
  });

  window.addEventListener('resize', () => {
    syncMobileLayout();
    pixelRatio = computeAdaptivePixelRatio(detectMobileDevice());
    renderer.setPixelRatio(pixelRatio);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);

    renderW = Math.max(64, Math.floor(window.innerWidth * pixelRatio));
    renderH = Math.max(64, Math.floor(window.innerHeight * pixelRatio));
    const prevDepth = composerTarget.depthTexture;
    composerTarget = createComposerTarget(renderW, renderH);
    prevDepth?.dispose();
    composer.renderTarget1.dispose();
    composer.renderTarget2.dispose();
    composer.setPixelRatio(pixelRatio);
    composer.reset(composerTarget);
    composer.renderTarget2.depthTexture = null;
    composer.setSize(window.innerWidth, window.innerHeight);
    distanceBlurPass.setDepthTexture(composerTarget.depthTexture);
    distanceBlurPass.setSize(renderW, renderH);
  });

  setLoadingProgress(100, '동탄2신도시 준비 완료');
  const overlay = document.getElementById('loading-overlay');
  setTimeout(() => overlay?.classList.add('fade-out'), 180);

  let lastDrawCalls = 0;
  let lastTriangles = 0;

  (window as unknown as Record<string, unknown>).__DONGTAN__ = {
    dataset,
    locomotion,
    physics,
    terrain,
    stationMasterplan,
    tramSystem,
    highQualityTrees,
    grassland,
    distanceBlurPass,
    smaaPass: { enabled: false, mode: 'fxaa-lite' },
    renderer,
    setTime: (h: number) => applyTimeOfDay(h),
    setBlur: (enabled: boolean, startM?: number, endM?: number) =>
      applyBlur(enabled, startM, endM),
    getRenderInfo: () => ({
      drawCalls: lastDrawCalls,
      triangles: lastTriangles,
      shadowUpdates,
      fps: Math.round(smoothedFps * 10) / 10,
      msaaSamples: 0,
      smaa: false,
      fxaaLite: true,
      ssao: distanceBlurPass.ssaoEnabled,
      bloomEnabled: bloomPass.enabled,
      logDepth: false,
      pixelRatio: Math.round(pixelRatio * 100) / 100,
      blurEnabled: distanceBlurPass.blurEnabled,
      blurStart: distanceBlurPass.blurStart,
      blurEnd: distanceBlurPass.blurEnd,
      cameraNear: camera.near,
      cameraFar: camera.far,
    }),
    getDrawCallBreakdown: () => {
      const counts: Record<string, { meshes: number; visible: number; instanced: number; triangles: number }> = {};
      const entries: Array<[string, THREE.Object3D]> = [
        ['terrain', terrain.mesh],
        ['roadsAndWater', roadsAndWater.group],
        ['danjiLandscape', danjiLandscape.group],
        ['stationMasterplan', stationMasterplan.group],
        ['highQualityTrees', highQualityTrees.group],
        ['grassland', grassland.group],
        ['cityArch', cityArch.group],
        ['tramSystem', tramSystem.group],
        ['traffic', traffic.group],
      ];
      for (const [label, root] of entries) {
        let meshes = 0, visible = 0, instanced = 0, triangles = 0;
        root.traverse((obj) => {
          if (obj instanceof THREE.Mesh) {
            meshes++;
            if (obj.visible) visible++;
            const count = obj instanceof THREE.InstancedMesh ? obj.count : 1;
            if (obj instanceof THREE.InstancedMesh) instanced++;
            const idx = obj.geometry.index;
            const pos = obj.geometry.attributes.position;
            const tri = idx ? idx.count / 3 : (pos ? pos.count / 3 : 0);
            triangles += Math.round(tri * count);
          }
        });
        counts[label] = { meshes, visible, instanced, triangles };
      }
      return counts;
    },
  };

  const clock = new THREE.Clock();
  let elapsed = 0;

  // Trigger one clean initial bake before the first rendered frame
  locomotion.getFocusPosition(focusPos);
  skyLighting.trackFocus(focusPos);
  lastShadowFocus.copy(focusPos);
  scheduleShadowBake();
  skyLighting.consumeShadowDirty();

  function animate(): void {
    requestAnimationFrame(animate);
    if (document.hidden) {
      clock.getDelta();
      return;
    }

    const dt = Math.min(clock.getDelta(), 0.05);
    elapsed += dt;
    if (dt > 0.0005) {
      const instFps = Math.min(240, 1 / dt);
      smoothedFps = smoothedFps * 0.92 + instFps * 0.08;
    }

    // Zero-waste physics: only step Rapier3D WASM during active walk/drive modes!
    const needPhysics = locomotion.mode === 'walk' || locomotion.mode === 'drive';
    if (needPhysics) {
      locomotion.getFocusPosition(focusPos);
      physics.updateBubble(focusPos.x, focusPos.z);
      physics.step(dt);
    }

    locomotion.update(dt);
    locomotion.getFocusPosition(focusPos);
    syncAdaptiveNear();

    // Event-driven shadow baking: ONLY when entering a new 36m cell or periodically while walking/driving
    const crossedCell = skyLighting.trackFocus(focusPos);
    if (crossedCell || skyLighting.consumeShadowDirty()) {
      scheduleShadowBake();
      skyLighting.consumeShadowDirty();
      lastShadowFocus.copy(focusPos);
      moveShadowFrameCounter = 0;
    } else if (needPhysics) {
      const moved =
        Math.hypot(focusPos.x - lastShadowFocus.x, focusPos.z - lastShadowFocus.z) > 1.5;
      if (moved) {
        moveShadowFrameCounter++;
        if (moveShadowFrameCounter >= 10) {
          moveShadowFrameCounter = 0;
          lastShadowFocus.copy(focusPos);
          scheduleShadowBake();
        }
      }
    }

    roadsAndWater.update(elapsed, skyLighting.sunDir, skyLighting.nightMix, camera.position);
    danjiLandscape.update(skyLighting.nightMix, elapsed, camera.position);
    stationMasterplan.update(elapsed, skyLighting.sunDir, skyLighting.nightMix, camera.position, currentHour);
    highQualityTrees.update(elapsed, camera.position);
    grassland.update(elapsed, camera.position);
    (cityArch.update as (elapsedSec: number, nightMix: number, cameraPos?: THREE.Vector3, currentHour?: number) => void)(
      elapsed,
      skyLighting.nightMix,
      camera.position,
      currentHour
    );
    tramSystem.update(dt, skyLighting.nightMix);
    traffic.update(dt, skyLighting.nightMix, camera.position);
    hud.update(dt, focusPos);

    renderer.info.reset();
    composer.render();
    lastDrawCalls = renderer.info.render.calls;
    lastTriangles = renderer.info.render.triangles;
  }

  animate();
}

bootstrap().catch((err) => {
  console.error('[VirtualDongtan] Bootstrap failed:', err);
  const status = document.getElementById('loading-status');
  if (status) status.textContent = `오류 발생: ${(err as Error).message}`;
});
