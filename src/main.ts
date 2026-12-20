/// <reference types="vite/client" />
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { SMAAPass } from 'three/addons/postprocessing/SMAAPass.js';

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

async function bootstrap(): Promise<void> {
  const container = document.getElementById('canvas-root')!;

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
    logarithmicDepthBuffer: true,
  });
  const pixelRatio = Math.min(window.devicePixelRatio, 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.76;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  // Tuned far plane (6,200m) slashes distant overdraw while Sky shader keeps gl_Position.z = gl_Position.w
  const camera = new THREE.PerspectiveCamera(
    55,
    window.innerWidth / window.innerHeight,
    0.35,
    6200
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

  // 3. Build carved waterways, 3D tunnels (경부동탄터널·동부대로), bridges, signals, bus shelters & roads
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

  // 4. Build 281 Korean Apartment Danji Inner Landscapes (designer tiles, fire lanes, curbed mounds, streams & facilities)
  setLoadingProgress(62, '281개 아파트 단지 내 디자인 보행로·화단 마운딩·실개천·문주·커뮤니티 구축 중...');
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

  // 5. Build Envisioned Dongtan Station 1.2km Upper Park (하늘문·선큰광장·오키드브릿지) & West Central Commercial District
  setLoadingProgress(74, '동탄역 경부고속도로 상부공원(하늘문·오키드브릿지) 및 중심상업지구 구축 중...');
  await new Promise((r) => setTimeout(r, 16));
  const stationMasterplan = new DongtanStationMasterplanBuilder(terrain);
  scene.add(stationMasterplan.group);

  // 6. Build 6-Species Photorealistic Korean Botanical Trees (18 variants, alpha-tested leaf cards, GPU wind sway & LOD)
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

  // 6b. Build Living Korean Grassland, Wildflowers, Riparian Reeds (억새/갈대) & Natural Bush Clumps (풀숲)
  setLoadingProgress(88, '공원·하천변 억새·들풀·자연 관목 풀숲(74,000 군락) 식재 중...');
  await new Promise((r) => setTimeout(r, 16));
  const grassland = new TerrainGrasslandSystem(
    dataset,
    terrain,
    DONGTAN_STATION_MASTERPLAN_EXCLUDE_BOXES
  );
  scene.add(grassland.group);

  // 7. Build Dongtan 2 Real-Palette 3D Architecture (per-complex facade archetypes + LOD culling)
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

  // 8. High-detail Korean Traffic, Dongtan Tram (Line 1 & Line 2, 21 stations, 16 5-module trams),
  //    Physical Sky/Sun Lighting, Locomotion & Post-Processing (4× MSAA + Distance Blur + SMAA)
  setLoadingProgress(95, '동탄트램 1·2호선 궤도·21개 정류장 및 5모듈 무가선 저상트램 운행 배치 중...');
  await new Promise((r) => setTimeout(r, 16));
  const tramSystem = new DongtanTramSystem(terrain, roadsAndWater, dataset.tunnels ?? []);
  scene.add(tramSystem.group);

  setLoadingProgress(97, '광역버스·차량 교통류, 4× MSAA + SMAA 및 원거리 블러 설정 중...');
  const traffic = new AmbientTrafficSystem(roadsAndWater.trafficSplines);
  scene.add(traffic.group);

  const skyLighting = new SkyAndLightingSystem(scene, renderer);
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

  // Default initial spawn: Dongtan Station postcard view framing GTX-A 동탄역, 롯데백화점/롯데캐슬,
  // 동탄역 상부공원, and West CBD (미래 AI & 반도체 센터 68F, NVIDIA R&D, SK hynix R&D) on both PC & Mobile
  const stnSpawnX = 945;
  const stnSpawnZ = 790;
  const stnGroundY = terrain.getHeightAt(stnSpawnX, stnSpawnZ);
  locomotion.setCameraPose(stnSpawnX, stnGroundY + 210, stnSpawnZ, 0.0, -0.22);

  // Explicit WebGL2 4× MSAA HDR render target so EffectComposer preserves hardware anti-aliasing
  const msaaSamples = renderer.capabilities.isWebGL2 ? 4 : 0;
  const composerTarget = new THREE.WebGLRenderTarget(
    window.innerWidth,
    window.innerHeight,
    {
      type: THREE.HalfFloatType,
      samples: msaaSamples,
    }
  );
  const composer = new EffectComposer(renderer, composerTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(window.innerWidth, window.innerHeight);

  const renderW = Math.floor(window.innerWidth * pixelRatio);
  const renderH = Math.floor(window.innerHeight * pixelRatio);

  composer.addPass(new RenderPass(scene, camera));

  const distanceBlurPass = new DistanceBlurPass(
    scene,
    camera,
    renderW,
    renderH,
    850,
    2100
  );
  composer.addPass(distanceBlurPass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.05,
    0.55,
    1.3
  );
  composer.addPass(bloomPass);

  composer.addPass(new OutputPass());

  // Final subpixel morphological AA smooths post-bloom & alpha-tested tree leaf edges
  const smaaPass = new SMAAPass(renderW, renderH);
  composer.addPass(smaaPass);

  let currentHour = 16.5;
  const focusPos = new THREE.Vector3();

  const applyTimeOfDay = (hour: number): void => {
    currentHour = hour;
    locomotion.getFocusPosition(focusPos);
    skyLighting.setTimeOfDay(currentHour, focusPos);
    const nightMix = skyLighting.nightMix;
    scene.environmentIntensity = THREE.MathUtils.lerp(0.28, 0.16, nightMix);
    renderer.toneMappingExposure = THREE.MathUtils.lerp(0.76, 0.92, nightMix);
    bloomPass.threshold = THREE.MathUtils.lerp(1.3, 0.82, nightMix);
    bloomPass.strength = THREE.MathUtils.lerp(0.05, 0.42, nightMix);
    locomotion.setNightHeadlights(nightMix);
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
    if (locomotion.isMobile) return; // Mobile double-tap glide is handled cleanly by touch events
    if (document.pointerLockElement === renderer.domElement) return;
    locomotion.glideToScreenPoint(e.clientX, e.clientY);
  });

  window.addEventListener('resize', () => {
    syncMobileLayout();
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
  });

  setLoadingProgress(100, '동탄2신도시 준비 완료');
  const overlay = document.getElementById('loading-overlay');
  setTimeout(() => overlay?.classList.add('fade-out'), 180);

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
    smaaPass,
    renderer,
    setTime: (h: number) => applyTimeOfDay(h),
    setBlur: (enabled: boolean, startM?: number, endM?: number) =>
      applyBlur(enabled, startM, endM),
    getRenderInfo: () => ({
      drawCalls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      msaaSamples: composerTarget.samples,
      smaa: smaaPass.enabled,
      blurEnabled: distanceBlurPass.blurEnabled,
      blurStart: distanceBlurPass.blurStart,
      blurEnd: distanceBlurPass.blurEnd,
      cameraFar: camera.far,
    }),
  };

  const clock = new THREE.Clock();
  let elapsed = 0;

  function animate(): void {
    requestAnimationFrame(animate);
    const dt = clock.getDelta();
    elapsed += dt;

    locomotion.getFocusPosition(focusPos);
    physics.updateBubble(focusPos.x, focusPos.z);
    physics.step(dt);

    locomotion.update(dt);
    locomotion.getFocusPosition(focusPos);

    skyLighting.trackFocus(focusPos);
    roadsAndWater.update(elapsed, skyLighting.sunDir, skyLighting.nightMix, camera.position);
    danjiLandscape.update(skyLighting.nightMix, elapsed, camera.position);
    stationMasterplan.update(elapsed, skyLighting.sunDir, skyLighting.nightMix, camera.position);
    highQualityTrees.update(elapsed, camera.position);
    grassland.update(elapsed, camera.position);
    cityArch.update(elapsed, skyLighting.nightMix, camera.position);
    tramSystem.update(dt, skyLighting.nightMix);
    traffic.update(dt, skyLighting.nightMix, camera.position);
    hud.update(dt, focusPos);

    composer.render();
  }

  animate();
}

bootstrap().catch((err) => {
  console.error('[VirtualDongtan] Bootstrap failed:', err);
  const status = document.getElementById('loading-status');
  if (status) status.textContent = `오류 발생: ${(err as Error).message}`;
});
