import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import type { WorldDataset } from '../types/world';

export interface NightLightFieldUniforms {
  uNightLightMap: { value: THREE.DataTexture };
  uNightLightBounds: { value: THREE.Vector4 }; // (minX, minZ, invSpanX, invSpanZ)
  uNightLightIntensity: { value: number };     // 0 in day -> ~1.0 at 19:00-23:30 -> ~0.80 overnight
}

const LIGHT_MAP_SIZE = 1024;

function createFallbackNightLightMap(): THREE.DataTexture {
  const data = new Uint8Array([0, 0, 0, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Bakes a 1024×1024 zero-lag RGB Korean urban streetlighting field from WorldDataset:
 *  - R: Warm LED/Sodium boulevard & streetlamp pools (roads + brighter intersections/crosswalks)
 *  - G: Warm amber courtyard, park, walkway & commercial sangga 1F storefront spill
 *  - B: Crisp modern 4500K-5000K cool-white arterial LED accent (main Dongtan boulevards)
 */
function bakeNightLightField(dataset?: WorldDataset): {
  texture: THREE.DataTexture;
  bounds: THREE.Vector4;
} {
  if (!dataset) {
    return {
      texture: createFallbackNightLightMap(),
      bounds: new THREE.Vector4(0, 0, 1, 1),
    };
  }

  const b = dataset.bounds;
  const pad = 160;
  const minX = b.minX - pad;
  const maxX = b.maxX + pad;
  const minZ = b.minZ - pad;
  const maxZ = b.maxZ + pad;
  const spanX = Math.max(100, maxX - minX);
  const spanZ = Math.max(100, maxZ - minZ);
  const invSpanX = 1 / spanX;
  const invSpanZ = 1 / spanZ;

  const size = LIGHT_MAP_SIZE;
  const data = new Uint8Array(size * size * 4);
  // Alpha = 255
  for (let i = 3; i < data.length; i += 4) data[i] = 255;

  const pxPerMeterX = (size - 1) * invSpanX;
  const pxPerMeterZ = (size - 1) * invSpanZ;

  const stamp = (
    wx: number,
    wz: number,
    radiusM: number,
    rAmt: number,
    gAmt: number,
    bAmt: number
  ): void => {
    const cx = (wx - minX) * pxPerMeterX;
    const cz = (wz - minZ) * pxPerMeterZ;
    const rx = Math.max(1, radiusM * pxPerMeterX);
    const rz = Math.max(1, radiusM * pxPerMeterZ);
    const x0 = Math.max(0, Math.floor(cx - rx));
    const x1 = Math.min(size - 1, Math.ceil(cx + rx));
    const z0 = Math.max(0, Math.floor(cz - rz));
    const z1 = Math.min(size - 1, Math.ceil(cz + rz));
    const invRx2 = 1 / (rx * rx);
    const invRz2 = 1 / (rz * rz);

    for (let pz = z0; pz <= z1; pz++) {
      const dz = pz - cz;
      const dz2 = dz * dz * invRz2;
      if (dz2 >= 1.0) continue;
      const row = pz * size;
      for (let px = x0; px <= x1; px++) {
        const dx = px - cx;
        const d2 = dx * dx * invRx2 + dz2;
        if (d2 >= 1.0) continue;
        // Soft Gaussian-like falloff
        const t = 1.0 - d2;
        const w = t * t;
        const idx = (row + px) * 4;
        if (rAmt > 0) {
          const nv = data[idx] + w * rAmt;
          data[idx] = nv > 255 ? 255 : nv;
        }
        if (gAmt > 0) {
          const nv = data[idx + 1] + w * gAmt;
          data[idx + 1] = nv > 255 ? 255 : nv;
        }
        if (bAmt > 0) {
          const nv = data[idx + 2] + w * bAmt;
          data[idx + 2] = nv > 255 ? 255 : nv;
        }
      }
    }
  };

  const stampPolyline = (
    pts: [number, number][],
    stepM: number,
    radiusM: number,
    rAmt: number,
    gAmt: number,
    bAmt: number
  ): void => {
    let carry = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const [ax, az] = pts[i];
      const [bx, bz] = pts[i + 1];
      const len = Math.hypot(bx - ax, bz - az);
      if (len < 1e-3) continue;
      let d = carry;
      while (d <= len) {
        const u = d / len;
        stamp(ax + (bx - ax) * u, az + (bz - az) * u, radiusM, rAmt, gAmt, bAmt);
        d += stepM;
      }
      carry = d - len;
    }
  };

  // 1. Roads -> R (warm boulevard/streetlight pools) + B (cool-white modern arterial LED)
  const VEHICLE_CLASSES = new Set([
    'motorway',
    'trunk',
    'primary',
    'secondary',
    'tertiary',
    'residential',
    'unclassified',
    'service',
  ]);
  const COOL_LED_NAMES = ['동탄대로', '동탄순환대로', '동탄기흥로', '동탄역로', '동탄광역환승로'];

  for (const r of dataset.roads) {
    if (r.isTunnel || !r.pts || r.pts.length < 2) continue;
    if (!VEHICLE_CLASSES.has(r.cls)) continue;
    const isMajor = r.cls === 'motorway' || r.cls === 'trunk' || r.cls === 'primary';
    const isMed = r.cls === 'secondary' || r.cls === 'tertiary';
    const name = r.name ?? '';
    const isCoolBoulevard = isMajor || COOL_LED_NAMES.some((n) => name.includes(n));

    if (isMajor) {
      stampPolyline(r.pts, 30, 27, 175, 45, isCoolBoulevard ? 185 : 95);
    } else if (isMed) {
      stampPolyline(r.pts, 30, 23, 155, 52, isCoolBoulevard ? 140 : 40);
    } else {
      stampPolyline(r.pts, 32, 19, 125, 55, 0);
    }
  }

  // 2. Brighter intersection & crosswalk pools
  for (const cw of dataset.crosswalks ?? []) {
    stamp(cw.x, cw.z, 22, 140, 60, 85);
  }

  // 3. Lamps -> G (warm amber courtyard & park walkways)
  for (const l of dataset.lamps ?? []) {
    stamp(l.x, l.z, 17, 65, 145, 0);
  }

  // 4. Danji walkways -> G (warm courtyard stroll glow)
  for (const w of dataset.danjiWalkways ?? []) {
    if (!w.pts || w.pts.length < 2) continue;
    stampPolyline(w.pts, 28, 16, 40, 120, 0);
  }

  // 5. Commercial sangga 1F storefront spill -> G + subtle R
  for (const bld of dataset.buildings) {
    if (bld.kind === 'sangga' || (bld.kind === 'office' && bld.floors >= 5)) {
      stamp(bld.cx, bld.cz, Math.min(34, 16 + Math.sqrt(Math.max(100, bld.height)) * 2.1), 72, 145, 28);
    }
  }

  // 6. Dongtan Station Upper Park & major park trails (warm legible civic promenade glow!)
  for (let z = -490; z <= 610; z += 36) {
    for (let x = 740; x <= 985; x += 42) {
      stamp(x, z, 36, 95, 155, 62);
    }
  }
  for (const z of dataset.waterAndZones) {
    if (z.kind !== 'park' || !z.rings.length || z.rings[0].length < 3) continue;
    const ring = z.rings[0];
    let cx = 0;
    let cz = 0;
    for (const [px, pz] of ring) {
      cx += px;
      cz += pz;
    }
    cx /= ring.length;
    cz /= ring.length;
    // Soft perimeter & center park trail pools
    stamp(cx, cz, 34, 30, 88, 0);
    const stride = Math.max(1, Math.floor(ring.length / 8));
    for (let i = 0; i < ring.length; i += stride) {
      stamp(ring[i][0], ring[i][1], 24, 38, 102, 0);
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearFilter;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;

  return {
    texture,
    bounds: new THREE.Vector4(minX, minZ, invSpanX, invSpanZ),
  };
}

export class SkyAndLightingSystem {
  public readonly sunDir = new THREE.Vector3(0.4, 0.7, 0.3).normalize();
  public nightMix = 0.0;
  public readonly nightLightUniforms: NightLightFieldUniforms;

  private readonly sky: Sky;
  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly ambientLight: THREE.AmbientLight;
  private readonly pmremGenerator: THREE.PMREMGenerator;
  private envRenderTarget?: THREE.WebGLRenderTarget;
  private lastEnvHour = -99;
  private lastShadowCellX = Number.NaN;
  private lastShadowCellY = Number.NaN;
  private lastShadowCellZ = Number.NaN;
  private shadowDirty = true;

  constructor(
    private readonly scene: THREE.Scene,
    renderer: THREE.WebGLRenderer,
    isMobile = false,
    dataset?: WorldDataset
  ) {
    this.sky = new Sky();
    this.sky.scale.setScalar(45000);
    this.scene.add(this.sky);

    const baked = bakeNightLightField(dataset);
    this.nightLightUniforms = {
      uNightLightMap: { value: baked.texture },
      uNightLightBounds: { value: baked.bounds },
      uNightLightIntensity: { value: 0.0 },
    };

    const skyUniforms = this.sky.material.uniforms;
    skyUniforms['turbidity'].value = 3.8;
    skyUniforms['rayleigh'].value = 1.55;
    skyUniforms['mieCoefficient'].value = 0.004;
    skyUniforms['mieDirectionalG'].value = 0.8;

    this.sunLight = new THREE.DirectionalLight(0xfff4e0, 3.15);
    this.sunLight.castShadow = true;
    const shadowSize = isMobile ? 2048 : 3072;
    this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
    this.sunLight.shadow.camera.near = 20;
    this.sunLight.shadow.camera.far = 2600;
    const d = 660;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.00038;
    this.sunLight.shadow.normalBias = 0.04;
    this.scene.add(this.sunLight, this.sunLight.target);

    // Rich Namsan-grade sky-blue hemisphere fill & warm stone-earth bounce
    this.hemiLight = new THREE.HemisphereLight(0x8ec2f7, 0x66655a, 0.96);
    this.ambientLight = new THREE.AmbientLight(0x465874, 0.24);
    this.scene.add(this.hemiLight, this.ambientLight);

    this.scene.fog = new THREE.FogExp2(0xc7d9ec, 0.000032);

    this.pmremGenerator = new THREE.PMREMGenerator(renderer);
    this.pmremGenerator.compileEquirectangularShader();

    this.setTimeOfDay(16.5, new THREE.Vector3(0, 0, 0));
  }

  public consumeShadowDirty(): boolean {
    if (!this.shadowDirty) return false;
    this.shadowDirty = false;
    return true;
  }

  public markShadowDirty(): void {
    this.shadowDirty = true;
  }

  private evaluateStreetlightIntensity(hour: number): number {
    // 0 in day -> ramps smoothly 17:30..19:00 -> 1.0 (19:00..23:30) -> 0.80 overnight -> off at dawn
    const h = ((hour % 24) + 24) % 24;
    if (h >= 7.0 && h <= 17.25) return 0.0;
    if (h > 17.25 && h < 19.0) {
      return THREE.MathUtils.smoothstep(h, 17.25, 19.0);
    }
    if (h >= 19.0 && h <= 23.5) return 1.0;
    if (h > 23.5) {
      return THREE.MathUtils.lerp(1.0, 0.80, THREE.MathUtils.smoothstep(h, 23.5, 24.0));
    }
    if (h < 5.5) return 0.80;
    // 05:50..07:00 dawn fadeout
    return 0.80 * (1.0 - THREE.MathUtils.smoothstep(h, 5.5, 7.0));
  }

  /** Sets solar angle, sky scattering, fog, streetlight field intensity, and IBL reflections for hour (0..24) */
  public setTimeOfDay(hour: number, focusPos: THREE.Vector3): void {
    const dayPhase = ((hour - 6.0) / 12.5) * Math.PI;
    const elevation = Math.sin(dayPhase) * 1.12;
    const azimuth = ((hour - 12.25) / 12.0) * Math.PI * 0.95;

    const cosEl = Math.cos(Math.max(-0.35, elevation));
    this.sunDir.set(
      -Math.sin(azimuth) * cosEl,
      Math.sin(Math.max(-0.35, elevation)),
      Math.cos(azimuth) * 0.65 * cosEl
    ).normalize();

    this.nightMix = THREE.MathUtils.clamp(1.0 - THREE.MathUtils.smoothstep(elevation, -0.14, 0.16), 0, 1);
    const goldenMix = THREE.MathUtils.clamp(1.0 - Math.abs(elevation - 0.12) / 0.24, 0, 1) * (1.0 - this.nightMix * 0.7);

    // Update baked urban streetlight field intensity
    this.nightLightUniforms.uNightLightIntensity.value =
      this.evaluateStreetlightIntensity(hour) * Math.max(this.nightMix, goldenMix * 0.25);

    // Update Preetham physical sky
    const skyPos = this.sunDir.clone();
    if (skyPos.y < -0.06) skyPos.y = -0.06;
    this.sky.material.uniforms['sunPosition'].value.copy(skyPos);
    this.sky.material.uniforms['turbidity'].value = THREE.MathUtils.lerp(3.8, 8.5, goldenMix);
    this.sky.material.uniforms['rayleigh'].value = THREE.MathUtils.lerp(1.4, 2.9, goldenMix);

    // Balanced Korean urban night skyglow (cool-silver moonlight instead of pitch black)
    const noonCol = new THREE.Color(0xfff4e0);
    const goldenCol = new THREE.Color(0xff9c52);
    const moonCol = new THREE.Color(0x7d9bd1);

    const sunCol = noonCol.clone().lerp(goldenCol, goldenMix).lerp(moonCol, this.nightMix);
    this.sunLight.color.copy(sunCol);
    this.sunLight.intensity = THREE.MathUtils.lerp(3.15, 0.62, this.nightMix);

    const activeLightDir = this.nightMix > 0.85
      ? new THREE.Vector3(-0.35, 0.62, 0.42).normalize()
      : this.sunDir.clone().setY(Math.max(0.08, this.sunDir.y)).normalize();

    this.shadowDirty = true;
    this.updateShadowTarget(focusPos, activeLightDir);

    // Deep atmospheric twilight-indigo night fog (never black void!)
    const dayFog = new THREE.Color(0xc8daee);
    const goldenFog = new THREE.Color(0xe5b798);
    const nightFog = new THREE.Color(0x162038);
    const fogCol = dayFog.clone().lerp(goldenFog, goldenMix * 0.78).lerp(nightFog, this.nightMix);
    (this.scene.fog as THREE.FogExp2).color.copy(fogCol);
    (this.scene.fog as THREE.FogExp2).density = THREE.MathUtils.lerp(0.000032, 0.000060, this.nightMix);

    this.hemiLight.color.copy(
      new THREE.Color(0x8ec2f7)
        .lerp(new THREE.Color(0xffb580), goldenMix)
        .lerp(new THREE.Color(0x365082), this.nightMix)
    );
    this.hemiLight.groundColor.copy(
      new THREE.Color(0x66655a).lerp(new THREE.Color(0x2c2824), this.nightMix)
    );
    this.hemiLight.intensity = THREE.MathUtils.lerp(0.98, 0.82, this.nightMix);
    this.ambientLight.color.copy(
      new THREE.Color(0x465874).lerp(new THREE.Color(0x2e3c58), this.nightMix)
    );
    this.ambientLight.intensity = THREE.MathUtils.lerp(0.22, 0.64, this.nightMix);

    // Re-bake sky IBL environment reflections whenever hour changes noticeably
    if (Math.abs(hour - this.lastEnvHour) > 0.35) {
      this.lastEnvHour = hour;
      const skyScene = new THREE.Scene();
      const skyClone = new Sky();
      skyClone.scale.setScalar(100);
      skyClone.material.uniforms['sunPosition'].value.copy(skyPos);
      skyClone.material.uniforms['turbidity'].value = this.sky.material.uniforms['turbidity'].value;
      skyClone.material.uniforms['rayleigh'].value = this.sky.material.uniforms['rayleigh'].value;
      skyScene.add(skyClone);

      const nextEnv = this.pmremGenerator.fromScene(skyScene, 0.03);
      this.envRenderTarget?.dispose();
      this.envRenderTarget = nextEnv;
      this.scene.environment = nextEnv.texture;
      this.scene.environmentIntensity = THREE.MathUtils.lerp(0.32, 0.24, this.nightMix);
      skyClone.geometry.dispose();
      skyClone.material.dispose();
    }
  }

  public trackFocus(focusPos: THREE.Vector3): boolean {
    const dir = this.nightMix > 0.85
      ? new THREE.Vector3(-0.35, 0.62, 0.42).normalize()
      : this.sunDir.clone().setY(Math.max(0.08, this.sunDir.y)).normalize();
    return this.updateShadowTarget(focusPos, dir);
  }

  private updateShadowTarget(focusPos: THREE.Vector3, lightDir: THREE.Vector3): boolean {
    const sx = Math.round(focusPos.x / 36) * 36;
    const sz = Math.round(focusPos.z / 36) * 36;
    const sy = Math.round(focusPos.y / 36) * 36;
    const changed =
      sx !== this.lastShadowCellX ||
      sy !== this.lastShadowCellY ||
      sz !== this.lastShadowCellZ;

    if (!changed && !this.shadowDirty) return false;

    this.lastShadowCellX = sx;
    this.lastShadowCellY = sy;
    this.lastShadowCellZ = sz;
    this.shadowDirty = true;

    this.sunLight.target.position.set(sx, sy, sz);
    this.sunLight.position.set(
      sx + lightDir.x * 1250,
      sy + lightDir.y * 1250,
      sz + lightDir.z * 1250
    );
    this.sunLight.target.updateMatrixWorld();
    return true;
  }
}
