import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';

export class SkyAndLightingSystem {
  public readonly sunDir = new THREE.Vector3(0.4, 0.7, 0.3).normalize();
  public nightMix = 0.0;

  private readonly sky: Sky;
  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly ambientLight: THREE.AmbientLight;
  private readonly pmremGenerator: THREE.PMREMGenerator;
  private envRenderTarget?: THREE.WebGLRenderTarget;
  private lastEnvHour = -99;

  constructor(
    private readonly scene: THREE.Scene,
    renderer: THREE.WebGLRenderer
  ) {
    this.sky = new Sky();
    this.sky.scale.setScalar(45000);
    this.scene.add(this.sky);

    const skyUniforms = this.sky.material.uniforms;
    skyUniforms['turbidity'].value = 4.2;
    skyUniforms['rayleigh'].value = 1.65;
    skyUniforms['mieCoefficient'].value = 0.0045;
    skyUniforms['mieDirectionalG'].value = 0.82;

    this.sunLight = new THREE.DirectionalLight(0xfff6e5, 3.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(4096, 4096);
    this.sunLight.shadow.camera.near = 20;
    this.sunLight.shadow.camera.far = 2600;
    const d = 580; // Crisp real-time shadows across a 1.16km box tracking active player!
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.00035;
    this.sunLight.shadow.normalBias = 0.035;
    this.scene.add(this.sunLight, this.sunLight.target);

    this.hemiLight = new THREE.HemisphereLight(0x9ec5ff, 0x4b5245, 0.85);
    this.ambientLight = new THREE.AmbientLight(0x3a475c, 0.35);
    this.scene.add(this.hemiLight, this.ambientLight);

    this.scene.fog = new THREE.FogExp2(0xc7d9ec, 0.000095);

    this.pmremGenerator = new THREE.PMREMGenerator(renderer);
    this.pmremGenerator.compileEquirectangularShader();

    this.setTimeOfDay(16.5, new THREE.Vector3(0, 0, 0));
  }

  /** Sets solar angle, sky scattering, fog, and IBL reflections for hour (0..24) */
  public setTimeOfDay(hour: number, focusPos: THREE.Vector3): void {
    // Dongtan solar path (37.2° N): sunrise ~06:00, solar noon ~12:30, sunset ~18:30
    const dayPhase = ((hour - 6.0) / 12.5) * Math.PI; // 0 at 06:00, PI at 18:30
    const elevation = Math.sin(dayPhase) * 1.12; // max ~64 deg
    const azimuth = ((hour - 12.25) / 12.0) * Math.PI * 0.95; // East (-X/+X) -> South (+Z) -> West

    // Note: in our local grid +X = East, +Z = South, -Z = North
    // Morning sun in East (+X, +Z), Noon in South (+Z), Evening in West (-X, +Z)
    const cosEl = Math.cos(Math.max(-0.35, elevation));
    this.sunDir.set(
      -Math.sin(azimuth) * cosEl,
      Math.sin(Math.max(-0.35, elevation)),
      Math.cos(azimuth) * 0.65 * cosEl
    ).normalize();

    this.nightMix = THREE.MathUtils.clamp(1.0 - THREE.MathUtils.smoothstep(elevation, -0.14, 0.16), 0, 1);
    const goldenMix = THREE.MathUtils.clamp(1.0 - Math.abs(elevation - 0.12) / 0.24, 0, 1) * (1.0 - this.nightMix * 0.7);

    // Update Preetham physical sky
    const skyPos = this.sunDir.clone();
    if (skyPos.y < -0.06) skyPos.y = -0.06;
    this.sky.material.uniforms['sunPosition'].value.copy(skyPos);
    this.sky.material.uniforms['turbidity'].value = THREE.MathUtils.lerp(3.8, 8.5, goldenMix);
    this.sky.material.uniforms['rayleigh'].value = THREE.MathUtils.lerp(1.4, 2.9, goldenMix);

    // Sun / Moonlight color & intensity
    const noonCol = new THREE.Color(0xfff9ee);
    const goldenCol = new THREE.Color(0xff9e54);
    const moonCol = new THREE.Color(0x6e8bbd);

    const sunCol = noonCol.clone().lerp(goldenCol, goldenMix).lerp(moonCol, this.nightMix);
    this.sunLight.color.copy(sunCol);
    this.sunLight.intensity = THREE.MathUtils.lerp(3.3, 0.42, this.nightMix);

    // Keep shadow light direction above horizon at night (moonlight)
    const activeLightDir = this.nightMix > 0.85
      ? new THREE.Vector3(-0.35, 0.62, 0.42).normalize()
      : this.sunDir.clone().setY(Math.max(0.08, this.sunDir.y)).normalize();

    this.updateShadowTarget(focusPos, activeLightDir);

    // Hemisphere & Fog atmosphere
    const dayFog = new THREE.Color(0xcadbed);
    const goldenFog = new THREE.Color(0xe6b89c);
    const nightFog = new THREE.Color(0x0a101d);
    const fogCol = dayFog.clone().lerp(goldenFog, goldenMix * 0.8).lerp(nightFog, this.nightMix);
    (this.scene.fog as THREE.FogExp2).color.copy(fogCol);
    (this.scene.fog as THREE.FogExp2).density = THREE.MathUtils.lerp(0.000082, 0.000125, this.nightMix);

    this.hemiLight.color.copy(new THREE.Color(0x9ec5ff).lerp(new THREE.Color(0xffb580), goldenMix).lerp(new THREE.Color(0x1e2c4a), this.nightMix));
    this.hemiLight.groundColor.copy(new THREE.Color(0x52584c).lerp(new THREE.Color(0x10141c), this.nightMix));
    this.hemiLight.intensity = THREE.MathUtils.lerp(0.95, 0.42, this.nightMix);
    this.ambientLight.intensity = THREE.MathUtils.lerp(0.32, 0.48, this.nightMix);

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
      this.scene.environmentIntensity = THREE.MathUtils.lerp(0.75, 0.22, this.nightMix);
      skyClone.geometry.dispose();
      skyClone.material.dispose();
    }
  }

  public trackFocus(focusPos: THREE.Vector3): void {
    const dir = this.nightMix > 0.85
      ? new THREE.Vector3(-0.35, 0.62, 0.42).normalize()
      : this.sunDir.clone().setY(Math.max(0.08, this.sunDir.y)).normalize();
    this.updateShadowTarget(focusPos, dir);
  }

  private updateShadowTarget(focusPos: THREE.Vector3, lightDir: THREE.Vector3): void {
    // Snap shadow target in 8m increments to eliminate shadow shimmer while moving!
    const sx = Math.round(focusPos.x / 8) * 8;
    const sz = Math.round(focusPos.z / 8) * 8;
    const sy = Math.round(focusPos.y / 8) * 8;
    this.sunLight.target.position.set(sx, sy, sz);
    this.sunLight.position.set(
      sx + lightDir.x * 1250,
      sy + lightDir.y * 1250,
      sz + lightDir.z * 1250
    );
    this.sunLight.target.updateMatrixWorld();
  }
}
