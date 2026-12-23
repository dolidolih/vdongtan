import * as THREE from 'three';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const SANITIZE_HDR_GLSL = /* glsl */ `
  // Airtight NaN/Inf/negative sanitizer (IEEE 754: any comparison with NaN is false)
  vec3 sanitizeHDR(vec3 c) {
    float r = (c.r >= 0.0 && c.r <= 16.0) ? c.r : (c.r > 16.0 ? 16.0 : 0.0);
    float g = (c.g >= 0.0 && c.g <= 16.0) ? c.g : (c.g > 16.0 ? 16.0 : 0.0);
    float b = (c.b >= 0.0 && c.b <= 16.0) ? c.b : (c.b > 16.0 ? 16.0 : 0.0);
    return vec3(r, g, b);
  }

  // Standard WebGL hardware depth linearization (perspectiveDepthToViewZ equivalent)
  float linearizeDepth(float depthSample, float nearP, float farP) {
    float z = clamp(depthSample, 0.0, 1.0) * 2.0 - 1.0; // NDC [-1..1]
    float denom = farP + nearP - z * (farP - nearP);
    if (abs(denom) < 1e-4) return farP;
    float d = (2.0 * nearP * farP) / denom;
    return (d >= nearP && d <= farP * 1.1) ? d : farP;
  }
`;

/**
 * Crystal-Clear Single-Pass Cinematic Post-Grade Pass (Round 27 — Distance Blur REMOVED!).
 *
 * Performs in ONE single full-res GPU pass (zero offscreen blur pyramids, zero extra scene renders!):
 * 1. Free hardware `DepthTexture` distance reconstruction.
 * 2. Hardware-Depth Contact SSAO (8-tap mobile / 12-tap desktop Fibonacci spiral) using
 *    minimum-slope eye-space normal reconstruction (zero silhouette halos!) and cool
 *    sky-shadow tint fading cleanly across 180m..480m.
 * 3. Luma-aware 5-tap subpixel FXAA-lite edge anti-aliasing for crisp mullions & foliage.
 * 4. Subtle distant horizon aerial veil (2200m..8200m, max 0.20) for crisp deep-sky separation.
 * 5. Soft filmic highlight shoulder, optical vignette, and airtight IEEE-754 HDR sanitizer.
 */
export class DistanceBlurPass extends Pass {
  public blurEnabled = false;
  public blurStart = 9500;
  public blurEnd = 9500;
  public ssaoEnabled = true;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private depthTexture: THREE.DepthTexture | null;
  private readonly compositeMat: THREE.ShaderMaterial;
  private readonly fsQuad: FullScreenQuad;
  private nightMix = 0;

  constructor(
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    width: number,
    height: number,
    _blurStart = 9500,
    _blurEnd = 9500,
    depthTexture: THREE.DepthTexture | null = null,
    isMobile = false
  ) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.depthTexture = depthTexture;
    this.needsSwap = true;
    this.enabled = true;

    const safeW = Math.max(64, width);
    const safeH = Math.max(64, height);
    const aoTaps = isMobile ? 8 : 12;

    const quadVert = /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `;

    this.compositeMat = new THREE.ShaderMaterial({
      defines: {
        AO_TAPS: aoTaps,
      },
      uniforms: {
        tDiffuse: { value: null },
        tDepth: { value: this.depthTexture },
        uTexelSize: { value: new THREE.Vector2(1 / safeW, 1 / safeH) },
        uNear: { value: this.camera.near },
        uFar: { value: this.camera.far },
        uTanHalfFov: { value: Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5)) },
        uAspect: { value: this.camera.aspect },
        uSsaoEnabled: { value: this.ssaoEnabled ? 1.0 : 0.0 },
        uFogColor: { value: new THREE.Color(0xc8daee) },
        uNightMix: { value: 0.0 },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform sampler2D tDepth;
        uniform vec2 uTexelSize;
        uniform float uNear;
        uniform float uFar;
        uniform float uTanHalfFov;
        uniform float uAspect;
        uniform float uSsaoEnabled;
        uniform vec3 uFogColor;
        uniform float uNightMix;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        float luma(vec3 c) {
          return dot(c, vec3(0.299, 0.587, 0.114));
        }

        vec3 reconstructViewPos(vec2 uv, float distZ) {
          vec2 ndc = uv * 2.0 - 1.0;
          return vec3(
            ndc.x * uAspect * uTanHalfFov * distZ,
            ndc.y * uTanHalfFov * distZ,
            -distZ
          );
        }

        float sampleLinearZ(vec2 uv) {
          return linearizeDepth(texture2D(tDepth, clamp(uv, vec2(0.001), vec2(0.999))).x, uNear, uFar);
        }

        // Fast luma-aware 5-tap FXAA-lite edge smoothing
        vec3 sampleFXAA(vec2 uv) {
          vec3 cM = sanitizeHDR(texture2D(tDiffuse, uv).rgb);
          vec3 cN = sanitizeHDR(texture2D(tDiffuse, clamp(uv + vec2(0.0,  uTexelSize.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 cS = sanitizeHDR(texture2D(tDiffuse, clamp(uv + vec2(0.0, -uTexelSize.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 cE = sanitizeHDR(texture2D(tDiffuse, clamp(uv + vec2( uTexelSize.x, 0.0), vec2(0.001), vec2(0.999))).rgb);
          vec3 cW = sanitizeHDR(texture2D(tDiffuse, clamp(uv + vec2(-uTexelSize.x, 0.0), vec2(0.001), vec2(0.999))).rgb);

          float lM = luma(cM);
          float lN = luma(cN);
          float lS = luma(cS);
          float lE = luma(cE);
          float lW = luma(cW);

          float lMin = min(lM, min(min(lN, lS), min(lE, lW)));
          float lMax = max(lM, max(max(lN, lS), max(lE, lW)));
          float contrast = lMax - lMin;
          if (contrast < max(0.032, lMax * 0.09)) {
            return cM;
          }

          float dirX = abs((lN + lS) - 2.0 * lM);
          float dirY = abs((lE + lW) - 2.0 * lM);
          bool isHoriz = dirX >= dirY;
          vec2 stepUv = isHoriz ? vec2(uTexelSize.x, 0.0) : vec2(0.0, uTexelSize.y);
          vec3 blurPair = 0.5 * (
            sanitizeHDR(texture2D(tDiffuse, clamp(uv - stepUv * 0.72, vec2(0.001), vec2(0.999))).rgb) +
            sanitizeHDR(texture2D(tDiffuse, clamp(uv + stepUv * 0.72, vec2(0.001), vec2(0.999))).rgb)
          );
          float blend = smoothstep(0.032, 0.28, contrast) * 0.58;
          return mix(cM, blurPair, blend);
        }

        // Minimum-slope eye-space normal reconstruction + Fibonacci spiral Contact SSAO
        float computeContactAO(vec2 uv, float centerZ) {
          vec3 pC = reconstructViewPos(uv, centerZ);
          float zL = sampleLinearZ(uv - vec2(uTexelSize.x, 0.0));
          float zR = sampleLinearZ(uv + vec2(uTexelSize.x, 0.0));
          float zD = sampleLinearZ(uv - vec2(0.0, uTexelSize.y));
          float zU = sampleLinearZ(uv + vec2(0.0, uTexelSize.y));

          vec3 pL = reconstructViewPos(uv - vec2(uTexelSize.x, 0.0), zL);
          vec3 pR = reconstructViewPos(uv + vec2(uTexelSize.x, 0.0), zR);
          vec3 pD = reconstructViewPos(uv - vec2(0.0, uTexelSize.y), zD);
          vec3 pU = reconstructViewPos(uv + vec2(0.0, uTexelSize.y), zU);

          vec3 dX = (abs(zR - centerZ) < abs(centerZ - zL)) ? (pR - pC) : (pC - pL);
          vec3 dY = (abs(zU - centerZ) < abs(centerZ - zD)) ? (pU - pC) : (pC - pD);
          vec3 nrm = cross(dX, dY);
          float nLen = length(nrm);
          if (nLen < 1e-5) return 0.0;
          nrm /= nLen;

          float radiusM = clamp(centerZ * 0.018, 1.3, 4.4);
          float uvRadius = clamp(radiusM / max(centerZ * uTanHalfFov * 2.0, 1.0), 0.0025, 0.022);
          float randRot = fract(sin(dot(floor(uv / uTexelSize), vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;

          float occ = 0.0;
          float goldenAngle = 2.39996323;
          for (int i = 0; i < AO_TAPS; i++) {
            float fi = float(i) + 0.5;
            float r = sqrt(fi / float(AO_TAPS)) * uvRadius;
            float ang = randRot + fi * goldenAngle;
            vec2 off = vec2(cos(ang) / uAspect, sin(ang)) * r;
            vec2 sUv = clamp(uv + off, vec2(0.001), vec2(0.999));
            float sZ = sampleLinearZ(sUv);
            vec3 v = reconstructViewPos(sUv, sZ) - pC;
            float vLen = length(v);
            if (vLen < 0.04 || vLen > radiusM * 2.2) continue;
            float rangeCheck = 1.0 - smoothstep(radiusM * 0.85, radiusM * 2.2, vLen);
            float ndot = max(0.0, dot(nrm, v / vLen) - 0.14);
            occ += ndot * rangeCheck;
          }

          return clamp((occ / float(AO_TAPS)) * 2.45, 0.0, 1.0);
        }

        void main() {
          vec4 sharpRaw = texture2D(tDiffuse, vUv);
          vec3 col = sampleFXAA(vUv);

          float centerDist = sampleLinearZ(vUv);
          float isGeo = 1.0 - step(uFar * 0.96, centerDist);

          // 1. Hardware-Depth Contact SSAO with cool shadow tint (fades out cleanly 180m..480m)
          if (uSsaoEnabled > 0.5 && isGeo > 0.5 && centerDist < 480.0) {
            float aoFade = 1.0 - smoothstep(180.0, 480.0, centerDist);
            float ao = computeContactAO(vUv, centerDist) * aoFade;
            float aoDarken = min(ao * mix(0.28, 0.18, uNightMix), 0.28);
            vec3 tint = mix(vec3(1.0), vec3(0.943, 1.0, 1.123), aoDarken * 0.55);
            col = col * (1.0 - aoDarken) * tint;
          }

          // 2. Subtle crystal-clear far-horizon aerial veil ONLY (2200m..8200m, max 0.20)
          float hazeT = smoothstep(2200.0, 8200.0, centerDist) * isGeo * mix(0.20, 0.10, uNightMix);
          col = mix(col, uFogColor, hazeT);

          // 3. Soft filmic highlight shoulder
          float lum = luma(col);
          if (lum > 1.25) {
            float rolled = 1.25 + (lum - 1.25) / (1.0 + (lum - 1.25) * 0.55);
            col *= rolled / max(lum, 1e-4);
          }

          // 4. Subtle optical vignette
          vec2 clip = vUv * 2.0 - 1.0;
          float vignette = clamp(1.014 - 0.032 * dot(clip, clip), 0.94, 1.014);
          col *= vignette;

          gl_FragColor = vec4(sanitizeHDR(col), clamp(sharpRaw.a, 0.0, 1.0));
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    this.fsQuad = new FullScreenQuad(this.compositeMat);
  }

  public setDepthTexture(depthTexture: THREE.DepthTexture | null): void {
    this.depthTexture = depthTexture;
    this.compositeMat.uniforms.tDepth.value = depthTexture;
  }

  public setNightMix(nightMix: number): void {
    this.nightMix = nightMix;
    this.compositeMat.uniforms.uNightMix.value = nightMix;
  }

  /** No-op compatibility stub (distance blur permanently removed in Round 27 for full-horizon clarity) */
  public setParams(_enabled: boolean, _startMeters?: number, _endMeters?: number): void {
    this.blurEnabled = false;
  }

  public setFogColor(color: THREE.Color): void {
    this.compositeMat.uniforms.uFogColor.value.copy(color);
  }

  public override setSize(width: number, height: number): void {
    const safeW = Math.max(64, width);
    const safeH = Math.max(64, height);
    this.compositeMat.uniforms.uTexelSize.value.set(1 / safeW, 1 / safeH);
  }

  public override render(
    renderer: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget
  ): void {
    // Guard against WebGL framebuffer feedback loop
    const writeDepth = this.renderToScreen ? null : writeBuffer?.depthTexture ?? null;
    const candidateDepth = readBuffer.depthTexture ?? this.depthTexture;
    const activeDepth = candidateDepth && candidateDepth !== writeDepth ? candidateDepth : null;
    this.compositeMat.uniforms.tDepth.value = activeDepth;

    this.compositeMat.uniforms.uNear.value = this.camera.near;
    this.compositeMat.uniforms.uFar.value = this.camera.far;
    this.compositeMat.uniforms.uTanHalfFov.value = Math.tan(
      THREE.MathUtils.degToRad(this.camera.fov * 0.5)
    );
    this.compositeMat.uniforms.uAspect.value = this.camera.aspect;
    this.compositeMat.uniforms.uSsaoEnabled.value =
      this.ssaoEnabled && activeDepth ? 1.0 : 0.0;
    this.compositeMat.uniforms.uNightMix.value = this.nightMix;

    if (this.scene.fog && 'color' in this.scene.fog) {
      this.compositeMat.uniforms.uFogColor.value.copy(this.scene.fog.color);
    }

    this.compositeMat.uniforms.tDiffuse.value = readBuffer.texture;
    this.fsQuad.material = this.compositeMat;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.fsQuad.render(renderer);
  }

  public override dispose(): void {
    this.compositeMat.dispose();
    this.fsQuad.dispose();
  }
}
