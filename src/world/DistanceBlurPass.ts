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
 * Unified Namsan-Grade Cinematic Post-Grade Pass (Single-Pass Hardware Depth!).
 *
 * Eliminates the expensive second full-scene `overrideMaterial` render pass AND replaces
 * redundant 4x MSAA + 3-pass SMAA with:
 * 1. Free hardware `DepthTexture` distance reconstruction (ZERO extra scene draw!).
 * 2. Hardware-Depth Contact SSAO (8-tap mobile / 12-tap desktop Fibonacci spiral) using
 *    minimum-slope eye-space normal reconstruction (zero silhouette halos!) and cool
 *    sky-shadow tint `vec3(1.06, 1.0, 0.89)` fading cleanly out across 180m..460m.
 * 3. Luma-aware 5-tap subpixel FXAA-lite edge anti-aliasing for crisp mullions & foliage.
 * 4. Optional depth-aware distance horizon blur (0.25x Kawase + contiguous 9-tap Gaussian).
 * 5. Soft filmic highlight shoulder, subtle micro-contrast, optical vignette, and airtight
 *    IEEE-754 HDR sanitizer (zero blinking black bloom squares!).
 */
export class DistanceBlurPass extends Pass {
  public blurEnabled = true;
  public blurStart = 850;
  public blurEnd = 2100;
  public ssaoEnabled = true;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private depthTexture: THREE.DepthTexture | null;

  private readonly halfRT: THREE.WebGLRenderTarget;
  private readonly quarterART: THREE.WebGLRenderTarget;
  private readonly quarterBRT: THREE.WebGLRenderTarget;

  private readonly downsampleHalfMat: THREE.ShaderMaterial;
  private readonly downsampleQuarterMat: THREE.ShaderMaterial;
  private readonly blurHMat: THREE.ShaderMaterial;
  private readonly blurVMat: THREE.ShaderMaterial;
  private readonly compositeMat: THREE.ShaderMaterial;

  private readonly fsQuad: FullScreenQuad;
  private nightMix = 0;

  constructor(
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    width: number,
    height: number,
    blurStart = 850,
    blurEnd = 2100,
    depthTexture: THREE.DepthTexture | null = null,
    isMobile = false
  ) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.blurStart = blurStart;
    this.blurEnd = blurEnd;
    this.depthTexture = depthTexture;
    this.needsSwap = true;
    this.enabled = true;

    const safeW = Math.max(64, width);
    const safeH = Math.max(64, height);
    const hW = Math.max(64, Math.floor(safeW * 0.5));
    const hH = Math.max(64, Math.floor(safeH * 0.5));
    const qW = Math.max(64, Math.floor(safeW * 0.25));
    const qH = Math.max(64, Math.floor(safeH * 0.25));

    const rtOpts: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };

    this.halfRT = new THREE.WebGLRenderTarget(hW, hH, rtOpts);
    this.halfRT.texture.name = 'CinematicPost.halfRT';

    this.quarterART = new THREE.WebGLRenderTarget(qW, qH, rtOpts);
    this.quarterART.texture.name = 'CinematicPost.quarterART';

    this.quarterBRT = new THREE.WebGLRenderTarget(qW, qH, rtOpts);
    this.quarterBRT.texture.name = 'CinematicPost.quarterBRT';

    const quadVert = /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `;

    // 1. Bilateral pre-filter downsample (1x -> 0.5x) reading hardware DepthTexture directly
    this.downsampleHalfMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        tDepth: { value: this.depthTexture },
        uTexelSize: { value: new THREE.Vector2(1 / safeW, 1 / safeH) },
        uNear: { value: this.camera.near },
        uFar: { value: this.camera.far },
        uBlurStart: { value: this.blurStart },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform sampler2D tDepth;
        uniform vec2 uTexelSize;
        uniform float uNear;
        uniform float uFar;
        uniform float uBlurStart;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        void main() {
          vec2 d = uTexelSize * 0.75;
          vec2 uvs[4];
          uvs[0] = clamp(vUv + vec2(-d.x, -d.y), vec2(0.001), vec2(0.999));
          uvs[1] = clamp(vUv + vec2( d.x, -d.y), vec2(0.001), vec2(0.999));
          uvs[2] = clamp(vUv + vec2(-d.x,  d.y), vec2(0.001), vec2(0.999));
          uvs[3] = clamp(vUv + vec2( d.x,  d.y), vec2(0.001), vec2(0.999));

          vec3 sum = vec3(0.0);
          float wSum = 0.0;
          vec3 fallback = vec3(0.0);

          for (int i = 0; i < 4; i++) {
            vec3 c = sanitizeHDR(texture2D(tDiffuse, uvs[i]).rgb);
            float distM = linearizeDepth(texture2D(tDepth, uvs[i]).x, uNear, uFar);
            float bgMask = smoothstep(uBlurStart * 0.78, uBlurStart * 1.06, distM);
            sum += c * bgMask;
            wSum += bgMask;
            fallback += c * 0.25;
          }

          if (wSum > 0.001) {
            gl_FragColor = vec4(sum / wSum, clamp(wSum * 0.25, 0.0, 1.0));
          } else {
            gl_FragColor = vec4(fallback, 0.0);
          }
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    // 2. Second progressive Kawase downsample (0.5x -> 0.25x)
    this.downsampleQuarterMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: this.halfRT.texture },
        uTexelSize: { value: new THREE.Vector2(1 / hW, 1 / hH) },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform vec2 uTexelSize;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        void main() {
          vec2 d = uTexelSize * 0.85;
          vec4 s0 = texture2D(tDiffuse, clamp(vUv + vec2(-d.x, -d.y), vec2(0.001), vec2(0.999)));
          vec4 s1 = texture2D(tDiffuse, clamp(vUv + vec2( d.x, -d.y), vec2(0.001), vec2(0.999)));
          vec4 s2 = texture2D(tDiffuse, clamp(vUv + vec2(-d.x,  d.y), vec2(0.001), vec2(0.999)));
          vec4 s3 = texture2D(tDiffuse, clamp(vUv + vec2( d.x,  d.y), vec2(0.001), vec2(0.999)));

          float w0 = max(s0.a, 0.001);
          float w1 = max(s1.a, 0.001);
          float w2 = max(s2.a, 0.001);
          float w3 = max(s3.a, 0.001);
          float wSum = w0 + w1 + w2 + w3;

          vec3 col = (
            sanitizeHDR(s0.rgb) * w0 +
            sanitizeHDR(s1.rgb) * w1 +
            sanitizeHDR(s2.rgb) * w2 +
            sanitizeHDR(s3.rgb) * w3
          ) / wSum;

          float avgMask = clamp((s0.a + s1.a + s2.a + s3.a) * 0.25, 0.0, 1.0);
          gl_FragColor = vec4(col, avgMask);
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    // 3. Contiguous bilinear 9-tap horizontal Gaussian on 0.25x
    this.blurHMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: this.quarterART.texture },
        uTexelSize: { value: new THREE.Vector2(1 / qW, 1 / qH) },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform vec2 uTexelSize;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        void main() {
          float offsets[3];
          offsets[0] = 0.0; offsets[1] = 1.38461538; offsets[2] = 3.23076923;
          float weights[3];
          weights[0] = 0.22702703; weights[1] = 0.31621622; weights[2] = 0.07027027;

          vec4 c0 = texture2D(tDiffuse, vUv);
          float baseW = max(c0.a, 0.01) * weights[0];
          vec3 accum = sanitizeHDR(c0.rgb) * baseW;
          float wSum = baseW;

          for (int i = 1; i < 3; i++) {
            float dx = offsets[i] * uTexelSize.x;
            vec4 sL = texture2D(tDiffuse, clamp(vUv - vec2(dx, 0.0), vec2(0.001), vec2(0.999)));
            vec4 sR = texture2D(tDiffuse, clamp(vUv + vec2(dx, 0.0), vec2(0.001), vec2(0.999)));
            float wL = weights[i] * (0.04 + 0.96 * clamp(sL.a, 0.0, 1.0));
            float wR = weights[i] * (0.04 + 0.96 * clamp(sR.a, 0.0, 1.0));
            accum += sanitizeHDR(sL.rgb) * wL + sanitizeHDR(sR.rgb) * wR;
            wSum += wL + wR;
          }
          gl_FragColor = vec4(accum / max(wSum, 1e-4), c0.a);
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    // 4. Contiguous bilinear 9-tap vertical Gaussian on 0.25x
    this.blurVMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: this.quarterBRT.texture },
        uTexelSize: { value: new THREE.Vector2(1 / qW, 1 / qH) },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform vec2 uTexelSize;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        void main() {
          float offsets[3];
          offsets[0] = 0.0; offsets[1] = 1.38461538; offsets[2] = 3.23076923;
          float weights[3];
          weights[0] = 0.22702703; weights[1] = 0.31621622; weights[2] = 0.07027027;

          vec4 c0 = texture2D(tDiffuse, vUv);
          float baseW = max(c0.a, 0.01) * weights[0];
          vec3 accum = sanitizeHDR(c0.rgb) * baseW;
          float wSum = baseW;

          for (int i = 1; i < 3; i++) {
            float dy = offsets[i] * uTexelSize.y;
            vec4 sD = texture2D(tDiffuse, clamp(vUv - vec2(0.0, dy), vec2(0.001), vec2(0.999)));
            vec4 sU = texture2D(tDiffuse, clamp(vUv + vec2(0.0, dy), vec2(0.001), vec2(0.999)));
            float wD = weights[i] * (0.04 + 0.96 * clamp(sD.a, 0.0, 1.0));
            float wU = weights[i] * (0.04 + 0.96 * clamp(sU.a, 0.0, 1.0));
            accum += sanitizeHDR(sD.rgb) * wD + sanitizeHDR(sU.rgb) * wU;
            wSum += wD + wU;
          }
          gl_FragColor = vec4(accum / max(wSum, 1e-4), c0.a);
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    const aoTaps = isMobile ? 8 : 12;

    // 5. Unified Namsan-Grade Composite: Contact SSAO + FXAA-lite + Distance Blur + Filmic Grade + Vignette
    this.compositeMat = new THREE.ShaderMaterial({
      defines: {
        AO_TAPS: aoTaps,
      },
      uniforms: {
        tDiffuse: { value: null },
        tBlurQ: { value: this.quarterART.texture },
        tDepth: { value: this.depthTexture },
        uTexelSize: { value: new THREE.Vector2(1 / safeW, 1 / safeH) },
        uQuarterTexel: { value: new THREE.Vector2(1 / qW, 1 / qH) },
        uNear: { value: this.camera.near },
        uFar: { value: this.camera.far },
        uTanHalfFov: { value: Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5)) },
        uAspect: { value: this.camera.aspect },
        uBlurEnabled: { value: this.blurEnabled ? 1.0 : 0.0 },
        uBlurStart: { value: this.blurStart },
        uBlurEnd: { value: this.blurEnd },
        uSsaoEnabled: { value: this.ssaoEnabled ? 1.0 : 0.0 },
        uFogColor: { value: new THREE.Color(0xc8daee) },
        uHazeStrength: { value: 0.13 },
        uNightMix: { value: 0.0 },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform sampler2D tBlurQ;
        uniform sampler2D tDepth;
        uniform vec2 uTexelSize;
        uniform vec2 uQuarterTexel;
        uniform float uNear;
        uniform float uFar;
        uniform float uTanHalfFov;
        uniform float uAspect;
        uniform float uBlurEnabled;
        uniform float uBlurStart;
        uniform float uBlurEnd;
        uniform float uSsaoEnabled;
        uniform vec3 uFogColor;
        uniform float uHazeStrength;
        uniform float uNightMix;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        float luma(vec3 c) {
          return dot(c, vec3(0.299, 0.587, 0.114));
        }

        // Reconstruct eye-space position from UV & linear depth z (positive forward distance)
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

          // Edge direction perpendicular to luma gradient
          float dirX = abs((lN + lS) - 2.0 * lM);
          float dirY = abs((lE + lW) - 2.0 * lM);
          bool isHoriz = dirX >= dirY;
          vec2 stepUv = isHoriz ? vec2(uTexelSize.x, 0.0) : vec2(0.0, uTexelSize.y);
          vec3 blurPair = 0.5 * (
            sanitizeHDR(texture2D(tDiffuse, clamp(uv - stepUv * 0.72, vec2(0.001), vec2(0.999))).rgb) +
            sanitizeHDR(texture2D(tDiffuse, clamp(uv + stepUv * 0.72, vec2(0.001), vec2(0.999))).rgb)
          );
          float blend = smoothstep(0.032, 0.28, contrast) * 0.62;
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

          // Minimum-slope side selection eliminates silhouette foreground halos!
          vec3 dX = (abs(zR - centerZ) < abs(centerZ - zL)) ? (pR - pC) : (pC - pL);
          vec3 dY = (abs(zU - centerZ) < abs(centerZ - zD)) ? (pU - pC) : (pC - pD);
          vec3 nrm = cross(dX, dY);
          float nLen = length(nrm);
          if (nLen < 1e-5) return 0.0;
          nrm /= nLen;

          // World-consistent sampling radius (~2.4m scaled into screen UVs, clamped)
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

          occ = clamp((occ / float(AO_TAPS)) * 2.45, 0.0, 1.0);
          return occ;
        }

        void main() {
          vec4 sharpRaw = texture2D(tDiffuse, vUv);
          vec3 col = sampleFXAA(vUv);

          float centerDist = sampleLinearZ(vUv);
          float isGeo = 1.0 - step(uFar * 0.96, centerDist);

          // 1. Hardware-Depth Contact SSAO with cool shadow tint (fades out cleanly 180m..460m)
          if (uSsaoEnabled > 0.5 && isGeo > 0.5 && centerDist < 460.0) {
            float aoFade = 1.0 - smoothstep(180.0, 460.0, centerDist);
            float ao = computeContactAO(vUv, centerDist) * aoFade;
            float aoDarken = min(ao * mix(0.28, 0.18, uNightMix), 0.28);
            // Namsan cool-shadow architectural tint (darker warm-cut -> airy blue-cool crevices)
            vec3 tint = mix(vec3(1.0), vec3(0.943, 1.0, 1.123), aoDarken * 0.55);
            col = col * (1.0 - aoDarken) * tint;
          }

          // 2. Depth-aware silky distance horizon blur (when toggled ON)
          float blurFactor = uBlurEnabled * smoothstep(uBlurStart, uBlurEnd, centerDist);
          if (blurFactor > 0.002) {
            vec2 t = uQuarterTexel * 0.5;
            vec3 b0 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2(-t.x, -t.y), vec2(0.001), vec2(0.999))).rgb);
            vec3 b1 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2( t.x, -t.y), vec2(0.001), vec2(0.999))).rgb);
            vec3 b2 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2(-t.x,  t.y), vec2(0.001), vec2(0.999))).rgb);
            vec3 b3 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2( t.x,  t.y), vec2(0.001), vec2(0.999))).rgb);
            vec3 blurred = (b0 + b1 + b2 + b3) * 0.25;
            blurred = mix(blurred, uFogColor, blurFactor * uHazeStrength * isGeo);
            col = mix(col, blurred, blurFactor);
          }

          // 3. Soft aerial horizon veil (subtle depth separation even when blur is OFF)
          float hazeT = smoothstep(550.0, uFar * 0.82, centerDist) * isGeo * mix(0.11, 0.05, uNightMix);
          col = mix(col, uFogColor, hazeT);

          // 4. Gentle filmic highlight shoulder (preserves sunlit white roofs & glowing glass crispness)
          float lum = luma(col);
          if (lum > 1.25) {
            float rolled = 1.25 + (lum - 1.25) / (1.0 + (lum - 1.25) * 0.55);
            col *= rolled / max(lum, 1e-4);
          }

          // 5. Subtle architectural micro-contrast & Namsan optical vignette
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
    this.downsampleHalfMat.uniforms.tDepth.value = depthTexture;
    this.compositeMat.uniforms.tDepth.value = depthTexture;
  }

  public setNightMix(nightMix: number): void {
    this.nightMix = nightMix;
    this.compositeMat.uniforms.uNightMix.value = nightMix;
  }

  public setParams(enabled: boolean, startMeters?: number, endMeters?: number): void {
    this.blurEnabled = enabled;
    if (startMeters !== undefined && Number.isFinite(startMeters)) {
      this.blurStart = Math.max(150, startMeters);
    }
    if (endMeters !== undefined && Number.isFinite(endMeters)) {
      this.blurEnd = Math.max(this.blurStart + 250, endMeters);
    }
    this.downsampleHalfMat.uniforms.uBlurStart.value = this.blurStart;
    this.compositeMat.uniforms.uBlurEnabled.value = enabled ? 1.0 : 0.0;
    this.compositeMat.uniforms.uBlurStart.value = this.blurStart;
    this.compositeMat.uniforms.uBlurEnd.value = this.blurEnd;
  }

  public setFogColor(color: THREE.Color): void {
    this.compositeMat.uniforms.uFogColor.value.copy(color);
  }

  public override setSize(width: number, height: number): void {
    const safeW = Math.max(64, width);
    const safeH = Math.max(64, height);
    const hW = Math.max(64, Math.floor(safeW * 0.5));
    const hH = Math.max(64, Math.floor(safeH * 0.5));
    const qW = Math.max(64, Math.floor(safeW * 0.25));
    const qH = Math.max(64, Math.floor(safeH * 0.25));

    this.halfRT.setSize(hW, hH);
    this.quarterART.setSize(qW, qH);
    this.quarterBRT.setSize(qW, qH);

    this.downsampleHalfMat.uniforms.uTexelSize.value.set(1 / safeW, 1 / safeH);
    this.downsampleQuarterMat.uniforms.uTexelSize.value.set(1 / hW, 1 / hH);
    this.blurHMat.uniforms.uTexelSize.value.set(1 / qW, 1 / qH);
    this.blurVMat.uniforms.uTexelSize.value.set(1 / qW, 1 / qH);
    this.compositeMat.uniforms.uTexelSize.value.set(1 / safeW, 1 / safeH);
    this.compositeMat.uniforms.uQuarterTexel.value.set(1 / qW, 1 / qH);
  }

  public override render(
    renderer: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget
  ): void {
    // Guard against WebGL framebuffer feedback loop (never sample a depthTexture attached to writeBuffer)
    const writeDepth = this.renderToScreen ? null : writeBuffer?.depthTexture ?? null;
    const candidateDepth = readBuffer.depthTexture ?? this.depthTexture;
    const activeDepth = candidateDepth && candidateDepth !== writeDepth ? candidateDepth : null;
    this.downsampleHalfMat.uniforms.tDepth.value = activeDepth;
    this.compositeMat.uniforms.tDepth.value = activeDepth;

    // Sync camera projection parameters & fog color
    this.downsampleHalfMat.uniforms.uNear.value = this.camera.near;
    this.downsampleHalfMat.uniforms.uFar.value = this.camera.far;
    this.compositeMat.uniforms.uNear.value = this.camera.near;
    this.compositeMat.uniforms.uFar.value = this.camera.far;
    this.compositeMat.uniforms.uTanHalfFov.value = Math.tan(
      THREE.MathUtils.degToRad(this.camera.fov * 0.5)
    );
    this.compositeMat.uniforms.uAspect.value = this.camera.aspect;
    this.compositeMat.uniforms.uBlurEnabled.value = this.blurEnabled && activeDepth ? 1.0 : 0.0;
    this.compositeMat.uniforms.uSsaoEnabled.value =
      this.ssaoEnabled && activeDepth ? 1.0 : 0.0;
    this.compositeMat.uniforms.uNightMix.value = this.nightMix;

    if (this.scene.fog && 'color' in this.scene.fog) {
      this.compositeMat.uniforms.uFogColor.value.copy(this.scene.fog.color);
    }

    // Only run 0.5x/0.25x Kawase + Gaussian pyramid when distance blur is ON
    if (this.blurEnabled && activeDepth) {
      this.downsampleHalfMat.uniforms.tDiffuse.value = readBuffer.texture;
      this.fsQuad.material = this.downsampleHalfMat;
      renderer.setRenderTarget(this.halfRT);
      this.fsQuad.render(renderer);

      this.fsQuad.material = this.downsampleQuarterMat;
      renderer.setRenderTarget(this.quarterART);
      this.fsQuad.render(renderer);

      this.blurHMat.uniforms.tDiffuse.value = this.quarterART.texture;
      this.fsQuad.material = this.blurHMat;
      renderer.setRenderTarget(this.quarterBRT);
      this.fsQuad.render(renderer);

      this.blurVMat.uniforms.tDiffuse.value = this.quarterBRT.texture;
      this.fsQuad.material = this.blurVMat;
      renderer.setRenderTarget(this.quarterART);
      this.fsQuad.render(renderer);
    }

    // Single full-res composite: Contact SSAO + FXAA-lite + Distance Blur + Filmic Grade + Vignette
    this.compositeMat.uniforms.tDiffuse.value = readBuffer.texture;
    this.compositeMat.uniforms.tBlurQ.value = this.quarterART.texture;
    this.fsQuad.material = this.compositeMat;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.fsQuad.render(renderer);
  }

  public override dispose(): void {
    this.halfRT.dispose();
    this.quarterART.dispose();
    this.quarterBRT.dispose();
    this.downsampleHalfMat.dispose();
    this.downsampleQuarterMat.dispose();
    this.blurHMat.dispose();
    this.blurVMat.dispose();
    this.compositeMat.dispose();
    this.fsQuad.dispose();
  }
}
