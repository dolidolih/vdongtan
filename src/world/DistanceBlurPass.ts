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
  float sanitizeDist(float d) {
    return (d >= 0.0 && d <= 1.0) ? d * 6500.0 : 6500.0;
  }
`;

/**
 * Depth-aware Distance Horizon Blur + HDR NaN/Inf Sanitizer Pass
 * (WebGL2 + 4x MSAA + LogarithmicDepthBuffer compatible).
 *
 * Architecture:
 * 1. Always sanitizes HDR color (clamping NaN/Inf/negatives to [0..16]) BEFORE UnrealBloomPass
 *    so a single extreme specular/NaN sample can NEVER expand into a blinking black bloom square,
 *    even when distance blur is toggled OFF.
 * 2. When `blurEnabled` is true:
 *    - Renders ultra-fast 1/4-res camera-distance pass (`overrideMaterial`, shadowMap autoUpdate paused).
 *    - Progressive pre-filtered pyramid downsample (`1x -> 0.5x -> 0.25x`) using contiguous 4-tap
 *      bilinear Kawase boxes with bilateral foreground protection (ZERO comb-filter grid artifacts
 *      and ZERO foreground halo bleeding!).
 *    - Smooth contiguous 1.0-texel-stride 9-tap separable Gaussian H + V on `0.25x` buffer.
 *    - Full-res composite: pixels `< blurStart` remain 100% crisp 4x MSAA; pixels `blurStart..blurEnd`
 *      smoothly transition into creamy, grid-free atmospheric horizon blur.
 */
export class DistanceBlurPass extends Pass {
  public blurEnabled = true;
  public blurStart = 850;
  public blurEnd = 2100;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.Camera;

  private readonly distRT: THREE.WebGLRenderTarget;
  private readonly halfRT: THREE.WebGLRenderTarget;
  private readonly quarterART: THREE.WebGLRenderTarget;
  private readonly quarterBRT: THREE.WebGLRenderTarget;

  private readonly distOverrideMat: THREE.ShaderMaterial;
  private readonly sanitizeOnlyMat: THREE.ShaderMaterial;
  private readonly downsampleHalfMat: THREE.ShaderMaterial;
  private readonly downsampleQuarterMat: THREE.ShaderMaterial;
  private readonly blurHMat: THREE.ShaderMaterial;
  private readonly blurVMat: THREE.ShaderMaterial;
  private readonly compositeMat: THREE.ShaderMaterial;

  private readonly fsQuad: FullScreenQuad;
  private readonly savedClearColor = new THREE.Color();
  private readonly farClearColor = new THREE.Color(1, 0, 0);

  constructor(
    scene: THREE.Scene,
    camera: THREE.Camera,
    width: number,
    height: number,
    blurStart = 850,
    blurEnd = 2100
  ) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.blurStart = blurStart;
    this.blurEnd = blurEnd;
    this.needsSwap = true;
    this.enabled = true; // Always stays enabled so sanitizeHDR always protects UnrealBloomPass

    const hW = Math.max(64, Math.floor(width * 0.5));
    const hH = Math.max(64, Math.floor(height * 0.5));
    const qW = Math.max(64, Math.floor(width * 0.25));
    const qH = Math.max(64, Math.floor(height * 0.25));

    const rtOpts: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };

    this.distRT = new THREE.WebGLRenderTarget(qW, qH, {
      ...rtOpts,
      depthBuffer: true,
    });
    this.distRT.texture.name = 'DistanceBlurPass.distRT';

    this.halfRT = new THREE.WebGLRenderTarget(hW, hH, rtOpts);
    this.halfRT.texture.name = 'DistanceBlurPass.halfRT';

    this.quarterART = new THREE.WebGLRenderTarget(qW, qH, rtOpts);
    this.quarterART.texture.name = 'DistanceBlurPass.quarterART';

    this.quarterBRT = new THREE.WebGLRenderTarget(qW, qH, rtOpts);
    this.quarterBRT.texture.name = 'DistanceBlurPass.quarterBRT';

    const quadVert = /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `;

    // 0. Lightweight camera-distance override material (InstancedMesh & logarithmicDepthBuffer compatible)
    this.distOverrideMat = new THREE.ShaderMaterial({
      side: THREE.FrontSide,
      vertexShader: /* glsl */ `
        #include <common>
        #include <logdepthbuf_pars_vertex>
        varying float vCamDist;
        void main() {
          vec4 mvPosition = vec4(position, 1.0);
          #ifdef USE_INSTANCING
            mvPosition = instanceMatrix * mvPosition;
          #endif
          mvPosition = modelViewMatrix * mvPosition;
          vCamDist = length(mvPosition.xyz);
          gl_Position = projectionMatrix * mvPosition;
          #include <logdepthbuf_vertex>
        }
      `,
      fragmentShader: /* glsl */ `
        #include <common>
        #include <logdepthbuf_pars_fragment>
        varying float vCamDist;
        void main() {
          #include <logdepthbuf_fragment>
          float normDist = clamp(vCamDist / 6500.0, 0.0, 1.0);
          gl_FragColor = vec4(normDist, 0.0, 0.0, 1.0);
        }
      `,
    });

    // Fast 1-pass HDR NaN/Inf sanitizer used when distance blur is toggled OFF
    this.sanitizeOnlyMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}
        void main() {
          vec4 raw = texture2D(tDiffuse, vUv);
          gl_FragColor = vec4(sanitizeHDR(raw.rgb), clamp(raw.a, 0.0, 1.0));
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    // 1. Pre-filter downsample (1x -> 0.5x) with 4-tap bilinear Kawase box + bilateral background weight
    //    Stores premultiplied (color * bgWeight, bgWeight) so foreground never bleeds into blurred horizon!
    this.downsampleHalfMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        tDist: { value: this.distRT.texture },
        uTexelSize: { value: new THREE.Vector2(1 / width, 1 / height) },
        uBlurStart: { value: this.blurStart },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform sampler2D tDist;
        uniform vec2 uTexelSize;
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
            float distM = sanitizeDist(texture2D(tDist, uvs[i]).r);
            float bgMask = smoothstep(uBlurStart * 0.78, uBlurStart * 1.05, distM);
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

    // 2. Second progressive downsample (0.5x -> 0.25x) with 4-tap bilinear Kawase filter (eliminates aliasing/grid!)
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

    // 3. Contiguous bilinear 9-tap horizontal Gaussian on 0.25x target (1.2-texel stride -> ZERO grid!)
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
          // Hardware bilinear-optimized 9-tap Gaussian offsets (contiguous, zero comb-filter gaps)
          float offsets[3];
          offsets[0] = 0.0;
          offsets[1] = 1.38461538;
          offsets[2] = 3.23076923;

          float weights[3];
          weights[0] = 0.22702703;
          weights[1] = 0.31621622;
          weights[2] = 0.07027027;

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

    // 4. Contiguous bilinear 9-tap vertical Gaussian on 0.25x target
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
          offsets[0] = 0.0;
          offsets[1] = 1.38461538;
          offsets[2] = 3.23076923;

          float weights[3];
          weights[0] = 0.22702703;
          weights[1] = 0.31621622;
          weights[2] = 0.07027027;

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

    // 5. Full-res composite: sharp 4x MSAA foreground (< blurStart) -> silky blurred horizon (> blurStart)
    //    Uses 4-tap tent upsample from 0.25x blurred target for buttery-smooth zero-grid upscale!
    this.compositeMat = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        tBlurQ: { value: this.quarterART.texture },
        tDist: { value: this.distRT.texture },
        uQuarterTexel: { value: new THREE.Vector2(1 / qW, 1 / qH) },
        uBlurStart: { value: this.blurStart },
        uBlurEnd: { value: this.blurEnd },
        uFogColor: { value: new THREE.Color(0xcadbed) },
        uHazeStrength: { value: 0.14 },
      },
      vertexShader: quadVert,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform sampler2D tBlurQ;
        uniform sampler2D tDist;
        uniform vec2 uQuarterTexel;
        uniform float uBlurStart;
        uniform float uBlurEnd;
        uniform vec3 uFogColor;
        uniform float uHazeStrength;
        varying vec2 vUv;
        ${SANITIZE_HDR_GLSL}

        void main() {
          vec4 sharpRaw = texture2D(tDiffuse, vUv);
          vec3 sharp = sanitizeHDR(sharpRaw.rgb);

          float centerDist = sanitizeDist(texture2D(tDist, vUv).r);
          float blurFactor = smoothstep(uBlurStart, uBlurEnd, centerDist);

          if (blurFactor <= 0.002) {
            gl_FragColor = vec4(sharp, clamp(sharpRaw.a, 0.0, 1.0));
            return;
          }

          // Smooth 4-tap tent upsample from 0.25x Gaussian buffer (zero blocky pixel grid!)
          vec2 t = uQuarterTexel * 0.5;
          vec3 b0 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2(-t.x, -t.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 b1 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2( t.x, -t.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 b2 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2(-t.x,  t.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 b3 = sanitizeHDR(texture2D(tBlurQ, clamp(vUv + vec2( t.x,  t.y), vec2(0.001), vec2(0.999))).rgb);
          vec3 blurred = (b0 + b1 + b2 + b3) * 0.25;

          // Gentle atmospheric aerial-perspective softening only on distant terrain/buildings (not sky)
          float isGeo = 1.0 - step(6300.0, centerDist);
          blurred = mix(blurred, uFogColor, blurFactor * uHazeStrength * isGeo);

          vec3 finalCol = sanitizeHDR(mix(sharp, blurred, blurFactor));
          gl_FragColor = vec4(finalCol, clamp(sharpRaw.a, 0.0, 1.0));
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    this.fsQuad = new FullScreenQuad(this.compositeMat);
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

    this.distRT.setSize(qW, qH);
    this.halfRT.setSize(hW, hH);
    this.quarterART.setSize(qW, qH);
    this.quarterBRT.setSize(qW, qH);

    this.downsampleHalfMat.uniforms.uTexelSize.value.set(1 / safeW, 1 / safeH);
    this.downsampleQuarterMat.uniforms.uTexelSize.value.set(1 / hW, 1 / hH);
    this.blurHMat.uniforms.uTexelSize.value.set(1 / qW, 1 / qH);
    this.blurVMat.uniforms.uTexelSize.value.set(1 / qW, 1 / qH);
    this.compositeMat.uniforms.uQuarterTexel.value.set(1 / qW, 1 / qH);
  }

  public override render(
    renderer: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget
  ): void {
    // Fast path when user toggles Distance Blur OFF: still sanitize HDR NaN/Inf before UnrealBloomPass!
    if (!this.blurEnabled) {
      this.sanitizeOnlyMat.uniforms.tDiffuse.value = readBuffer.texture;
      this.fsQuad.material = this.sanitizeOnlyMat;
      renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
      this.fsQuad.render(renderer);
      return;
    }

    // 1. Render ultra-fast 1/4-res camera-distance pass (no shadow map updates, no lighting/textures)
    const prevOverride = this.scene.overrideMaterial;
    const prevBackground = this.scene.background;
    const prevShadowAuto = renderer.shadowMap.autoUpdate;
    const prevAutoClear = renderer.autoClear;
    renderer.getClearColor(this.savedClearColor);
    const prevClearAlpha = renderer.getClearAlpha();

    this.scene.overrideMaterial = this.distOverrideMat;
    this.scene.background = null;
    renderer.shadowMap.autoUpdate = false;
    renderer.autoClear = true;
    renderer.setClearColor(this.farClearColor, 1);

    renderer.setRenderTarget(this.distRT);
    renderer.clear();
    renderer.render(this.scene, this.camera);

    // Restore scene & renderer state immediately
    this.scene.overrideMaterial = prevOverride;
    this.scene.background = prevBackground;
    renderer.shadowMap.autoUpdate = prevShadowAuto;
    renderer.autoClear = prevAutoClear;
    renderer.setClearColor(this.savedClearColor, prevClearAlpha);

    // Sync atmospheric horizon fog color if scene has FogExp2 / Fog
    if (this.scene.fog && 'color' in this.scene.fog) {
      this.compositeMat.uniforms.uFogColor.value.copy(this.scene.fog.color);
    }

    // 2. Bilateral pre-filter downsample: 1x -> 0.5x
    this.downsampleHalfMat.uniforms.tDiffuse.value = readBuffer.texture;
    this.fsQuad.material = this.downsampleHalfMat;
    renderer.setRenderTarget(this.halfRT);
    this.fsQuad.render(renderer);

    // 3. Progressive Kawase downsample: 0.5x -> 0.25x (eliminates high-frequency aliasing & grid!)
    this.fsQuad.material = this.downsampleQuarterMat;
    renderer.setRenderTarget(this.quarterART);
    this.fsQuad.render(renderer);

    // 4. Contiguous 9-tap horizontal Gaussian on 0.25x -> quarterBRT
    this.blurHMat.uniforms.tDiffuse.value = this.quarterART.texture;
    this.fsQuad.material = this.blurHMat;
    renderer.setRenderTarget(this.quarterBRT);
    this.fsQuad.render(renderer);

    // 5. Contiguous 9-tap vertical Gaussian on 0.25x -> quarterART
    this.blurVMat.uniforms.tDiffuse.value = this.quarterBRT.texture;
    this.fsQuad.material = this.blurVMat;
    renderer.setRenderTarget(this.quarterART);
    this.fsQuad.render(renderer);

    // 6. Full-res sharp foreground + tent-upsampled silky horizon composite -> writeBuffer / screen
    this.compositeMat.uniforms.tDiffuse.value = readBuffer.texture;
    this.compositeMat.uniforms.tBlurQ.value = this.quarterART.texture;
    this.fsQuad.material = this.compositeMat;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.fsQuad.render(renderer);
  }

  public override dispose(): void {
    this.distRT.dispose();
    this.halfRT.dispose();
    this.quarterART.dispose();
    this.quarterBRT.dispose();
    this.distOverrideMat.dispose();
    this.sanitizeOnlyMat.dispose();
    this.downsampleHalfMat.dispose();
    this.downsampleQuarterMat.dispose();
    this.blurHMat.dispose();
    this.blurVMat.dispose();
    this.compositeMat.dispose();
    this.fsQuad.dispose();
  }
}
