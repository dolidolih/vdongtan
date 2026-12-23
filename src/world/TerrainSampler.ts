import * as THREE from 'three';
import type {
  PolygonZoneRecord,
  RoadSegmentRecord,
  TerrainGridMeta,
  TunnelPortal,
  TunnelRecord,
  WorldDataset,
} from '../types/world';

/** Shared formula for cut-and-cover tunnel approach ramp length (clamped safely before any perpendicular crossing road!) */
export function computeTunnelApproachLen(
  groundY: number,
  floorY: number,
  portal?: TunnelPortal,
  roads?: RoadSegmentRecord[]
): number {
  // Exact 36.0m match with build_world.py's hard -36.0m portal approach trim (zero 10m road chopping across 75/88 portals!)
  let len = 36.0;
  if (!portal || !roads || !roads.length) return len;

  const outX = -Math.cos(portal.yaw);
  const outZ = -Math.sin(portal.yaw);
  const px = portal.x;
  const pz = portal.z;

  for (let i = 0; i < roads.length; i++) {
    const r = roads[i];
    if (r.isTunnel || r.cls === 'footway' || (r.layer ?? 0) >= 1 || r.pts.length < 2) continue;
    for (let j = 0; j < r.pts.length - 1; j++) {
      const ax = r.pts[j][0], az = r.pts[j][1];
      const bx = r.pts[j + 1][0], bz = r.pts[j + 1][1];
      const rdx = bx - ax, rdz = bz - az;
      const rLen = Math.hypot(rdx, rdz);
      if (rLen < 1.0) continue;
      const rtx = rdx / rLen, rtz = rdz / rLen;
      // Only check crossing / perpendicular roads (not the aligned highway entering the tunnel!)
      if (Math.abs(outX * rtx + outZ * rtz) > 0.55) continue;

      // Ray-segment intersection: P + d * out = A + s * (B - A)
      const det = outX * (-rdz) - outZ * (-rdx);
      if (Math.abs(det) < 1e-5) continue;
      const qx = ax - px, qz = az - pz;
      const d = (qx * (-rdz) - qz * (-rdx)) / det;
      const s = (outX * qz - outZ * qx) / det;
      if (d > 2.0 && d < len + r.width && s >= -0.05 && s <= 1.05) {
        const safe = Math.max(8.0, d - r.width * 0.5 - 3.5);
        if (safe < len) len = safe;
      }
    }
  }
  return len;
}

interface PortalCutRect {
  x: number;
  z: number;
  outX: number;
  outZ: number;
  halfW: number;
  approachLen: number;
}

function pointInRing(px: number, pz: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const zi = ring[i][1];
    const xj = ring[j][0];
    const zj = ring[j][1];
    const intersect =
      zi > pz !== zj > pz && px < ((xj - xi) * (pz - zi)) / (zj - zi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolygonRings(px: number, pz: number, rings: [number, number][][]): boolean {
  if (!rings.length || !pointInRing(px, pz, rings[0])) return false;
  for (let r = 1; r < rings.length; r++) {
    if (pointInRing(px, pz, rings[r])) return false;
  }
  return true;
}

function distToSegmentSq(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number
): number {
  const dx = bx - ax;
  const dz = bz - az;
  const lenSq = dx * dx + dz * dz;
  if (lenSq < 1e-8) return (px - ax) * (px - ax) + (pz - az) * (pz - az);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / lenSq));
  const cx = ax + dx * t;
  const cz = az + dz * t;
  return (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
}

export interface NightLightFieldUniforms {
  uNightLightMap: { value: THREE.DataTexture };
  uNightLightBounds: { value: THREE.Vector4 };
  uNightLightIntensity: { value: number };
}

export class TerrainSystem {
  public readonly meta: TerrainGridMeta;
  public readonly mesh: THREE.Mesh;
  private readonly heights: Float32Array;
  private readonly waterDistGrid: Float32Array;
  private readonly portalCuts: PortalCutRect[];
  private readonly nightLightDummyTex: THREE.DataTexture;
  private readonly nightLightUniforms: NightLightFieldUniforms;
  private readonly compiledNightShaders: Array<Record<string, THREE.IUniform>> = [];
  private portalCutTex?: THREE.DataTexture;
  private portalCutData?: Float32Array;
  private portalCutUniforms?: {
    uPortalCutTex: { value: THREE.DataTexture };
    uPortalCutCount: { value: number };
  };

  constructor(dataset: WorldDataset, aerialTexture?: THREE.Texture | null) {
    this.meta = dataset.terrain;
    this.heights = new Float32Array(this.meta.heights);
    this.waterDistGrid = this.computeWaterDistanceField(dataset.waterAndZones ?? []);
    this.portalCuts = this.extractPortalCuts(dataset.tunnels ?? [], dataset.roads ?? []);
    this.nightLightDummyTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, THREE.RGBAFormat);
    this.nightLightDummyTex.needsUpdate = true;
    this.nightLightUniforms = {
      uNightLightMap: { value: this.nightLightDummyTex },
      uNightLightBounds: { value: new THREE.Vector4(0, 0, 0.0001, 0.0001) },
      uNightLightIntensity: { value: 0 },
    };
    this.mesh = this.buildTerrainMesh(dataset.bounds, aerialTexture ?? null);
  }

  /** Connects the shared baked urban streetlight field (zero GPU point lights) for warm night parks & turf. */
  public setNightLightField(uniforms: NightLightFieldUniforms): void {
    this.nightLightUniforms.uNightLightMap = uniforms.uNightLightMap;
    this.nightLightUniforms.uNightLightBounds = uniforms.uNightLightBounds;
    this.nightLightUniforms.uNightLightIntensity = uniforms.uNightLightIntensity;
    for (const s of this.compiledNightShaders) {
      s.uNightLightMap = uniforms.uNightLightMap;
      s.uNightLightBounds = uniforms.uNightLightBounds;
      s.uNightLightIntensity = uniforms.uNightLightIntensity;
    }
  }

  /**
   * Fast O(1) exact barycentric height query in local meters.
   * Matches Three.js PlaneGeometry triangulation identically:
   * - Triangle 1 (fu + fv <= 1): (c0,r0), (c0,r0+1), (c0+1,r0)
   * - Triangle 2 (fu + fv >  1): (c0,r0+1), (c0+1,r0+1), (c0+1,r0)
   * Guarantees < 0.001m agreement with the rendered GPU terrain surface!
   */
  public getHeightAt(x: number, z: number): number {
    const { minX, maxX, minZ, maxZ, cols, rows } = this.meta;
    const u = ((x - minX) / (maxX - minX)) * (cols - 1);
    const v = ((z - minZ) / (maxZ - minZ)) * (rows - 1);

    const c0 = Math.max(0, Math.min(cols - 2, Math.floor(u)));
    const r0 = Math.max(0, Math.min(rows - 2, Math.floor(v)));
    const fu = Math.max(0, Math.min(1, u - c0));
    const fv = Math.max(0, Math.min(1, v - r0));

    const i00 = r0 * cols + c0;
    const h00 = this.heights[i00];
    const h10 = this.heights[i00 + 1];
    const h01 = this.heights[i00 + cols];
    const h11 = this.heights[i00 + cols + 1];

    if (fu + fv <= 1.0) {
      return h00 + (h10 - h00) * fu + (h01 - h00) * fv;
    }
    return h11 + (h01 - h11) * (1.0 - fu) + (h10 - h11) * (1.0 - fv);
  }

  /** Fast O(1) bilinear distance (meters) to nearest carved water body/stream (0 inside water) */
  public getWaterDistanceAt(x: number, z: number): number {
    const { minX, maxX, minZ, maxZ, cols, rows } = this.meta;
    const u = ((x - minX) / (maxX - minX)) * (cols - 1);
    const v = ((z - minZ) / (maxZ - minZ)) * (rows - 1);

    const c0 = Math.max(0, Math.min(cols - 2, Math.floor(u)));
    const r0 = Math.max(0, Math.min(rows - 2, Math.floor(v)));
    const fu = Math.max(0, Math.min(1, u - c0));
    const fv = Math.max(0, Math.min(1, v - r0));

    const i00 = r0 * cols + c0;
    const d00 = this.waterDistGrid[i00];
    const d10 = this.waterDistGrid[i00 + 1];
    const d01 = this.waterDistGrid[i00 + cols];
    const d11 = this.waterDistGrid[i00 + cols + 1];

    return (d00 * (1 - fu) + d10 * fu) * (1 - fv) + (d01 * (1 - fu) + d11 * fu) * fv;
  }

  /** Finite-difference terrain slope magnitude (rise/run) */
  public getSlopeAt(x: number, z: number, sampleStep = 4.0): number {
    const hx0 = this.getHeightAt(x - sampleStep, z);
    const hx1 = this.getHeightAt(x + sampleStep, z);
    const hz0 = this.getHeightAt(x, z - sampleStep);
    const hz1 = this.getHeightAt(x, z + sampleStep);
    const dhdx = (hx1 - hx0) / (2 * sampleStep);
    const dhdz = (hz1 - hz0) / (2 * sampleStep);
    return Math.hypot(dhdx, dhdz);
  }

  public samplePatchTrimesh(
    minX: number,
    minZ: number,
    size: number,
    segments: number
  ): { vertices: Float32Array; indices: Uint32Array } {
    const count = segments + 1;
    const vertices = new Float32Array(count * count * 3);
    const step = size / segments;

    let ptr = 0;
    for (let rz = 0; rz < count; rz++) {
      const z = minZ + rz * step;
      for (let cx = 0; cx < count; cx++) {
        const x = minX + cx * step;
        vertices[ptr++] = x;
        vertices[ptr++] = this.getHeightAt(x, z);
        vertices[ptr++] = z;
      }
    }

    const indices = new Uint32Array(segments * segments * 6);
    let ip = 0;
    for (let rz = 0; rz < segments; rz++) {
      for (let cx = 0; cx < segments; cx++) {
        const a = rz * count + cx;
        const b = a + 1;
        const c = a + count;
        const d = c + 1;
        indices[ip++] = a;
        indices[ip++] = c;
        indices[ip++] = b;
        indices[ip++] = b;
        indices[ip++] = c;
        indices[ip++] = d;
      }
    }
    return { vertices, indices };
  }

  private extractPortalCuts(tunnels: TunnelRecord[], roads: RoadSegmentRecord[]): PortalCutRect[] {
    const cuts: PortalCutRect[] = [];
    for (const t of tunnels) {
      if (t.pts.length < 2) continue;
      // Above-grade semicircular soundproof tunnels (e.g. 동부대로 방음터널) sit at surface grade — never carve terrain holes!
      if (t.tunnelType === 'soundproof_arch') continue;
      const portals = [t.startPortal, t.endPortal];
      // Keep terrain discard strictly inside the tunnel bore width so zero sky/void leaks outside retaining walls or between twin bores!
      const halfW = Math.max(1.8, t.width * 0.5 - 0.12);
      for (const p of portals) {
        // p.yaw points INTO tunnel; outDir points OUT toward the recessed approach ramp
        const outX = -Math.cos(p.yaw);
        const outZ = -Math.sin(p.yaw);
        let approachLen = computeTunnelApproachLen(p.groundY, p.floorY, p, roads);
        // When a box underpass portal feeds directly into an above-grade soundproof arch (e.g. 영천지하차도 -> 동부대로 방음터널),
        // extend the smooth approach ramp cleanly inside the arch (~85m, ~5.5% civil grade) so traffic rises smoothly!
        const feedsArch = tunnels.some(
          (other) =>
            other.tunnelType === 'soundproof_arch' &&
            (Math.hypot(other.startPortal.x - p.x, other.startPortal.z - p.z) < 28.0 ||
              Math.hypot(other.endPortal.x - p.x, other.endPortal.z - p.z) < 28.0)
        );
        if (feedsArch) {
          approachLen = Math.max(approachLen, 85.0);
        }
        cuts.push({ x: p.x, z: p.z, outX, outZ, halfW, approachLen });
      }
    }
    return cuts;
  }

  /** Returns the shared GPU portal-cutout uniforms so overlay ground layers (e.g. parks) never blanket open tunnel mouths. */
  public getPortalCutUniforms(): {
    uPortalCutTex: { value: THREE.DataTexture };
    uPortalCutCount: { value: number };
  } | null {
    return this.portalCutUniforms ?? null;
  }

  /** Syncs exact post-bridge-snap approachLen back into the GPU terrain/zone cutout texture (eliminates white abutment holes!). */
  public syncPortalCutLength(x: number, z: number, approachLen: number): void {
    const data = this.portalCutData;
    const tex = this.portalCutTex;
    if (!data || !tex || this.portalCuts.length === 0) return;
    const count = this.portalCuts.length;
    let changed = false;
    for (let i = 0; i < count; i++) {
      const c = this.portalCuts[i];
      if (Math.hypot(c.x - x, c.z - z) < 0.75) {
        c.approachLen = approachLen;
        data[(count + i) * 4 + 1] = approachLen;
        changed = true;
      }
    }
    if (changed) tex.needsUpdate = true;
  }

  private buildPortalCutTexture(): THREE.DataTexture {
    const count = Math.max(1, this.portalCuts.length);
    const data = new Float32Array(count * 2 * 4);
    for (let i = 0; i < this.portalCuts.length; i++) {
      const c = this.portalCuts[i];
      // Row 0: (portalX, portalZ, outDirX, outDirZ)
      const r0 = i * 4;
      data[r0] = c.x;
      data[r0 + 1] = c.z;
      data[r0 + 2] = c.outX;
      data[r0 + 3] = c.outZ;
      // Row 1: (halfW, approachLen, 0, 0)
      const r1 = (count + i) * 4;
      data[r1] = c.halfW;
      data[r1 + 1] = c.approachLen;
      data[r1 + 2] = 0;
      data[r1 + 3] = 0;
    }
    this.portalCutData = data;
    const tex = new THREE.DataTexture(data, count, 2, THREE.RGBAFormat, THREE.FloatType);
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  /**
   * Computes a fast 2-pass Chamfer distance field (in meters) from all water polygons
   * on the DEM grid so carved river channels (오산천, 치동천, 신리천, 동탄호수공원)
   * get authentic stone/gravel riverbeds and natural riparian embankments.
   */
  private computeWaterDistanceField(zones: PolygonZoneRecord[]): Float32Array {
    const { minX, maxX, minZ, maxZ, cols, rows } = this.meta;
    const dist = new Float32Array(cols * rows);
    dist.fill(9999.0);

    const dx = (maxX - minX) / Math.max(1, cols - 1);
    const dz = (maxZ - minZ) / Math.max(1, rows - 1);
    const diag = Math.hypot(dx, dz);
    const edgeSeedRadiusSq = Math.pow(Math.max(dx, dz) * 0.72, 2);

    for (const z of zones) {
      if (z.kind !== 'water' || !z.rings.length) continue;
      const outer = z.rings[0];
      if (outer.length < 3) continue;

      let bMinX = Infinity;
      let bMaxX = -Infinity;
      let bMinZ = Infinity;
      let bMaxZ = -Infinity;
      for (const [px, pz] of outer) {
        if (px < bMinX) bMinX = px;
        if (px > bMaxX) bMaxX = px;
        if (pz < bMinZ) bMinZ = pz;
        if (pz > bMaxZ) bMaxZ = pz;
      }

      const cMin = Math.max(0, Math.floor(((bMinX - minX) / (maxX - minX)) * (cols - 1)) - 1);
      const cMax = Math.min(cols - 1, Math.ceil(((bMaxX - minX) / (maxX - minX)) * (cols - 1)) + 1);
      const rMin = Math.max(0, Math.floor(((bMinZ - minZ) / (maxZ - minZ)) * (rows - 1)) - 1);
      const rMax = Math.min(rows - 1, Math.ceil(((bMaxZ - minZ) / (maxZ - minZ)) * (rows - 1)) + 1);

      for (let r = rMin; r <= rMax; r++) {
        const wz = minZ + r * dz;
        for (let c = cMin; c <= cMax; c++) {
          const idx = r * cols + c;
          if (dist[idx] === 0) continue;
          const wx = minX + c * dx;
          if (pointInPolygonRings(wx, wz, z.rings)) {
            dist[idx] = 0;
            continue;
          }
          // Catch narrow streams (< 1 DEM cell wide) by checking proximity to outer boundary edges
          let minSq = Infinity;
          for (let e = 0; e < outer.length; e++) {
            const p0 = outer[e];
            const p1 = outer[(e + 1) % outer.length];
            const dSq = distToSegmentSq(wx, wz, p0[0], p0[1], p1[0], p1[1]);
            if (dSq < minSq) minSq = dSq;
          }
          if (minSq < edgeSeedRadiusSq) {
            const dM = Math.sqrt(minSq);
            if (dM < dist[idx]) dist[idx] = dM;
          }
        }
      }
    }

    // Pass 1: top-left to bottom-right
    for (let r = 0; r < rows; r++) {
      const rowOff = r * cols;
      for (let c = 0; c < cols; c++) {
        let best = dist[rowOff + c];
        if (best === 0) continue;
        if (c > 0) best = Math.min(best, dist[rowOff + c - 1] + dx);
        if (r > 0) {
          const prevOff = (r - 1) * cols;
          best = Math.min(best, dist[prevOff + c] + dz);
          if (c > 0) best = Math.min(best, dist[prevOff + c - 1] + diag);
          if (c < cols - 1) best = Math.min(best, dist[prevOff + c + 1] + diag);
        }
        dist[rowOff + c] = best;
      }
    }

    // Pass 2: bottom-right to top-left
    for (let r = rows - 1; r >= 0; r--) {
      const rowOff = r * cols;
      for (let c = cols - 1; c >= 0; c--) {
        let best = dist[rowOff + c];
        if (best === 0) continue;
        if (c < cols - 1) best = Math.min(best, dist[rowOff + c + 1] + dx);
        if (r < rows - 1) {
          const nextOff = (r + 1) * cols;
          best = Math.min(best, dist[nextOff + c] + dz);
          if (c > 0) best = Math.min(best, dist[nextOff + c - 1] + diag);
          if (c < cols - 1) best = Math.min(best, dist[nextOff + c + 1] + diag);
        }
        dist[rowOff + c] = best;
      }
    }

    return dist;
  }

  private buildTerrainMesh(
    urbanBounds: WorldDataset['bounds'],
    _aerialTex: THREE.Texture | null
  ): THREE.Mesh {
    const { minX, maxX, minZ, maxZ, cols, rows } = this.meta;
    const width = maxX - minX;
    const depth = maxZ - minZ;

    const geom = new THREE.PlaneGeometry(width, depth, cols - 1, rows - 1);
    geom.rotateX(-Math.PI / 2);

    const pos = geom.attributes.position as THREE.BufferAttribute;
    const waterDistAttr = new Float32Array(pos.count);
    const nearPortalAttr = new Float32Array(pos.count);

    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i) + (minX + maxX) * 0.5;
      const vz = pos.getZ(i) + (minZ + maxZ) * 0.5;
      pos.setXYZ(i, vx, this.getHeightAt(vx, vz), vz);
      waterDistAttr[i] = this.getWaterDistanceAt(vx, vz);

      // Flag only vertices near tunnel portals so 98%+ of terrain skips portal cut checks in fragment shader
      let near = 0;
      for (let p = 0; p < this.portalCuts.length; p++) {
        const pc = this.portalCuts[p];
        const dx = vx - (pc.x + pc.outX * pc.approachLen * 0.5);
        const dz = vz - (pc.z + pc.outZ * pc.approachLen * 0.5);
        if (dx * dx + dz * dz < 115 * 115) {
          near = 1;
          break;
        }
      }
      nearPortalAttr[i] = near;
    }

    geom.setAttribute('aWaterDist', new THREE.Float32BufferAttribute(waterDistAttr, 1));
    geom.setAttribute('aNearPortal', new THREE.Float32BufferAttribute(nearPortalAttr, 1));
    geom.computeVertexNormals();
    geom.computeBoundingBox();
    geom.computeBoundingSphere();

    const portalCutTex = this.buildPortalCutTexture();
    const portalCutCount = this.portalCuts.length;
    this.portalCutTex = portalCutTex;
    this.portalCutUniforms = {
      uPortalCutTex: { value: portalCutTex },
      uPortalCutCount: { value: portalCutCount },
    };

    // Pure 3D Procedural PBR Urban, Carved Riparian & Mountain Ground (with crisp cut-and-cover tunnel portal openings)
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.91,
      metalness: 0.02,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uUrbanBounds = {
        value: new THREE.Vector4(
          urbanBounds.minX,
          urbanBounds.minZ,
          urbanBounds.maxX,
          urbanBounds.maxZ
        ),
      };
      shader.uniforms.uPortalCutTex = { value: portalCutTex };
      shader.uniforms.uPortalCutCount = { value: portalCutCount };
      shader.uniforms.uNightLightMap = this.nightLightUniforms.uNightLightMap;
      shader.uniforms.uNightLightBounds = this.nightLightUniforms.uNightLightBounds;
      shader.uniforms.uNightLightIntensity = this.nightLightUniforms.uNightLightIntensity;
      this.compiledNightShaders.push(shader.uniforms);

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute float aWaterDist;
          attribute float aNearPortal;
          varying vec3 vWorldPos;
          varying vec3 vWorldNorm;
          varying float vWaterDist;
          varying float vNearPortal;`
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
          vWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vWorldNorm = normalize(mat3(modelMatrix) * objectNormal);
          vWaterDist = aWaterDist;
          vNearPortal = aNearPortal;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec4 uUrbanBounds;
          uniform sampler2D uPortalCutTex;
          uniform int uPortalCutCount;
          uniform sampler2D uNightLightMap;
          uniform vec4 uNightLightBounds;
          uniform float uNightLightIntensity;
          varying vec3 vWorldPos;
          varying vec3 vWorldNorm;
          varying float vWaterDist;
          varying float vNearPortal;

          float hash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
          }

          float vnoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = hash21(i);
            float b = hash21(i + vec2(1.0, 0.0));
            float c = hash21(i + vec2(0.0, 1.0));
            float d = hash21(i + vec2(1.0, 1.0));
            return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `
          // Razor-sharp cutout for cut-and-cover tunnel approach troughs so tunnel mouths open cleanly into earth!
          if (vNearPortal > 0.01 && uPortalCutCount > 0) {
            float invN = 1.0 / float(uPortalCutCount);
            for (int i = 0; i < 360; i++) {
              if (i >= uPortalCutCount) break;
              float u = (float(i) + 0.5) * invN;
              vec4 p0 = texture2D(uPortalCutTex, vec2(u, 0.25));
              vec4 p1 = texture2D(uPortalCutTex, vec2(u, 0.75));
              vec2 d = vWorldPos.xz - p0.xy;
              float along = dot(d, p0.zw);
              if (along >= -1.8 && along <= p1.y) {
                float across = abs(-d.x * p0.w + d.y * p0.z);
                if (across <= p1.x) {
                  discard;
                }
              }
            }
          }

          vec2 buv = vec2(
            (vWorldPos.x - uUrbanBounds.x) / (uUrbanBounds.z - uUrbanBounds.x),
            (vWorldPos.z - uUrbanBounds.y) / (uUrbanBounds.w - uUrbanBounds.y)
          );
          vec2 edgeDist = min(buv, 1.0 - buv);
          float inCity = smoothstep(-0.02, 0.06, min(edgeDist.x, edgeDist.y));

          float nMacro = vnoise(vWorldPos.xz * 0.005);
          float nMid = vnoise(vWorldPos.xz * 0.045);
          float nFine = vnoise(vWorldPos.xz * 0.45);
          float slope = 1.0 - clamp(vWorldNorm.y, 0.0, 1.0);
          float elevFactor = smoothstep(20.0, 70.0, vWorldPos.y);

          // Natural Korean sage-emerald urban turf, parks, medians & greenbelts (ONLY explicitly paved roads/plazas/walkways are stone!)
          // Calibrated LINEAR-space albedos softened ~16-18% toward warm architectural greens for Namsan-grade lighting & SSAO
          vec3 turfSun = vec3(0.104, 0.148, 0.068);
          vec3 turfMid = vec3(0.080, 0.122, 0.055);
          vec3 turfShade = vec3(0.058, 0.096, 0.044);
          vec3 urbanGreen = mix(turfMid, turfSun, smoothstep(0.28, 0.74, nMacro * 0.65 + nMid * 0.35));
          urbanGreen = mix(urbanGreen, turfShade, smoothstep(0.62, 0.88, nMid) * 0.45);

          // Rich natural Korean pine-oak mountain forest floor (무봉산, 왕배산, 치동천 북측/동측 구릉) beneath dense 3D mountain canopy
          vec3 forestDeep = vec3(0.024, 0.046, 0.022);
          vec3 forestRich = vec3(0.048, 0.079, 0.036);
          vec3 mossSoil = vec3(0.040, 0.048, 0.028);
          vec3 rockSlope = vec3(0.095, 0.092, 0.084);
          float canopyDapple = vnoise(vWorldPos.xz * 0.16);
          vec3 naturalCol = mix(forestDeep, forestRich, clamp(nMacro * 0.55 + nMid * 0.25 + canopyDapple * 0.20, 0.0, 1.0));
          naturalCol = mix(naturalCol, mossSoil, smoothstep(0.14, 0.30, slope) * 0.35 * (1.0 - nFine * 0.4));
          // Subtle granite rock strata only on steep mountain cliffs (> 0.28 slope)
          naturalCol = mix(naturalCol, rockSlope, smoothstep(0.28, 0.52, slope) * 0.62);

          float hillMask = clamp(smoothstep(0.075, 0.20, slope) + elevFactor * 0.80, 0.0, 1.0);
          vec3 baseGround = mix(naturalCol, mix(urbanGreen, naturalCol, hillMask), inCity);

          // Stream-Side Riparian Emerald Park Meadows (오산천, 치동천, 신리천, 송방천, 동탄호수공원)
          float nearChannel = 1.0 - smoothstep(10.0, 58.0, vWaterDist);
          if (nearChannel > 0.001) {
            // Submerged wet gravel/pebble bed strictly inside waterline (< 1.8m)
            float inBed = 1.0 - smoothstep(0.0, 1.8, vWaterDist);
            vec3 riverBedCol = mix(vec3(0.048, 0.046, 0.038), vec3(0.082, 0.078, 0.066), nFine * 0.6 + nMid * 0.4);

            // Natural stone riprap toe along deep carved channel walls (1.2m .. 5.8m)
            float riprapToe = smoothstep(1.2, 2.4, vWaterDist) * (1.0 - smoothstep(3.8, 6.2, vWaterDist));
            vec3 bankStone = mix(vec3(0.115, 0.110, 0.098), vec3(0.155, 0.148, 0.132), nFine);

            // Natural sage-emerald riparian grass & meadow slopes across the full stream corridor (3m .. 55m)
            vec3 riparianLush = mix(vec3(0.066, 0.126, 0.054), vec3(0.100, 0.156, 0.068), nMacro * 0.55 + nMid * 0.45);
            vec3 riparianCol = mix(riparianLush, bankStone, riprapToe * 0.65);

            vec3 channelMix = mix(riparianCol, riverBedCol, inBed);
            baseGround = mix(baseGround, channelMix, clamp(inBed + nearChannel * 0.85, 0.0, 1.0));
          }

          // Fine organic grass/foliage blade micro-grain within 850m of camera (NO gray concrete paver grid on base terrain!)
          float camDist = length(cameraPosition - vWorldPos);
          float microFade = 1.0 - smoothstep(220.0, 850.0, camDist);
          if (microFade > 0.001) {
            float g = vnoise(vWorldPos.xz * 2.8) * 0.55 + vnoise(vWorldPos.xz * 11.5) * 0.45;
            float grassClump = (vnoise(vWorldPos.xz * 0.65) - 0.5) * 0.022;
            baseGround = clamp(
              baseGround + ((g - 0.5) * 0.036 + grassClump) * microFade + (nFine - 0.5) * 0.014,
              0.0,
              1.0
            );
          }

          diffuseColor.rgb *= baseGround;
          `
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          if (uNightLightIntensity > 0.001) {
            vec2 nlUv = vec2(
              (vWorldPos.x - uNightLightBounds.x) * uNightLightBounds.z,
              (vWorldPos.z - uNightLightBounds.y) * uNightLightBounds.w
            );
            if (nlUv.x >= 0.0 && nlUv.x <= 1.0 && nlUv.y >= 0.0 && nlUv.y <= 1.0) {
              vec3 nlPool = texture2D(uNightLightMap, nlUv).rgb;
              vec3 nlLight =
                nlPool.r * vec3(1.0, 0.78, 0.46) * 0.42 +
                nlPool.g * vec3(1.0, 0.68, 0.34) * 0.34 +
                nlPool.b * vec3(0.86, 0.92, 1.0) * 0.24;
              totalEmissiveRadiance += nlLight * (diffuseColor.rgb + 0.08) * uNightLightIntensity;
            }
          }`
        );
    };

    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    mesh.name = 'DongtanTerrain';
    return mesh;
  }
}
