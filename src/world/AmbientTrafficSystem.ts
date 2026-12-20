import * as THREE from 'three';
import type { TrafficSpline } from './RoadAndWaterBuilder';

type VehicleKind = 'sedan' | 'suv' | 'bus';

interface TrafficAgent {
  splineIdx: number;
  dist: number;
  speed: number;
  kind: VehicleKind;
  laneJitter: number;
}

interface PartSpec {
  geom: THREE.BufferGeometry;
  color?: THREE.ColorRepresentation;
}

/** Merges multiple geometries into a single non-indexed BufferGeometry with optional vertex colors */
function mergeVehicleParts(parts: PartSpec[], withColors = false): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const tmpC = new THREE.Color();

  for (const part of parts) {
    const g = part.geom.index ? part.geom.toNonIndexed() : part.geom;
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    const pos = g.getAttribute('position') as THREE.BufferAttribute;
    const norm = g.getAttribute('normal') as THREE.BufferAttribute;
    tmpC.set(part.color ?? 0xffffff);

    for (let i = 0; i < pos.count; i++) {
      positions.push(pos.getX(i), pos.getY(i), pos.getZ(i));
      normals.push(norm.getX(i), norm.getY(i), norm.getZ(i));
      if (withColors) {
        colors.push(tmpC.r, tmpC.g, tmpC.b);
      }
    }
    if (g !== part.geom) g.dispose();
    part.geom.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  if (withColors) {
    out.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }
  out.computeBoundingSphere();
  return out;
}

/** Creates a box with optional top-face X/Z taper (for sloped automotive hoods, windshields & cabins) */
function makeTaperedBox(
  wBottom: number,
  h: number,
  dBottom: number,
  wTop: number,
  dTop: number,
  topShiftZ: number,
  cx: number,
  cy: number,
  cz: number
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(1, 1, 1);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const isTop = y > 0;
    const wx = isTop ? wTop : wBottom;
    const wz = isTop ? dTop : dBottom;
    const sz = isTop ? topShiftZ : 0;
    pos.setXYZ(i, x * wx + cx, y * h + cy, z * wz + cz + sz);
  }
  g.computeVertexNormals();
  return g;
}

function makeBox(w: number, h: number, d: number, x: number, y: number, z: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(x, y, z);
  return g;
}

function makeWheelParts(
  axleX: number,
  frontZ: number,
  rearZ: number,
  radius: number,
  width: number
): PartSpec[] {
  const parts: PartSpec[] = [];
  const positions: [number, number][] = [
    [-axleX, frontZ],
    [axleX, frontZ],
    [-axleX, rearZ],
    [axleX, rearZ],
  ];
  for (const [wx, wz] of positions) {
    const tire = new THREE.CylinderGeometry(radius, radius, width, 12);
    tire.rotateZ(Math.PI * 0.5);
    tire.translate(wx, radius, wz);
    parts.push({ geom: tire, color: '#17191e' });

    const rim = new THREE.CylinderGeometry(radius * 0.58, radius * 0.58, width + 0.03, 10);
    rim.rotateZ(Math.PI * 0.5);
    rim.translate(wx, radius, wz);
    parts.push({ geom: rim, color: '#c0c8d4' });
  }
  return parts;
}

interface VehicleMeshPack {
  body: THREE.InstancedMesh;
  glass: THREE.InstancedMesh;
  trim: THREE.InstancedMesh;
  headlights: THREE.InstancedMesh;
  taillights: THREE.InstancedMesh;
}

/**
 * High-detail multi-part instanced Korean urban traffic:
 * - Modern Korean Sedans (Sonata / Grandeur / K5 / Genesis silhouette)
 * - Korean Mid/Full-size SUVs (Palisade / Sorento / Santa Fe silhouette)
 * - Gyeonggi Red Express M-Buses & Hwaseong Green/Blue City Buses
 * Local orientation: -Z is forward (front headlights), +Z is rear (red LED tail light bar).
 */
export class AmbientTrafficSystem {
  public readonly group = new THREE.Group();
  private readonly agents: TrafficAgent[] = [];
  private sedanPack?: VehicleMeshPack;
  private suvPack?: VehicleMeshPack;
  private busPack?: VehicleMeshPack;

  private headlightMat!: THREE.MeshStandardMaterial;
  private taillightMat!: THREE.MeshStandardMaterial;
  private busLedMat!: THREE.MeshStandardMaterial;

  private readonly dummy = new THREE.Object3D();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpNext = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();

  constructor(private readonly splines: TrafficSpline[]) {
    this.group.name = 'AmbientTraffic';
    this.dummy.rotation.order = 'YXZ';
    if (!splines.length) return;
    this.spawnAgents();
  }

  private spawnAgents(): void {
    const MAX_AGENTS = 320;
    const step = Math.max(1, Math.floor(this.splines.length / MAX_AGENTS));

    const sedanIndices: number[] = [];
    const suvIndices: number[] = [];
    const busIndices: number[] = [];

    for (let sIdx = 0; sIdx < this.splines.length && this.agents.length < MAX_AGENTS; sIdx += step) {
      const sp = this.splines[sIdx];
      const agentIdx = this.agents.length;
      const mod = agentIdx % 11;
      const kind: VehicleKind = mod === 0 ? 'bus' : mod % 3 === 0 ? 'suv' : 'sedan';
      const speedMult =
        kind === 'bus'
          ? 0.80
          : kind === 'suv'
            ? 0.90 + ((agentIdx * 13) % 18) * 0.01
            : 0.92 + ((agentIdx * 17) % 22) * 0.01;

      // Slight lane-choice offset on wider multi-lane roads so traffic spreads across lanes
      const laneJitter =
        kind === 'bus'
          ? 0.25
          : ((agentIdx % 3) - 1) * Math.min(1.6, Math.abs(sp.laneOffset) * 0.35);

      this.agents.push({
        splineIdx: sIdx,
        dist: (agentIdx * 73.1 + 19.4) % sp.totalLen,
        speed: sp.speedLimit * speedMult,
        kind,
        laneJitter,
      });

      if (kind === 'bus') busIndices.push(agentIdx);
      else if (kind === 'suv') suvIndices.push(agentIdx);
      else sedanIndices.push(agentIdx);
    }

    const carPaintMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      metalness: 0.58,
      roughness: 0.26,
    });
    const busPaintMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      metalness: 0.32,
      roughness: 0.34,
    });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x162432,
      metalness: 0.88,
      roughness: 0.08,
    });
    const trimMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      metalness: 0.38,
      roughness: 0.58,
    });
    this.headlightMat = new THREE.MeshStandardMaterial({
      color: 0xf8fbff,
      emissive: new THREE.Color(0xfff1d6),
      emissiveIntensity: 0.65,
      roughness: 0.15,
    });
    this.taillightMat = new THREE.MeshStandardMaterial({
      color: 0xcc1820,
      emissive: new THREE.Color(0xff1a24),
      emissiveIntensity: 0.85,
      roughness: 0.2,
    });
    this.busLedMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      emissive: new THREE.Color(0xff4020),
      emissiveIntensity: 0.85,
      roughness: 0.2,
    });

    // Authentic Korean car paint distribution (Pearl White, Silver, Titanium Gray, Black, Deep Navy, Warm Silver)
    const carPalette = [
      '#f4f6f9',
      '#e5e9f0',
      '#cfd6df',
      '#586475',
      '#202833',
      '#1e3554',
      '#dce1e7',
      '#3c4756',
      '#f8fafc',
      '#6d7887',
    ];
    const suvPalette = [
      '#f1f5f9',
      '#242c38',
      '#475569',
      '#d4dae2',
      '#1d344f',
      '#394642',
      '#e8ecf1',
    ];
    // Gyeonggi Red Express M-Bus (#c9262e), Hwaseong Teal/Green City Bus (#177d5c), Gyeonggi Blue Trunk Bus (#1f5fa8)
    const busPalette = ['#c9262e', '#177d5c', '#c9262e', '#1f5fa8', '#177d5c'];

    if (sedanIndices.length > 0) {
      this.sedanPack = this.buildSedanPack(
        sedanIndices.length,
        carPaintMat,
        glassMat,
        trimMat,
        carPalette
      );
    }
    if (suvIndices.length > 0) {
      this.suvPack = this.buildSuvPack(
        suvIndices.length,
        carPaintMat,
        glassMat,
        trimMat,
        suvPalette
      );
    }
    if (busIndices.length > 0) {
      this.busPack = this.buildBusPack(
        busIndices.length,
        busPaintMat,
        glassMat,
        trimMat,
        busPalette
      );
    }
  }

  private buildSedanPack(
    count: number,
    bodyMat: THREE.Material,
    glassMat: THREE.Material,
    trimMat: THREE.Material,
    palette: string[]
  ): VehicleMeshPack {
    // Sedan dimensions: W=1.86m, H=1.44m, L=4.78m (-Z front, +Z rear)
    const bodyGeom = mergeVehicleParts([
      // Main lower body + slightly tapered shoulder
      { geom: makeTaperedBox(1.86, 0.56, 4.72, 1.80, 4.54, 0.06, 0, 0.58, 0) },
      // Sleek hood slope toward -Z
      { geom: makeTaperedBox(1.76, 0.14, 1.48, 1.66, 1.24, 0.14, 0, 0.89, -1.46) },
      // Cabin upper body & roof (pillars & roof cap)
      { geom: makeTaperedBox(1.66, 0.52, 2.38, 1.42, 1.42, 0.08, 0, 1.12, 0.14) },
      // Rear trunk decklip
      { geom: makeTaperedBox(1.74, 0.14, 0.96, 1.64, 0.82, -0.06, 0, 0.90, 1.78) },
      // Side mirrors (body-colored caps)
      { geom: makeBox(0.18, 0.11, 0.16, -0.96, 0.96, -0.58) },
      { geom: makeBox(0.18, 0.11, 0.16, 0.96, 0.96, -0.58) },
    ]);

    const glassGeom = mergeVehicleParts([
      // Sloped windshield + side greenhouse + rear window slightly proud of cabin core
      { geom: makeTaperedBox(1.69, 0.44, 2.28, 1.46, 1.36, 0.08, 0, 1.11, 0.14) },
    ]);

    const trimGeom = mergeVehicleParts(
      [
        // Dark lower bumper skirts, front radiator grille, rear diffuser
        { geom: makeBox(1.82, 0.18, 4.78, 0, 0.28, 0), color: '#20242a' },
        { geom: makeBox(1.18, 0.24, 0.12, 0, 0.52, -2.35), color: '#181b20' },
        { geom: makeBox(1.42, 0.14, 0.10, 0, 0.34, 2.36), color: '#252930' },
        // License plates (white Korean plate front & rear)
        { geom: makeBox(0.52, 0.12, 0.04, 0, 0.42, -2.40), color: '#eef2f6' },
        { geom: makeBox(0.52, 0.12, 0.04, 0, 0.56, 2.38), color: '#eef2f6' },
        ...makeWheelParts(0.84, -1.42, 1.40, 0.34, 0.24),
      ],
      true
    );

    const headGeom = mergeVehicleParts([
      // Sleek Korean LED front headlights (-Z)
      { geom: makeBox(0.46, 0.12, 0.12, -0.64, 0.68, -2.33) },
      { geom: makeBox(0.46, 0.12, 0.12, 0.64, 0.68, -2.33) },
      // Thin DRL accent strip
      { geom: makeBox(1.62, 0.04, 0.08, 0, 0.77, -2.33) },
    ]);

    const tailGeom = mergeVehicleParts([
      // Signature Korean horizontal full-width red LED tail light bar (+Z)
      { geom: makeBox(1.68, 0.11, 0.10, 0, 0.78, 2.34) },
    ]);

    return this.createPack(
      count,
      bodyGeom,
      glassGeom,
      trimGeom,
      headGeom,
      tailGeom,
      bodyMat,
      glassMat,
      trimMat,
      this.headlightMat,
      this.taillightMat,
      palette
    );
  }

  private buildSuvPack(
    count: number,
    bodyMat: THREE.Material,
    glassMat: THREE.Material,
    trimMat: THREE.Material,
    palette: string[]
  ): VehicleMeshPack {
    // Korean SUV dimensions: W=1.96m, H=1.74m, L=4.92m
    const bodyGeom = mergeVehicleParts([
      { geom: makeTaperedBox(1.96, 0.68, 4.86, 1.90, 4.72, 0.04, 0, 0.68, 0) },
      { geom: makeTaperedBox(1.86, 0.16, 1.46, 1.78, 1.32, 0.10, 0, 1.04, -1.56) },
      // Boxier tall SUV cabin extending back to tailgate
      { geom: makeTaperedBox(1.82, 0.64, 3.16, 1.58, 2.52, 0.16, 0, 1.34, 0.56) },
      // Side mirrors
      { geom: makeBox(0.20, 0.14, 0.18, -1.03, 1.12, -0.66) },
      { geom: makeBox(0.20, 0.14, 0.18, 1.03, 1.12, -0.66) },
    ]);

    const glassGeom = mergeVehicleParts([
      { geom: makeTaperedBox(1.85, 0.54, 3.04, 1.61, 2.44, 0.16, 0, 1.34, 0.55) },
    ]);

    const trimGeom = mergeVehicleParts(
      [
        // SUV wheel-arch cladding & skid plates
        { geom: makeBox(1.98, 0.22, 4.92, 0, 0.34, 0), color: '#1f2329' },
        { geom: makeBox(1.26, 0.36, 0.12, 0, 0.66, -2.42), color: '#191c22' },
        // Silver roof rails
        { geom: makeBox(0.06, 0.06, 2.15, -0.68, 1.69, 0.64), color: '#b9c2ce' },
        { geom: makeBox(0.06, 0.06, 2.15, 0.68, 1.69, 0.64), color: '#b9c2ce' },
        // Plates
        { geom: makeBox(0.52, 0.12, 0.04, 0, 0.46, -2.47), color: '#eef2f6' },
        { geom: makeBox(0.52, 0.12, 0.04, 0, 0.68, 2.46), color: '#eef2f6' },
        ...makeWheelParts(0.90, -1.48, 1.48, 0.39, 0.26),
      ],
      true
    );

    const headGeom = mergeVehicleParts([
      { geom: makeBox(0.42, 0.18, 0.12, -0.72, 0.80, -2.41) },
      { geom: makeBox(0.42, 0.18, 0.12, 0.72, 0.80, -2.41) },
    ]);

    const tailGeom = mergeVehicleParts([
      { geom: makeBox(1.76, 0.15, 0.10, 0, 0.96, 2.43) },
    ]);

    return this.createPack(
      count,
      bodyGeom,
      glassGeom,
      trimGeom,
      headGeom,
      tailGeom,
      bodyMat,
      glassMat,
      trimMat,
      this.headlightMat,
      this.taillightMat,
      palette
    );
  }

  private buildBusPack(
    count: number,
    bodyMat: THREE.Material,
    glassMat: THREE.Material,
    trimMat: THREE.Material,
    palette: string[]
  ): VehicleMeshPack {
    // Korean Gyeonggi M-Bus / City Bus: W=2.50m, H=3.24m, L=11.2m
    const bodyGeom = mergeVehicleParts([
      // Lower body skirt + waist band
      { geom: makeBox(2.50, 1.12, 11.1, 0, 0.96, 0) },
      // Upper roof fascia & pillars frame
      { geom: makeTaperedBox(2.46, 1.56, 11.0, 2.34, 10.65, 0.14, 0, 2.26, 0.04) },
      // Roof cap
      { geom: makeBox(2.34, 0.14, 10.6, 0, 3.08, 0.12) },
    ]);

    const glassGeom = mergeVehicleParts([
      // Panoramic tinted side passenger windows
      { geom: makeBox(2.52, 1.18, 9.55, 0, 2.18, 0.36) },
      // Tall sloped front bus windshield (-Z)
      { geom: makeTaperedBox(2.38, 1.52, 0.36, 2.28, 0.24, 0.16, 0, 2.02, -5.42) },
      // Rear window (+Z)
      { geom: makeBox(2.14, 0.96, 0.12, 0, 2.24, 5.52) },
    ]);

    const trimGeom = mergeVehicleParts(
      [
        // Dark bumpers, lower rocker trim, bus side mirror arms
        { geom: makeBox(2.52, 0.32, 11.22, 0, 0.42, 0), color: '#22262e' },
        // White/silver Korean bus side livery stripe along waist
        { geom: makeBox(2.53, 0.20, 10.8, 0, 1.48, 0.05), color: '#f1f5f9' },
        // Rooftop white/gray HVAC air-conditioning condenser unit
        { geom: makeTaperedBox(1.86, 0.34, 3.85, 1.66, 3.35, 0, 0, 3.30, 0.25), color: '#d8dee6' },
        // Long coach mirrors
        { geom: makeBox(0.18, 0.36, 0.22, -1.34, 2.15, -5.48), color: '#1b1e24' },
        { geom: makeBox(0.18, 0.36, 0.22, 1.34, 2.15, -5.48), color: '#1b1e24' },
        // Korean yellow commercial license plate
        { geom: makeBox(0.58, 0.18, 0.05, 0, 0.62, -5.62), color: '#f2b705' },
        { geom: makeBox(0.58, 0.18, 0.05, 0, 0.72, 5.62), color: '#f2b705' },
        ...makeWheelParts(1.14, -3.25, 3.15, 0.52, 0.34),
      ],
      true
    );

    const headGeom = mergeVehicleParts([
      // Dual front bus headlamps (-Z)
      { geom: makeBox(0.48, 0.20, 0.12, -0.92, 0.86, -5.56) },
      { geom: makeBox(0.48, 0.20, 0.12, 0.92, 0.86, -5.56) },
    ]);

    const tailGeom = mergeVehicleParts(
      [
        // Rear red tail light clusters + upper brake markers (+Z)
        { geom: makeBox(0.32, 0.42, 0.10, -1.02, 1.05, 5.58), color: '#ff2222' },
        { geom: makeBox(0.32, 0.42, 0.10, 1.02, 1.05, 5.58), color: '#ff2222' },
        { geom: makeBox(0.65, 0.10, 0.08, 0, 2.94, 5.52), color: '#ff2222' },
        // Front amber LED route number board ("M4108 / 6001") above windshield (-Z)
        { geom: makeBox(1.52, 0.24, 0.08, 0, 2.86, -5.42), color: '#ffaa1d' },
      ],
      true
    );

    return this.createPack(
      count,
      bodyGeom,
      glassGeom,
      trimGeom,
      headGeom,
      tailGeom,
      bodyMat,
      glassMat,
      trimMat,
      this.headlightMat,
      this.busLedMat,
      palette
    );
  }

  private createPack(
    count: number,
    bodyGeom: THREE.BufferGeometry,
    glassGeom: THREE.BufferGeometry,
    trimGeom: THREE.BufferGeometry,
    headGeom: THREE.BufferGeometry,
    tailGeom: THREE.BufferGeometry,
    bodyMat: THREE.Material,
    glassMat: THREE.Material,
    trimMat: THREE.Material,
    headMat: THREE.Material,
    tailMat: THREE.Material,
    palette: string[]
  ): VehicleMeshPack {
    const body = new THREE.InstancedMesh(bodyGeom, bodyMat, count);
    body.castShadow = true;
    body.receiveShadow = true;
    body.frustumCulled = false;

    const glass = new THREE.InstancedMesh(glassGeom, glassMat, count);
    glass.frustumCulled = false;

    const trim = new THREE.InstancedMesh(trimGeom, trimMat, count);
    trim.frustumCulled = false;

    const headlights = new THREE.InstancedMesh(headGeom, headMat, count);
    headlights.frustumCulled = false;

    const taillights = new THREE.InstancedMesh(tailGeom, tailMat, count);
    taillights.frustumCulled = false;

    const col = new THREE.Color();
    for (let i = 0; i < count; i++) {
      col.set(palette[i % palette.length]);
      body.setColorAt(i, col);
    }
    if (body.instanceColor) body.instanceColor.needsUpdate = true;

    this.group.add(body, glass, trim, headlights, taillights);
    return { body, glass, trim, headlights, taillights };
  }

  private setPackMatrix(pack: VehicleMeshPack, idx: number, mat: THREE.Matrix4): void {
    pack.body.setMatrixAt(idx, mat);
    pack.glass.setMatrixAt(idx, mat);
    pack.trim.setMatrixAt(idx, mat);
    pack.headlights.setMatrixAt(idx, mat);
    pack.taillights.setMatrixAt(idx, mat);
  }

  private markPackNeedsUpdate(pack?: VehicleMeshPack): void {
    if (!pack) return;
    pack.body.instanceMatrix.needsUpdate = true;
    pack.glass.instanceMatrix.needsUpdate = true;
    pack.trim.instanceMatrix.needsUpdate = true;
    pack.headlights.instanceMatrix.needsUpdate = true;
    pack.taillights.instanceMatrix.needsUpdate = true;
  }

  private readonly hiddenMatrix = new THREE.Matrix4().makeScale(0, 0, 0);

  public update(dt: number, nightMix: number, cameraPos?: THREE.Vector3): void {
    if (!this.agents.length) return;

    if (this.headlightMat) {
      this.headlightMat.emissiveIntensity = THREE.MathUtils.lerp(0.35, 4.2, nightMix);
    }
    if (this.taillightMat) {
      this.taillightMat.emissiveIntensity = THREE.MathUtils.lerp(0.55, 3.6, nightMix);
    }
    if (this.busLedMat) {
      this.busLedMat.emissiveIntensity = THREE.MathUtils.lerp(0.65, 3.4, nightMix);
    }

    // Disable vehicle shadow casting when camera is high overhead (> 420m) to save shadow-pass cost
    if (cameraPos) {
      const castShadows = cameraPos.y < 420;
      if (this.sedanPack) this.sedanPack.body.castShadow = castShadows;
      if (this.suvPack) this.suvPack.body.castShadow = castShadows;
      if (this.busPack) this.busPack.body.castShadow = castShadows;
    }

    const cullDistSq = 1300 * 1300;
    let sedanPtr = 0;
    let suvPtr = 0;
    let busPtr = 0;

    for (let i = 0; i < this.agents.length; i++) {
      const ag = this.agents[i];
      const sp = this.splines[ag.splineIdx];
      ag.dist = (ag.dist + ag.speed * dt) % sp.totalLen;

      this.sampleSpline(sp, ag.dist, this.tmpPos, this.tmpDir);

      // Cull vehicles deep inside the horizon distance-blur zone (> 1,300m)
      if (cameraPos) {
        const dx = this.tmpPos.x - cameraPos.x;
        const dz = this.tmpPos.z - cameraPos.z;
        if (dx * dx + dz * dz > cullDistSq) {
          if (ag.kind === 'bus' && this.busPack) {
            this.setPackMatrix(this.busPack, busPtr++, this.hiddenMatrix);
          } else if (ag.kind === 'suv' && this.suvPack) {
            this.setPackMatrix(this.suvPack, suvPtr++, this.hiddenMatrix);
          } else if (this.sedanPack) {
            this.setPackMatrix(this.sedanPack, sedanPtr++, this.hiddenMatrix);
          }
          continue;
        }
      }

      // Right-hand driving lane offset in XZ
      this.tmpRight.set(-this.tmpDir.z, 0, this.tmpDir.x);
      if (this.tmpRight.lengthSq() > 1e-6) {
        this.tmpRight.normalize();
        this.tmpPos.addScaledVector(this.tmpRight, sp.laneOffset + ag.laneJitter);
      }

      const yaw = Math.atan2(this.tmpDir.x, this.tmpDir.z) + Math.PI;
      const pitch = Math.asin(THREE.MathUtils.clamp(this.tmpDir.y, -0.35, 0.35));
      this.dummy.position.copy(this.tmpPos);
      this.dummy.rotation.set(pitch, yaw, 0);
      this.dummy.scale.set(1, 1, 1);
      this.dummy.updateMatrix();

      if (ag.kind === 'bus' && this.busPack) {
        this.setPackMatrix(this.busPack, busPtr++, this.dummy.matrix);
      } else if (ag.kind === 'suv' && this.suvPack) {
        this.setPackMatrix(this.suvPack, suvPtr++, this.dummy.matrix);
      } else if (this.sedanPack) {
        this.setPackMatrix(this.sedanPack, sedanPtr++, this.dummy.matrix);
      }
    }

    this.markPackNeedsUpdate(this.sedanPack);
    this.markPackNeedsUpdate(this.suvPack);
    this.markPackNeedsUpdate(this.busPack);
  }

  private sampleSpline(
    sp: TrafficSpline,
    dist: number,
    outPos: THREE.Vector3,
    outDir: THREE.Vector3
  ): void {
    const cum = sp.cumulativeLen;
    let lo = 0;
    let hi = cum.length - 2;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (cum[mid] <= dist) lo = mid;
      else hi = mid - 1;
    }
    const segLen = Math.max(0.01, cum[lo + 1] - cum[lo]);
    const t = THREE.MathUtils.clamp((dist - cum[lo]) / segLen, 0, 1);
    const p0 = sp.pts[lo];
    const p1 = sp.pts[lo + 1];
    outPos.lerpVectors(p0, p1, t);
    this.tmpNext.subVectors(p1, p0);
    if (this.tmpNext.lengthSq() > 1e-5) {
      outDir.copy(this.tmpNext).normalize();
    } else {
      outDir.set(0, 0, 1);
    }
  }
}
