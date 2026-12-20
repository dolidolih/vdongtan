import RAPIER from '@dimforge/rapier3d-compat';
import type { BuildingRecord } from '../types/world';
import type { TerrainSystem } from '../world/TerrainSampler';

interface PhysicsChunk {
  key: string;
  gx: number;
  gz: number;
  body: RAPIER.RigidBody;
}

export class StreamingPhysicsWorld {
  public readonly world: RAPIER.World;
  private readonly chunkSize = 500.0;
  private readonly buildingsByCell = new Map<string, BuildingRecord[]>();
  private readonly activeChunks = new Map<string, PhysicsChunk>();
  private lastCenterGx = Number.NaN;
  private lastCenterGz = Number.NaN;

  private constructor(
    world: RAPIER.World,
    buildings: BuildingRecord[],
    private readonly terrain: TerrainSystem
  ) {
    this.world = world;
    for (const b of buildings) {
      const gx = Math.floor(b.cx / this.chunkSize);
      const gz = Math.floor(b.cz / this.chunkSize);
      const key = `${gx}_${gz}`;
      let list = this.buildingsByCell.get(key);
      if (!list) {
        list = [];
        this.buildingsByCell.set(key, list);
      }
      list.push(b);
    }
  }

  public static async create(
    buildings: BuildingRecord[],
    terrain: TerrainSystem
  ): Promise<StreamingPhysicsWorld> {
    await RAPIER.init();
    const world = new RAPIER.World({ x: 0.0, y: -20.0, z: 0.0 });
    return new StreamingPhysicsWorld(world, buildings, terrain);
  }

  /** Ensures a 3x3 chunk (1.5km x 1.5km) physics bubble is active around (x, z) */
  public updateBubble(x: number, z: number): void {
    const gx = Math.floor(x / this.chunkSize);
    const gz = Math.floor(z / this.chunkSize);
    if (gx === this.lastCenterGx && gz === this.lastCenterGz) return;

    this.lastCenterGx = gx;
    this.lastCenterGz = gz;

    const needed = new Set<string>();
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = gx + dx;
        const cz = gz + dz;
        const key = `${cx}_${cz}`;
        needed.add(key);
        if (!this.activeChunks.has(key)) {
          this.materializeChunk(cx, cz, key);
        }
      }
    }

    for (const [key, chunk] of this.activeChunks) {
      if (!needed.has(key)) {
        this.world.removeRigidBody(chunk.body);
        this.activeChunks.delete(key);
      }
    }
  }

  public step(dt: number): void {
    this.world.timestep = Math.min(dt, 1 / 30);
    this.world.step();
  }

  public get activeChunkCount(): number {
    return this.activeChunks.size;
  }

  private materializeChunk(gx: number, gz: number, key: string): void {
    const bodyDesc = RAPIER.RigidBodyDesc.fixed();
    const body = this.world.createRigidBody(bodyDesc);

    // 1. Terrain surface trimesh for this 500m x 500m cell (24x24 grid = ~20.8m triangles)
    const minX = gx * this.chunkSize;
    const minZ = gz * this.chunkSize;
    const { vertices, indices } = this.terrain.samplePatchTrimesh(
      minX,
      minZ,
      this.chunkSize,
      24
    );
    const terrainCol = RAPIER.ColliderDesc.trimesh(vertices, indices).setFriction(0.9);
    this.world.createCollider(terrainCol, body);

    // 2. Building wall segment cuboids (handles L-shape / V-shape apartment courtyards cleanly!)
    const list = this.buildingsByCell.get(key);
    if (list) {
      for (const b of list) {
        const ring = b.footprint;
        const halfH = (b.height + 2.0) * 0.5;
        const centerY = b.baseY - 1.0 + halfH;

        for (let i = 0; i < ring.length; i++) {
          const p0 = ring[i];
          const p1 = ring[(i + 1) % ring.length];
          const dx = p1[0] - p0[0];
          const dz = p1[1] - p0[1];
          const len = Math.hypot(dx, dz);
          if (len < 0.8) continue;

          const mx = (p0[0] + p1[0]) * 0.5;
          const mz = (p0[1] + p1[1]) * 0.5;
          const yaw = -Math.atan2(dz, dx);
          const halfYaw = yaw * 0.5;

          const wallDesc = RAPIER.ColliderDesc.cuboid(len * 0.5, halfH, 0.45)
            .setTranslation(mx, centerY, mz)
            .setRotation({
              x: 0,
              y: Math.sin(halfYaw),
              z: 0,
              w: Math.cos(halfYaw),
            })
            .setFriction(0.4);
          this.world.createCollider(wallDesc, body);
        }
      }
    }

    this.activeChunks.set(key, { key, gx, gz, body });
  }
}
