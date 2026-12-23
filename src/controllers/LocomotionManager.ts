import * as THREE from 'three';
import RAPIER from '@dimforge/rapier3d-compat';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { LocomotionMode } from '../types/world';
import type { StreamingPhysicsWorld } from '../physics/StreamingPhysicsWorld';
import type { TerrainSystem } from '../world/TerrainSampler';

export function detectMobileDevice(): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.matchMedia('(pointer: coarse)').matches ||
    (window.innerWidth <= 820 && navigator.maxTouchPoints > 0)
  );
}

export class LocomotionManager {
  public mode: LocomotionMode = 'fly';
  public flySpeed = 55.0; // m/s
  public currentSpeedDisplay = 0; // m/s or km/h depending on mode
  public walkThirdPerson = false;
  public driveHoodCam = false;
  public readonly isMobile: boolean;

  public readonly orbit: OrbitControls;
  private readonly keys = new Set<string>();
  private yaw = 0.2;
  private pitch = -0.22;
  private targetYaw = 0.2;
  private targetPitch = -0.22;
  private readonly flyVel = new THREE.Vector3();
  private driveLookYawOffset = 0;
  private driveLookPitchOffset = 0;

  // Smooth parabolic-arc glide state (double-tap, double-click, and landmark teleports)
  private glideActive = false;
  private glideElapsed = 0;
  private glideDuration = 0.65;
  private glideArcHeight = 0;
  private readonly glideStartPos = new THREE.Vector3();
  private readonly glideTargetPos = new THREE.Vector3();
  private glideHasTargetYawPitch = false;
  private glideStartYaw = 0;
  private glideStartPitch = -0.22;
  private glideEndYaw = 0;
  private glideEndPitch = -0.22;

  // Touch interaction state (1-finger drag look, double-tap glide, 2-finger pinch zoom)
  private touchActive = false;
  private touchMoved = false;
  private touchStartX = 0;
  private touchStartY = 0;
  private lastTouchX = 0;
  private lastTouchY = 0;
  private lastTapTime = 0;
  private lastTapX = 0;
  private lastTapY = 0;
  private pinchPrevDist = 0;

  private readonly touchRaycaster = new THREE.Raycaster();
  private readonly touchNdc = new THREE.Vector2();

  // Walk character physics & visual avatar
  private charBody!: RAPIER.RigidBody;
  private charCollider!: RAPIER.Collider;
  private charController!: RAPIER.KinematicCharacterController;
  private walkVelY = 0;
  private readonly avatarGroup = new THREE.Group();

  // Drive vehicle physics & visual Korean EV sedan
  private carBody!: RAPIER.RigidBody;
  private carCollider!: RAPIER.Collider;
  private readonly carGroup = new THREE.Group();
  private readonly wheelMeshes: THREE.Object3D[] = [];
  private brakeLightMat!: THREE.MeshStandardMaterial;
  private headLightL!: THREE.SpotLight;
  private headLightR!: THREE.SpotLight;
  private steerAngle = 0;
  private carForwardSpeed = 0;

  private onModeChangeCb?: (mode: LocomotionMode) => void;
  private onToastCb?: (msg: string | null) => void;
  private pointerLockToastTimer: number | null = null;
  private walkCarToastActive = false;

  constructor(
    private readonly camera: THREE.PerspectiveCamera,
    private readonly domElement: HTMLElement,
    private readonly scene: THREE.Scene,
    private readonly physics: StreamingPhysicsWorld,
    private readonly terrain: TerrainSystem
  ) {
    this.isMobile = detectMobileDevice();

    this.orbit = new OrbitControls(this.camera, this.domElement);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = 0.07;
    this.orbit.maxPolarAngle = Math.PI * 0.492;
    this.orbit.minDistance = 25;
    this.orbit.maxDistance = 8500;
    // Disable ALL left-click/right-click drag orbiting; camera direction uses Right-Click Pointer Lock (PC) or touch drag (mobile)
    this.orbit.enableRotate = false;
    this.orbit.enablePan = false;
    this.orbit.enableZoom = true;
    this.orbit.mouseButtons = {
      LEFT: null as unknown as THREE.MOUSE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: null as unknown as THREE.MOUSE,
    };
    this.orbit.touches = {
      ONE: null as unknown as THREE.TOUCH,
      TWO: null as unknown as THREE.TOUCH,
    };
    this.orbit.enabled = false;

    this.domElement.style.touchAction = 'none';

    this.initWalkCharacter();
    this.initDriveVehicle();
    this.bindInputEvents();
  }

  /** Smoothly glides the camera toward a tapped/double-clicked 3D point (mobile double-tap & desktop quick-move) */
  public glideToScreenPoint(clientX: number, clientY: number): void {
    const rect = this.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    this.touchNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.touchNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.touchRaycaster.setFromCamera(this.touchNdc, this.camera);

    const hits = this.touchRaycaster.intersectObject(this.terrain.mesh, false);
    const curPos = this.camera.position.clone();
    const curGround = this.terrain.getHeightAt(curPos.x, curPos.z);
    const curClearance = THREE.MathUtils.clamp(curPos.y - curGround, 26, 180);

    let dest: THREE.Vector3;
    if (hits.length > 0) {
      const hitPt = hits[0].point;
      // Keep a comfortable viewing pullback toward current camera so user sees the tapped target cleanly
      const toCam = curPos.clone().sub(hitPt);
      toCam.y = 0;
      const horizDist = toCam.length();
      const pullback = Math.min(horizDist * 0.35, 95);
      if (horizDist > 1e-3) {
        toCam.multiplyScalar(pullback / horizDist);
      }
      const tx = hitPt.x + toCam.x;
      const tz = hitPt.z + toCam.z;
      const tGround = this.terrain.getHeightAt(tx, tz);
      const targetAlt = Math.max(tGround + 22, tGround + curClearance * 0.78);
      dest = new THREE.Vector3(tx, targetAlt, tz);
    } else {
      // Tapped sky/horizon: glide smoothly forward along the tapped ray
      const rayDir = this.touchRaycaster.ray.direction.clone().normalize();
      dest = curPos.clone().addScaledVector(rayDir, 145);
      const tGround = this.terrain.getHeightAt(dest.x, dest.z);
      dest.y = Math.max(dest.y, tGround + 24);
    }

    if (this.mode !== 'fly') {
      this.setMode('fly');
    }
    this.startParabolicGlide(dest, false, 0, 0);
    if (this.mode === 'walk' || this.mode === 'drive') {
      this.physics.updateBubble(dest.x, dest.z);
    }
  }

  private startParabolicGlide(
    dest: THREE.Vector3,
    rotateToTarget: boolean,
    endYaw: number,
    endPitch: number
  ): void {
    const dist = this.camera.position.distanceTo(dest);
    this.glideStartPos.copy(this.camera.position);
    this.glideTargetPos.copy(dest);
    this.glideElapsed = 0;
    this.glideDuration = THREE.MathUtils.clamp(0.45 + dist * 0.00055, 0.52, 1.35);
    this.glideArcHeight = THREE.MathUtils.clamp(dist * 0.14, 14, 165);
    this.glideHasTargetYawPitch = rotateToTarget;
    this.glideStartYaw = this.yaw;
    this.glideStartPitch = this.pitch;
    this.glideEndYaw = endYaw;
    this.glideEndPitch = endPitch;
    this.flyVel.set(0, 0, 0);
    this.glideActive = true;
  }

  public onModeChanged(cb: (mode: LocomotionMode) => void): void {
    this.onModeChangeCb = cb;
  }

  public onActionToast(cb: (msg: string | null) => void): void {
    this.onToastCb = cb;
  }

  public getFocusPosition(out = new THREE.Vector3()): THREE.Vector3 {
    if (this.mode === 'overview') {
      return out.copy(this.orbit.target);
    }
    if (this.mode === 'walk') {
      const t = this.charBody.translation();
      return out.set(t.x, t.y, t.z);
    }
    if (this.mode === 'drive') {
      const t = this.carBody.translation();
      return out.set(t.x, t.y, t.z);
    }
    return out.copy(this.camera.position);
  }

  public getHeadingRadians(): number {
    if (this.mode === 'drive') {
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.carGroup.quaternion);
      return Math.atan2(fwd.x, -fwd.z);
    }
    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    return Math.atan2(dir.x, -dir.z);
  }

  public toggleCameraSubmode(): void {
    if (this.mode === 'walk') {
      this.walkThirdPerson = !this.walkThirdPerson;
      this.avatarGroup.visible = this.walkThirdPerson;
    } else if (this.mode === 'drive') {
      this.driveHoodCam = !this.driveHoodCam;
    } else if (this.mode === 'fly') {
      // Toggle architectural telephoto vs wide lens in Fly mode
      this.camera.fov = this.camera.fov < 50 ? 62 : 42;
      this.camera.updateProjectionMatrix();
    }
  }

  public setNightHeadlights(nightMix: number): void {
    const on = nightMix > 0.25;
    const intensity = on ? THREE.MathUtils.lerp(5, 95, nightMix) : 0;
    this.headLightL.intensity = intensity;
    this.headLightR.intensity = intensity;
  }

  /** Sets an exact camera pose in Fly mode (used for default Dongtan Station hero framing) */
  public setCameraPose(x: number, y: number, z: number, yaw: number, pitch: number): void {
    this.glideActive = false;
    this.flyVel.set(0, 0, 0);
    this.yaw = yaw;
    this.targetYaw = yaw;
    this.pitch = THREE.MathUtils.clamp(pitch, -Math.PI * 0.47, Math.PI * 0.47);
    this.targetPitch = this.pitch;
    this.camera.position.set(x, y, z);
    this.applyLookEuler();
  }

  /** Teleports active player/camera/vehicle cleanly to a landmark or minimap coordinate */
  public teleportTo(x: number, z: number, heading = 0): void {
    const groundY = this.terrain.getHeightAt(x, z);

    if (this.mode === 'overview') {
      this.glideActive = false;
      this.yaw = heading;
      this.targetYaw = heading;
      this.orbit.target.set(x, groundY + 10, z);
      this.camera.position.set(x - Math.sin(heading) * 520, groundY + 380, z + Math.cos(heading) * 520);
      this.orbit.update();
    } else if (this.mode === 'fly') {
      const dest = new THREE.Vector3(
        x - Math.sin(heading) * 150,
        groundY + 135,
        z + Math.cos(heading) * 150
      );
      if (this.camera.position.distanceTo(dest) < 4200 && this.camera.position.distanceTo(dest) > 8) {
        this.startParabolicGlide(dest, true, heading, -0.32);
      } else {
        this.setCameraPose(dest.x, dest.y, dest.z, heading, -0.32);
      }
    } else if (this.mode === 'walk') {
      this.glideActive = false;
      this.physics.updateBubble(x, z);
      this.yaw = heading;
      this.targetYaw = heading;
      this.pitch = -0.05;
      this.targetPitch = -0.05;
      this.charBody.setNextKinematicTranslation({ x, y: groundY + 1.45, z });
      this.charBody.setTranslation({ x, y: groundY + 1.45, z }, true);
      this.walkVelY = 0;
      // Park car nearby so user can hop in anytime
      this.placeVehicleAt(x + 4.5, z + 2.5, heading);
    } else if (this.mode === 'drive') {
      this.glideActive = false;
      this.physics.updateBubble(x, z);
      this.yaw = heading;
      this.targetYaw = heading;
      this.placeVehicleAt(x, z, heading);
    }
  }

  public setMode(next: LocomotionMode): void {
    if (next === this.mode) return;

    const focus = this.getFocusPosition();
    const groundY = this.terrain.getHeightAt(focus.x, focus.z);
    this.physics.updateBubble(focus.x, focus.z);

    if (document.pointerLockElement && next === 'overview') {
      document.exitPointerLock();
    }

    const prev = this.mode;
    this.mode = next;
    this.flyVel.set(0, 0, 0);
    this.targetYaw = this.yaw;
    this.targetPitch = this.pitch;
    this.orbit.enabled = next === 'overview';
    this.avatarGroup.visible = next === 'walk' && this.walkThirdPerson;

    if (next === 'overview') {
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      const tx = focus.x + dir.x * 120;
      const tz = focus.z + dir.z * 120;
      this.orbit.target.set(tx, this.terrain.getHeightAt(tx, tz) + 15, tz);
      if (this.camera.position.y < groundY + 90) {
        this.camera.position.set(focus.x - 220, groundY + 260, focus.z + 260);
      }
      this.orbit.update();
    } else if (next === 'fly') {
      if (prev === 'walk' || prev === 'drive') {
        this.camera.position.set(focus.x, Math.max(this.camera.position.y, groundY + 45), focus.z + 35);
        this.pitch = -0.25;
      } else {
        const dir = new THREE.Vector3();
        this.camera.getWorldDirection(dir);
        this.yaw = Math.atan2(-dir.x, -dir.z);
        this.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -0.95, 0.95));
      }
      this.applyLookEuler();
    } else if (next === 'walk') {
      let spawnX = focus.x;
      let spawnZ = focus.z;
      if (prev === 'drive') {
        // Step out 2.3m to the left of the driver's door!
        const left = new THREE.Vector3(-2.3, 0, 0).applyQuaternion(this.carGroup.quaternion);
        spawnX += left.x;
        spawnZ += left.z;
      }
      const sy = this.terrain.getHeightAt(spawnX, spawnZ) + 1.35;
      this.charBody.setTranslation({ x: spawnX, y: sy, z: spawnZ }, true);
      this.charBody.setNextKinematicTranslation({ x: spawnX, y: sy, z: spawnZ });
      this.walkVelY = 0;
      this.pitch = -0.04;
      if (prev !== 'drive') {
        // Also bring car nearby if coming from Fly/Overview far away
        const carT = this.carBody.translation();
        if (Math.hypot(carT.x - spawnX, carT.z - spawnZ) > 120) {
          this.placeVehicleAt(spawnX + 4.5, spawnZ + 2.0, this.yaw);
        }
      }
    } else if (next === 'drive') {
      const carT = this.carBody.translation();
      if (prev === 'walk' && Math.hypot(carT.x - focus.x, carT.z - focus.z) < 20) {
        // Enter the existing parked car right next to us!
        this.carBody.wakeUp();
      } else {
        // Summon vehicle onto surface directly at current focus
        this.placeVehicleAt(focus.x, focus.z, this.yaw);
      }
    }

    this.clearPointerLockToastTimer();
    this.walkCarToastActive = false;
    this.onToastCb?.(null);
    this.onModeChangeCb?.(next);
  }

  private clearPointerLockToastTimer(): void {
    if (this.pointerLockToastTimer !== null) {
      window.clearTimeout(this.pointerLockToastTimer);
      this.pointerLockToastTimer = null;
    }
  }

  public update(dt: number): void {
    const clampedDt = Math.min(dt, 0.05);

    if (this.mode === 'overview') {
      this.updateOverview(clampedDt);
      this.currentSpeedDisplay = 0;
      this.syncVehicleVisual();
      return;
    }

    if (this.mode === 'fly') {
      this.updateFly(clampedDt);
      this.syncVehicleVisual();
      return;
    }

    if (this.mode === 'walk') {
      this.updateWalk(clampedDt);
      this.syncVehicleVisual();
      return;
    }

    if (this.mode === 'drive') {
      this.updateDrive(clampedDt);
      return;
    }
  }

  private updateOverview(dt: number): void {
    const damp = 1.0 - Math.exp(-dt / 0.042);
    this.yaw = THREE.MathUtils.lerp(this.yaw, this.targetYaw, damp);
    this.pitch = THREE.MathUtils.lerp(this.pitch, this.targetPitch, damp);

    const locked = document.pointerLockElement === this.domElement;
    if (locked) {
      // Keep camera rotated smoothly in place & sync orbit target ahead so ESC release NEVER jumps
      this.applyLookEuler();
      const dist = Math.max(40, this.camera.position.distanceTo(this.orbit.target));
      const fwd = new THREE.Vector3();
      this.camera.getWorldDirection(fwd);
      this.orbit.target.copy(this.camera.position).addScaledVector(fwd, dist);
    }

    // Allow smooth WASD + Space/Q/E navigation in Overview mode too
    const boost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 2.6 : 1.0;
    const moveSpeed = 140.0 * boost;
    const fwd = new THREE.Vector3();
    this.camera.getWorldDirection(fwd);
    fwd.y = 0;
    if (fwd.lengthSq() > 1e-5) fwd.normalize();
    const right = new THREE.Vector3().crossVectors(fwd, THREE.Object3D.DEFAULT_UP).normalize();
    const delta = new THREE.Vector3();
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) delta.add(fwd);
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) delta.sub(fwd);
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) delta.add(right);
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) delta.sub(right);
    if (this.keys.has('Space') || this.keys.has('KeyE')) delta.y += 0.7;
    if (this.keys.has('KeyQ') || this.keys.has('KeyC')) delta.y -= 0.7;
    if (delta.lengthSq() > 0) {
      delta.normalize().multiplyScalar(moveSpeed * dt);
      this.camera.position.add(delta);
      this.orbit.target.add(delta);
    }

    if (!locked) {
      this.orbit.update();
    }
  }

  private updateFly(dt: number): void {
    // Framerate-independent Namsan-grade exponential damping (1 - exp(-dt / 0.042))
    const lookDamp = 1.0 - Math.exp(-dt / 0.038);
    if (!this.glideActive || !this.glideHasTargetYawPitch) {
      this.yaw = THREE.MathUtils.lerp(this.yaw, this.targetYaw, lookDamp);
      this.pitch = THREE.MathUtils.lerp(this.pitch, this.targetPitch, lookDamp);
    }

    // Smooth parabolic-arc glide animation (double-tap, double-click, and landmark teleports)
    if (this.glideActive) {
      this.glideElapsed += dt;
      const t = Math.min(1, this.glideElapsed / this.glideDuration);
      const ease = 1 - Math.pow(1 - t, 3);
      this.camera.position.lerpVectors(this.glideStartPos, this.glideTargetPos, ease);
      this.camera.position.y += Math.sin(t * Math.PI) * this.glideArcHeight;
      if (this.glideHasTargetYawPitch) {
        let dYaw = this.glideEndYaw - this.glideStartYaw;
        while (dYaw > Math.PI) dYaw -= Math.PI * 2;
        while (dYaw < -Math.PI) dYaw += Math.PI * 2;
        this.yaw = this.glideStartYaw + dYaw * ease;
        this.pitch = THREE.MathUtils.lerp(this.glideStartPitch, this.glideEndPitch, ease);
        this.targetYaw = this.yaw;
        this.targetPitch = this.pitch;
      }
      if (t >= 1) {
        this.glideActive = false;
      }
    }
    this.applyLookEuler();

    const boost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 2.8 : 1.0;
    const speed = this.flySpeed * boost;

    const fwd = new THREE.Vector3();
    this.camera.getWorldDirection(fwd);
    const right = new THREE.Vector3().crossVectors(fwd, THREE.Object3D.DEFAULT_UP).normalize();

    const move = new THREE.Vector3();
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) move.add(fwd);
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) move.sub(fwd);
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) move.add(right);
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) move.sub(right);
    if (this.keys.has('Space') || this.keys.has('KeyE')) move.y += 1;
    if (this.keys.has('KeyQ') || this.keys.has('KeyC')) move.y -= 1;

    const targetVel = new THREE.Vector3();
    if (move.lengthSq() > 0) {
      this.glideActive = false;
      targetVel.copy(move).normalize().multiplyScalar(speed);
    }

    const velDamp = 1.0 - Math.exp(-dt / 0.042);
    this.flyVel.lerp(targetVel, velDamp);
    if (this.flyVel.lengthSq() > 0.002) {
      this.camera.position.addScaledVector(this.flyVel, dt);
      this.currentSpeedDisplay = Math.round(this.flyVel.length());
    } else {
      this.flyVel.set(0, 0, 0);
      this.currentSpeedDisplay = Math.round(this.flySpeed);
    }

    // Soft ground clearance clamp
    const minGround = this.terrain.getHeightAt(this.camera.position.x, this.camera.position.z) + 1.65;
    if (this.camera.position.y < minGround) {
      this.camera.position.y = minGround;
    }
  }

  private updateWalk(dt: number): void {
    const lookDamp = 1.0 - Math.exp(-dt / 0.036);
    this.yaw = THREE.MathUtils.lerp(this.yaw, this.targetYaw, lookDamp);
    this.pitch = THREE.MathUtils.lerp(this.pitch, this.targetPitch, lookDamp);
    const isSprint = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const walkSpeed = isSprint ? 6.5 : 2.35;

    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);
    // Forward in Three.js with yaw around Y: (-sin(yaw), 0, -cos(yaw))
    const fwdX = -sinY;
    const fwdZ = -cosY;
    const rightX = cosY;
    const rightZ = -sinY;

    let mx = 0;
    let mz = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) {
      mx += fwdX;
      mz += fwdZ;
    }
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) {
      mx -= fwdX;
      mz -= fwdZ;
    }
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) {
      mx += rightX;
      mz += rightZ;
    }
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) {
      mx -= rightX;
      mz -= rightZ;
    }

    const horizLen = Math.hypot(mx, mz);
    if (horizLen > 0) {
      mx = (mx / horizLen) * walkSpeed;
      mz = (mz / horizLen) * walkSpeed;
    }

    const grounded = this.charController.computedGrounded();
    if (grounded && this.walkVelY < 0) {
      this.walkVelY = -1.5;
    }
    if (grounded && this.keys.has('Space')) {
      this.walkVelY = 6.8;
    } else {
      this.walkVelY = Math.max(-28.0, this.walkVelY - 19.6 * dt);
    }

    const desired = { x: mx * dt, y: this.walkVelY * dt, z: mz * dt };
    this.charController.computeColliderMovement(this.charCollider, desired);
    const corrected = this.charController.computedMovement();

    const cur = this.charBody.translation();
    let nx = cur.x + corrected.x;
    let ny = cur.y + corrected.y;
    let nz = cur.z + corrected.z;

    // Failsafe floor guard if teleporting across chunk seams
    const floorY = this.terrain.getHeightAt(nx, nz) + 0.86;
    if (ny < floorY) {
      ny = floorY;
      this.walkVelY = 0;
    }

    this.charBody.setNextKinematicTranslation({ x: nx, y: ny, z: nz });
    this.currentSpeedDisplay = Math.round((Math.hypot(corrected.x, corrected.z) / Math.max(dt, 1e-3)) * 3.6);

    // Update avatar & camera
    this.avatarGroup.position.set(nx, ny - 0.85, nz);
    this.avatarGroup.rotation.y = this.yaw;

    if (!this.walkThirdPerson) {
      this.camera.position.set(nx, ny + 0.72, nz);
      this.applyLookEuler();
    } else {
      const lookTarget = new THREE.Vector3(nx, ny + 0.65, nz);
      const camBack = new THREE.Vector3(
        Math.sin(this.yaw) * Math.cos(this.pitch) * 3.8,
        -Math.sin(this.pitch) * 3.8 + 0.6,
        Math.cos(this.yaw) * Math.cos(this.pitch) * 3.8
      );
      this.camera.position.copy(lookTarget).add(camBack);
      const minCamY = this.terrain.getHeightAt(this.camera.position.x, this.camera.position.z) + 0.35;
      if (this.camera.position.y < minCamY) this.camera.position.y = minCamY;
      this.camera.lookAt(lookTarget);
    }

    // Proximity prompt to enter parked vehicle (do not clobber active 2s pointer-lock toast)
    if (this.pointerLockToastTimer === null) {
      const carPos = this.carBody.translation();
      const distToCar = Math.hypot(carPos.x - nx, carPos.z - nz);
      if (distToCar < 9.0) {
        if (!this.walkCarToastActive) {
          this.walkCarToastActive = true;
          this.onToastCb?.('차량 근처입니다 — [F] 키를 눌러 탑승 (Drive Mode)');
        }
      } else if (this.walkCarToastActive) {
        this.walkCarToastActive = false;
        this.onToastCb?.(null);
      }
    }
  }

  private updateDrive(dt: number): void {
    this.carBody.wakeUp();

    const pos = this.carBody.translation();
    const rot = this.carBody.rotation();
    const quat = new THREE.Quaternion(rot.x, rot.y, rot.z, rot.w);

    const linVel = this.carBody.linvel();
    const velVec = new THREE.Vector3(linVel.x, linVel.y, linVel.z);

    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(quat);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quat);

    this.carForwardSpeed = velVec.dot(forward); // m/s
    const speedKmh = Math.abs(this.carForwardSpeed) * 3.6;
    this.currentSpeedDisplay = Math.round(speedKmh);

    // Steering input with speed-sensitive reduction for high-speed stability on Dongtan boulevards
    let steerInput = 0;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) steerInput += 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) steerInput -= 1;

    const maxSteer = THREE.MathUtils.lerp(0.56, 0.16, THREE.MathUtils.clamp(speedKmh / 115.0, 0, 1));
    const targetSteer = steerInput * maxSteer;
    this.steerAngle = THREE.MathUtils.lerp(this.steerAngle, targetSteer, 1.0 - Math.exp(-11.0 * dt));

    let throttle = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) throttle += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) throttle -= 1;
    const handbrake = this.keys.has('Space');

    const isBraking = handbrake || (throttle < 0 && this.carForwardSpeed > 1.2) || (throttle > 0 && this.carForwardSpeed < -1.2);
    if (this.brakeLightMat) {
      this.brakeLightMat.emissiveIntensity = isBraking ? 4.2 : 0.85;
    }

    // 4-Wheel Spring-Damper Raycast Suspension
    const wheelOffsets = [
      new THREE.Vector3(-0.88, 0.05, -1.42), // FL
      new THREE.Vector3(0.88, 0.05, -1.42),  // FR
      new THREE.Vector3(-0.88, 0.05, 1.42),  // RL
      new THREE.Vector3(0.88, 0.05, 1.42),   // RR
    ];

    const restLen = 0.62;
    const springK = 26000.0;
    const damperC = 3800.0;
    const wheelRadius = 0.34;
    const rayDir = new THREE.Vector3(0, -1, 0).applyQuaternion(quat);

    let groundedWheels = 0;

    for (let i = 0; i < 4; i++) {
      const localOff = wheelOffsets[i];
      const worldAnchor = localOff.clone().applyQuaternion(quat).add(pos);

      const ray = new RAPIER.Ray(
        { x: worldAnchor.x, y: worldAnchor.y, z: worldAnchor.z },
        { x: rayDir.x, y: rayDir.y, z: rayDir.z }
      );
      const maxToi = restLen + wheelRadius;
      const hit = this.physics.world.castRay(
        ray,
        maxToi,
        true,
        undefined,
        undefined,
        this.carCollider,
        this.carBody
      );

      let suspLen = restLen;

      if (hit && hit.timeOfImpact <= maxToi) {
        groundedWheels++;
        const dist = hit.timeOfImpact - wheelRadius;
        suspLen = THREE.MathUtils.clamp(dist, 0.12, restLen);
        const compression = restLen - suspLen;

        // Point velocity at wheel anchor: v + w x r
        const angVel = this.carBody.angvel();
        const rVec = new THREE.Vector3().subVectors(worldAnchor, pos);
        const ptVel = new THREE.Vector3(angVel.x, angVel.y, angVel.z).cross(rVec).add(velVec);

        const springVel = ptVel.dot(up);
        const suspForceMag = Math.max(0, compression * springK - springVel * damperC);

        // Wheel coordinate frame (front wheels rotated by steerAngle)
        const isFront = i < 2;
        const wQuat = quat.clone();
        if (isFront) {
          wQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), this.steerAngle));
        }
        const wFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(wQuat);
        const wRight = new THREE.Vector3(1, 0, 0).applyQuaternion(wQuat);

        // Lateral tire grip (prevents sliding sideways; handbrake loosens rear lateral grip for drifting!)
        const latSpeed = ptVel.dot(wRight);
        const gripFactor = handbrake && !isFront ? 1300.0 : 4800.0;
        const latForceMag = THREE.MathUtils.clamp(-latSpeed * gripFactor, -13500, 13500);

        // Longitudinal drive / brake force
        let longForceMag = 0;
        if (handbrake) {
          longForceMag = -ptVel.dot(wFwd) * 4200.0;
        } else if (isBraking) {
          longForceMag = -Math.sign(this.carForwardSpeed) * 6200.0;
        } else if (Math.abs(throttle) > 0.01 && speedKmh < 145) {
          const enginePower = throttle > 0 ? 4800.0 : -3400.0;
          longForceMag = enginePower;
        } else {
          // Rolling resistance
          longForceMag = -ptVel.dot(wFwd) * 260.0;
        }

        const totalImpulse = new THREE.Vector3()
          .addScaledVector(up, suspForceMag * dt)
          .addScaledVector(wRight, latForceMag * dt)
          .addScaledVector(wFwd, longForceMag * dt);

        this.carBody.applyImpulseAtPoint(
          { x: totalImpulse.x, y: totalImpulse.y, z: totalImpulse.z },
          { x: worldAnchor.x, y: worldAnchor.y, z: worldAnchor.z },
          true
        );
      }

      // Animate visual wheel position, steer & spin
      const wMesh = this.wheelMeshes[i];
      if (wMesh) {
        wMesh.position.set(localOff.x, localOff.y - suspLen, localOff.z);
        wMesh.rotation.y = i < 2 ? this.steerAngle : 0;
        wMesh.children[0].rotation.x -= (this.carForwardSpeed * dt) / wheelRadius;
      }
    }

    // Gentle anti-roll stabilization & terrain floor safety
    const minTerrain = this.terrain.getHeightAt(pos.x, pos.z) + 0.45;
    if (pos.y < minTerrain) {
      this.carBody.setTranslation({ x: pos.x, y: minTerrain + 0.35, z: pos.z }, true);
    }
    if (up.y < 0.25 && groundedWheels === 0 && this.keys.has('KeyR')) {
      this.placeVehicleAt(pos.x, pos.z, this.yaw);
    }

    this.syncVehicleVisual();

    // Smooth Chase Camera vs Hood Camera (supports Right-Click Pointer Lock free-look orbit!)
    const locked = document.pointerLockElement === this.domElement;
    if (!locked) {
      // Gently return look offset toward car heading when not locked
      this.driveLookYawOffset = THREE.MathUtils.lerp(this.driveLookYawOffset, 0, 1.0 - Math.exp(-3.5 * dt));
      this.driveLookPitchOffset = THREE.MathUtils.lerp(this.driveLookPitchOffset, 0, 1.0 - Math.exp(-3.5 * dt));
    }

    if (this.driveHoodCam) {
      const hoodPos = new THREE.Vector3(0, 1.18, -0.35).applyQuaternion(quat).add(this.carGroup.position);
      const lookQuat = quat.clone().multiply(
        new THREE.Quaternion().setFromEuler(new THREE.Euler(this.driveLookPitchOffset, this.driveLookYawOffset, 0, 'YXZ'))
      );
      const lookAt = new THREE.Vector3(0, 1.05, -25.0).applyQuaternion(lookQuat).add(this.carGroup.position);
      this.camera.position.copy(hoodPos);
      this.camera.lookAt(lookAt);
    } else {
      const carYaw = Math.atan2(-forward.x, -forward.z);
      this.yaw = THREE.MathUtils.lerp(this.yaw, carYaw, 1.0 - Math.exp(-4.5 * dt));
      const camOffset = new THREE.Vector3(0, 2.55, 6.8)
        .applyEuler(new THREE.Euler(this.driveLookPitchOffset * 0.6, this.driveLookYawOffset, 0, 'YXZ'))
        .applyQuaternion(quat);
      const desiredCam = camOffset.add(this.carGroup.position);
      const camGround = this.terrain.getHeightAt(desiredCam.x, desiredCam.z) + 0.6;
      if (desiredCam.y < camGround) desiredCam.y = camGround;

      this.camera.position.lerp(desiredCam, 1.0 - Math.exp(-10.0 * dt));
      const targetLook = new THREE.Vector3(0, 1.05, -4.5).applyQuaternion(quat).add(this.carGroup.position);
      this.camera.lookAt(targetLook);
    }
  }

  private syncVehicleVisual(): void {
    const t = this.carBody.translation();
    const r = this.carBody.rotation();
    this.carGroup.position.set(t.x, t.y, t.z);
    this.carGroup.quaternion.set(r.x, r.y, r.z, r.w);
  }

  private placeVehicleAt(x: number, z: number, heading: number): void {
    const y = this.terrain.getHeightAt(x, z) + 1.15;
    const half = heading * 0.5;
    this.carBody.setTranslation({ x, y, z }, true);
    this.carBody.setRotation({ x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) }, true);
    this.carBody.setLinvel({ x: 0, y: 0, z: 0 }, true);
    this.carBody.setAngvel({ x: 0, y: 0, z: 0 }, true);
    this.syncVehicleVisual();
  }

  private applyLookEuler(): void {
    const euler = new THREE.Euler(this.pitch, this.yaw, 0, 'YXZ');
    this.camera.quaternion.setFromEuler(euler);
  }

  private initWalkCharacter(): void {
    const desc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(0, 25, 0);
    this.charBody = this.physics.world.createRigidBody(desc);
    const colDesc = RAPIER.ColliderDesc.capsule(0.52, 0.33);
    this.charCollider = this.physics.world.createCollider(colDesc, this.charBody);

    this.charController = this.physics.world.createCharacterController(0.08);
    this.charController.enableAutostep(0.32, 0.15, true);
    this.charController.enableSnapToGround(0.35);
    this.charController.setMaxSlopeClimbAngle((52 * Math.PI) / 180);

    // Clean 3rd-person pedestrian avatar
    const torso = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.24, 0.65, 6, 12),
      new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.6 })
    );
    torso.position.y = 1.05;
    torso.castShadow = true;

    const head = new THREE.Mesh(
      new THREE.SphereGeometry(0.18, 14, 14),
      new THREE.MeshStandardMaterial({ color: 0xf1c7a6, roughness: 0.65 })
    );
    head.position.y = 1.64;
    head.castShadow = true;

    const legs = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.15, 0.68, 10),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 })
    );
    legs.position.y = 0.36;
    legs.castShadow = true;

    this.avatarGroup.add(legs, torso, head);
    this.avatarGroup.visible = false;
    this.scene.add(this.avatarGroup);
  }

  private initDriveVehicle(): void {
    // Dynamic 1,450 kg EV sedan chassis with lowered center of mass for anti-roll stability
    const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(900, 30, -800)
      .setLinearDamping(0.22)
      .setAngularDamping(2.4);
    this.carBody = this.physics.world.createRigidBody(bodyDesc);

    const chassisCol = RAPIER.ColliderDesc.cuboid(0.92, 0.42, 2.26)
      .setTranslation(0, 0.18, 0)
      .setMass(1450)
      .setFriction(0.25)
      .setRestitution(0.08);
    this.carCollider = this.physics.world.createCollider(chassisCol, this.carBody);

    // Visual stylized Korean EV sedan (Metallic Cyber Gray + Tinted Cabin + Pixel LED Bars)
    const paintMat = new THREE.MeshStandardMaterial({
      color: 0xd4dae2,
      metalness: 0.72,
      roughness: 0.24,
    });
    const darkTrimMat = new THREE.MeshStandardMaterial({
      color: 0x1a1e24,
      roughness: 0.6,
    });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x111923,
      metalness: 0.85,
      roughness: 0.1,
    });

    const lowerBody = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.56, 4.58), paintMat);
    lowerBody.position.y = 0.08;
    lowerBody.castShadow = true;
    lowerBody.receiveShadow = true;

    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.58, 0.5, 2.35), glassMat);
    cabin.position.set(0, 0.56, 0.12);
    cabin.castShadow = true;

    const roofPanel = new THREE.Mesh(new THREE.BoxGeometry(1.48, 0.06, 1.85), paintMat);
    roofPanel.position.set(0, 0.82, 0.15);

    const bumperF = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.22, 0.25), darkTrimMat);
    bumperF.position.set(0, -0.1, -2.22);
    const bumperR = bumperF.clone();
    bumperR.position.set(0, -0.1, 2.22);

    // Front Pixel LED DRL Bar
    const drlMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: new THREE.Color(0xdbeafe),
      emissiveIntensity: 2.6,
    });
    const drlBar = new THREE.Mesh(new THREE.BoxGeometry(1.68, 0.08, 0.06), drlMat);
    drlBar.position.set(0, 0.16, -2.28);

    // Rear Brake / Tail Pixel LED Bar
    this.brakeLightMat = new THREE.MeshStandardMaterial({
      color: 0xff2222,
      emissive: new THREE.Color(0xff1e1e),
      emissiveIntensity: 0.85,
    });
    const tailBar = new THREE.Mesh(new THREE.BoxGeometry(1.72, 0.09, 0.06), this.brakeLightMat);
    tailBar.position.set(0, 0.22, 2.28);

    this.carGroup.add(lowerBody, cabin, roofPanel, bumperF, bumperR, drlBar, tailBar);

    // 4 Articulated Wheels
    const tireMat = new THREE.MeshStandardMaterial({ color: 0x17191c, roughness: 0.88 });
    const rimMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.8, roughness: 0.25 });
    for (let i = 0; i < 4; i++) {
      const steerPivot = new THREE.Group();
      const spinGroup = new THREE.Group();
      const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.34, 0.24, 18), tireMat);
      tire.rotation.z = Math.PI * 0.5;
      tire.castShadow = true;
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.21, 0.21, 0.25, 10), rimMat);
      rim.rotation.z = Math.PI * 0.5;
      spinGroup.add(tire, rim);
      steerPivot.add(spinGroup);
      this.wheelMeshes.push(steerPivot);
      this.carGroup.add(steerPivot);
    }

    // Night Headlight SpotLights
    this.headLightL = new THREE.SpotLight(0xfff4e0, 0, 95, Math.PI * 0.22, 0.45, 1.3);
    this.headLightL.position.set(-0.65, 0.2, -2.2);
    this.headLightL.target.position.set(-0.5, -0.4, -22);
    this.headLightR = new THREE.SpotLight(0xfff4e0, 0, 95, Math.PI * 0.22, 0.45, 1.3);
    this.headLightR.position.set(0.65, 0.2, -2.2);
    this.headLightR.target.position.set(0.5, -0.4, -22);
    this.carGroup.add(this.headLightL, this.headLightL.target, this.headLightR, this.headLightR.target);

    this.scene.add(this.carGroup);
  }

  private bindInputEvents(): void {
    window.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT') return;
      this.keys.add(e.code);

      if (e.code === 'Digit0') this.setMode('overview');
      else if (e.code === 'Digit1') this.setMode('fly');
      else if (e.code === 'Digit2') this.setMode('walk');
      else if (e.code === 'Digit3') this.setMode('drive');
      else if (e.code === 'KeyV') this.toggleCameraSubmode();
      else if (e.code === 'KeyF') {
        if (this.mode === 'walk') {
          const ct = this.carBody.translation();
          const pt = this.charBody.translation();
          if (Math.hypot(ct.x - pt.x, ct.z - pt.z) < 12.0) {
            this.setMode('drive');
          } else {
            // Summon vehicle nearby and enter
            this.setMode('drive');
          }
        } else if (this.mode === 'drive') {
          this.setMode('walk');
        }
      }
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.touchActive = false;
    });

    // Always block browser right-click context menu on the 3D canvas
    this.domElement.addEventListener('contextmenu', (e) => {
      e.preventDefault();
    });

    // PC Controls: Right-click (button === 2) locks pointer for smooth camera orientation across ALL modes.
    // Left-click drag is completely removed (left-click is reserved strictly for building selection & double-click move).
    this.domElement.addEventListener('mousedown', (e) => {
      if (e.button !== 2) return;
      e.preventDefault();

      if (this.mode === 'overview') {
        const dir = new THREE.Vector3();
        this.camera.getWorldDirection(dir);
        this.yaw = Math.atan2(-dir.x, -dir.z);
        this.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -0.95, 0.95));
        this.targetYaw = this.yaw;
        this.targetPitch = this.pitch;
      }

      if (document.pointerLockElement !== this.domElement) {
        this.domElement.requestPointerLock?.();
      }
    });

    document.addEventListener('pointerlockchange', () => {
      this.clearPointerLockToastTimer();
      const locked = document.pointerLockElement === this.domElement;
      if (locked) {
        this.walkCarToastActive = false;
        this.onToastCb?.('마우스 시점 고정됨 — 마우스 이동으로 방향 전환 · [ESC] 해제');
        this.pointerLockToastTimer = window.setTimeout(() => {
          this.pointerLockToastTimer = null;
          this.onToastCb?.(null);
        }, 2000);
      } else {
        this.onToastCb?.(null);
      }
    });

    window.addEventListener('mousemove', (e) => {
      if (document.pointerLockElement !== this.domElement) return;
      const sens = 0.0024;
      if (this.mode === 'drive') {
        this.driveLookYawOffset = THREE.MathUtils.clamp(
          this.driveLookYawOffset - e.movementX * sens,
          -Math.PI * 0.75,
          Math.PI * 0.75
        );
        this.driveLookPitchOffset = THREE.MathUtils.clamp(
          this.driveLookPitchOffset - e.movementY * sens,
          -0.45,
          0.65
        );
        return;
      }
      this.targetYaw -= e.movementX * sens;
      this.targetPitch = THREE.MathUtils.clamp(this.targetPitch - e.movementY * sens, -Math.PI * 0.47, Math.PI * 0.47);
    });

    // Mobile Touch Controls:
    // - 1-finger drag: smoothly rotate camera look direction (yaw & pitch)
    // - Double-tap (< 320ms, < 32px): smoothly glide camera toward tapped 3D terrain/direction
    // - 2-finger pinch: smoothly move forward/backward (zoom) along look ray
    this.domElement.addEventListener(
      'touchstart',
      (e) => {
        if (e.touches.length === 1) {
          const t = e.touches[0];
          this.touchActive = true;
          this.touchMoved = false;
          this.touchStartX = t.clientX;
          this.touchStartY = t.clientY;
          this.lastTouchX = t.clientX;
          this.lastTouchY = t.clientY;
          this.pinchPrevDist = 0;

          if (this.mode === 'overview') {
            this.setMode('fly');
          }
        } else if (e.touches.length === 2) {
          this.touchActive = false;
          this.touchMoved = true;
          this.glideActive = false;
          const dx = e.touches[0].clientX - e.touches[1].clientX;
          const dy = e.touches[0].clientY - e.touches[1].clientY;
          this.pinchPrevDist = Math.hypot(dx, dy);
        }
      },
      { passive: true }
    );

    this.domElement.addEventListener(
      'touchmove',
      (e) => {
        if (e.touches.length === 1 && this.touchActive) {
          e.preventDefault();
          const t = e.touches[0];
          const dx = t.clientX - this.lastTouchX;
          const dy = t.clientY - this.lastTouchY;
          this.lastTouchX = t.clientX;
          this.lastTouchY = t.clientY;

          if (Math.hypot(t.clientX - this.touchStartX, t.clientY - this.touchStartY) > 10) {
            this.touchMoved = true;
          }

          const touchSens = 0.0044;
          this.targetYaw -= dx * touchSens;
          this.targetPitch = THREE.MathUtils.clamp(
            this.targetPitch - dy * touchSens,
            -Math.PI * 0.46,
            Math.PI * 0.46
          );
        } else if (e.touches.length === 2) {
          e.preventDefault();
          const dx = e.touches[0].clientX - e.touches[1].clientX;
          const dy = e.touches[0].clientY - e.touches[1].clientY;
          const dist = Math.hypot(dx, dy);
          if (this.pinchPrevDist > 0) {
            const delta = dist - this.pinchPrevDist;
            const fwd = new THREE.Vector3();
            this.camera.getWorldDirection(fwd);
            this.camera.position.addScaledVector(fwd, delta * 0.85);
            const minGround =
              this.terrain.getHeightAt(this.camera.position.x, this.camera.position.z) + 2.0;
            if (this.camera.position.y < minGround) this.camera.position.y = minGround;
          }
          this.pinchPrevDist = dist;
        }
      },
      { passive: false }
    );

    this.domElement.addEventListener(
      'touchend',
      (e) => {
        if (e.touches.length === 0) {
          if (this.touchActive && !this.touchMoved && e.changedTouches.length === 1) {
            const ct = e.changedTouches[0];
            const now = performance.now();
            const distFromPrev = Math.hypot(ct.clientX - this.lastTapX, ct.clientY - this.lastTapY);
            if (now - this.lastTapTime < 320 && distFromPrev < 32) {
              this.glideToScreenPoint(ct.clientX, ct.clientY);
              this.lastTapTime = 0;
            } else {
              this.lastTapTime = now;
              this.lastTapX = ct.clientX;
              this.lastTapY = ct.clientY;
            }
          }
          this.touchActive = false;
          this.pinchPrevDist = 0;
        }
      },
      { passive: true }
    );

    this.domElement.addEventListener(
      'wheel',
      (e) => {
        if (this.mode === 'fly') {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.16 : 0.86;
          this.flySpeed = THREE.MathUtils.clamp(this.flySpeed * factor, 4.0, 380.0);
        }
      },
      { passive: false }
    );
  }
}
