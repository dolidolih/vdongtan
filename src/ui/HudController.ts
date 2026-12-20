import * as THREE from 'three';
import type { BuildingRecord, LocomotionMode, WorldDataset } from '../types/world';
import { getBrandPalette } from '../world/BrandPalettes';
import type { LocomotionManager } from '../controllers/LocomotionManager';

const MODE_HINTS: Record<LocomotionMode, string> = {
  overview:
    '<b>OVERVIEW:</b> <b>우클릭</b> 시점 전환(마우스 고정) · <b>ESC</b> 고정 해제 · <b>WASD/휠</b> 이동·줌 · <b>좌클릭</b> 건물 정보 · <b>더블클릭</b> 이동 · <b>[1/2/3]</b> 모드',
  fly:
    '<b>FLY:</b> <b>우클릭</b> 시점 전환(마우스 고정) · <b>ESC</b> 고정 해제 · <b>WASD</b> 비행 · <b>Space/E·Q/C</b> 고도 · <b>Shift</b> 부스트 · <b>휠</b> 속도 · <b>좌클릭</b> 건물 정보',
  walk:
    '<b>WALK:</b> <b>우클릭</b> 시점 전환(마우스 고정) · <b>ESC</b> 고정 해제 · <b>WASD</b> 보행 · <b>Shift</b> 달리기 · <b>Space</b> 점프 · <b>[V]</b> 1/3인칭 · <b>[F]</b> 차량 탑승',
  drive:
    '<b>DRIVE:</b> <b>W/S</b> 가속·후진 · <b>A/D</b> 조향 · <b>Space</b> 핸드브레이크 · <b>우클릭</b> 자유 시점 · <b>ESC</b> 해제 · <b>[V]</b> 시점 · <b>[F]</b> 하차',
};

export class HudController {
  private readonly minimapCanvas: HTMLCanvasElement;
  private readonly minimapCtx: CanvasRenderingContext2D;
  private readonly minimapBase: HTMLCanvasElement;
  private readonly telemetryEl: HTMLElement;
  private readonly speedLabelEl: HTMLElement;
  private readonly speedValEl: HTMLElement;
  private readonly speedUnitEl: HTMLElement;
  private readonly hintEl: HTMLElement;
  private readonly toastEl: HTMLElement;
  private readonly reticleEl: HTMLElement;
  private readonly inspectorEl: HTMLElement;

  private fpsAccum = 0;
  private fpsFrames = 0;
  private currentFps = 60;

  private blurToggleBtn: HTMLButtonElement | null = null;
  private blurSlider: HTMLInputElement | null = null;
  private blurDisplay: HTMLElement | null = null;
  private blurEnabled = true;
  private blurStartM = 850;

  constructor(
    private readonly dataset: WorldDataset,
    private readonly locomotion: LocomotionManager,
    private readonly onTimeChange: (hour: number) => void,
    private readonly getActiveChunks: () => number,
    private readonly onBlurChange?: (enabled: boolean, startM: number, endM: number) => void
  ) {
    this.minimapCanvas = document.getElementById('minimap-canvas') as HTMLCanvasElement;
    this.minimapCtx = this.minimapCanvas.getContext('2d')!;
    this.minimapBase = document.createElement('canvas');
    this.minimapBase.width = this.minimapCanvas.width;
    this.minimapBase.height = this.minimapCanvas.height;

    this.telemetryEl = document.getElementById('telemetry-line')!;
    this.speedLabelEl = document.getElementById('speed-label')!;
    this.speedValEl = document.getElementById('speed-val')!;
    this.speedUnitEl = document.getElementById('speed-unit')!;
    this.hintEl = document.getElementById('controls-hint-text')!;
    this.toastEl = document.getElementById('action-toast')!;
    this.reticleEl = document.getElementById('reticle')!;
    this.inspectorEl = document.getElementById('inspector-card')!;

    this.prerenderMinimapBase();
    this.bindControls();
  }

  public syncBlurUI(enabled: boolean, startM: number): void {
    this.blurEnabled = enabled;
    this.blurStartM = Math.round(startM);
    if (this.blurToggleBtn) {
      this.blurToggleBtn.textContent = enabled ? '거리 블러 ON' : '거리 블러 OFF';
      this.blurToggleBtn.classList.toggle('active', enabled);
    }
    if (this.blurSlider) {
      this.blurSlider.value = String(this.blurStartM);
    }
    if (this.blurDisplay) {
      this.blurDisplay.textContent = enabled ? `${this.blurStartM}m` : 'OFF';
    }
  }

  public showBuildingInspector(b: BuildingRecord | null): void {
    if (!b) {
      this.inspectorEl.classList.add('hidden');
      return;
    }

    const brand = getBrandPalette(b.brandId);
    const badge = document.getElementById('insp-badge')!;
    badge.textContent = b.kind === 'apartment' ? brand.label : b.kind.toUpperCase();
    badge.style.background = brand.accentColor;

    document.getElementById('insp-name')!.textContent = b.name;
    document.getElementById('insp-sub')!.textContent =
      `${b.district}${b.dongLabel ? ` · ${b.dongLabel}` : ''}`;
    document.getElementById('insp-height')!.textContent = `${b.floors}층 · ${b.height.toFixed(1)}m`;

    const KIND_KO: Record<BuildingRecord['kind'], string> = {
      apartment: '공동주택 (아파트)',
      sangga: '근린생활시설 (상가)',
      office: '업무·지식산업센터',
      school: '교육연구시설 (학교)',
      public: '공공청사·문화시설',
      house: '단독·블록형 주택',
      industrial: '첨단산업시설',
    };
    document.getElementById('insp-type')!.textContent = KIND_KO[b.kind] ?? b.kind;
    document.getElementById('insp-source')!.textContent = b.id >= 900000
      ? '광비콤 마스터플랜 랜드마크'
      : 'Overture + OSM Conflated';
    const gx = Math.floor(b.cx / this.dataset.chunkSize);
    const gz = Math.floor(b.cz / this.dataset.chunkSize);
    document.getElementById('insp-chunk')!.textContent = `Chunk (${gx}, ${gz})`;

    const heroNote = document.getElementById('insp-hero-note');
    heroNote?.classList.add('hidden');

    this.inspectorEl.classList.remove('hidden');
  }

  public update(dt: number, focusPos: THREE.Vector3): void {
    this.fpsAccum += dt;
    this.fpsFrames++;
    if (this.fpsAccum >= 0.4) {
      this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
      this.fpsAccum = 0;
      this.fpsFrames = 0;

      // Nearest landmark district indicator
      let nearestDist = Infinity;
      let distLabel = '동탄2신도시';
      for (const lm of this.dataset.landmarks) {
        if (lm.id === 'prugio-hero' || lm.name.includes('푸르지오')) continue;
        const d = Math.hypot(lm.x - focusPos.x, lm.z - focusPos.z);
        if (d < nearestDist) {
          nearestDist = d;
          distLabel = lm.name.replace('★ ', '');
        }
      }
      const alt = Math.max(0, Math.round(focusPos.y));
      this.telemetryEl.textContent = `${distLabel} 인근 · ALT ${alt}m · ${this.currentFps} FPS · Physics ${this.getActiveChunks()} chunks`;
    }

    // Speedometer / Flight speed readout
    const mode = this.locomotion.mode;
    if (mode === 'fly') {
      this.speedLabelEl.textContent = 'FLIGHT SPEED';
      this.speedValEl.textContent = String(this.locomotion.currentSpeedDisplay);
      this.speedUnitEl.textContent = 'm/s';
    } else if (mode === 'drive') {
      this.speedLabelEl.textContent = 'VEHICLE SPEED';
      this.speedValEl.textContent = String(this.locomotion.currentSpeedDisplay);
      this.speedUnitEl.textContent = 'km/h';
    } else if (mode === 'walk') {
      this.speedLabelEl.textContent = 'WALK SPEED';
      this.speedValEl.textContent = String(this.locomotion.currentSpeedDisplay);
      this.speedUnitEl.textContent = 'km/h';
    } else {
      this.speedLabelEl.textContent = 'OVERVIEW ALT';
      this.speedValEl.textContent = String(Math.round(focusPos.y));
      this.speedUnitEl.textContent = 'm';
    }

    const locked = Boolean(document.pointerLockElement);
    this.reticleEl.classList.toggle('hidden', !locked);

    this.drawMinimapOverlay(focusPos, this.locomotion.getHeadingRadians());
  }

  private bindControls(): void {
    // Mode switcher buttons
    const modeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.mode-btn'));
    const syncActiveModeUI = (mode: LocomotionMode) => {
      for (const btn of modeBtns) {
        btn.classList.toggle('active', btn.dataset.mode === mode);
      }
      this.hintEl.innerHTML = MODE_HINTS[mode];
    };

    for (const btn of modeBtns) {
      btn.addEventListener('click', () => {
        const m = btn.dataset.mode as LocomotionMode;
        this.locomotion.setMode(m);
        syncActiveModeUI(m);
      });
    }
    this.locomotion.onModeChanged(syncActiveModeUI);
    this.locomotion.onActionToast((msg) => {
      if (msg) {
        this.toastEl.textContent = msg;
        this.toastEl.classList.remove('hidden');
      } else {
        this.toastEl.classList.add('hidden');
      }
    });

    // Landmark teleporter buttons (Dongtan Station is primary default; Prugio button removed)
    const lmContainer = document.getElementById('landmark-buttons')!;
    for (const lm of this.dataset.landmarks) {
      if (lm.id === 'prugio-hero' || lm.name.includes('푸르지오')) continue;
      const isPrimary = lm.id === 'dongtan-stn';
      const btn = document.createElement('button');
      btn.className = `lm-btn${isPrimary ? ' hero' : ''}`;
      btn.textContent = lm.name;
      btn.title = lm.district;
      btn.addEventListener('click', () => {
        if (isPrimary && this.locomotion.mode === 'fly') {
          this.locomotion.setCameraPose(945, 225, 790, 0.0, -0.22);
          return;
        }
        if (isPrimary && this.locomotion.mode === 'overview') {
          this.locomotion.teleportTo(940, 60, 0.0);
          return;
        }
        this.locomotion.teleportTo(lm.x, lm.z, lm.heading ?? 0);
      });
      lmContainer.appendChild(btn);
    }

    // Sub-camera button [V]
    document.getElementById('camera-submode-btn')!.addEventListener('click', () => {
      this.locomotion.toggleCameraSubmode();
    });

    // Time of day slider & quick chips
    const slider = document.getElementById('time-slider') as HTMLInputElement;
    const timeLabel = document.getElementById('time-display')!;
    const chips = Array.from(document.querySelectorAll<HTMLButtonElement>('.chip'));

    const applyHour = (h: number) => {
      slider.value = String(h);
      const hrs = Math.floor(h) % 24;
      const mins = Math.floor((h - Math.floor(h)) * 60);
      timeLabel.textContent = `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}`;
      this.onTimeChange(h);
    };

    slider.addEventListener('input', () => {
      chips.forEach((c) => c.classList.remove('active'));
      applyHour(parseFloat(slider.value));
    });

    for (const chip of chips) {
      chip.addEventListener('click', () => {
        chips.forEach((c) => c.classList.remove('active'));
        chip.classList.add('active');
        applyHour(parseFloat(chip.dataset.time!));
      });
    }

    // Distance Blur toggle & start distance slider
    this.blurToggleBtn = document.getElementById('blur-toggle-btn') as HTMLButtonElement | null;
    this.blurSlider = document.getElementById('blur-slider') as HTMLInputElement | null;
    this.blurDisplay = document.getElementById('blur-display');

    const emitBlur = () => {
      this.syncBlurUI(this.blurEnabled, this.blurStartM);
      this.onBlurChange?.(this.blurEnabled, this.blurStartM, this.blurStartM + 1250);
    };

    this.blurToggleBtn?.addEventListener('click', () => {
      this.blurEnabled = !this.blurEnabled;
      emitBlur();
    });

    this.blurSlider?.addEventListener('input', () => {
      this.blurStartM = parseFloat(this.blurSlider!.value);
      emitBlur();
    });

    // Dismissible mobile bottom hint pill
    const mobileHintPill = document.getElementById('mobile-hint-pill');
    const mobileHintClose = document.getElementById('mobile-hint-close');
    mobileHintClose?.addEventListener('click', () => {
      mobileHintPill?.classList.add('hidden');
    });

    // Close inspector button
    document.getElementById('insp-close')!.addEventListener('click', () => {
      this.showBuildingInspector(null);
    });

    // Click anywhere on Minimap to teleport!
    this.minimapCanvas.addEventListener('click', (e) => {
      const rect = this.minimapCanvas.getBoundingClientRect();
      const u = (e.clientX - rect.left) / rect.width;
      const v = (e.clientY - rect.top) / rect.height;
      const { minX, maxX, minZ, maxZ } = this.getMinimapWorldBounds();
      const wx = minX + u * (maxX - minX);
      const wz = minZ + v * (maxZ - minZ);
      this.locomotion.teleportTo(wx, wz, this.locomotion.getHeadingRadians());
    });
  }

  private getMinimapWorldBounds() {
    // Include slight western margin across Osancheon so the reserved Dongtan 1 border is visible!
    const b = this.dataset.bounds;
    return {
      minX: b.minX - 600,
      maxX: b.maxX,
      minZ: b.minZ,
      maxZ: b.maxZ,
    };
  }

  private worldToMap(x: number, z: number): [number, number] {
    const { minX, maxX, minZ, maxZ } = this.getMinimapWorldBounds();
    const w = this.minimapBase.width;
    const h = this.minimapBase.height;
    return [
      ((x - minX) / (maxX - minX)) * w,
      ((z - minZ) / (maxZ - minZ)) * h,
    ];
  }

  private prerenderMinimapBase(): void {
    const ctx = this.minimapBase.getContext('2d')!;
    const w = this.minimapBase.width;
    const h = this.minimapBase.height;

    ctx.fillStyle = '#0b121b';
    ctx.fillRect(0, 0, w, h);

    // Draw reserved Dongtan 1 dashed expansion zone on the west across Osancheon
    for (const reg of this.dataset.regions) {
      for (const poly of reg.polygons) {
        if (poly.length < 3) continue;
        ctx.beginPath();
        poly.forEach((pt, idx) => {
          const [mx, mz] = this.worldToMap(pt[0], pt[1]);
          if (idx === 0) ctx.moveTo(mx, mz);
          else ctx.lineTo(mx, mz);
        });
        ctx.closePath();
        if (reg.id === 'dongtan2') {
          ctx.fillStyle = 'rgba(30, 46, 64, 0.65)';
          ctx.fill();
          ctx.setLineDash([]);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        } else {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.03)';
          ctx.fill();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }
    ctx.setLineDash([]);

    // Parks & Apartment Danji landscaped green blocks on minimap
    for (const z of this.dataset.waterAndZones) {
      if ((z.kind !== 'park' && z.kind !== 'danji') || !z.rings.length) continue;
      ctx.fillStyle = z.kind === 'park' ? 'rgba(34, 118, 66, 0.55)' : 'rgba(52, 112, 68, 0.35)';
      ctx.beginPath();
      z.rings[0].forEach((pt, idx) => {
        const [mx, mz] = this.worldToMap(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(mx, mz);
        else ctx.lineTo(mx, mz);
      });
      ctx.closePath();
      ctx.fill();
    }

    // Water bodies (Osancheon & Dongtan Lake Park)
    ctx.fillStyle = '#19648a';
    for (const z of this.dataset.waterAndZones) {
      if (z.kind !== 'water' || !z.rings.length) continue;
      ctx.beginPath();
      z.rings[0].forEach((pt, idx) => {
        const [mx, mz] = this.worldToMap(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(mx, mz);
        else ctx.lineTo(mx, mz);
      });
      ctx.closePath();
      ctx.fill();
    }

    // Major road skeleton
    ctx.strokeStyle = 'rgba(203, 213, 225, 0.42)';
    ctx.lineWidth = 0.9;
    for (const r of this.dataset.roads) {
      if (r.isTunnel || (r.cls !== 'primary' && r.cls !== 'secondary' && r.cls !== 'trunk')) continue;
      ctx.beginPath();
      r.pts.forEach((pt, idx) => {
        const [mx, mz] = this.worldToMap(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(mx, mz);
        else ctx.lineTo(mx, mz);
      });
      ctx.stroke();
    }

    // Apartment building dots
    ctx.fillStyle = 'rgba(226, 232, 240, 0.45)';
    for (let i = 0; i < this.dataset.buildings.length; i += 2) {
      const b = this.dataset.buildings[i];
      if (b.kind !== 'apartment') continue;
      const [mx, mz] = this.worldToMap(b.cx, b.cz);
      ctx.fillRect(mx - 0.6, mz - 0.6, 1.3, 1.3);
    }
  }

  private drawMinimapOverlay(pos: THREE.Vector3, heading: number): void {
    const ctx = this.minimapCtx;
    ctx.drawImage(this.minimapBase, 0, 0);

    const [px, pz] = this.worldToMap(pos.x, pos.z);

    // View cone
    ctx.save();
    ctx.translate(px, pz);
    ctx.rotate(heading);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.28)';
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-9, -22);
    ctx.lineTo(9, -22);
    ctx.closePath();
    ctx.fill();

    // Player marker
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(0, 0, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();
  }
}
