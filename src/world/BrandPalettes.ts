/// <reference types="vite/client" />
import type { BrandStyle, BuildingRecord } from '../types/world';

/**
 * Raw ground-truth complex exterior specification captured from live Kakao Roadview / Naver Street View
 * (`docs/dongtan2_complex_facades_{A,C,B}.json`).
 */
export interface StreetViewComplexSpec {
  blockCode?: string;
  complexName: string;
  matchKeys?: string[];
  buildingIds?: number[];
  brand?: string;
  brandMark?: string;
  baseWallHex?: string;
  secondaryWallHex?: string;
  darkAccentHex?: string;
  highlightStripeHex?: string;
  podiumHex?: string;
  roofTrimHex?: string;
  windowTintHex?: string;
  facadePattern?: string;
  subVariant?: number;
  crownStyle?: string;
  podiumStyle?: string;
  podiumFloors?: number;
  balconyStyle?: string;
  sidewallGraphic?: string;
  curtainWallLook?: number;
  notes?: string;
}

/**
 * Full architectural facade, geometry archetype & exterior livery profile for real Dongtan 2 complexes.
 * Grounded in:
 *  - Street-level A → C → B complex facade specs (`docs/dongtan2_complex_facades_{A,C,B}.json`)
 *  - Per-complex architectural color & roof/podium profiles
 */
export interface ComplexLivery extends BrandStyle {
  /** Secondary structural trim / vertical or horizontal color-block color */
  secondaryColor: string;
  /** Tertiary accent / highlight stripe color */
  tertiaryColor: string;
  /** Architectural low-E window glass base tint */
  glassColor: string;
  /** Window sash & mullion frame color */
  sashColor: string;
  /** Curtain-wall look (커튼월룩) intensity: 0..1 */
  curtainWallLook: number;
  /** Balcony railing style: 0 = dark metallic safety bars, 1 = translucent frameless glass balustrade */
  glassBalustrade: number;
  /** Granite / stone / brick podium height in floors (typically 0..3.8) */
  podiumFloors: number;
  /**
   * Podium cladding style:
   * 0 = Flamed Korean granite ashlar (버너구이 화강석)
   * 1 = Polished warm limestone / travertine
   * 2 = Red-clay brick & terracotta street-mall base (Lake Como / Aliceville / Terrace)
   * 3 = Crisp white vertical architectural louvers (Lotte Dept Store)
   * 4 = Honed dark charcoal basalt / slate ashlar (2022–2026 modern complexes)
   */
  podiumMaterial: number;
  /**
   * 10 Genuinely Distinct 3D Facade Archetypes (0..9):
   * 0 = Prugio Vertical Color-Block & Green Spine (4-column vertical color-block)
   * 1 = Full Curtain-Wall Landmark Towers (subVariant 0-2 dark metallic/blue-silver, 3 bright champagne-ivory)
   * 2 = High-Density Framed / Tight-Slab Grid (subVariant 0 terracotta/accent framed in white, 1 tight white slabs over dark stack)
   * 3 = Modern Horizontal-Ribbon Slabs (wide panoramic ribbons + horizontal eyebrows + 2F top brand collar)
   * 4 = Lakeside Brick Podium + Warm Vertical Pier Towers
   * 5 = 2024-2026 Monochrome / 2-Tone Recessed Grid + Black-Sash 입면분할창 + 3D Picture-Frame Ribs
   * 6 = Gallery Art-Wall Hybrid (double-floor paired window groupings + 6F stone belt courses)
   * 7 = Low-Rise B-Block Terrace & Eco-Density (subVariant 0 cedar-soffit deep terrace, 1 eco neutral, 2 brick townhouse terrace)
   * 8 = Vertical Ribbon & Continuous Highlight-Stripe Apartment (alternating vertical ribbons + continuous vertical accent strips)
   * 9 = Diagonal / Stepped Geometric Art-Wall Repaint Facade (sweeping diagonal color-blocks + crisp highlight diagonal stripes)
   */
  facadePattern: number;
  /** Sub-variant index within facadePattern (0..3) */
  subVariant: number;
  /** Side-wall color-blocking style (legacy) */
  patternStyle: number;
  /** Rooftop crown architectural silhouette (legacy) */
  crownStyle: number;
  /**
   * Decoupled Sidewall Supergraphic Archetype (0..9) for verified per-complex specs:
   * 0 = asymmetric_vertical (20% light / 80% colored panel)
   * 1 = two_tone_split (vertical split + highlight divider + top crown)
   * 2 = centered_stripe (centered column + bold accent & highlight vertical stripes)
   * 3 = diagonal_slash (sweeping diagonal geometric supergraphic + highlight slash)
   * 4 = chevron_frame (upper L-frame / chevron corner wrap + highlight edge)
   * 5 = framed_inset (crisp light outer border framing recessed colored inset)
   * 6 = horizontal_crown_band (clean body + tight floor lines + bold 2.5F top crown ribbon)
   * 7 = minimal_monochrome (2024-2026 luxury monochrome + panel seams + subtle vertical micro-line)
   * 8 = corner_accent (dual corner vertical pilasters + twin pinstripes + top crown)
   * 9 = brick_gable (full-height warm brick / limestone masonry courses)
   */
  sidewallGraphic?: number;
  /**
   * Decoupled 3D Rooftop Crown Archetype (0..9) for verified per-complex specs:
   * 0 = clean_flat_oktap, 1 = tall_glass_skycrown, 2 = champagne_stepped_crown,
   * 3 = louver_pergola_frame, 4 = bronze_wood_pergola, 5 = angular_L_frame,
   * 6 = stepped_frieze, 7 = stepped_white_parapet, 8 = dark_zinc_terrace, 9 = pitched_zinc_gable
   */
  crownArchetype?: number;
  /** Window glass tint mode (0=cool blue-silver, 1=deep charcoal smoked, 2=warm champagne-bronze, 3=bright sky-cyan) */
  glassTintMode?: number;
  /** Balcony opening style (0=standard, 1=flush curtain wall, 2=black-sash 입면분할창, 3=deep cedar-soffit terrace) */
  balconyMode?: number;
  /** Verified Dongtan 2 LH block code (e.g. A66, C11, B2) */
  blockCode?: string;
  /** True when loaded from Street-View verified A/C/B JSON specs */
  isStreetViewVerified?: boolean;
  /** Crisp brand wordmark rendered on tower shear walls (측벽) & crowns */
  brandMark: string;
  /** Subtle dusk/night architectural LED glow tint */
  crownGlowColor: string;
}

interface ComplexRegistryRule {
  keys: string[];
  livery: ComplexLivery;
}

/**
 * Backward-compatible base brand palettes (used by HudController & DanjiLandscapeBuilder).
 */
export const KOREAN_BRAND_PALETTES: Record<string, BrandStyle> = {
  prugio: {
    id: 'prugio',
    label: 'PRUGIO 푸르지오',
    wallColor: '#dcdfe3',
    podiumColor: '#86827f',
    accentColor: '#395f60',
    roofColor: '#a4a5a9',
  },
  thesharp: {
    id: 'thesharp',
    label: 'THE SHARP 더샵',
    wallColor: '#d2d7de',
    podiumColor: '#565d66',
    accentColor: '#162d50',
    roofColor: '#1c2d47',
  },
  xi: {
    id: 'xi',
    label: 'Xi 자이',
    wallColor: '#d3d1ca',
    podiumColor: '#52545a',
    accentColor: '#a64f30',
    roofColor: '#292e36',
  },
  hillstate: {
    id: 'hillstate',
    label: 'HILLSTATE 힐스테이트',
    wallColor: '#d5cdc1',
    podiumColor: '#615750',
    accentColor: '#5e1a29',
    roofColor: '#3d1a22',
  },
  raemian: {
    id: 'raemian',
    label: 'RAEMIAN 래미안',
    wallColor: '#d4d1ca',
    podiumColor: '#5a5853',
    accentColor: '#185456',
    roofColor: '#224143',
  },
  lotte: {
    id: 'lotte',
    label: 'LOTTE CASTLE 롯데캐슬',
    wallColor: '#cfc5b4',
    podiumColor: '#756653',
    accentColor: '#a6885b',
    roofColor: '#423326',
  },
  ipark: {
    id: 'ipark',
    label: 'IPARK 아이파크',
    wallColor: '#cfd4da',
    podiumColor: '#565b63',
    accentColor: '#8c2222',
    roofColor: '#2b3038',
  },
  umilynn: {
    id: 'umilynn',
    label: 'UMI LYNN 우미린',
    wallColor: '#cdc6bb',
    podiumColor: '#8d5036',
    accentColor: '#87452a',
    roofColor: '#3b312a',
  },
  ubora: {
    id: 'ubora',
    label: 'UBORA 반도유보라',
    wallColor: '#dfe2e6',
    podiumColor: '#585d66',
    accentColor: '#b86a4b',
    roofColor: '#3a3e46',
  },
  hoban: {
    id: 'hoban',
    label: 'HOBAN 호반써밋·베르디움',
    wallColor: '#c3c8cf',
    podiumColor: '#57544e',
    accentColor: '#262e3a',
    roofColor: '#242a34',
  },
  elife: {
    id: 'elife',
    label: 'e편한세상',
    wallColor: '#cfd3d8',
    podiumColor: '#5b5e63',
    accentColor: '#b54d1e',
    roofColor: '#32363c',
  },
  lh: {
    id: 'lh',
    label: '자연앤 · LH',
    wallColor: '#d4cfc5',
    podiumColor: '#66615a',
    accentColor: '#335445',
    roofColor: '#323a3d',
  },
  itaekji: {
    id: 'itaekji',
    label: '이택지 상가주택',
    wallColor: '#9a4b35',
    podiumColor: '#55524e',
    accentColor: '#2f4a3a',
    roofColor: '#3a3f46',
  },
};

// ============================================================================
// DONGTAN 2 이택지 (이주자택지 / 점포겸용 단독주택) 상가주택 건축가이드
// 지구단위계획: 최고 4층 이하, 1층 근린생활(카페·상점) + 2~4층 다가구, 다락방 징크 경사지붕 또는 옥상 테라스
// ============================================================================

export type ItaekjiRoofStyle = 'gable_zinc' | 'mono_zinc' | 'mansard_zinc' | 'terrace_flat';

export interface ItaekjiLivery {
  /** 0 적벽돌, 1 고벽돌, 2 청고벽돌/tan brick, 3 라임스톤, 4 스타코플렉스(화이트), 5 노출콘크리트+우드루버, 6 회색벽돌, 7 차콜 스타코 */
  material: number;
  materialLabel: string;
  roofStyle: ItaekjiRoofStyle;
  wallColor: string;
  /** Precast lintel / sill / cornice trim */
  trimColor: string;
  /** Base granite plinth */
  plinthColor: string;
  /** 1F storefront dark-steel / bronze mullion frame */
  storefrontColor: string;
  /** Cafe awning canvas */
  awningColor: string;
  /** Sign-band lettering & 돌출간판 night glow */
  signGlowColor: string;
  /** Standing-seam zinc (징크) roof */
  roofColor: string;
  /** Flat roof deck (green urethane 방수 / concrete) */
  roofDeckColor: string;
}

const ITAEKJI_MATERIALS: Array<{ label: string; wall: string; trim: string; weight: number }> = [
  { label: '적벽돌', wall: '#9a4b35', trim: '#e2ddd3', weight: 22 },
  { label: '고벽돌', wall: '#5e463a', trim: '#cbc4b7', weight: 16 },
  { label: '청고벽돌', wall: '#ad8a66', trim: '#3d3b39', weight: 12 },
  { label: '라임스톤', wall: '#d6cab2', trim: '#8a7a64', weight: 14 },
  { label: '스타코플렉스', wall: '#ecebe5', trim: '#3a3d42', weight: 14 },
  { label: '노출콘크리트', wall: '#a8a9a5', trim: '#6b4a2e', weight: 8 },
  { label: '회색벽돌', wall: '#8c8985', trim: '#2f3134', weight: 8 },
  { label: '차콜 스타코', wall: '#4b4e53', trim: '#d9d4ca', weight: 6 },
];

const ITAEKJI_AWNINGS = ['#2f4a3a', '#24324a', '#6a2430', '#2d2f33', '#a5552e', '#b08a2e', '#1d1f22', '#5a6b3a'];
const ITAEKJI_SIGN_GLOWS = ['#ffd59a', '#f2f4ff', '#ffe7b8', '#bfe3ff', '#ffc9a6', '#e9ffd8'];
const ITAEKJI_STOREFRONTS = ['#26282c', '#1f2124', '#4a3b2c', '#33363b'];
const ITAEKJI_ROOFS: Array<{ style: ItaekjiRoofStyle; weight: number }> = [
  { style: 'gable_zinc', weight: 34 },
  { style: 'mono_zinc', weight: 18 },
  { style: 'mansard_zinc', weight: 18 },
  { style: 'terrace_flat', weight: 30 },
];
const ITAEKJI_ZINC = ['#3a3f46', '#2f3339', '#45494f', '#4a4038'];

function itaekjiHash(id: number, salt: number): number {
  let h = (Math.imul(id ^ (salt * 0x9e3779b1), 2654435761) >>> 0) ^ (salt * 2246822519);
  h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 3266489917) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function weightedPick<T extends { weight: number }>(list: T[], r: number): T {
  const total = list.reduce((s, e) => s + e.weight, 0);
  let acc = 0;
  for (const e of list) {
    acc += e.weight / total;
    if (r < acc) return e;
  }
  return list[list.length - 1];
}

/** True for Dongtan 2 이택지 상가주택 / 단독·다가구 buildings (never apartment towers). */
export function isItaekjiBuilding(b: Pick<BuildingRecord, 'kind' | 'brandId' | 'floors'>): boolean {
  if (b.kind === 'apartment' || b.kind === 'office' || b.kind === 'school') return false;
  if (b.floors > 5) return false;
  return b.brandId === 'itaekji' || b.kind === 'house';
}

/** Deterministic per-lot 이택지 건축가이드 livery (honors optional `itaekjiStyle` / `roofStyle` from world JSON). */
export function getItaekjiLivery(
  b: Pick<BuildingRecord, 'id'> & { itaekjiStyle?: number; roofStyle?: string }
): ItaekjiLivery {
  const matIdx =
    typeof b.itaekjiStyle === 'number' && b.itaekjiStyle >= 0
      ? Math.floor(b.itaekjiStyle) % ITAEKJI_MATERIALS.length
      : ITAEKJI_MATERIALS.indexOf(weightedPick(ITAEKJI_MATERIALS, itaekjiHash(b.id, 1)));
  const mat = ITAEKJI_MATERIALS[matIdx];
  const validRoofs: ItaekjiRoofStyle[] = ['gable_zinc', 'mono_zinc', 'mansard_zinc', 'terrace_flat'];
  const roofStyle: ItaekjiRoofStyle = validRoofs.includes(b.roofStyle as ItaekjiRoofStyle)
    ? (b.roofStyle as ItaekjiRoofStyle)
    : weightedPick(ITAEKJI_ROOFS, itaekjiHash(b.id, 2)).style;
  const pick = <T>(arr: T[], salt: number): T => arr[Math.floor(itaekjiHash(b.id, salt) * arr.length) % arr.length];
  return {
    material: matIdx,
    materialLabel: mat.label,
    roofStyle,
    wallColor: mat.wall,
    trimColor: mat.trim,
    plinthColor: matIdx === 3 ? '#7d766b' : '#55524e',
    storefrontColor: pick(ITAEKJI_STOREFRONTS, 3),
    awningColor: pick(ITAEKJI_AWNINGS, 4),
    signGlowColor: pick(ITAEKJI_SIGN_GLOWS, 5),
    roofColor: pick(ITAEKJI_ZINC, 6),
    roofDeckColor: roofStyle === 'terrace_flat' ? '#5f7d69' : '#6a6e72',
  };
}

const BRAND_DEFAULT_LIVERIES: Record<string, ComplexLivery> = {
  prugio: {
    ...KOREAN_BRAND_PALETTES.prugio,
    secondaryColor: '#585a5e',
    tertiaryColor: '#4e696d',
    glassColor: '#263844',
    sashColor: '#383c42',
    curtainWallLook: 0.35,
    glassBalustrade: 0.45,
    podiumFloors: 3.0,
    podiumMaterial: 0,
    facadePattern: 0,
    subVariant: 0,
    patternStyle: 0,
    crownStyle: 0,
    brandMark: 'PRUGIO',
    crownGlowColor: '#ffe0a8',
  },
  thesharp: {
    ...KOREAN_BRAND_PALETTES.thesharp,
    secondaryColor: '#454d58',
    tertiaryColor: '#a88f6c',
    glassColor: '#213648',
    sashColor: '#323842',
    curtainWallLook: 0.45,
    glassBalustrade: 0.58,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 3,
    subVariant: 0,
    patternStyle: 3,
    crownStyle: 2,
    brandMark: 'THE SHARP',
    crownGlowColor: '#a3ccff',
  },
  xi: {
    ...KOREAN_BRAND_PALETTES.xi,
    secondaryColor: '#3e4248',
    tertiaryColor: '#284a54',
    glassColor: '#243846',
    sashColor: '#363a40',
    curtainWallLook: 0.46,
    glassBalustrade: 0.58,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 6,
    subVariant: 1,
    patternStyle: 4,
    crownStyle: 2,
    brandMark: 'Xi',
    crownGlowColor: '#ffd2b2',
  },
  hillstate: {
    ...KOREAN_BRAND_PALETTES.hillstate,
    secondaryColor: '#44403e',
    tertiaryColor: '#334e66',
    glassColor: '#253846',
    sashColor: '#3a3735',
    curtainWallLook: 0.44,
    glassBalustrade: 0.55,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 6,
    subVariant: 0,
    patternStyle: 5,
    crownStyle: 3,
    brandMark: 'HILLSTATE',
    crownGlowColor: '#ffccb8',
  },
  raemian: {
    ...KOREAN_BRAND_PALETTES.raemian,
    secondaryColor: '#484e54',
    tertiaryColor: '#7b9c98',
    glassColor: '#243a45',
    sashColor: '#3a3e44',
    curtainWallLook: 0.4,
    glassBalustrade: 0.55,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 3,
    subVariant: 1,
    patternStyle: 3,
    crownStyle: 2,
    brandMark: 'RAEMIAN',
    crownGlowColor: '#a6e0db',
  },
  lotte: {
    ...KOREAN_BRAND_PALETTES.lotte,
    secondaryColor: '#4e3f32',
    tertiaryColor: '#612b32',
    glassColor: '#223342',
    sashColor: '#443b33',
    curtainWallLook: 0.65,
    glassBalustrade: 0.72,
    podiumFloors: 3.0,
    podiumMaterial: 1,
    facadePattern: 6,
    subVariant: 2,
    patternStyle: 1,
    crownStyle: 1,
    brandMark: 'LOTTE CASTLE',
    crownGlowColor: '#ffe2a8',
  },
  ipark: {
    ...KOREAN_BRAND_PALETTES.ipark,
    secondaryColor: '#41474f',
    tertiaryColor: '#8c2222',
    glassColor: '#223646',
    sashColor: '#1d2126',
    curtainWallLook: 0.65,
    glassBalustrade: 0.85,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 5,
    subVariant: 1,
    patternStyle: 4,
    crownStyle: 3,
    brandMark: 'IPARK',
    crownGlowColor: '#ffb3b3',
  },
  umilynn: {
    ...KOREAN_BRAND_PALETTES.umilynn,
    secondaryColor: '#52443b',
    tertiaryColor: '#3d3834',
    glassColor: '#243644',
    sashColor: '#383431',
    curtainWallLook: 0.55,
    glassBalustrade: 0.68,
    podiumFloors: 3.6,
    podiumMaterial: 2,
    facadePattern: 4,
    subVariant: 0,
    patternStyle: 2,
    crownStyle: 2,
    brandMark: 'LYNN',
    crownGlowColor: '#ffd4ae',
  },
  ubora: {
    ...KOREAN_BRAND_PALETTES.ubora,
    secondaryColor: '#484c54',
    tertiaryColor: '#c27654',
    glassColor: '#24384a',
    sashColor: '#3c4048',
    curtainWallLook: 0.3,
    glassBalustrade: 0.45,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 2,
    subVariant: 0,
    patternStyle: 1,
    crownStyle: 0,
    brandMark: 'UBORA',
    crownGlowColor: '#ffd6b0',
  },
  hoban: {
    ...KOREAN_BRAND_PALETTES.hoban,
    secondaryColor: '#3a3f47',
    tertiaryColor: '#8f653e',
    glassColor: '#243644',
    sashColor: '#1c2026',
    curtainWallLook: 0.68,
    glassBalustrade: 0.85,
    podiumFloors: 2.6,
    podiumMaterial: 0,
    facadePattern: 5,
    subVariant: 0,
    patternStyle: 3,
    crownStyle: 4,
    brandMark: 'HOBAN',
    crownGlowColor: '#ffe0b5',
  },
  elife: {
    ...KOREAN_BRAND_PALETTES.elife,
    secondaryColor: '#4d5056',
    tertiaryColor: '#3a423e',
    glassColor: '#253846',
    sashColor: '#22262c',
    curtainWallLook: 0.58,
    glassBalustrade: 0.78,
    podiumFloors: 2.5,
    podiumMaterial: 0,
    facadePattern: 5,
    subVariant: 2,
    patternStyle: 3,
    crownStyle: 3,
    brandMark: 'e편한세상',
    crownGlowColor: '#ffd0a6',
  },
  lh: {
    ...KOREAN_BRAND_PALETTES.lh,
    secondaryColor: '#5c5e61',
    tertiaryColor: '#768a78',
    glassColor: '#283c48',
    sashColor: '#3f4348',
    curtainWallLook: 0.16,
    glassBalustrade: 0.28,
    podiumFloors: 2.2,
    podiumMaterial: 0,
    facadePattern: 7,
    subVariant: 1,
    patternStyle: 0,
    crownStyle: 0,
    brandMark: 'LH',
    crownGlowColor: '#cbe6d2',
  },
};

/**
 * Authentic Dongtan 2 Complex-Specific Livery Registry mapped to 8 genuinely distinct 3D archetypes.
 */
const DONGTAN2_COMPLEX_REGISTRY: ComplexRegistryRule[] = [
  // === PATTERN 0: 동탄역 푸르지오 & PRUGIO ===
  {
    keys: ['동탄역푸르지오'],
    livery: {
      id: 'prugio-hero',
      label: '동탄역 푸르지오 (PRUGIO)',
      // Vivid Daylight PBR Palette:
      // 1: S 1000-N (#edeff2), 2: S 3000-N (#aeb1b7), 3: S 4000-N (#91949a),
      // 4: S 6500-N (#4b4e53), 5: S 6510-B50G (#416b6f), 6: S 7020-B50G (#225253), Stone: #87827d
      wallColor: '#edeff2', // 1: NCS S 1000-N crisp bright off-white
      secondaryColor: '#4b4e53', // 4: NCS S 6500-N dark charcoal vertical window-stack pattern
      podiumColor: '#87827d', // 1-3F modular warm-grey ashlar granite
      accentColor: '#225253', // 6: NCS S 7020-B50G Deep Prugio British Green (강조측벽A & stripe)
      tertiaryColor: '#416b6f', // 5: NCS S 6510-B50G Muted British Green (vertical spine & 강조측벽B)
      roofColor: '#aeb1b7', // 2: NCS S 3000-N light-mid neutral grey rooftop machine room & standard shear wall
      glassColor: '#20323e',
      sashColor: '#31353a',
      curtainWallLook: 0.36,
      glassBalustrade: 0.48,
      podiumFloors: 3.0, // Exact 1-3F stone podium (~9.0m)
      podiumMaterial: 0,
      facadePattern: 0,
      subVariant: 0,
      patternStyle: 0,
      crownStyle: 0,
      brandMark: 'PRUGIO',
      crownGlowColor: '#ffdca0', // Metallic champagne gold BI night glow
    },
  },
  {
    keys: ['동탄역센트럴푸르지오', '오산센트럴푸르지오', '동탄레이크자연앤푸르지오', '파크푸르지오', '동탄행복마을푸르지오', '푸르지오'],
    livery: {
      id: 'prugio-dongtan',
      label: 'PRUGIO 푸르지오',
      wallColor: '#d7dadf',
      secondaryColor: '#52555a',
      podiumColor: '#7e7a76',
      accentColor: '#294c4c',
      tertiaryColor: '#4c686a',
      roofColor: '#9c9ea3',
      glassColor: '#253743',
      sashColor: '#383c42',
      curtainWallLook: 0.38,
      glassBalustrade: 0.48,
      podiumFloors: 2.8,
      podiumMaterial: 0,
      facadePattern: 0,
      subVariant: 0,
      patternStyle: 0,
      crownStyle: 0,
      brandMark: 'PRUGIO',
      crownGlowColor: '#ffdca0',
    },
  },

  // === PATTERN 1: DONGTAN STATION 40F-49F FULL CURTAIN-WALL LANDMARK TOWERS ===
  {
    keys: ['롯데백화점'],
    livery: {
      id: 'lotte-dept',
      label: '롯데백화점 동탄점',
      wallColor: '#e2e0da', // Benoy architectural warm ivory-white limestone
      secondaryColor: '#cfc9be', // Warm travertine / matte ivory
      podiumColor: '#c9c1b4',
      accentColor: '#9c8664', // Champagne-bronze cantilevered terrace edges
      tertiaryColor: '#e8e4dc',
      roofColor: '#cfc7ba', // Warm travertine rooftop terrace deck (더 테라스)
      glassColor: '#2d485e',
      sashColor: '#cfc9be',
      curtainWallLook: 0.94,
      glassBalustrade: 1.0,
      podiumFloors: 3.0,
      podiumMaterial: 3, // Benoy sculpted limestone louvers + grand triple-height showcase glass bays
      facadePattern: 1,
      subVariant: 3,
      patternStyle: 3,
      crownStyle: 4,
      brandMark: 'LOTTE DEPARTMENT STORE',
      crownGlowColor: '#ffecc4',
    },
  },
  {
    keys: ['동탄역롯데캐슬', '프런트캐슬'],
    livery: {
      id: 'lotte-station-49',
      label: '동탄역 롯데캐슬',
      // Exact photographic C11 Lotte Castle palette (docs/lotte_complex_spec.md):
      // Bright warm champagne-ivory & light-silver frames + reflective cool blue-silver glass + champagne-gold crown!
      wallColor: '#ddd6c8', // Bright Warm Champagne-Ivory architectural frame & piers
      secondaryColor: '#bdb5a7', // Light Champagne-Silver metallic spandrel ribs (NO dark black-brown!)
      podiumColor: '#cfc6b6', // Warm Ivory-Travertine stone base
      accentColor: '#bfa476', // Refined Champagne Gold crown & vertical accents
      tertiaryColor: '#917c5d', // Warm Metallic Champagne-Bronze mid-tower refuge belt
      roofColor: '#cbc4b8', // Clean Light Champagne-Silver roof crown
      glassColor: '#345169', // Crisp reflective cool blue-silver low-E curtain wall
      sashColor: '#4c4a46', // Slim gunmetal-champagne aluminum mullions
      curtainWallLook: 1.0,
      glassBalustrade: 1.0,
      podiumFloors: 3.0,
      podiumMaterial: 1,
      facadePattern: 1,
      subVariant: 3, // Dedicated Bright Champagne-Ivory Curtain-Wall sub-variant!
      patternStyle: 1,
      crownStyle: 1, // Refined stepped champagne-gold & ivory crown
      brandMark: 'LOTTE CASTLE',
      crownGlowColor: '#ffe4ad',
    },
  },
  {
    keys: ['동탄역디에트르퍼스티지', '동탄역대방디엠시티', '디에트르'],
    livery: {
      id: 'dietre-2025',
      label: '동탄역 대방디에트르',
      wallColor: '#c2c8d0', // 2025 Metallic Silver-Grey
      secondaryColor: '#2c323b', // Graphite Metallic
      podiumColor: '#4e545d', // Dark Flamed Granite
      accentColor: '#244663', // Steel Blue
      tertiaryColor: '#8fa0b2', // Brushed Silver
      roofColor: '#252c35',
      glassColor: '#223f58', // High-gloss blue-silver curtain wall
      sashColor: '#272d35',
      curtainWallLook: 1.0,
      glassBalustrade: 1.0,
      podiumFloors: 3.4,
      podiumMaterial: 0,
      facadePattern: 1,
      subVariant: 1,
      patternStyle: 3,
      crownStyle: 4,
      brandMark: 'DÊTRE',
      crownGlowColor: '#bde0ff',
    },
  },
  {
    keys: ['동탄역예미지시그너스', '예미지시그너스'],
    livery: {
      id: 'yemizi-signus',
      label: '동탄역 예미지 시그너스',
      wallColor: '#cec9bf',
      secondaryColor: '#403f3d',
      podiumColor: '#67625b',
      accentColor: '#806648',
      tertiaryColor: '#4a4845',
      roofColor: '#343331',
      glassColor: '#223342',
      sashColor: '#3a3936',
      curtainWallLook: 0.92,
      glassBalustrade: 0.95,
      podiumFloors: 3.4,
      podiumMaterial: 0,
      facadePattern: 1,
      subVariant: 2,
      patternStyle: 1,
      crownStyle: 3,
      brandMark: 'YEMIZI',
      crownGlowColor: '#ffe2b8',
    },
  },
  {
    keys: ['동탄역유림노르웨이숲', '유림노르웨이숲'],
    livery: {
      id: 'norway-forest',
      label: '동탄역 유림노르웨이숲',
      wallColor: '#c9ced4',
      secondaryColor: '#283444',
      podiumColor: '#5c6066',
      accentColor: '#1f354e',
      tertiaryColor: '#8c9cad',
      roofColor: '#222f3f',
      glassColor: '#203344',
      sashColor: '#2d3642',
      curtainWallLook: 0.92,
      glassBalustrade: 0.95,
      podiumFloors: 3.5,
      podiumMaterial: 0,
      facadePattern: 1,
      subVariant: 1,
      patternStyle: 1,
      crownStyle: 2,
      brandMark: 'NORWAY FOREST',
      crownGlowColor: '#b0d4ff',
    },
  },
  {
    keys: ['동탄역파라곤', '파라곤', '동탄역삼정그린코아'],
    livery: {
      id: 'paragon-station',
      label: '동탄역 파라곤',
      wallColor: '#d0cac0',
      secondaryColor: '#443f3b',
      podiumColor: '#72685c',
      accentColor: '#7f684c',
      tertiaryColor: '#443f3b',
      roofColor: '#38332e',
      glassColor: '#233544',
      sashColor: '#3d3935',
      curtainWallLook: 0.88,
      glassBalustrade: 0.9,
      podiumFloors: 3.4,
      podiumMaterial: 1,
      facadePattern: 1,
      subVariant: 0,
      patternStyle: 1,
      crownStyle: 1,
      brandMark: 'PARAGON',
      crownGlowColor: '#ffe2b3',
    },
  },
  {
    keys: ['힐스테이트동탄역'],
    livery: {
      id: 'hillstate-station',
      label: '힐스테이트 동탄역',
      wallColor: '#cfc9c0',
      secondaryColor: '#3a3838',
      podiumColor: '#605852',
      accentColor: '#5e1a29',
      tertiaryColor: '#355068',
      roofColor: '#332026',
      glassColor: '#223444',
      sashColor: '#343232',
      curtainWallLook: 0.9,
      glassBalustrade: 0.92,
      podiumFloors: 3.2,
      podiumMaterial: 0,
      facadePattern: 1,
      subVariant: 2,
      patternStyle: 5,
      crownStyle: 3,
      brandMark: 'HILLSTATE',
      crownGlowColor: '#ffc8b5',
    },
  },

  // === PATTERN 2: BANDO UBORA (2A Warm Terracotta Grid + 2B Dark Charcoal Tight-Slab Towers) ===
  {
    keys: ['반도유보라아이비파크7차', '반도유보라아이비파크8차', '반도유보라아이비파크4.0'],
    livery: {
      id: 'ubora-dark-grid',
      label: '동탄역 반도유보라 7·8차',
      // Tight white horizontal slab lines cutting across charcoal & slate-grey vertical window stacks
      wallColor: '#d4d7dc', // Crisp white horizontal slab bands & slim frame
      secondaryColor: '#393738', // Deep brown-charcoal dominant window stack bays
      podiumColor: '#5a5d64',
      accentColor: '#4f545e', // Slate-grey companion wing panels
      tertiaryColor: '#233663', // Ubora Royal Navy crown accent
      roofColor: '#35383e',
      glassColor: '#223342',
      sashColor: '#2b2c30',
      curtainWallLook: 0.85,
      glassBalustrade: 0.9,
      podiumFloors: 3.2,
      podiumMaterial: 0,
      facadePattern: 2,
      subVariant: 1, // 2B Dark Charcoal Grid + stepped telescopic penthouse!
      patternStyle: 1,
      crownStyle: 4,
      brandMark: 'UBORA',
      crownGlowColor: '#a6cbff',
    },
  },
  {
    keys: ['반도유보라', '시범반도유보라'],
    livery: {
      id: 'ubora-terracotta-grid',
      label: '반도유보라 아이비파크',
      // Warm salmon-terracotta recessed front bays framed cleanly in bright white + stepped peaked parapet
      wallColor: '#e0e2e6', // Crisp bright white outer structural frame
      secondaryColor: '#b96f50', // Signature warm salmon-terracotta vertical window bay fill!
      podiumColor: '#686765',
      accentColor: '#9c583c', // Deeper terracotta trim
      tertiaryColor: '#2c3d6b', // Ubora Navy small accent
      roofColor: '#d4d6da',
      glassColor: '#2a3c4a',
      sashColor: '#42403f',
      curtainWallLook: 0.25,
      glassBalustrade: 0.4,
      podiumFloors: 2.5,
      podiumMaterial: 0,
      facadePattern: 2,
      subVariant: 0, // 2A Warm Terracotta Grid + peaked stepped parapet!
      patternStyle: 2,
      crownStyle: 0,
      brandMark: 'UBORA',
      crownGlowColor: '#ffd4b0',
    },
  },

  // === PATTERN 3: SIBEOM MODERN HORIZONTAL-RIBBON SLABS (Protruding Horizontal Eyebrows + Pitched Cantilevered Roof!) ===
  {
    keys: ['동탄역더샵센트럴시티', '시범더샵'],
    livery: {
      id: 'thesharp-sibeom-2023',
      label: '동탄역 시범더샵 센트럴시티',
      wallColor: '#d5d9df', // 2023 Crisp Modern White-Grey repaint
      secondaryColor: '#434b56', // Graphite horizontal band backing
      podiumColor: '#585f68',
      accentColor: '#152c4f', // POSCO Prussian Blue 2F top collar
      tertiaryColor: '#a88f6c', // Champagne thin trim
      roofColor: '#1f304a',
      glassColor: '#213648',
      sashColor: '#323842',
      curtainWallLook: 0.48,
      glassBalustrade: 0.62,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 0,
      patternStyle: 3,
      crownStyle: 2,
      brandMark: 'THE SHARP',
      crownGlowColor: '#a6d0ff',
    },
  },
  {
    keys: ['동탄더샾레이크에듀타운', '동탄더샵레이크에듀타운', '더샾', '더샵'],
    livery: {
      id: 'thesharp-lake-edu',
      label: '동탄 더샵 레이크에듀타운',
      wallColor: '#cfd4da',
      secondaryColor: '#444c57',
      podiumColor: '#5a6068',
      accentColor: '#183254',
      tertiaryColor: '#a88f6c',
      roofColor: '#1f324c',
      glassColor: '#223648',
      sashColor: '#383e48',
      curtainWallLook: 0.4,
      glassBalustrade: 0.55,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 0,
      patternStyle: 3,
      crownStyle: 2,
      brandMark: 'THE SHARP',
      crownGlowColor: '#a3ccff',
    },
  },
  {
    keys: ['시범우남퍼스트빌', '우남퍼스트빌'],
    livery: {
      id: 'sibeom-firstville',
      label: '시범우남퍼스트빌',
      wallColor: '#ccc9c3',
      secondaryColor: '#4c5157',
      podiumColor: '#5b5955',
      accentColor: '#244059', // Deep Slate Blue top collar
      tertiaryColor: '#6c7985',
      roofColor: '#2c3138',
      glassColor: '#233645',
      sashColor: '#383d43',
      curtainWallLook: 0.42,
      glassBalustrade: 0.55,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 1,
      patternStyle: 1,
      crownStyle: 4,
      brandMark: 'FIRSTVILLE',
      crownGlowColor: '#b5d4f0',
    },
  },
  {
    keys: ['동탄역한화꿈에그린프레스티지', '한화꿈에그린', '꿈에그린'],
    livery: {
      id: 'sibeom-hanwha',
      label: '시범한화꿈에그린 프레스티지',
      wallColor: '#d7cfc1', // Warm Earth Sand-Beige
      secondaryColor: '#665748',
      podiumColor: '#6e6051',
      accentColor: '#b05022', // Hanwha Warm Terracotta-Orange 2F collar
      tertiaryColor: '#7d6a52',
      roofColor: '#453629',
      glassColor: '#253742',
      sashColor: '#4a433c',
      curtainWallLook: 0.24,
      glassBalustrade: 0.35,
      podiumFloors: 2.5,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 2,
      patternStyle: 2,
      crownStyle: 0,
      brandMark: 'HANWHA',
      crownGlowColor: '#ffd4ad',
    },
  },
  {
    keys: ['시범계룡리슈빌', '계룡리슈빌', '상록리슈빌', '리슈빌', '동탄역센트럴상록'],
    livery: {
      id: 'sibeom-richeville',
      label: '계룡리슈빌',
      wallColor: '#d8d3c9',
      secondaryColor: '#6c6962',
      podiumColor: '#66625b',
      accentColor: '#3b5944', // Natural Moss Green top collar
      tertiaryColor: '#7c8c70',
      roofColor: '#304536',
      glassColor: '#263a47',
      sashColor: '#444644',
      curtainWallLook: 0.2,
      glassBalustrade: 0.32,
      podiumFloors: 2.4,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 1,
      patternStyle: 0,
      crownStyle: 0,
      brandMark: 'RICHEVILLE',
      crownGlowColor: '#c4e6cc',
    },
  },
  {
    keys: ['시범예미지', '금성백조예미지', '예미지'],
    livery: {
      id: 'yemizi-classic',
      label: '금성백조 예미지',
      wallColor: '#d4cec4',
      secondaryColor: '#56524d',
      podiumColor: '#645f57',
      accentColor: '#7d5c3b',
      tertiaryColor: '#56524d',
      roofColor: '#3d3730',
      glassColor: '#263845',
      sashColor: '#44413e',
      curtainWallLook: 0.26,
      glassBalustrade: 0.4,
      podiumFloors: 2.5,
      podiumMaterial: 0,
      facadePattern: 3,
      subVariant: 2,
      patternStyle: 2,
      crownStyle: 0,
      brandMark: 'YEMIZI',
      crownGlowColor: '#ffe0b2',
    },
  },

  // === PATTERN 4: LAKESIDE RED-BRICK STREET-MALL PODIUM + WARM URBAN TOWERS ===
  {
    keys: ['동탄린스트라우스더레이크', '린스트라우스더레이크'],
    livery: {
      id: 'lynn-lake',
      label: '동탄 린스트라우스 더레이크',
      wallColor: '#d1cac0', // Warm Limestone-Grey
      secondaryColor: '#4e4138', // Deep Espresso-Brown
      podiumColor: '#8d4c34', // Signature Red-Clay Brick & Terracotta Lake Como Mall!
      accentColor: '#985035',
      tertiaryColor: '#36312d',
      roofColor: '#36312d',
      glassColor: '#223544',
      sashColor: '#36312d',
      curtainWallLook: 0.72,
      glassBalustrade: 0.85,
      podiumFloors: 3.8, // Tall Lake Como red-brick mall podium!
      podiumMaterial: 2,
      facadePattern: 4,
      subVariant: 0,
      patternStyle: 2,
      crownStyle: 2,
      brandMark: 'LYNN',
      crownGlowColor: '#ffcca0',
    },
  },
  {
    keys: ['동탄린스트라우스더센트럴', '린스트라우스더센트럴', '동탄역린스트라우스'],
    livery: {
      id: 'lynn-central',
      label: '동탄역 린스트라우스 더센트럴',
      wallColor: '#cbc5bd',
      secondaryColor: '#4f433a',
      podiumColor: '#725948', // Aliceville Brick-Granite Street Mall base
      accentColor: '#85472d',
      tertiaryColor: '#4f433a',
      roofColor: '#3c322b',
      glassColor: '#223442',
      sashColor: '#353230',
      curtainWallLook: 0.78,
      glassBalustrade: 0.88,
      podiumFloors: 3.6,
      podiumMaterial: 2,
      facadePattern: 4,
      subVariant: 0,
      patternStyle: 2,
      crownStyle: 2,
      brandMark: 'LYNN',
      crownGlowColor: '#ffd4ad',
    },
  },
  {
    keys: ['포레나'],
    livery: {
      id: 'forena-lake',
      label: '한화 포레나 동탄호수',
      wallColor: '#d3d5da',
      secondaryColor: '#39404d',
      podiumColor: '#83523d', // Warm lakeside brick-stone terrace podium
      accentColor: '#243c56', // Forena Deep Navy
      tertiaryColor: '#ab885e',
      roofColor: '#233245',
      glassColor: '#233849',
      sashColor: '#313740',
      curtainWallLook: 0.6,
      glassBalustrade: 0.75,
      podiumFloors: 3.2,
      podiumMaterial: 2,
      facadePattern: 4,
      subVariant: 1,
      patternStyle: 3,
      crownStyle: 3,
      brandMark: 'FORENA',
      crownGlowColor: '#b5d6ff',
    },
  },

  // === PATTERN 5: 2024-2026 CHIC 2-TONE COOL GREY + BLACK SASH 입면분할창 + 3D PICTURE-FRAME RIBS ===
  {
    keys: ['호반써밋', '센트럴써밋'],
    livery: {
      id: 'hoban-summit',
      label: '호반써밋 동탄',
      wallColor: '#c0c5cc', // Famous A62 Chic Two-Tone Grey
      secondaryColor: '#565c66', // Mid-dark slate 2-tone block
      podiumColor: '#50545b',
      accentColor: '#202630', // Black-steel L-frame sky-gate
      tertiaryColor: '#916336', // Warm amber metallic accent
      roofColor: '#222830',
      glassColor: '#203444',
      sashColor: '#191d23', // Pure-black window sashes!
      curtainWallLook: 0.76,
      glassBalustrade: 0.92,
      podiumFloors: 2.8,
      podiumMaterial: 0,
      facadePattern: 5,
      subVariant: 0,
      patternStyle: 3,
      crownStyle: 4,
      brandMark: 'HOBAN SUMMIT',
      crownGlowColor: '#ffdca8',
    },
  },
  {
    keys: ['동탄호수공원아이파크', '동탄2아이파크', '아이파크'],
    livery: {
      id: 'ipark-lake',
      label: '동탄호수공원 아이파크',
      wallColor: '#d2d6dc', // Crisp Silver-White
      secondaryColor: '#454b54', // Cool Graphite 3D picture-frame ribs
      podiumColor: '#585d64',
      accentColor: '#8c2222', // HDC Signature Red thin accent
      tertiaryColor: '#32373e',
      roofColor: '#30343b',
      glassColor: '#223648',
      sashColor: '#1e2228',
      curtainWallLook: 0.65,
      glassBalustrade: 0.85,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 5,
      subVariant: 1,
      patternStyle: 4,
      crownStyle: 3,
      brandMark: 'IPARK',
      crownGlowColor: '#ffb5b5',
    },
  },
  {
    keys: ['동탄파크릭스', '파크릭스'],
    livery: {
      id: 'parkrix',
      label: '동탄 파크릭스',
      wallColor: '#ccc9c2', // 2025 Eco-Chic Warm Grey
      secondaryColor: '#494e54', // Dark Slate 3D box frames
      podiumColor: '#5c5953',
      accentColor: '#2f4e3f', // Forest Deep Green
      tertiaryColor: '#826447',
      roofColor: '#2a3730',
      glassColor: '#233746',
      sashColor: '#1d2126', // Pure-black sashes
      curtainWallLook: 0.66,
      glassBalustrade: 0.85,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 5,
      subVariant: 2,
      patternStyle: 2,
      crownStyle: 3,
      brandMark: 'PARKRIX',
      crownGlowColor: '#b8e0c8',
    },
  },
  {
    keys: ['e편한세상', '동탄e편한세상'],
    livery: {
      id: 'elife-dongtan',
      label: 'e편한세상 동탄',
      wallColor: '#d3cec6',
      secondaryColor: '#504b45',
      podiumColor: '#615b52',
      accentColor: '#b54d1e', // DL Warm Orange accent
      tertiaryColor: '#353e3a',
      roofColor: '#383430',
      glassColor: '#243745',
      sashColor: '#21252b',
      curtainWallLook: 0.56,
      glassBalustrade: 0.78,
      podiumFloors: 2.5,
      podiumMaterial: 0,
      facadePattern: 5,
      subVariant: 2,
      patternStyle: 0,
      crownStyle: 3,
      brandMark: 'e편한세상',
      crownGlowColor: '#ffd2a8',
    },
  },
  {
    keys: ['금강펜테리움', '금강4차', '금호펜테리움', '동탄역포레너스', '포레너스', 'kcc스위첸', '스위첸'],
    livery: {
      id: 'pentarium-modern',
      label: '금강펜테리움 · 포레너스',
      wallColor: '#ccd0d5',
      secondaryColor: '#454b53',
      podiumColor: '#5b5e63',
      accentColor: '#2b4764',
      tertiaryColor: '#91734d',
      roofColor: '#2b3642',
      glassColor: '#233747',
      sashColor: '#1e2228',
      curtainWallLook: 0.62,
      glassBalustrade: 0.8,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 5,
      subVariant: 0,
      patternStyle: 3,
      crownStyle: 2,
      brandMark: 'PENTARIUM',
      crownGlowColor: '#c2dcf2',
    },
  },

  // === PATTERN 6: GALLERY ART-WALL HYBRID (Hillstate, Xi, Lotte Classic, Royal Duke, S-Class) ===
  {
    keys: ['힐스테이트동탄', '힐스테이트'],
    livery: {
      id: 'hillstate-dongtan',
      label: '힐스테이트 동탄',
      wallColor: '#d5cdc1', // Warm Gallery Ivory
      secondaryColor: '#433f3d',
      podiumColor: '#635952',
      accentColor: '#5e1a29', // Hillstate Burgundy Wine
      tertiaryColor: '#344f67', // Gen-Z Slate Blue geometric art-wall
      roofColor: '#3d1a22',
      glassColor: '#243745',
      sashColor: '#383534',
      curtainWallLook: 0.48,
      glassBalustrade: 0.62,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 6,
      subVariant: 0,
      patternStyle: 5,
      crownStyle: 3,
      brandMark: 'HILLSTATE',
      crownGlowColor: '#ffc8b5',
    },
  },
  {
    keys: ['동탄레이크자이', '동탄호수공원자연자이', '동탄자이', '동탄센트럴자이', '동탄파크자이', '자이'],
    livery: {
      id: 'xi-dongtan',
      label: '동탄 자이',
      wallColor: '#d4d1ca', // Refined Warm Sand-Grey
      secondaryColor: '#3e4248', // Deep Charcoal
      podiumColor: '#57585d',
      accentColor: '#a64f30', // Xi Terracotta
      tertiaryColor: '#254852', // Xi Urban Teal
      roofColor: '#2b3037',
      glassColor: '#243846',
      sashColor: '#363a40',
      curtainWallLook: 0.48,
      glassBalustrade: 0.62,
      podiumFloors: 2.6,
      podiumMaterial: 0,
      facadePattern: 6,
      subVariant: 1,
      patternStyle: 4,
      crownStyle: 2,
      brandMark: 'Xi',
      crownGlowColor: '#ffd0b0',
    },
  },
  {
    keys: ['롯데캐슬알바트로스', '동탄2롯데캐슬', '롯데캐슬'],
    livery: {
      id: 'lotte-classic',
      label: 'LOTTE CASTLE 롯데캐슬',
      wallColor: '#d6ccb9',
      secondaryColor: '#5c4c3c',
      podiumColor: '#756654',
      accentColor: '#82623c',
      tertiaryColor: '#a88c60',
      roofColor: '#483726',
      glassColor: '#243645',
      sashColor: '#4a3f34',
      curtainWallLook: 0.34,
      glassBalustrade: 0.5,
      podiumFloors: 2.8,
      podiumMaterial: 1,
      facadePattern: 6,
      subVariant: 2,
      patternStyle: 1,
      crownStyle: 1,
      brandMark: 'LOTTE CASTLE',
      crownGlowColor: '#ffdfa0',
    },
  },
  {
    keys: ['동원로얄듀크', '로얄듀크', '중흥s클래스', 's클래스', '시범호반베르디움', '호반베르디움', '호반5차', '호반'],
    livery: {
      id: 'dongtan-classic-gallery',
      label: '동탄2 클래식 단지',
      wallColor: '#d3cdc3',
      secondaryColor: '#514d48',
      podiumColor: '#666058',
      accentColor: '#364659',
      tertiaryColor: '#8d6c45',
      roofColor: '#323942',
      glassColor: '#253846',
      sashColor: '#3e4044',
      curtainWallLook: 0.36,
      glassBalustrade: 0.5,
      podiumFloors: 2.6,
      podiumMaterial: 1,
      facadePattern: 6,
      subVariant: 2,
      patternStyle: 2,
      crownStyle: 1,
      brandMark: 'ROYAL DUKE',
      crownGlowColor: '#ffe0b3',
    },
  },

  // === PATTERN 7: LOW-RISE TERRACE HOUSES, ECO-DENSITY & ZINC PITCHED ROOFS ===
  {
    keys: ['로렌하우스', '더테라스', '모스트테라스', '테라스하우스', '에코릿지타운하우스'],
    livery: {
      id: 'dongtan-terrace',
      label: '동탄2 테라스하우스',
      wallColor: '#d6cfc4',
      secondaryColor: '#544a40',
      podiumColor: '#825842', // Warm brick/stone terrace base
      accentColor: '#3c3834',
      tertiaryColor: '#8f6544', // Warm cedar-wood soffits
      roofColor: '#343a42', // Standing-seam dark zinc roof!
      glassColor: '#253846',
      sashColor: '#33302d',
      curtainWallLook: 0.25,
      glassBalustrade: 0.72,
      podiumFloors: 1.0,
      podiumMaterial: 2,
      facadePattern: 7,
      subVariant: 0,
      patternStyle: 2,
      crownStyle: 0,
      brandMark: 'TERRACE',
      crownGlowColor: '#ffdbb0',
    },
  },
  {
    keys: ['더레이크시티부영', '사랑으로부영', '부영', '금호어울림', '어울림', '신안인스빌', '인스빌', '제일풍경채', '풍경채'],
    livery: {
      id: 'dongtan-eco-pitched',
      label: '동탄2 에코 타운',
      wallColor: '#d7d1c5',
      secondaryColor: '#625d55',
      podiumColor: '#69635a',
      accentColor: '#486552',
      tertiaryColor: '#8f6544',
      roofColor: '#343b42', // Dark zinc pitched/mansard roof!
      glassColor: '#273b48',
      sashColor: '#3e4042',
      curtainWallLook: 0.22,
      glassBalustrade: 0.36,
      podiumFloors: 2.4,
      podiumMaterial: 0,
      facadePattern: 7,
      subVariant: 1,
      patternStyle: 0,
      crownStyle: 0,
      brandMark: 'DONGTAN',
      crownGlowColor: '#d0e8d4',
    },
  },
  {
    keys: [
      '한양수자인',
      '수자인',
      '대원칸타빌',
      '에일린의뜰',
      '숨마데시앙',
      '서희스타힐스',
      '경남아너스빌',
      '헤리엇',
      '이지더원',
      '한신',
      '아테라',
      '모아미래도',
      '센트럴힐즈',
      '레이크팰리스',
      '성원상떼빌',
      '신미주',
      '인헤리티지',
      '하우스디',
      'lh',
      '행복주택',
      '자연&',
    ],
    livery: {
      id: 'lh-eco-dongtan',
      label: '자연앤 · LH · 동탄2 단지',
      wallColor: '#d5d0c7',
      secondaryColor: '#56595d',
      podiumColor: '#646059',
      accentColor: '#345446',
      tertiaryColor: '#86694c',
      roofColor: '#343b42',
      glassColor: '#273b48',
      sashColor: '#3e4246',
      curtainWallLook: 0.22,
      glassBalustrade: 0.35,
      podiumFloors: 2.3,
      podiumMaterial: 0,
      facadePattern: 7,
      subVariant: 1,
      patternStyle: 0,
      crownStyle: 0,
      brandMark: 'LH',
      crownGlowColor: '#cbe6d2',
    },
  },
];

function normalizeComplexKey(raw: string): string {
  return raw.toLowerCase().replace(/\s+/g, '');
}

function sanitizeHex(raw: string | undefined, fallback: string): string {
  if (!raw) return fallback;
  const s = raw.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(s)) return s;
  if (/^[0-9a-fA-F]{6}$/.test(s)) return `#${s}`;
  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    return `#${s[1]}${s[1]}${s[2]}${s[2]}${s[3]}${s[3]}`;
  }
  return fallback;
}

function inferGlassTintMode(hex: string): number {
  const h = sanitizeHex(hex, '#284056');
  const r = parseInt(h.slice(1, 3), 16) / 255;
  const g = parseInt(h.slice(3, 5), 16) / 255;
  const b = parseInt(h.slice(5, 7), 16) / 255;
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  if (r > b + 0.04) return 2; // Warm champagne / bronze tinted glass
  if (lum < 0.14) return 1; // Deep smoked charcoal glass
  if (b > 0.36 && g > 0.28) return 3; // Bright sky-cyan / silver reflective glass
  return 0; // Crisp cool blue-silver low-E glass
}

function parsePodiumMaterial(raw: string | undefined): number {
  const s = (raw || '').toLowerCase();
  if (s.includes('louver') || s.includes('white_louver')) return 3;
  if (s.includes('brick') || s.includes('terracotta') || s.includes('red_brick')) return 2;
  if (s.includes('basalt') || s.includes('dark_stone') || s.includes('slate') || s.includes('charcoal_stone')) return 4;
  if (s.includes('limestone') || s.includes('travertine') || s.includes('ivory') || s.includes('marble') || s.includes('stucco') || s.includes('cream')) return 1;
  return 0; // Default Korean flamed granite ashlar
}

function parseFacadePattern(
  raw: string | undefined,
  brand: string | undefined,
  podiumStyle: string | undefined,
  explicitSub?: number
): { facadePattern: number; subVariant: number } {
  const s = (raw || '').toLowerCase();
  const b = (brand || '').toLowerCase();
  const p = (podiumStyle || '').toLowerCase();

  let facadePattern = 6;
  let subVariant = explicitSub ?? 0;

  if (s.includes('prugio') || s.includes('4col') || s.includes('vertical_block')) {
    facadePattern = 0;
    subVariant = 3; // Street-View verified 4-column block: darkAccent=dark col, secondaryWall=mid col, highlightStripe=spine
  } else if (s.includes('luxury_podium') || s.includes('champagne_curtain')) {
    facadePattern = 1;
    subVariant = explicitSub ?? 3;
  } else if (s.includes('curtain_wall') || s.includes('curtainwall') || s.includes('full_glass')) {
    facadePattern = 1;
    subVariant = explicitSub ?? (s.includes('bright') || s.includes('ivory') || s.includes('champagne') ? 3 : s.includes('silver') ? 1 : 0);
  } else if (s.includes('tight_slab') || s.includes('charcoal_grid') || s.includes('slab_grid')) {
    facadePattern = 2;
    subVariant = explicitSub ?? 1;
  } else if (s.includes('terracotta_frame') || s.includes('framed_bay') || s.includes('ubora_frame')) {
    facadePattern = 2;
    subVariant = explicitSub ?? 0;
  } else if (s.includes('horizontal_band') || s.includes('horizontal_ribbon') || s.includes('ribbon_slab') || s.includes('horizontal')) {
    facadePattern = 3;
  } else if (s.includes('brick_podium') || (s.includes('podium_tower') && p.includes('brick'))) {
    facadePattern = 4;
  } else if (s.includes('monochrome') || s.includes('recessed_grid') || s.includes('picture_frame') || s.includes('ipmyeon') || s.includes('modern_grey') || s.includes('two_tone')) {
    facadePattern = 5;
  } else if (s.includes('brick_terrace') || s.includes('terrace') || s.includes('townhouse') || s.includes('low_rise') || s.includes('eco')) {
    facadePattern = 7;
    subVariant = explicitSub ?? (s.includes('brick') || p.includes('brick') ? 2 : s.includes('eco') ? 1 : 0);
  } else if (s.includes('vertical_ribbon') || s.includes('vertical_stripe') || s.includes('vertical_fin') || s.includes('vertical')) {
    facadePattern = 8;
  } else if (s.includes('diagonal') || s.includes('geometric_art') || s.includes('supergraphic')) {
    facadePattern = 9;
  } else if (s.includes('gallery') || s.includes('artwall') || s.includes('art_wall') || s.includes('paired') || s.includes('classic')) {
    facadePattern = 6;
  } else if (b.includes('prugio') || b.includes('푸르지오')) {
    facadePattern = 0;
  } else if (b.includes('ubora') || b.includes('반도')) {
    facadePattern = 2;
  } else if (b.includes('sharp') || b.includes('더샵')) {
    facadePattern = 3;
  } else if (b.includes('hoban') || b.includes('호반') || b.includes('ipark') || b.includes('아이파크')) {
    facadePattern = 5;
  }

  return { facadePattern, subVariant: Math.max(0, Math.min(3, Math.round(subVariant))) };
}

function parseSidewallGraphic(raw: string | undefined, facadePattern: number): number {
  const s = (raw || '').toLowerCase();
  if (s.includes('asymmetric') || s.includes('20_80')) return 0;
  if (s.includes('two_tone') || s.includes('split')) return 1;
  if (s.includes('centered') || s.includes('center_stripe') || s.includes('vertical_stripe') || s.includes('vertical_bar')) return 2;
  if (s.includes('diagonal') || s.includes('slash') || s.includes('angled')) return 3;
  if (s.includes('chevron') || s.includes('l_frame') || s.includes('geometric')) return 4;
  if (s.includes('framed') || s.includes('inset') || s.includes('border')) return 5;
  if (s.includes('horizontal') || s.includes('crown_band') || s.includes('top_band')) return 6;
  if (s.includes('minimal') || s.includes('monochrome') || s.includes('clean') || s.includes('solid')) return 7;
  if (s.includes('corner') || s.includes('pinstripe') || s.includes('pilaster')) return 8;
  if (s.includes('brick') || s.includes('masonry') || s.includes('stone_gable')) return 9;

  // Sensible architectural default matching the facade pattern
  const defaults: Record<number, number> = { 0: 0, 1: 8, 2: 5, 3: 6, 4: 1, 5: 7, 6: 2, 7: 9, 8: 2, 9: 3 };
  return defaults[facadePattern] ?? 2;
}

function parseCrownStyle(raw: string | undefined, facadePattern: number, subVariant: number): number {
  const s = (raw || '').toLowerCase();
  if (s.includes('pitched') || s.includes('gable') || s.includes('hipped') || s.includes('mansard')) return 9;
  if (s.includes('zinc') || s.includes('terrace_roof')) return 8;
  if (s.includes('white_parapet') || s.includes('stepped_parapet') || s.includes('peak')) return 7;
  if (s.includes('frieze') || s.includes('classic_stepped') || s.includes('stepped_crown')) return 6;
  if (s.includes('angular') || s.includes('l_frame') || s.includes('gate') || s.includes('asymmetric')) return 5;
  if (s.includes('bronze') || s.includes('wood_pergola') || s.includes('timber')) return 4;
  if (s.includes('pergola') || s.includes('louver_frame') || s.includes('canopy')) return 3;
  if (s.includes('champagne') || s.includes('gold_crown') || s.includes('luxury_stepped')) return 2;
  if (s.includes('skycrown') || s.includes('glass_crown') || s.includes('tall_crown') || s.includes('illuminated')) return 1;
  if (s.includes('flat') || s.includes('oktap') || s.includes('clean') || s.includes('minimal')) return 0;

  if (facadePattern === 1) return subVariant === 3 ? 2 : 1;
  if (facadePattern === 2) return subVariant === 0 ? 7 : 0;
  if (facadePattern === 3) return 3;
  if (facadePattern === 4) return 4;
  if (facadePattern === 5) return 5;
  if (facadePattern === 6) return 6;
  if (facadePattern === 7) return 8;
  return 0;
}

function parseBalconyStyle(
  raw: string | undefined,
  facadePattern: number
): { glassBalustrade: number; balconyMode: number; curtainMin: number } {
  const s = (raw || '').toLowerCase();
  if (s.includes('curtain') || s.includes('flush')) {
    return { glassBalustrade: 1.0, balconyMode: 1, curtainMin: 0.85 };
  }
  if (s.includes('split') || s.includes('ipmyeon') || s.includes('black_sash') || s.includes('frameless')) {
    return { glassBalustrade: 0.95, balconyMode: 2, curtainMin: 0.72 };
  }
  if (s.includes('terrace') || s.includes('recessed') || s.includes('wood_soffit') || s.includes('deep')) {
    return { glassBalustrade: 0.78, balconyMode: 3, curtainMin: 0.30 };
  }
  if (s.includes('iron') || s.includes('picket') || s.includes('metal_rail') || s.includes('bar')) {
    return { glassBalustrade: 0.15, balconyMode: 0, curtainMin: 0.15 };
  }
  if (s.includes('glass')) {
    return { glassBalustrade: 0.92, balconyMode: 0, curtainMin: 0.45 };
  }
  if (facadePattern === 1) return { glassBalustrade: 1.0, balconyMode: 1, curtainMin: 0.90 };
  if (facadePattern === 5) return { glassBalustrade: 0.92, balconyMode: 2, curtainMin: 0.70 };
  if (facadePattern === 7) return { glassBalustrade: 0.65, balconyMode: 3, curtainMin: 0.22 };
  return { glassBalustrade: 0.55, balconyMode: 0, curtainMin: 0.30 };
}

function inferBrandMark(spec: StreetViewComplexSpec): string {
  if (spec.brandMark && spec.brandMark.trim()) return spec.brandMark.trim().toUpperCase();
  const text = `${spec.brand || ''} ${spec.complexName || ''}`.toLowerCase();
  if (text.includes('롯데백화점')) return 'LOTTE DEPARTMENT STORE';
  if (text.includes('푸르지오') || text.includes('prugio')) return 'PRUGIO';
  if (text.includes('더샵') || text.includes('thesharp') || text.includes('posco')) return 'THE SHARP';
  if (text.includes('롯데캐슬') || text.includes('lotte')) return 'LOTTE CASTLE';
  if (text.includes('힐스테이트') || text.includes('hillstate')) return 'HILLSTATE';
  if (text.includes('자이') || text.includes('xi')) return 'Xi';
  if (text.includes('래미안') || text.includes('raemian')) return 'RAEMIAN';
  if (text.includes('아이파크') || text.includes('ipark')) return 'IPARK';
  if (text.includes('반도') || text.includes('유보라') || text.includes('ubora')) return 'UBORA';
  if (text.includes('호반') || text.includes('hoban')) return 'HOBAN';
  if (text.includes('린스트라우스') || text.includes('우미린') || text.includes('lynn')) return 'LYNN';
  if (text.includes('e편한세상') || text.includes('elife') || text.includes('파크릭스')) return 'e편한세상';
  if (text.includes('디에트르') || text.includes('대방')) return 'DIETRE';
  if (text.includes('펜테리움') || text.includes('금강')) return 'PENTARIUM';
  if (text.includes('예미지') || text.includes('금성백조')) return 'YEMIJI';
  if (text.includes('리슈빌') || text.includes('계룡')) return 'RICHEVILLE';
  if (text.includes('포레나') || text.includes('한화') || text.includes('꿈에그린')) return 'FORENA';
  if (text.includes('우남') || text.includes('퍼스트빌')) return 'FIRSTVILLE';
  if (text.includes('인스빌') || text.includes('신안')) return 'INSVILLE';
  if (text.includes('부영') || text.includes('booyoung')) return 'BOOYOUNG';
  if (text.includes('어울림') || text.includes('금호')) return 'RICHENZIA';
  if (text.includes('풍경채') || text.includes('제일')) return 'JEIL';
  if (text.includes('모아미래도') || text.includes('모아')) return 'MOA';
  if (text.includes('데시앙') || text.includes('태영')) return 'DESIAN';
  if (text.includes('칸타빌') || text.includes('대원')) return 'CANTAVIL';
  if (text.includes('에일린')) return 'EILEEN';
  if (text.includes('수자인') || text.includes('한양')) return 'SUJAIN';
  if (text.includes('파라곤') || text.includes('동양')) return 'PARAGON';
  if (text.includes('유림') || text.includes('노르웨이숲')) return 'NORWAY FOREST';
  if (text.includes('자연앤') || text.includes('자연&') || text.includes('lh') || text.includes('행복주택')) return 'LH';
  if (text.includes('테라스') || text.includes('로렌하우스') || text.includes('라피아노')) return 'TERRACE';
  return (spec.brand || 'DONGTAN').toUpperCase().slice(0, 14);
}

/**
 * Compiles a live Street-View verified `A / C / B` complex JSON record into a full `ComplexLivery`.
 */
export function compileStreetViewComplexSpec(spec: StreetViewComplexSpec): ComplexRegistryRule {
  const { facadePattern, subVariant } = parseFacadePattern(
    spec.facadePattern,
    spec.brand,
    spec.podiumStyle,
    spec.subVariant
  );
  const podiumMaterial = parsePodiumMaterial(spec.podiumStyle);
  const { glassBalustrade, balconyMode, curtainMin } = parseBalconyStyle(spec.balconyStyle, facadePattern);
  const sidewallGraphic = parseSidewallGraphic(spec.sidewallGraphic, facadePattern);
  const crownArchetype = parseCrownStyle(spec.crownStyle, facadePattern, subVariant);

  const wallColor = sanitizeHex(spec.baseWallHex, '#d6d4ce');
  const secondaryColor = sanitizeHex(spec.secondaryWallHex, '#5d6168');
  const accentColor = sanitizeHex(spec.darkAccentHex, '#2d3b4a');
  const tertiaryColor = sanitizeHex(spec.highlightStripeHex, '#b59a6a');
  const podiumColor = sanitizeHex(spec.podiumHex, '#6c6861');
  const roofColor = sanitizeHex(spec.roofTrimHex, '#4a4f56');
  const glassColor = sanitizeHex(spec.windowTintHex, '#294054');
  const glassTintMode = inferGlassTintMode(glassColor);

  const isLowRiseBlock = Boolean(spec.blockCode && spec.blockCode.toUpperCase().startsWith('B'));
  const podiumFloors =
    spec.podiumFloors !== undefined
      ? Math.max(0, Math.min(5, spec.podiumFloors))
      : isLowRiseBlock || facadePattern === 7
        ? 1.1
        : facadePattern === 1 || facadePattern === 4
          ? 3.2
          : 2.8;

  const curtainWallLook = Math.max(
    curtainMin,
    spec.curtainWallLook !== undefined ? Math.max(0, Math.min(1, spec.curtainWallLook)) : curtainMin
  );

  const rawKeys = [...(spec.matchKeys || []), spec.complexName].filter((k) => Boolean(k && k.trim()));
  const keys = Array.from(new Set(rawKeys.map((k) => normalizeComplexKey(k)))).filter(
    (k) => k.length >= 2 && k !== '공동주택단지' && k !== '동탄공동주택단지'
  );

  const livery: ComplexLivery = {
    id: `sv-${(spec.blockCode || spec.complexName || 'complex').toLowerCase().replace(/[^a-z0-9가-힣]+/g, '-')}`,
    label: spec.blockCode ? `${spec.blockCode} ${spec.complexName}` : spec.complexName,
    wallColor,
    secondaryColor,
    podiumColor,
    accentColor,
    tertiaryColor,
    roofColor,
    glassColor,
    sashColor: balconyMode === 2 ? '#23272e' : '#3a3f46',
    curtainWallLook,
    glassBalustrade,
    podiumFloors,
    podiumMaterial,
    facadePattern,
    subVariant,
    patternStyle: sidewallGraphic,
    crownStyle: crownArchetype,
    sidewallGraphic,
    crownArchetype,
    glassTintMode,
    balconyMode,
    blockCode: spec.blockCode,
    isStreetViewVerified: true,
    brandMark: inferBrandMark(spec),
    crownGlowColor: glassTintMode === 2 ? '#ffe5b4' : '#e6eef8',
  };

  return { keys, livery };
}

// Auto-ingest all Street-View verified A → C → B complex JSON files written by @researcher!
const verifiedFacadeModules = import.meta.glob('../../docs/dongtan2_complex_facades_*.json', {
  eager: true,
}) as Record<string, { default?: unknown } | unknown>;

// Auto-ingest all Round 12 5-shard live Street View audit corrections (docs/dongtan2_audit_shard_{1..5}.json),
// Round 13 dark-apartment audit corrections (docs/dongtan2_dark_apts_audit.json),
// AND Round 14 highest-priority true-color overrides (docs/bando7_karim1_and_cbd_true_colors.json)!
const auditShardModules = import.meta.glob(
  [
    '../../docs/dongtan2_audit_shard_*.json',
    '../../docs/dongtan2_dark_apts_audit.json',
    '../../docs/bando7_karim1_and_cbd_true_colors.json',
  ],
  { eager: true }
) as Record<string, { default?: unknown } | unknown>;

interface AuditShardEntry {
  blockCode?: string;
  complexName?: string;
  worldComplexName?: string;
  matchKeys?: string[];
  brandMark?: string;
  curtainWallLook?: number;
  correctedColors?: {
    baseWallHex?: string;
    secondaryWallHex?: string;
    darkAccentHex?: string;
    highlightStripeHex?: string;
    podiumHex?: string;
    roofTrimHex?: string;
    windowTintHex?: string;
  };
  patternChanges?: {
    facadePattern?: string;
    to?: string;
    subVariant?: number;
    sidewallGraphic?: string;
    crownStyle?: string;
    podiumStyle?: string;
    balconyStyle?: string;
    curtainWallLook?: number;
    podiumFloors?: number;
  };
}

const VERIFIED_COMPLEX_RULES: ComplexRegistryRule[] = [];
const VERIFIED_BUILDING_ID_MAP = new Map<number, ComplexLivery>();

function extractSpecArray<T = StreetViewComplexSpec>(mod: unknown): T[] {
  const payload = mod && typeof mod === 'object' && 'default' in mod ? (mod as { default: unknown }).default : mod;
  if (Array.isArray(payload)) return payload as T[];
  if (payload && typeof payload === 'object') {
    const obj = payload as Record<string, unknown>;
    if (Array.isArray(obj.complexes)) return obj.complexes as T[];
    if (Array.isArray(obj.items)) return obj.items as T[];
    if (Array.isArray(obj.data)) return obj.data as T[];
    if (Array.isArray(obj.audits)) return obj.audits as T[];
    if (Array.isArray(obj.results)) return obj.results as T[];
  }
  return [];
}

// Build override maps keyed by (blockCode + normalized complexName), blockCode, AND normalized complexName
const shardByKey = new Map<string, AuditShardEntry>();
const shardByBlock = new Map<string, AuditShardEntry>();
const shardByName = new Map<string, AuditShardEntry>();
const sortedAuditEntries = Object.entries(auditShardModules).sort(([a], [b]) => {
  const rank = (p: string) =>
    p.includes('bando7_karim1_and_cbd_true_colors') ? 2 : p.includes('dark_apts_audit') ? 1 : 0;
  const ra = rank(a);
  const rb = rank(b);
  if (ra !== rb) return ra - rb;
  return a.localeCompare(b);
});
for (const [, mod] of sortedAuditEntries) {
  const rawEntries = extractSpecArray<AuditShardEntry & StreetViewComplexSpec>(mod);
  for (const rawE of rawEntries) {
    if (!rawE || (!rawE.complexName && !rawE.worldComplexName)) continue;
    // Normalize flat StreetViewComplexSpec entries (e.g. Round 14 bando7_karim1_and_cbd_true_colors.json)
    // Strip undefined keys so sparse final overrides never clobber earlier shard fields (e.g. crownStyle/sidewallGraphic/balconyStyle).
    const compact = <T extends Record<string, unknown>>(obj: T): Partial<T> =>
      Object.fromEntries(Object.entries(obj).filter(([, v]) => v !== undefined)) as Partial<T>;
    const e: AuditShardEntry = rawE.correctedColors
      ? rawE
      : {
          ...rawE,
          correctedColors: compact({
            baseWallHex: rawE.baseWallHex,
            secondaryWallHex: rawE.secondaryWallHex,
            darkAccentHex: rawE.darkAccentHex,
            highlightStripeHex: rawE.highlightStripeHex,
            podiumHex: rawE.podiumHex,
            roofTrimHex: rawE.roofTrimHex,
            windowTintHex: rawE.windowTintHex,
          }),
          patternChanges: compact({
            ...(rawE.patternChanges || {}),
            facadePattern: rawE.patternChanges?.facadePattern ?? rawE.facadePattern,
            subVariant: rawE.patternChanges?.subVariant ?? rawE.subVariant,
            sidewallGraphic: rawE.patternChanges?.sidewallGraphic ?? rawE.sidewallGraphic,
            crownStyle: rawE.patternChanges?.crownStyle ?? rawE.crownStyle,
            podiumStyle: rawE.patternChanges?.podiumStyle ?? rawE.podiumStyle,
            balconyStyle: rawE.patternChanges?.balconyStyle ?? rawE.balconyStyle,
            curtainWallLook: rawE.patternChanges?.curtainWallLook ?? rawE.curtainWallLook,
            podiumFloors: rawE.patternChanges?.podiumFloors ?? rawE.podiumFloors,
          }),
        };
    const bc = (e.blockCode || '').trim().toUpperCase();
    // Preserve earlier shard entries when merging dark_apts_audit / Round 14 overrides (skip clobbering tower block fallback with Karim retail sub-entry)
    const isKarimSubEntry = (e.complexName || '').includes('카림애비뉴');
    const prev = bc ? shardByBlock.get(bc) : undefined;
    const mergedEntry: AuditShardEntry = prev && e.correctedColors
      ? {
          ...prev,
          ...e,
          correctedColors: { ...(prev.correctedColors || {}), ...(e.correctedColors || {}) },
          patternChanges: { ...(prev.patternChanges || {}), ...(e.patternChanges || {}) },
        }
      : e;
    if (bc && !isKarimSubEntry) shardByBlock.set(bc, mergedEntry);
    const names = [e.complexName, e.worldComplexName, ...(e.matchKeys || [])].filter((x): x is string => Boolean(x && x.trim()));
    for (const nm of names) {
      const k = normalizeComplexKey(nm);
      if (k.length < 2) continue;
      if (bc) {
        const pk = shardByKey.get(`${bc}|${k}`);
        shardByKey.set(
          `${bc}|${k}`,
          pk && e.correctedColors
            ? {
                ...pk,
                ...e,
                correctedColors: { ...(pk.correctedColors || {}), ...(e.correctedColors || {}) },
                patternChanges: { ...(pk.patternChanges || {}), ...(e.patternChanges || {}) },
              }
            : e
        );
      }
      const pn = shardByName.get(k);
      shardByName.set(
        k,
        pn && e.correctedColors
          ? {
              ...pn,
              ...e,
              correctedColors: { ...(pn.correctedColors || {}), ...(e.correctedColors || {}) },
              patternChanges: { ...(pn.patternChanges || {}), ...(e.patternChanges || {}) },
            }
          : e
      );
    }
  }
}

function mergeAuditOverride(base: StreetViewComplexSpec): StreetViewComplexSpec {
  const bc = (base.blockCode || '').trim().toUpperCase();
  const baseName = normalizeComplexKey(base.complexName || '');
  const ov =
    (bc && shardByKey.get(`${bc}|${baseName}`)) ||
    shardByName.get(baseName) ||
    (base.matchKeys || []).map((k) => shardByName.get(normalizeComplexKey(k))).find(Boolean) ||
    (bc === 'B11' ? shardByBlock.get('B13') : bc ? shardByBlock.get(bc) : undefined);
  if (!ov) return base;
  matchedShardEntries.add(ov);

  const cc = ov.correctedColors || {};
  const pc = ov.patternChanges || {};
  const nextPat = pc.facadePattern || pc.to;
  // Detect sidewall-only override tokens like 'two_tone_split' in Shard 2 `patternChanges.to`
  const isSidewallToken =
    nextPat &&
    ['two_tone_split', 'diagonal_slash', 'chevron_frame', 'framed_inset', 'asymmetric_vertical', 'centered_stripe', 'corner_accent', 'horizontal_crown_band', 'minimal_monochrome', 'brick_gable'].some(
      (tok) => nextPat.toLowerCase().includes(tok)
    );

  return {
    ...base,
    brandMark: ov.brandMark ?? base.brandMark,
    baseWallHex: cc.baseWallHex ?? base.baseWallHex,
    secondaryWallHex: cc.secondaryWallHex ?? base.secondaryWallHex,
    darkAccentHex: cc.darkAccentHex ?? base.darkAccentHex,
    highlightStripeHex: cc.highlightStripeHex ?? base.highlightStripeHex,
    podiumHex: cc.podiumHex ?? base.podiumHex,
    roofTrimHex: cc.roofTrimHex ?? base.roofTrimHex,
    windowTintHex: cc.windowTintHex ?? base.windowTintHex,
    facadePattern: nextPat ?? base.facadePattern,
    subVariant: pc.subVariant ?? base.subVariant,
    sidewallGraphic: pc.sidewallGraphic ?? (isSidewallToken ? nextPat : base.sidewallGraphic),
    crownStyle: pc.crownStyle ?? base.crownStyle,
    podiumStyle: pc.podiumStyle ?? base.podiumStyle,
    balconyStyle: pc.balconyStyle ?? base.balconyStyle,
    curtainWallLook: ov.curtainWallLook ?? pc.curtainWallLook ?? base.curtainWallLook,
    podiumFloors: pc.podiumFloors ?? base.podiumFloors,
  };
}

const matchedShardEntries = new Set<AuditShardEntry>();

for (const mod of Object.values(verifiedFacadeModules)) {
  const specs = extractSpecArray<StreetViewComplexSpec>(mod);
  for (const rawSpec of specs) {
    if (!rawSpec || (!rawSpec.complexName && !(rawSpec.matchKeys && rawSpec.matchKeys.length))) continue;
    const spec = mergeAuditOverride(rawSpec);
    const rule = compileStreetViewComplexSpec(spec);
    if (Array.isArray(spec.buildingIds)) {
      for (const id of spec.buildingIds) {
        if (typeof id === 'number') VERIFIED_BUILDING_ID_MAP.set(id, rule.livery);
      }
    }
    if (rule.keys.length > 0) {
      VERIFIED_COMPLEX_RULES.push(rule);
    }
  }
}

// Also register newly discovered standalone complexes from audit shards (e.g. C14 e편한세상 동탄역 어반원, 힐스테이트 동탄 르센텀, 동탄역루센채)
for (const e of shardByKey.values()) {
  if (matchedShardEntries.has(e)) continue;
  matchedShardEntries.add(e);
  const cc = e.correctedColors || {};
  const pc = e.patternChanges || {};
  const cname = (e.complexName || e.worldComplexName || '').trim();
  if (!cname || !cc.baseWallHex) continue;
  const rawKeys = [cname, e.worldComplexName || '', ...(e.matchKeys || [])].filter((k) => Boolean(k && k.trim()));
  const standalone: StreetViewComplexSpec = {
    blockCode: e.blockCode,
    complexName: cname,
    matchKeys: Array.from(new Set(rawKeys)),
    brandMark: e.brandMark,
    baseWallHex: cc.baseWallHex,
    secondaryWallHex: cc.secondaryWallHex,
    darkAccentHex: cc.darkAccentHex,
    highlightStripeHex: cc.highlightStripeHex,
    podiumHex: cc.podiumHex,
    roofTrimHex: cc.roofTrimHex,
    windowTintHex: cc.windowTintHex,
    facadePattern: pc.facadePattern || pc.to,
    subVariant: pc.subVariant,
    sidewallGraphic: pc.sidewallGraphic,
    crownStyle: pc.crownStyle,
    podiumStyle: pc.podiumStyle,
    balconyStyle: pc.balconyStyle,
    curtainWallLook: e.curtainWallLook ?? pc.curtainWallLook,
    podiumFloors: pc.podiumFloors,
  };
  const rule = compileStreetViewComplexSpec(standalone);
  if (rule.keys.length > 0) {
    VERIFIED_COMPLEX_RULES.push(rule);
  }
}

// Sort verified rules by longest specific key first so specific complex names always beat shorter tokens!
VERIFIED_COMPLEX_RULES.sort((a, b) => {
  const maxA = Math.max(...a.keys.map((k) => k.length));
  const maxB = Math.max(...b.keys.map((k) => k.length));
  return maxB - maxA;
});

/** Diagnostic summary of loaded Street-View verified A/C/B complex rules. */
export function getVerifiedComplexStats(): {
  ruleCount: number;
  buildingIdOverrides: number;
  byBlockPrefix: { A: number; C: number; B: number; other: number };
} {
  const byBlockPrefix = { A: 0, C: 0, B: 0, other: 0 };
  for (const r of VERIFIED_COMPLEX_RULES) {
    const p = (r.livery.blockCode || '').trim().toUpperCase()[0];
    if (p === 'A') byBlockPrefix.A++;
    else if (p === 'C') byBlockPrefix.C++;
    else if (p === 'B') byBlockPrefix.B++;
    else byBlockPrefix.other++;
  }
  return {
    ruleCount: VERIFIED_COMPLEX_RULES.length,
    buildingIdOverrides: VERIFIED_BUILDING_ID_MAP.size,
    byBlockPrefix,
  };
}

const liveryCache = new Map<string, ComplexLivery>();

/** Backward-compatible palette getter used by HudController & DanjiLandscapeBuilder. */
export function getBrandPalette(brandId: string): BrandStyle {
  return KOREAN_BRAND_PALETTES[brandId] ?? KOREAN_BRAND_PALETTES.prugio;
}

/**
 * Resolves the authentic Dongtan 2 Per-Complex Livery & 3D Facade Archetype (0..9):
 *   Tier 0: Detailed complex profile (`동탄역 푸르지오`)
 *   Tier 1: Verified `A → C → B` Complex Registry (`docs/dongtan2_complex_facades_*.json`)
 *   Tier 2: Curated Dongtan 2 Complex Registry (`DONGTAN2_COMPLEX_REGISTRY`)
 *   Tier 3: Brand Default Fallback (`BRAND_DEFAULT_LIVERIES`)
 */
export function getComplexLivery(
  b: Pick<BuildingRecord, 'brandId' | 'name' | 'complexName' | 'floors' | 'isHero'> & { id?: number }
): ComplexLivery {
  if (b.isHero) {
    return DONGTAN2_COMPLEX_REGISTRY[0].livery;
  }

  if (b.id !== undefined) {
    const byId = VERIFIED_BUILDING_ID_MAP.get(b.id);
    if (byId) return byId;
  }

  const normComplex = normalizeComplexKey(b.complexName || '');
  const normName = normalizeComplexKey(b.name || '');
  const combinedNorm = `${normComplex}|${normName}`;
  const tier = b.floors >= 36 ? 'hi' : b.floors <= 8 ? 'lo' : 'std';
  const cacheKey = `${b.brandId}|${combinedNorm}|${tier}`;
  const cached = liveryCache.get(cacheKey);
  if (cached) return cached;

  const isGeneric = (s: string) => !s || s === '공동주택단지' || s === '동탄공동주택단지';
  const searchTargets = [normName, normComplex].filter((s) => !isGeneric(s));

  let resolved: ComplexLivery | undefined;

  // Tier 1: Street-View Verified A/C/B Complex Specs (longest-match wins across name & complexName!)
  if (searchTargets.length > 0 && VERIFIED_COMPLEX_RULES.length > 0) {
    let bestLen = -1;
    for (const rule of VERIFIED_COMPLEX_RULES) {
      for (const key of rule.keys) {
        if (key.length <= bestLen) continue;
        if (searchTargets.some((t) => t.includes(key))) {
          bestLen = key.length;
          resolved = rule.livery;
        }
      }
    }
  }

  // Tier 2: Curated Legacy Complex Registry (check both name & complexName so e.g. 롯데백화점 beats 동탄역롯데캐슬!)
  if (!resolved && searchTargets.length > 0) {
    for (const rule of DONGTAN2_COMPLEX_REGISTRY) {
      if (rule.keys.some((k) => searchTargets.some((t) => t.includes(k)))) {
        resolved = rule.livery;
        break;
      }
    }
  }

  // Tier 3: Brand Default Fallback
  if (!resolved) {
    resolved = BRAND_DEFAULT_LIVERIES[b.brandId] ?? BRAND_DEFAULT_LIVERIES.prugio;
  }

  // Only apply generic height-tier overrides to UNVERIFIED fallback complexes (NEVER clobber verified Street View specs!)
  if (!resolved.isStreetViewVerified) {
    if (b.floors <= 8 && resolved.facadePattern !== 7) {
      resolved = {
        ...resolved,
        facadePattern: 7,
        subVariant: 0,
        podiumFloors: Math.min(1.2, resolved.podiumFloors),
      };
    } else if (b.floors >= 36 && resolved.facadePattern !== 1 && resolved.facadePattern !== 2) {
      resolved = {
        ...resolved,
        facadePattern: 1,
        curtainWallLook: Math.max(resolved.curtainWallLook, 0.88),
        glassBalustrade: Math.max(resolved.glassBalustrade, 0.92),
        podiumFloors: Math.max(resolved.podiumFloors, 3.2),
      };
    }
  }

  liveryCache.set(cacheKey, resolved);
  return resolved;
}
