export type LocomotionMode = 'overview' | 'fly' | 'walk' | 'drive';

export type BuildingKind =
  | 'apartment'
  | 'sangga'
  | 'office'
  | 'school'
  | 'public'
  | 'house'
  | 'industrial';

export interface BrandStyle {
  id: string;
  label: string;
  wallColor: string;
  podiumColor: string;
  accentColor: string;
  roofColor: string;
}

export interface LandmarkDef {
  id: string;
  name: string;
  district: string;
  x: number;
  z: number;
  y?: number;
  heading?: number;
  isHero?: boolean;
  description?: string;
}

export interface HeroParcelDef {
  id: string;
  name: string;
  legalDong: string;
  brand: string;
  center: [number, number];
  polygon: [number, number][];
  buildingIds: number[];
  glbOverrideUrl?: string | null;
}

export interface BuildingRecord {
  id: number;
  cx: number;
  cz: number;
  baseY: number;
  height: number;
  floors: number;
  kind: BuildingKind;
  brandId: string;
  name: string;
  /** Normalized Dongtan 2 apartment complex name for authentic per-complex facade liveries */
  complexName?: string;
  /** Real 2024–2026 Dongtan 2 architectural facade & roof geometry archetype (0..7 per docs/dongtan_facade_patterns_v2.md) */
  facadePattern?: number;
  /** 이택지 (점포겸용 단독주택용지) facade material archetype (0..7: 0 red brick 적벽돌, 1 dark 고벽돌, 2 tan 청고벽돌, 3 beige limestone, 4 white stucco, 5 exposed concrete+wood louver, 6 grey brick, 7 charcoal stucco) */
  itaekjiStyle?: number;
  /** Roof geometry archetype for 이택지 / low-rise urban houses */
  roofStyle?: 'gable_zinc' | 'mono_zinc' | 'mansard_zinc' | 'terrace_flat';
  dongLabel: string;
  district: string;
  isHero?: boolean;
  /** Outer ring [x, z][] in local meters (CCW) */
  footprint: [number, number][];
}

export type RoadMedianType =
  | 'concrete_barrier'
  | 'steel_median'
  | 'double_yellow'
  | 'curbed_green';

export interface RoadSegmentRecord {
  pts: [number, number][];
  width: number;
  lanes: number;
  cls: 'motorway' | 'trunk' | 'primary' | 'secondary' | 'tertiary' | 'residential' | 'footway';
  isOneWay?: boolean;
  isTunnel?: boolean;
  isBridge?: boolean;
  /** True for riverside footways/bike trails passing underneath a vehicle bridge on the lower embankment */
  underBridge?: boolean;
  /** True for highway interchange ramps / IC-JC links (Overture subclass='link' or road_flags 'is_link') */
  isLink?: boolean;
  /** Multi-level vertical separation tier from Overture level_rules & crossing inference (-2..-1 underground, 0 ground/flush river bridge, 1..3 elevated viaduct/overpass/flyover) */
  layer?: number;
  /** True when this bridge/viaduct spans over another lower road or multi-level interchange */
  overRoad?: boolean;
  /** Pre-carve bank elevation at start/end of bridge segments so decks span cleanly above carved rivers */
  startY?: number;
  endY?: number;
  /** Pre-carve civil-engineered world Y per polyline vertex (length === pts.length). Authoritative road surface base height unaffected by carved stream canyons or local pre-construction hills. */
  ptYs?: number[];
  /** Unified dual-carriageway real Korean median type when paired with an opposite sibling */
  medianType?: RoadMedianType;
  /** Side of this carriageway (+1 = +n=(-tz, tx), -1 = -n=(tz, -tx) in [x, z] coords) facing its paired opposite sibling */
  pairedInnerSide?: 1 | -1;
  /** Half-width (m) from this carriageway's inner edge to the shared centerline axis (0 when edges touch) */
  innerFlushM?: number;
  /** Per-vertex meters expanding the paired inner edge toward the shared median axis (0 on curbed_green/splits/portals; length === pts.length) */
  innerExpand?: number[];
  /** Shared pair ID linking opposite NB/SB carriageways */
  unifiedPairId?: number;
  name?: string;
}

export interface UnifiedMedianRecord {
  /** Shared centerline [x, z][] running midway between paired opposite carriageways */
  pts: [number, number][];
  /** Inner gap width (m) between the two carriageways' inner asphalt edges (add ~0.5m overlap when rendering flush asphalt) */
  gapWidth: number;
  /** Total curb-to-curb roadbed width (m) spanning outer edge A to outer edge B */
  totalWidth: number;
  cls: RoadSegmentRecord['cls'];
  layer: number;
  isBridge?: boolean;
  overRoad?: boolean;
  medianType: RoadMedianType;
  name?: string;
}

export interface TunnelPortal {
  x: number;
  z: number;
  /** Heading in radians (atan2(dz, dx)) pointing INTO the tunnel */
  yaw: number;
  groundY: number;
  floorY: number;
}

export interface TunnelRecord {
  id: string;
  name: string;
  /** Concise Korean tunnel portal signage text (e.g. '동탄터널', '여울지하차도', '동부대로 방음터널') */
  portalLabel: string;
  /** 'box' = underground cut-and-cover concrete tunnel; 'soundproof_arch' = above-grade semicircular polycarbonate acoustic tunnel */
  tunnelType?: 'box' | 'soundproof_arch';
  cls: RoadSegmentRecord['cls'];
  pts: [number, number][];
  width: number;
  lanes: number;
  isOneWay: boolean;
  /** True when two opposing parallel bores were merged into a monolithic unified twin-cell box underpass/tunnel */
  isUnifiedTwin?: boolean;
  /** Single-direction carriageway cell width (m) when isUnifiedTwin is true */
  cellWidth?: number;
  /** Central structural concrete divider pier thickness (m) separating opposing cells (default 0.85m) */
  centerPierWidth?: number;
  /** Recessed tunnel roadway floor elevation (m) */
  floorY: number;
  /** Interior ceiling clearance height above floorY (m) */
  clearanceHeight: number;
  startPortal: TunnelPortal;
  endPortal: TunnelPortal;
}

export interface TrafficSignalRecord {
  x: number;
  z: number;
  yaw: number;
  roadWidth: number;
  lanes: number;
}

export interface BusStopRecord {
  x: number;
  z: number;
  yaw: number;
  name: string;
}

export interface BridgeRecord {
  x: number;
  z: number;
  yaw: number;
  length: number;
  width: number;
  deckY: number;
  bedY: number;
  overWater: boolean;
  /** True when this bridge/viaduct spans over a lower road or multi-level IC/JC interchange */
  overRoad?: boolean;
  /** Multi-level elevation tier (0 = flush river bridge, 1..3 = elevated viaduct/overpass/flyover) */
  layer?: number;
  cls: RoadSegmentRecord['cls'];
  name: string;
  pts: [number, number][];
}

export interface InfrastructureData {
  trafficSignals: TrafficSignalRecord[];
  busStops: BusStopRecord[];
  bridges: BridgeRecord[];
}

export interface CrosswalkRecord {
  x: number;
  z: number;
  yaw: number;
  width: number;
  length: number;
}

export interface PolygonZoneRecord {
  kind: 'water' | 'park' | 'danji' | 'commercial' | 'school' | 'pitch' | 'parking' | 'golf_fairway' | 'golf_green' | 'golf_bunker';
  name?: string;
  brandId?: string;
  complexName?: string;
  /** Carved water surface elevation (m), ~1.5m below top-of-bank and cleanly above carved riverbed */
  waterY?: number;
  /** Per-vertex water surface elevations in flattened rings order so sloping streams flow smoothly inside carved channels */
  waterVertexY?: number[];
  /** Carved channel depth below surrounding bank (m) */
  bankDepth?: number;
  waterKind?: 'river' | 'stream' | 'lake' | 'pond';
  rings: [number, number][][];
}

export type DanjiFacilityKind =
  | 'munju'
  | 'parking_ramp'
  | 'central_plaza'
  | 'playground'
  | 'sports_court'
  | 'teahouse'
  | 'pond'
  | 'community_center'
  | 'recycling_station'
  | 'bike_shelter'
  | 'sunken_plaza';

export interface DanjiFacilityRecord {
  kind: DanjiFacilityKind;
  x: number;
  z: number;
  yaw: number;
  w: number;
  d: number;
  brandId: string;
  label?: string;
}

export interface DanjiWalkwayRecord {
  pts: [number, number][];
  width: number;
  style: 'promenade' | 'trail' | 'entry';
}

export interface DanjiSubZoneRecord {
  style:
    | 'central_plaza'
    | 'entry_plaza'
    | 'sunken_plaza'
    | 'mound_bed'
    | 'perimeter_bed'
    | 'rock_garden';
  brandId: string;
  complexName?: string;
  /** Height of raised granite curb / planting mound in meters */
  curbHeight?: number;
  rings: [number, number][][];
}

export interface FireLaneRecord {
  pts: [number, number][];
  width: number;
  /** Emergency fire truck zone pads (소방차 전용구역 6m x 12m) in front of apartment towers */
  pads?: Array<{ x: number; z: number; yaw: number }>;
}

export interface DanjiStreamRecord {
  pts: [number, number][];
  width: number;
  brandId: string;
}

export interface TreePlacementRecord {
  x: number;
  z: number;
  scale: number;
  /** 0=zelkova, 1=korean red pine, 2=ginkgo, 3=cherry blossom, 4=japanese maple, 5=metasequoia */
  species: number;
}

export interface LampPlacementRecord {
  x: number;
  z: number;
  yaw: number;
  /** 0 = 8m streetlamp, 1 = 1.1m danji courtyard bollard warm garden light */
  kind: number;
}

export interface StoreSignRecord {
  x: number;
  z: number;
  name: string;
  category: string;
}

export interface TerrainGridMeta {
  minX: number;
  minZ: number;
  maxX: number;
  maxZ: number;
  cols: number;
  rows: number;
  heights: number[];
}

export interface RegionBoundaryMeta {
  id: 'dongtan2' | 'dongtan1';
  name: string;
  active: boolean;
  polygons: [number, number][][];
}

export interface WorldDataset {
  version: number;
  originWgs84: [number, number];
  epsg: string;
  chunkSize: number;
  bounds: {
    minX: number;
    minZ: number;
    maxX: number;
    maxZ: number;
  };
  regions: RegionBoundaryMeta[];
  landmarks: LandmarkDef[];
  heroParcels: HeroParcelDef[];
  terrain: TerrainGridMeta;
  waterAndZones: PolygonZoneRecord[];
  roads: RoadSegmentRecord[];
  /** Unified dual-carriageway center asphalt/median strips bridging paired opposite lanes into single Korean roadbeds */
  unifiedMedians?: UnifiedMedianRecord[];
  tunnels?: TunnelRecord[];
  infrastructure?: InfrastructureData;
  crosswalks: CrosswalkRecord[];
  buildings: BuildingRecord[];
  danjiWalkways: DanjiWalkwayRecord[];
  danjiFacilities: DanjiFacilityRecord[];
  danjiPlazas?: DanjiSubZoneRecord[];
  danjiPlantingBeds?: DanjiSubZoneRecord[];
  fireLanes?: FireLaneRecord[];
  danjiStreams?: DanjiStreamRecord[];
  trees: TreePlacementRecord[];
  lamps: LampPlacementRecord[];
  signs: StoreSignRecord[];
}
