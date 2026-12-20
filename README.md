# Virtual Dongtan (동탄2신도시 3D Digital Twin)

Full-3D interactive web simulation of **Whole Dongtan 2 New Town (동탄2신도시, ~24.01 km², 동탄4~9동)** in Hwaseong-si, Korea — built with **Vanilla Three.js, TypeScript, Vite, and Rapier3D WASM physics**.

Engineered on an `EPSG:5179` (Korea Central Belt) local metric coordinate grid anchored on **Osancheon (`오산천`, `37.2000° N, 127.0850° E`)** so **Dongtan 1 (`동탄1신도시`, west of Osancheon)** can be activated on the negative-X grid without any engine refactor.

## Quick Start

```bash
npm install
npm run dev
```

Open the printed local URL (default `http://localhost:5173`).

## Exploration Modes & Controls

| Mode | Shortcut | Controls |
| :--- | :---: | :--- |
| **Overview (조망)** | `0` | Right-click pointer lock look (`ESC` release), `WASD` move, Scroll zoom, Left-click building inspect, Double-click ground glide |
| **Fly (드론 비행)** | `1` | Right-click pointer lock look (`ESC` release), `WASD` fly, `Space`/`E` climb, `Q`/`C` descend, `Shift` 2.8x boost, **Scroll wheel** adjust speed (`4..380 m/s`), `V` wide/telephoto lens |
| **Walk (보행 모드)** | `2` | Right-click pointer lock look (`ESC` release), `WASD` walk, `Shift` run, `Space` jump, `V` 1st/3rd person, `F` enter nearby/summoned car |
| **Drive (주행 모드)** | `3` | `W`/`S` throttle/brake/reverse, `A`/`D` speed-sensitive steering, `Space` handbrake drift, `V` chase/hood camera, `F` step out to Walk mode, `R` upright reset |
| **Mobile (터치)** | — | 1-finger drag look, Double-tap smooth glide, 2-finger pinch zoom, Tap building to inspect |

## Expanding Data (`동탄1신도시`)

The data pipeline supports expanding westward across Osancheon (`동탄1~3동`):

```bash
npm run pipeline -- --include-dongtan1
```

## Data Attribution
- Building footprints, roads, water, land-use & POIs: **OpenStreetMap contributors** & **Overture Maps Foundation**.
- Terrain DEM: **Copernicus DEM GLO-30**.
