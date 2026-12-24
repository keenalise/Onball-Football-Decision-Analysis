/**
 * The 3D match viewer: scene, playback clock, picking and overlays.
 *
 * Playback runs entirely in the browser. Python sends a segment of tracking
 * (typically two minutes), and this animates within it at display rate,
 * interpolating between transport samples. Only moving outside the loaded
 * segment costs a round trip. That is what keeps playback smooth: a Streamlit
 * rerun per frame could never be.
 *
 * Interpolation is presentation only. The segment's samples are the provider's
 * own values at the provider's own frame numbers; the frame counter and the
 * readout always report the nearest real sample, never an interpolated one.
 */

import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { buildLighting, buildPitch, pitchToWorld } from "./pitch.js";
import { createPlayerModel, poseModel } from "./player.js";
import { drawOverlays } from "./overlays.js";

const BALL_ID = "BALL";
const BALL_RADIUS = 0.11;

/** Camera presets, as fractions of pitch length/width. */
const CAMERAS = {
  tactical: { pos: [0, 0.62, 0.92], look: [0, 0, 0] },
  broadcast: { pos: [-0.16, 0.3, 0.66], look: [0, 0, 0.02] },
  behind: { pos: [-0.78, 0.22, 0.0], look: [0.1, 0, 0] },
  top: { pos: [0, 1.02, 0.001], look: [0, 0, 0] },
};

/** Short-circuit angle interpolation across the +/-pi seam. */
function lerpAngle(a, b, t) {
  if (!Number.isFinite(a)) return b;
  if (!Number.isFinite(b)) return a;
  let delta = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (delta < -Math.PI) delta += Math.PI * 2;
  return a + delta * t;
}

export class MatchViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0e1116");
    this.scene.fog = new THREE.Fog("#0e1116", 120, 320);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.5, 600);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03; // never go under the turf
    this.controls.minDistance = 8;
    this.controls.maxDistance = 260;

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    this.models = new Map(); // objectId -> THREE.Group
    this.pickTargets = [];
    this.overlayGroup = new THREE.Group();
    this.scene.add(this.overlayGroup);

    this.segment = null;
    this.meta = null;
    this.sampleCursor = 0; // fractional index into the segment's samples
    this.playing = false;
    this.rate = 1;
    this.playerScale = 1;
    this.selectedId = null;
    this.lastTick = performance.now();

    this.onSelect = () => {};
    this.onSegmentEnd = () => {};
    this.onTick = () => {};

    canvas.addEventListener("pointerdown", (event) => this._handlePick(event));
    this._loop = this._loop.bind(this);
  }

  /** Build the pitch and lighting. Called once per match. */
  setMatch(meta) {
    this.meta = meta;
    if (this.pitch) {
      this.scene.remove(this.pitch.group);
      this.scene.remove(this.lights);
    }
    const { length, width } = meta.pitch;
    this.pitch = buildPitch(length, width);
    this.lights = buildLighting(length, width);
    this.scene.add(this.pitch.group, this.lights);
    this.setCameraPreset("tactical");
  }

  setCameraPreset(name) {
    const preset = CAMERAS[name] ?? CAMERAS.tactical;
    const { length, width } = this.meta.pitch;
    const span = Math.max(length, width);
    this.camera.position.set(
      preset.pos[0] * length,
      preset.pos[1] * span,
      preset.pos[2] * span,
    );
    this.controls.target.set(preset.look[0] * length, preset.look[1] * span, preset.look[2] * span);
    this.controls.update();
  }

  /**
   * Install a segment of tracking.
   *
   * `keepCursor` preserves playback position when the segment is replaced by a
   * neighbouring one, so continuous playback does not visibly restart.
   */
  setSegment(segment, { keepCursor = false } = {}) {
    const previousFrame = this.currentFrame();
    this.segment = segment;
    this._decodeChannels();
    this._syncModels();

    if (keepCursor && previousFrame !== null) {
      this.seekToFrame(previousFrame);
    } else {
      this.sampleCursor = 0;
    }
    this._applyPose(0);
  }

  _decodeChannels() {
    const segment = this.segment;
    const nObjects = segment.objectIds.length;
    const n = segment.nSamples;
    const view = (key, Type = Float32Array) =>
      key in segment.decoded ? segment.decoded[key] : new Type(0);
    segment.grid = {
      x: view("x"),
      y: view("y"),
      heading: view("heading"),
      speed: view("speed_kmh"),
      z: view("z"),
      possession: view("ballPossession", Int8Array),
      status: view("ballStatus", Int8Array),
    };
    segment.nObjects = nObjects;
    segment.rowLength = n;
  }

  /** Create or remove player models so they match the segment's objects. */
  _syncModels() {
    const segment = this.segment;
    const wanted = new Set(segment.objectIds);

    for (const [id, model] of this.models) {
      if (!wanted.has(id)) {
        this.scene.remove(model);
        this.models.delete(id);
      }
    }

    if (!this.materialCache) this.materialCache = new Map();

    segment.objectIds.forEach((id, row) => {
      if (this.models.has(id)) return;
      if (id === BALL_ID) {
        const ball = new THREE.Mesh(
          new THREE.SphereGeometry(BALL_RADIUS, 20, 16),
          new THREE.MeshStandardMaterial({ color: "#fbfbf7", roughness: 0.42 }),
        );
        ball.castShadow = true;
        ball.userData.row = row;
        this.models.set(id, ball);
        this.scene.add(ball);
        return;
      }
      const identity = this.meta.players[id];
      const kit = this.meta.kits[segment.teamIds[row]];
      if (!kit) return;
      const model = createPlayerModel({
        number: identity?.shirtNumber ?? null,
        kit,
        materialCache: this.materialCache,
        scale: this.playerScale,
      });
      model.userData.objectId = id;
      model.userData.row = row;
      model.userData.pick.userData.objectId = id;
      this.models.set(id, model);
      this.scene.add(model);
    });

    // Rows change between segments when the object order changes, so refresh
    // every model's row rather than trusting the one set at creation.
    segment.objectIds.forEach((id, row) => {
      const model = this.models.get(id);
      if (model) model.userData.row = row;
    });

    this.pickTargets = [...this.models.values()]
      .filter((m) => m.userData.pick)
      .map((m) => m.userData.pick);
  }

  setPlayerScale(scale) {
    this.playerScale = scale;
    for (const model of this.models.values()) {
      if (model.userData.body) model.userData.body.scale.setScalar(scale);
    }
  }

  /** Sample a channel for one object row at a fractional sample index. */
  _sample(channel, row, cursor) {
    const segment = this.segment;
    const n = segment.rowLength;
    const i0 = Math.max(0, Math.min(n - 1, Math.floor(cursor)));
    const i1 = Math.max(0, Math.min(n - 1, i0 + 1));
    const t = cursor - i0;
    const base = row * n;
    const a = channel[base + i0];
    const b = channel[base + i1];
    if (!Number.isFinite(a)) return b;
    if (!Number.isFinite(b)) return a;
    return a + (b - a) * t;
  }

  /** Position every model at the given fractional sample index. */
  _applyPose(dt) {
    const segment = this.segment;
    if (!segment) return;
    const cursor = this.sampleCursor;
    const grid = segment.grid;

    for (const [id, model] of this.models) {
      const row = model.userData.row;
      const x = this._sample(grid.x, row, cursor);
      const y = this._sample(grid.y, row, cursor);

      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        // Not tracked at this moment. Hidden rather than parked at the origin,
        // which would read as a real position on the centre spot.
        model.visible = false;
        continue;
      }
      model.visible = true;

      if (id === BALL_ID) {
        const z = this._sample(grid.z, 0, cursor);
        model.position.copy(pitchToWorld(x, y, Math.max(BALL_RADIUS, (z || 0) + BALL_RADIUS)));
        continue;
      }

      model.position.copy(pitchToWorld(x, y, 0));

      const heading = this._sample(grid.heading, row, cursor);
      if (Number.isFinite(heading)) {
        // Pitch heading is atan2(dy, dx) about +x; world rotation about +y
        // runs the other way because +y maps to -z.
        const target = -heading;
        model.rotation.y = lerpAngle(model.rotation.y, target, Math.min(1, dt * 9 + 0.08));
      }
      poseModel(model, this._sample(grid.speed, row, cursor), dt);
    }

    this._updateHighlights();
  }

  _updateHighlights() {
    const possessionTeam = this.possessionTeamId();
    for (const [id, model] of this.models) {
      if (!model.userData.ring) continue;
      const selected = id === this.selectedId;
      const inPossession = id === this.ballCarrierId;
      model.userData.ring.visible = selected || inPossession;
      if (model.userData.ring.visible) {
        model.userData.ring.material.color.set(selected ? "#2a78d6" : "#ffd166");
      }
    }
    this.possessionTeam = possessionTeam;
  }

  /**
   * Which team the provider records as being in possession at this moment.
   * `BallPossession` is 1 or 2, indexing the match's teams in file order.
   */
  possessionTeamId() {
    const segment = this.segment;
    if (!segment?.grid?.possession?.length) return null;
    const index = Math.max(0, Math.min(segment.rowLength - 1, Math.round(this.sampleCursor)));
    const code = segment.grid.possession[index];
    return code > 0 ? this.meta.possessionTeams?.[code - 1] ?? null : null;
  }

  /** Whether the provider records the ball as in play. */
  ballInPlay() {
    const segment = this.segment;
    if (!segment?.grid?.status?.length) return null;
    const index = Math.max(0, Math.min(segment.rowLength - 1, Math.round(this.sampleCursor)));
    const code = segment.grid.status[index];
    return code < 0 ? null : code === 1;
  }

  /** The real frame number nearest the playback cursor. Never interpolated. */
  currentFrame() {
    const segment = this.segment;
    if (!segment) return null;
    const index = Math.max(0, Math.min(segment.rowLength - 1, Math.round(this.sampleCursor)));
    return segment.firstFrame + index * segment.stride;
  }

  seekToFrame(frame) {
    const segment = this.segment;
    if (!segment) return;
    const index = (frame - segment.firstFrame) / segment.stride;
    this.sampleCursor = Math.max(0, Math.min(segment.rowLength - 1, index));
    this._applyPose(0);
  }

  seekToSample(index) {
    this.sampleCursor = Math.max(0, Math.min((this.segment?.rowLength ?? 1) - 1, index));
    this._applyPose(0);
  }

  step(samples) {
    this.seekToSample(Math.round(this.sampleCursor) + samples);
  }

  play() {
    this.playing = true;
    this.lastTick = performance.now();
  }

  pause() {
    this.playing = false;
  }

  stop() {
    this.playing = false;
    this.seekToSample(0);
  }

  setRate(rate) {
    this.rate = rate;
  }

  setSelected(objectId) {
    this.selectedId = objectId;
    this._updateHighlights();
  }

  /** Mark which tracked object is carrying the ball, if the host knows. */
  setBallCarrier(objectId) {
    this.ballCarrierId = objectId;
    this._updateHighlights();
  }

  /**
   * Install decision overlays.
   *
   * Positions are resolved at `overlays.atFrame` rather than at the playback
   * cursor, so a pass stays drawn from where the passer actually stood when
   * they played it -- which is the moment the decision was made -- instead of
   * sliding along with the replay.
   */
  setOverlays(overlays) {
    this.overlays = overlays;
    if (!this.segment || !overlays) {
      drawOverlays(this.overlayGroup, null, () => null);
      return;
    }
    const segment = this.segment;
    const atFrame = overlays.atFrame ?? this.currentFrame();
    const index = Math.max(
      0,
      Math.min(segment.rowLength - 1, Math.round((atFrame - segment.firstFrame) / segment.stride)),
    );
    const rowOf = new Map(segment.objectIds.map((id, row) => [id, row]));
    const resolve = (objectId) => {
      const row = rowOf.get(objectId);
      if (row === undefined) return null;
      const x = segment.grid.x[row * segment.rowLength + index];
      const y = segment.grid.y[row * segment.rowLength + index];
      return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
    };
    drawOverlays(this.overlayGroup, overlays, resolve);
  }

  _handlePick(event) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.pickTargets, false);
    const objectId = hits.length ? hits[0].object.userData.objectId : null;
    // Clicking empty turf clears the selection; clicking a player selects them.
    // Neither pauses playback -- the brief asks for inspection without
    // interrupting the replay.
    this.setSelected(objectId);
    this.onSelect(objectId);
  }

  /** Live state for one object, for the readout panel. */
  objectState(objectId) {
    const segment = this.segment;
    const model = this.models.get(objectId);
    if (!segment || !model) return null;
    const row = model.userData.row;
    const index = Math.max(0, Math.min(segment.rowLength - 1, Math.round(this.sampleCursor)));
    const at = (channel) => channel[row * segment.rowLength + index];
    return {
      objectId,
      frame: this.currentFrame(),
      x: at(segment.grid.x),
      y: at(segment.grid.y),
      speedKmh: at(segment.grid.speed),
      heading: at(segment.grid.heading),
      teamId: segment.teamIds[row],
    };
  }

  resize() {
    const width = this.canvas.clientWidth || 1;
    const height = this.canvas.clientHeight || 1;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  start() {
    this.resize();
    requestAnimationFrame(this._loop);
  }

  _loop(now) {
    requestAnimationFrame(this._loop);
    const dt = Math.min(0.1, (now - this.lastTick) / 1000);
    this.lastTick = now;

    if (this.playing && this.segment) {
      const advance = dt * this.segment.frameRateHz * this.rate;
      this.sampleCursor += advance;
      if (this.sampleCursor >= this.segment.rowLength - 1) {
        this.sampleCursor = this.segment.rowLength - 1;
        this.playing = false;
        this.onSegmentEnd();
      }
    }

    if (this.segment) {
      this._applyPose(dt);
      this.onTick();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
