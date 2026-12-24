/**
 * Entry point: decodes the payload, drives the viewer and the HUD, and talks
 * to Streamlit.
 *
 * Values sent back to Python (each triggers one rerun):
 *   { type: "select", objectId }        a player was clicked
 *   { type: "needSegment", period, firstFrame }  playback ran past the segment
 *   { type: "frame", period, frame }    the user scrubbed or stepped
 */

import { Streamlit, decodeArray } from "./streamlit-bridge.js";
import { MatchViewer } from "./viewer.js";

const el = (id) => document.getElementById(id);

const viewer = new MatchViewer(el("stage"));
let state = { meta: null, segment: null, overlays: null };
let suppressScrub = false;

/* ------------------------------------------------------------------ */
/* Payload decoding                                                     */
/* ------------------------------------------------------------------ */
function decodeSegment(raw) {
  const decoded = {};
  for (const [name, b64] of Object.entries(raw.channels ?? {})) {
    decoded[name] = decodeArray(b64, Float32Array);
  }
  decoded.ballPossession = decodeArray(raw.ballPossession, Int8Array);
  decoded.ballStatus = decodeArray(raw.ballStatus, Int8Array);
  return { ...raw, decoded };
}

/* ------------------------------------------------------------------ */
/* HUD                                                                  */
/* ------------------------------------------------------------------ */
function renderLegend(meta) {
  const rows = Object.values(meta.kits)
    .map(
      (kit) => `
      <div class="team">
        <span class="swatch" style="background:${kit.shirt}"></span>
        <span>${kit.name}</span>
      </div>`,
    )
    .join("");
  const overlayKeys = (state.overlays?.legend ?? [])
    .map(
      (item) =>
        `<div class="team"><span class="swatch" style="background:${item.colour}"></span>` +
        `<span>${item.label}</span></div>`,
    )
    .join("");
  const note = meta.kitWarning
    ? `<div class="note">${meta.kitWarning}</div>`
    : `<div class="note">Kit colours as recorded by the data provider for this fixture.</div>`;
  el("legend").innerHTML = rows + (overlayKeys ? `<hr style="border:0;border-top:1px solid var(--line);margin:7px 0">${overlayKeys}` : "") + note;
}

/** Clock from the provider's own frame numbering. */
function formatClock(frame, segment, meta) {
  if (frame === null || !segment) return "--:--";
  const elapsed = (frame - meta.periodStart[segment.period]) / 25;
  const offset = segment.period === 2 ? 45 * 60 : 0;
  const total = Math.max(0, elapsed) + offset;
  const minutes = Math.floor(total / 60);
  const seconds = Math.floor(total % 60);
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function updateHud() {
  const { segment, meta } = state;
  if (!segment || !meta) return;
  const frame = viewer.currentFrame();
  el("clock").textContent = `${formatClock(frame, segment, meta)}  ·  H${segment.period}`;

  const teamId = viewer.possessionTeamId();
  const inPlay = viewer.ballInPlay();
  const kit = teamId ? meta.kits[teamId] : null;
  el("possession").textContent = inPlay === false
    ? "ball out of play"
    : kit
      ? `possession: ${kit.name}`
      : "possession: not recorded";

  if (!suppressScrub) {
    el("scrub").value = String(Math.round(viewer.sampleCursor));
  }
  el("scrub-label").textContent = `frame ${frame?.toLocaleString() ?? "--"}`;

  // Hide as well as show: without the else, clearing the selection left the
  // previous player's panel on screen reporting a frame that had moved on.
  if (viewer.selectedId) renderReadout(viewer.selectedId);
  else el("readout").hidden = true;
}

function renderReadout(objectId) {
  const panel = el("readout");
  const info = viewer.objectState(objectId);
  if (!info) {
    panel.hidden = true;
    return;
  }
  const meta = state.meta;
  const identity = meta.players[objectId];
  const kit = meta.kits[info.teamId];
  const analysis = state.overlays?.playerNotes?.[objectId];

  const rows = [
    ["Shirt", identity?.shirtNumber ?? "not recorded"],
    ["Team", kit?.name ?? info.teamId],
    ["Position", identity?.position ?? "not recorded"],
    ["Player ID", objectId],
    ["Coordinates", `${info.x.toFixed(2)}, ${info.y.toFixed(2)} m`],
    ["Speed", Number.isFinite(info.speedKmh) ? `${info.speedKmh.toFixed(1)} km/h` : "--"],
    ["Frame", info.frame?.toLocaleString() ?? "--"],
    ["On the ball", objectId === viewer.ballCarrierId ? "yes" : "no"],
  ];
  if (analysis) rows.push(["Analysis", analysis]);

  panel.innerHTML =
    `<button class="dismiss" title="Close">&times;</button>` +
    `<h4>${identity?.name ?? objectId}</h4><dl>` +
    rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("") +
    `</dl>`;
  panel.hidden = false;
  panel.querySelector(".dismiss").onclick = () => {
    viewer.setSelected(null);
    panel.hidden = true;
  };
}

function showFallback(message) {
  const panel = el("fallback");
  panel.innerHTML = message;
  panel.hidden = false;
}

/* ------------------------------------------------------------------ */
/* Controls                                                             */
/* ------------------------------------------------------------------ */
function wireControls() {
  el("btn-play").onclick = () => {
    if (viewer.playing) {
      viewer.pause();
      el("btn-play").innerHTML = "&#9654;";
    } else {
      viewer.play();
      el("btn-play").innerHTML = "&#10073;&#10073;";
    }
  };
  el("btn-stop").onclick = () => {
    viewer.stop();
    el("btn-play").innerHTML = "&#9654;";
  };
  el("btn-reset").onclick = () => {
    viewer.stop();
    el("btn-play").innerHTML = "&#9654;";
  };
  el("btn-prev").onclick = () => viewer.step(-1);
  el("btn-next").onclick = () => viewer.step(1);

  const scrub = el("scrub");
  scrub.addEventListener("pointerdown", () => {
    suppressScrub = true;
  });
  scrub.addEventListener("pointerup", () => {
    suppressScrub = false;
  });
  scrub.addEventListener("input", () => {
    viewer.seekToSample(Number(scrub.value));
    updateHud();
  });

  el("speed").onchange = (event) => viewer.setRate(Number(event.target.value));
  el("camera").onchange = (event) => viewer.setCameraPreset(event.target.value);

  window.addEventListener("resize", () => viewer.resize());

  // Keyboard: space toggles playback, arrows step. Guarded so typing in a
  // control does not hijack the key.
  window.addEventListener("keydown", (event) => {
    if (event.target.tagName === "SELECT" || event.target.tagName === "INPUT") return;
    if (event.code === "Space") {
      event.preventDefault();
      el("btn-play").click();
    } else if (event.code === "ArrowLeft") {
      viewer.step(-1);
    } else if (event.code === "ArrowRight") {
      viewer.step(1);
    }
  });
}

/* ------------------------------------------------------------------ */
/* Streamlit lifecycle                                                  */
/* ------------------------------------------------------------------ */
viewer.onSelect = (objectId) => {
  if (objectId) renderReadout(objectId);
  else el("readout").hidden = true;
  Streamlit.setComponentValue({ type: "select", objectId, nonce: Date.now() });
};

viewer.onSegmentEnd = () => {
  el("btn-play").innerHTML = "&#9654;";
  const segment = state.segment;
  if (!segment || !state.meta) return;
  const next = segment.lastFrame + segment.stride;
  if (next <= state.meta.periodEnd[segment.period]) {
    Streamlit.setComponentValue({
      type: "needSegment",
      period: segment.period,
      firstFrame: next,
      nonce: Date.now(),
    });
  }
};

viewer.onTick = updateHud;

Streamlit.onRender((payload) => {
  const args = payload.args ?? {};
  if (args.error) {
    showFallback(args.error);
    return;
  }
  el("fallback").hidden = true;

  const isNewMatch = !state.meta || state.meta.matchId !== args.meta?.matchId;
  if (args.meta) {
    state.meta = args.meta;
    if (isNewMatch) viewer.setMatch(args.meta);
    renderLegend(args.meta);
  }

  if (args.segment) {
    const continuing = Boolean(state.segment) && args.continuePlayback === true;
    state.segment = decodeSegment(args.segment);
    viewer.setSegment(state.segment, { keepCursor: false });
    el("scrub").max = String(state.segment.nSamples - 1);
    if (args.seekFrame != null) viewer.seekToFrame(args.seekFrame);
    if (continuing) {
      viewer.play();
      el("btn-play").innerHTML = "&#10073;&#10073;";
    }
  }

  state.overlays = args.overlays ?? null;
  if (args.meta) renderLegend(args.meta);
  viewer.setBallCarrier(args.overlays?.ballCarrier ?? null);
  viewer.setOverlays(state.overlays);
  if (args.playerScale) viewer.setPlayerScale(args.playerScale);
  if (args.selected !== undefined) viewer.setSelected(args.selected);

  Streamlit.setFrameHeight(args.height ?? 680);
  updateHud();
});

// Debug/test hook. The viewer runs inside an iframe with no other way in,
// so automated checks and manual inspection both need a handle on it.
window.__btrViewer = viewer;
window.__btrState = state;

wireControls();
viewer.start();
Streamlit.setComponentReady();
Streamlit.setFrameHeight(680);
