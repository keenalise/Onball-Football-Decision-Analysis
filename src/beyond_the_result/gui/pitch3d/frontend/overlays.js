/**
 * Decision overlays drawn on the pitch.
 *
 * Every overlay carries its provenance in `source`, and the legend states it,
 * because the three kinds of line on this pitch mean very different things:
 *
 * `observed`  the pass the player actually played, from the provider's event
 *             feed, drawn between the two players' tracked positions at the
 *             moment the pass was made.
 * `geometry`  a teammate who was on the pitch at that moment. This is the set
 *             of bodies available, computed from tracking alone. It is NOT the
 *             candidate menu the model scores, and it carries no value.
 * `model`     an option scored by the trained model. Nothing emits this for
 *             tracking data yet; the slot exists so that when cross-domain
 *             scoring is validated it has somewhere to go, and so that its
 *             absence is visible rather than quietly filled by `geometry`.
 */

import * as THREE from "three";
import { pitchToWorld } from "./pitch.js";

export const STYLES = {
  observed: { colour: "#2a78d6", radius: 0.1, lift: 2.6, opacity: 0.95 },
  geometry: { colour: "#9aa4b2", radius: 0.045, lift: 1.1, opacity: 0.5 },
  model: { colour: "#1baf7a", radius: 0.09, lift: 2.0, opacity: 0.9 },
};

/** A raised arc between two pitch points, as a tube so it reads from any angle. */
function arc(from, to, style) {
  const a = pitchToWorld(from[0], from[1], 0.35);
  const b = pitchToWorld(to[0], to[1], 0.35);
  const mid = a.clone().add(b).multiplyScalar(0.5);
  mid.y += style.lift * Math.min(1.6, a.distanceTo(b) / 22 + 0.45);
  const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
  return new THREE.Mesh(
    new THREE.TubeGeometry(curve, 24, style.radius, 7, false),
    new THREE.MeshBasicMaterial({
      color: style.colour,
      transparent: true,
      opacity: style.opacity,
      depthWrite: false,
    }),
  );
}

/** A cone at the receiving end, so direction is unambiguous. */
function head(from, to, style) {
  const a = pitchToWorld(from[0], from[1], 0.35);
  const b = pitchToWorld(to[0], to[1], 0.35);
  const cone = new THREE.Mesh(
    new THREE.ConeGeometry(style.radius * 3.1, style.radius * 9, 10),
    new THREE.MeshBasicMaterial({
      color: style.colour,
      transparent: true,
      opacity: style.opacity,
      depthWrite: false,
    }),
  );
  const direction = b.clone().sub(a).normalize();
  cone.position.copy(b).addScaledVector(direction, -style.radius * 5);
  cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
  return cone;
}

/**
 * Rebuild the overlay group.
 *
 * `resolve(objectId)` returns `[x, y]` in pitch metres, or null when that
 * object is not tracked at the moment being shown.
 */
export function drawOverlays(group, overlays, resolve) {
  for (const child of [...group.children]) {
    child.geometry?.dispose();
    child.material?.dispose();
    group.remove(child);
  }
  if (!overlays) return;

  const origin = overlays.ballCarrier ? resolve(overlays.ballCarrier) : null;
  if (!origin) return;

  for (const option of overlays.options ?? []) {
    const target = resolve(option);
    if (!target) continue;
    group.add(arc(origin, target, STYLES.geometry));
  }

  for (const line of overlays.lines ?? []) {
    const style = STYLES[line.source] ?? STYLES.geometry;
    const from = line.fromId ? resolve(line.fromId) : line.from;
    const to = line.toId ? resolve(line.toId) : line.to;
    if (!from || !to) continue;
    group.add(arc(from, to, style));
    group.add(head(from, to, style));
  }
}
