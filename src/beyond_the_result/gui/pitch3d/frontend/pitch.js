/**
 * The pitch: turf, markings, goals, surround.
 *
 * Markings are painted into one canvas texture rather than built from dozens
 * of line meshes. That keeps the turf a single draw call, makes the centre
 * circle and corner arcs exact rather than polygonal, and means the markings
 * scale with the real pitch size read from the provider's metadata instead of
 * being hard-coded for 105x68.
 *
 * All dimensions follow the IFAB Laws of the Game. Pitch length and width come
 * from the match metadata; everything else (penalty area, goal area, radii) is
 * fixed by the Laws and does not vary with pitch size.
 */

import * as THREE from "three";

/** Fixed markings, in metres, from the IFAB Laws of the Game. */
export const LAWS = {
  lineWidth: 0.12,
  centreCircleRadius: 9.15,
  centreSpotRadius: 0.2,
  penaltyAreaDepth: 16.5,
  penaltyAreaHalfWidth: 20.16, // 40.32 m wide
  goalAreaDepth: 5.5,
  goalAreaHalfWidth: 9.16, // 18.32 m wide
  penaltySpotDistance: 11.0,
  penaltyArcRadius: 9.15,
  cornerArcRadius: 1.0,
  goalWidth: 7.32,
  goalHeight: 2.44,
  goalDepth: 1.8,
  postRadius: 0.06,
};

const TURF = {
  dark: "#2f7a3f",
  light: "#378d48",
  surround: "#1f5a2d",
  line: "#f4f7f4",
  stripes: 14,
};

/** Pixels per metre in the baked marking texture. */
const TEXTURE_RESOLUTION = 22;

/**
 * Map a pitch coordinate (metres, origin at the centre spot, +y towards the
 * far touchline) to Three.js world space (+y up, pitch in the x/z plane).
 *
 * This is the only place the handedness flip happens. Everything upstream --
 * the Parquet store, the payload, the Python modules -- stays in the single
 * canonical frame documented in `tracking/schema.py`.
 */
export function pitchToWorld(x, y, height = 0) {
  return new THREE.Vector3(x, height, -y);
}

/** Bake turf stripes and all markings into one texture. */
function paintPitch(length, width, margin) {
  const totalW = length + 2 * margin;
  const totalH = width + 2 * margin;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(totalW * TEXTURE_RESOLUTION);
  canvas.height = Math.round(totalH * TEXTURE_RESOLUTION);
  const ctx = canvas.getContext("2d");

  // Pitch metres -> canvas pixels. Canvas y grows downwards, so +y (far
  // touchline) must map to a smaller pixel y.
  const px = (mx) => (mx + length / 2 + margin) * TEXTURE_RESOLUTION;
  const py = (my) => (width / 2 + margin - my) * TEXTURE_RESOLUTION;
  const pl = (m) => m * TEXTURE_RESOLUTION;

  ctx.fillStyle = TURF.surround;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Mowing stripes, bounded to the playing area plus a little run-off.
  const stripeWidth = length / TURF.stripes;
  for (let i = 0; i < TURF.stripes; i += 1) {
    ctx.fillStyle = i % 2 === 0 ? TURF.dark : TURF.light;
    ctx.fillRect(
      px(-length / 2 + i * stripeWidth),
      py(width / 2 + margin * 0.6),
      pl(stripeWidth) + 1,
      pl(width + margin * 1.2),
    );
  }

  ctx.strokeStyle = TURF.line;
  ctx.fillStyle = TURF.line;
  ctx.lineWidth = pl(LAWS.lineWidth);
  ctx.lineCap = "butt";

  const halfL = length / 2;
  const halfW = width / 2;

  // Touchlines and goal lines.
  ctx.strokeRect(px(-halfL), py(halfW), pl(length), pl(width));

  // Halfway line.
  ctx.beginPath();
  ctx.moveTo(px(0), py(halfW));
  ctx.lineTo(px(0), py(-halfW));
  ctx.stroke();

  // Centre circle and centre spot.
  ctx.beginPath();
  ctx.arc(px(0), py(0), pl(LAWS.centreCircleRadius), 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(px(0), py(0), pl(LAWS.centreSpotRadius), 0, Math.PI * 2);
  ctx.fill();

  for (const side of [-1, 1]) {
    const goalLine = side * halfL;

    // Penalty area.
    ctx.strokeRect(
      px(Math.min(goalLine, goalLine - side * LAWS.penaltyAreaDepth)),
      py(LAWS.penaltyAreaHalfWidth),
      pl(LAWS.penaltyAreaDepth),
      pl(LAWS.penaltyAreaHalfWidth * 2),
    );

    // Goal area.
    ctx.strokeRect(
      px(Math.min(goalLine, goalLine - side * LAWS.goalAreaDepth)),
      py(LAWS.goalAreaHalfWidth),
      pl(LAWS.goalAreaDepth),
      pl(LAWS.goalAreaHalfWidth * 2),
    );

    // Penalty spot.
    const spotX = goalLine - side * LAWS.penaltySpotDistance;
    ctx.beginPath();
    ctx.arc(px(spotX), py(0), pl(LAWS.centreSpotRadius), 0, Math.PI * 2);
    ctx.fill();

    // Penalty arc: only the part outside the penalty area is drawn, which is
    // what makes it an arc rather than a circle.
    const areaEdge = goalLine - side * LAWS.penaltyAreaDepth;
    const dx = Math.abs(areaEdge - spotX);
    const theta = Math.acos(Math.min(1, dx / LAWS.penaltyArcRadius));
    ctx.beginPath();
    if (side > 0) {
      ctx.arc(px(spotX), py(0), pl(LAWS.penaltyArcRadius), Math.PI - theta, Math.PI + theta);
    } else {
      ctx.arc(px(spotX), py(0), pl(LAWS.penaltyArcRadius), -theta, theta);
    }
    ctx.stroke();

    // Corner arcs, quarter circles inside the field of play.
    for (const edge of [-1, 1]) {
      const cx = px(goalLine);
      const cy = py(edge * halfW);
      const from = side > 0 ? (edge > 0 ? 0.5 : 1.0) : edge > 0 ? 0.0 : 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, pl(LAWS.cornerArcRadius), from * Math.PI, (from + 0.5) * Math.PI);
      ctx.stroke();
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return { texture, totalW, totalH };
}

/** A goal frame with posts, crossbar and a net. */
function buildGoal(side, materials) {
  const group = new THREE.Group();
  const { goalWidth, goalHeight, goalDepth, postRadius } = LAWS;
  const halfGoal = goalWidth / 2;

  const postGeometry = new THREE.CylinderGeometry(postRadius, postRadius, goalHeight, 12);
  for (const z of [-halfGoal, halfGoal]) {
    const post = new THREE.Mesh(postGeometry, materials.frame);
    post.position.set(0, goalHeight / 2, z);
    post.castShadow = true;
    group.add(post);
  }

  const bar = new THREE.Mesh(
    new THREE.CylinderGeometry(postRadius, postRadius, goalWidth, 12),
    materials.frame,
  );
  bar.rotation.x = Math.PI / 2;
  bar.position.set(0, goalHeight, 0);
  bar.castShadow = true;
  group.add(bar);

  // Net: a wireframe shell behind the goal line. Lines read correctly from any
  // angle and cost one draw call, where a transparent mesh would need sorting.
  const points = [];
  const depth = goalDepth * side * -1;
  const cols = 14;
  const rows = 7;
  for (let i = 0; i <= cols; i += 1) {
    const z = -halfGoal + (goalWidth * i) / cols;
    points.push(0, goalHeight, z, depth, goalHeight * 0.82, z);
    points.push(depth, goalHeight * 0.82, z, depth, 0, z);
  }
  for (let j = 0; j <= rows; j += 1) {
    const y = (goalHeight * j) / rows;
    points.push(depth, Math.min(y, goalHeight * 0.82), -halfGoal, depth, Math.min(y, goalHeight * 0.82), halfGoal);
  }
  for (let j = 0; j <= rows; j += 1) {
    const t = j / rows;
    const y = goalHeight * (1 - t) + goalHeight * 0.82 * t;
    points.push(0, goalHeight * (1 - t) + goalHeight * t, -halfGoal, depth, y, -halfGoal);
    points.push(0, goalHeight * (1 - t) + goalHeight * t, halfGoal, depth, y, halfGoal);
  }
  const netGeometry = new THREE.BufferGeometry();
  netGeometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  group.add(new THREE.LineSegments(netGeometry, materials.net));

  return group;
}

/**
 * Build the pitch for a match of the given real dimensions.
 * Returns the group plus the margin used, so the camera can frame it.
 */
export function buildPitch(length, width) {
  const group = new THREE.Group();
  const margin = 5.0; // run-off beyond the touchlines

  const { texture, totalW, totalH } = paintPitch(length, width, margin);
  const turf = new THREE.Mesh(
    new THREE.PlaneGeometry(totalW, totalH),
    new THREE.MeshLambertMaterial({ map: texture }),
  );
  turf.rotation.x = -Math.PI / 2;
  turf.receiveShadow = true;
  group.add(turf);

  const materials = {
    frame: new THREE.MeshStandardMaterial({ color: "#f6f8f6", roughness: 0.55, metalness: 0.05 }),
    net: new THREE.LineBasicMaterial({ color: "#e8eef0", transparent: true, opacity: 0.42 }),
  };

  for (const side of [-1, 1]) {
    const goal = buildGoal(side, materials);
    goal.position.copy(pitchToWorld(side * (length / 2), 0, 0));
    if (side < 0) goal.rotation.y = Math.PI;
    group.add(goal);
  }

  return { group, margin, length, width };
}

/** Lights sized to the pitch: one key light that casts, plus ambient fill. */
export function buildLighting(length, width) {
  const group = new THREE.Group();

  group.add(new THREE.HemisphereLight("#dce8f2", "#2a5c33", 1.15));

  const key = new THREE.DirectionalLight("#fff6e8", 1.5);
  key.position.set(-length * 0.32, Math.max(length, width) * 0.78, width * 0.42);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  const span = Math.max(length, width) * 0.62;
  Object.assign(key.shadow.camera, {
    left: -span,
    right: span,
    top: span,
    bottom: -span,
    near: 1,
    far: Math.max(length, width) * 2.2,
  });
  key.shadow.bias = -0.0012;
  key.shadow.normalBias = 0.02;
  key.shadow.camera.updateProjectionMatrix();
  group.add(key);

  const fill = new THREE.DirectionalLight("#cfe0f0", 0.4);
  fill.position.set(length * 0.4, width * 0.5, -width * 0.5);
  group.add(fill);

  return group;
}
