/**
 * Articulated football-player models.
 *
 * Why these are built from geometry rather than loaded from a rigged asset:
 * a licensed, redistributable, rigged footballer with a customisable kit and a
 * per-player shirt number is not something this project has, and the brief is
 * explicit that an asset's licence must be verified rather than assumed. So the
 * body is assembled here from proportioned parts -- head, neck, torso, upper
 * and lower arms, hands, thighs, shins, socks, boots -- posed and animated
 * procedurally. The result is a stylised human figure, not a photoreal one.
 *
 * `createPlayerModel` is the seam: anything that produces a THREE.Group with
 * the same joint names and a `setPose` method can replace it, so a licensed
 * GLB can be dropped in later without touching the viewer.
 *
 * Cost control: every geometry is created once in `sharedGeometry()` and reused
 * across all 22 players. Materials are shared per team, except the torso, which
 * carries a per-player number texture.
 */

import * as THREE from "three";

/** Body proportions in metres for a 1.80 m player. */
const BODY = {
  height: 1.8,
  headRadius: 0.112,
  headY: 1.645,
  neckY: 1.525,
  neckRadius: 0.052,
  torsoTop: 1.5,
  torsoBottom: 0.95,
  shoulderRadius: 0.21,
  hipRadius: 0.155,
  torsoFlatten: 0.62,
  shoulderY: 1.44,
  shoulderX: 0.235,
  upperArm: 0.3,
  upperArmRadius: 0.05,
  foreArm: 0.27,
  foreArmRadius: 0.042,
  handRadius: 0.048,
  hipY: 0.95,
  hipX: 0.088,
  thigh: 0.45,
  thighRadius: 0.072,
  shin: 0.42,
  shinRadius: 0.052,
  sockTop: 0.37,
  bootLength: 0.26,
  bootHeight: 0.075,
  bootWidth: 0.1,
};

let SHARED = null;

/** Geometries built once and shared by every player model. */
function sharedGeometry() {
  if (SHARED) return SHARED;
  const B = BODY;
  SHARED = {
    head: new THREE.SphereGeometry(B.headRadius, 18, 14),
    // A cap over the top of the skull. Uniform across all 22 models on
    // purpose: these are stand-ins, not likenesses, and giving a real named
    // player a hairstyle or a skin tone drawn from a hash of their id would
    // be inventing an attribute of a real person that the data never records.
    hair: new THREE.SphereGeometry(B.headRadius * 1.04, 18, 10, 0, Math.PI * 2, 0, Math.PI * 0.58),
    neck: new THREE.CylinderGeometry(B.neckRadius, B.neckRadius * 1.15, 0.09, 10),
    torso: new THREE.CylinderGeometry(
      B.shoulderRadius,
      B.hipRadius,
      B.torsoTop - B.torsoBottom,
      20,
      1,
      true,
    ),
    torsoCap: new THREE.CircleGeometry(B.shoulderRadius, 20),
    upperArm: new THREE.CapsuleGeometry(B.upperArmRadius, B.upperArm - 2 * B.upperArmRadius, 4, 8),
    foreArm: new THREE.CapsuleGeometry(B.foreArmRadius, B.foreArm - 2 * B.foreArmRadius, 4, 8),
    hand: new THREE.SphereGeometry(B.handRadius, 10, 8),
    thigh: new THREE.CapsuleGeometry(B.thighRadius, B.thigh - 2 * B.thighRadius, 4, 10),
    shin: new THREE.CapsuleGeometry(B.shinRadius, B.shin - 2 * B.shinRadius, 4, 10),
    sock: new THREE.CylinderGeometry(B.shinRadius * 1.1, B.shinRadius * 0.92, B.sockTop, 10),
    boot: new THREE.BoxGeometry(B.bootLength, B.bootHeight, B.bootWidth),
    /** Invisible proxy used for click picking, so a ray tests one shape. */
    pick: new THREE.CapsuleGeometry(0.42, 1.0, 2, 8),
    /** Ring drawn on the turf beneath a highlighted player. */
    ring: new THREE.RingGeometry(0.46, 0.62, 32),
  };
  // The torso is open-ended so the texture wraps cleanly; flatten it into a
  // chest shape rather than a tube.
  SHARED.torso.scale(1, 1, BODY.torsoFlatten);
  SHARED.torsoCap.rotateX(-Math.PI / 2);
  return SHARED;
}

/**
 * A kit texture carrying the shirt number on both the front and the back.
 *
 * The torso is a cylinder, so the texture's u axis runs around the body.
 * Drawing the number at u = 0.25 and u = 0.75 puts one on each side regardless
 * of which way the geometry's seam faces.
 */
function kitTexture(number, shirtColour, numberColour) {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = shirtColour;
  ctx.fillRect(0, 0, size, size);

  if (number !== null && number !== undefined) {
    ctx.fillStyle = numberColour;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const label = String(number);
    ctx.font = `700 ${label.length > 1 ? 96 : 112}px ui-sans-serif, system-ui, sans-serif`;
    for (const u of [0.25, 0.75]) {
      ctx.fillText(label, u * size, size * 0.42);
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/** Materials for one player. Team-wide ones are cached on `cache`. */
function playerMaterials(kit, number, cache) {
  const key = kit.teamId;
  if (!cache.has(key)) {
    cache.set(key, {
      shorts: new THREE.MeshStandardMaterial({ color: kit.shorts, roughness: 0.82 }),
      socks: new THREE.MeshStandardMaterial({ color: kit.socks, roughness: 0.86 }),
      // One neutral tone for every model, for the reason given above.
      skin: new THREE.MeshStandardMaterial({ color: "#c0906e", roughness: 0.78 }),
      hair: new THREE.MeshStandardMaterial({ color: "#2b2622", roughness: 0.9 }),
      boot: new THREE.MeshStandardMaterial({ color: "#121419", roughness: 0.5 }),
      shirtPlain: new THREE.MeshStandardMaterial({ color: kit.shirt, roughness: 0.8 }),
    });
  }
  const team = cache.get(key);
  return {
    ...team,
    // Per player: only the torso differs, because only it shows a number.
    shirt: new THREE.MeshStandardMaterial({
      map: kitTexture(number, kit.shirt, kit.number),
      roughness: 0.8,
    }),
  };
}

function limb(geometry, material, length) {
  // Capsules are centred on their own origin; shift so the group's origin is
  // the joint and the limb hangs downwards from it, which makes rotation about
  // the joint the natural transform.
  const pivot = new THREE.Group();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.y = -length / 2;
  mesh.castShadow = true;
  pivot.add(mesh);
  return pivot;
}

/**
 * Build one player model.
 *
 * Returns a group with `userData.joints` for animation, `userData.pick` for
 * raycasting and `userData.ring` for the possession/selection highlight.
 */
export function createPlayerModel({ number, kit, materialCache, scale = 1 }) {
  const G = sharedGeometry();
  const M = playerMaterials(kit, number, materialCache);
  const B = BODY;

  const root = new THREE.Group();
  const body = new THREE.Group();
  body.scale.setScalar(scale);
  root.add(body);

  const head = new THREE.Mesh(G.head, M.skin);
  head.position.y = B.headY;
  head.castShadow = true;
  body.add(head);

  const hair = new THREE.Mesh(G.hair, M.hair);
  hair.position.y = B.headY + 0.004;
  hair.castShadow = true;
  body.add(hair);

  const neck = new THREE.Mesh(G.neck, M.skin);
  neck.position.y = B.neckY;
  body.add(neck);

  const torso = new THREE.Mesh(G.torso, M.shirt);
  torso.position.y = (B.torsoTop + B.torsoBottom) / 2;
  torso.castShadow = true;
  body.add(torso);

  const shoulderCap = new THREE.Mesh(G.torsoCap, M.shirtPlain);
  shoulderCap.position.y = B.torsoTop;
  body.add(shoulderCap);

  const joints = {};
  for (const sideName of ["left", "right"]) {
    const side = sideName === "left" ? 1 : -1;

    const shoulder = limb(G.upperArm, M.shirtPlain, B.upperArm);
    shoulder.position.set(0, B.shoulderY, side * B.shoulderX);
    shoulder.rotation.x = side * 0.12; // a small natural splay
    body.add(shoulder);

    const elbow = limb(G.foreArm, M.skin, B.foreArm);
    elbow.position.y = -B.upperArm;
    shoulder.add(elbow);

    const hand = new THREE.Mesh(G.hand, M.skin);
    hand.position.y = -B.foreArm;
    elbow.add(hand);

    const hip = limb(G.thigh, M.shorts, B.thigh);
    hip.position.set(0, B.hipY, side * B.hipX);
    body.add(hip);

    const knee = limb(G.shin, M.skin, B.shin);
    knee.position.y = -B.thigh;
    hip.add(knee);

    const sock = new THREE.Mesh(G.sock, M.socks);
    sock.position.y = -B.shin + B.sockTop / 2 - 0.01;
    sock.castShadow = true;
    knee.add(sock);

    const boot = new THREE.Mesh(G.boot, M.boot);
    boot.position.set(B.bootLength * 0.22, -B.shin - B.bootHeight / 2, 0);
    boot.castShadow = true;
    knee.add(boot);

    joints[`${sideName}Shoulder`] = shoulder;
    joints[`${sideName}Elbow`] = elbow;
    joints[`${sideName}Hip`] = hip;
    joints[`${sideName}Knee`] = knee;
  }

  const pick = new THREE.Mesh(
    G.pick,
    new THREE.MeshBasicMaterial({ visible: false, depthWrite: false }),
  );
  pick.position.y = 0.95;
  root.add(pick);

  const ring = new THREE.Mesh(
    G.ring,
    new THREE.MeshBasicMaterial({
      color: "#ffd166",
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.02;
  ring.visible = false;
  root.add(ring);

  root.userData = { joints, body, pick, ring, phase: Math.random() * Math.PI * 2 };
  return root;
}

/**
 * Pose a model for the current speed.
 *
 * `speedKmh` is the provider's recorded speed; `dt` advances the stride phase.
 * The gait is procedural -- limb angles are a function of phase and amplitude --
 * so it conveys whether a player is standing, jogging or sprinting without
 * claiming to reproduce their actual limb motion, which the data does not
 * contain.
 */
export function poseModel(model, speedKmh, dt) {
  const data = model.userData;
  const speed = Number.isFinite(speedKmh) ? Math.max(0, speedKmh) : 0;
  const metresPerSecond = speed / 3.6;

  // Stride frequency rises with speed, roughly 1.1 strides/s walking to
  // 2.4 strides/s sprinting.
  const frequency = metresPerSecond < 0.25 ? 0 : 0.9 + metresPerSecond * 0.21;
  data.phase += dt * frequency * Math.PI * 2;

  const run = Math.min(1, metresPerSecond / 6.5);
  const swing = 0.14 + run * 0.72;
  const armSwing = 0.1 + run * 0.52;
  const phase = data.phase;
  const { joints, body } = data;

  joints.leftHip.rotation.z = Math.sin(phase) * swing;
  joints.rightHip.rotation.z = Math.sin(phase + Math.PI) * swing;
  joints.leftKnee.rotation.z = -Math.max(0, Math.sin(phase - 0.7)) * (0.28 + run * 0.95);
  joints.rightKnee.rotation.z = -Math.max(0, Math.sin(phase + Math.PI - 0.7)) * (0.28 + run * 0.95);

  // Arms counter-swing against the legs.
  joints.leftShoulder.rotation.z = Math.sin(phase + Math.PI) * armSwing;
  joints.rightShoulder.rotation.z = Math.sin(phase) * armSwing;
  joints.leftElbow.rotation.z = -(0.22 + run * 0.78);
  joints.rightElbow.rotation.z = -(0.22 + run * 0.78);

  // A standing player keeps a slight athletic bend rather than locking
  // straight, and leans forward as they accelerate.
  body.rotation.z = -run * 0.17;
  body.position.y = Math.abs(Math.sin(phase)) * run * 0.035;
}

/** Scale used when the viewer is asked to exaggerate player size. */
export const TRUE_SCALE = 1.0;

export { BODY };
