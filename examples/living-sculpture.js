// A sculpture of satin balls floating and slowly changing at the end of a long, dark room: limewash walls, a low sun
// through tall windows, traced soft shadows, bounced light and the GUI.

import * as THREE from "three/webgpu";
import {
  abs,
  cameraViewMatrix,
  clamp,
  color,
  cos,
  diffuseColor,
  dot,
  exp,
  float,
  floor,
  Fn,
  frontFacing,
  fwidth,
  hash,
  If,
  instanceIndex,
  length,
  lights,
  luminance,
  materialColor,
  max,
  min,
  mix,
  mod,
  mrt,
  mx_fractal_noise_float,
  mx_noise_float,
  mx_noise_vec3,
  normalViewGeometry,
  normalWorld,
  normalWorldGeometry,
  output,
  packNormalToRGB,
  pass,
  positionGeometry,
  positionLocal,
  positionWorld,
  property,
  renderOutput,
  rtt,
  sample,
  sin,
  smoothstep,
  sRGBTransferEOTF,
  sRGBTransferOETF,
  step,
  TBNViewMatrix,
  texture,
  uint,
  uniform,
  unpackRGBToNormal,
  uv,
  vec2,
  vec3,
  vec4,
  velocity,
} from "three/tsl";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import GUI from "lil-gui";
import Stats from "stats-gl";
import { syncUnjitteredProjection, taau } from "../rendering/taau/TAAUNode.js";
import { xeGTAO } from "../rendering/ambient-occlusion/XeGTAONode.js";
import { FastRectAreaLight } from "../rendering/area-light/FastRectAreaLight.js";
import {
  RectAreaLightShadow,
  RectAreaLightShadowHelper,
} from "../rendering/area-light/RectAreaLightShadow.js";
import { ssgi } from "../rendering/ssgi/SSGINode.js";
import { GrainsSimulation } from "../simulations/grains/GrainsSimulation.js";
import { demoTier } from "../utils/demoTier.js";
import { StatsGPUTimer } from "../utils/StatsGPUTimer.js";
import { SwishBall } from "./utils/SwishBall.js";

// The fastest a swish moves the spheres, m/s, however fast the pointer.
const SWISH_MAX_SPEED = 5;
const swishStart = new THREE.Vector3();
const swishEnd = new THREE.Vector3();
// The most steps settle() runs between waits for the GPU (the simulation's maxSteps goes up to 64).
const SETTLE_STEPS = 60;
// Random close packing: the share of the shape the spheres fill.
const PACKING = 0.6;
// The limb's points: where each wanders around, along x and y, and how thick the limb is there, before scaling; in
// sculpture sizes (the radius of a ball the spheres would fill).
const POINTS = [
  [-1.7, 0.55, 0.6],
  [-1.15, -0.2, 0.85],
  [-0.5, -0.5, 1],
  [0, 0.1, 1],
  [0.5, 0.55, 1],
  [1.15, 0.05, 0.85],
  [1.7, -0.55, 0.6],
];
// How far each point wanders along x, y and z: across and up more than towards the viewer, so the shape shows.
const REACH = [0.5, 0.7, 0.35];
// The limb's smooth joins, in sculpture sizes.
const BLEND = 0.3;
// Segments round a sphere, and how far its outline may stray from round, in output pixels: the fewest that hold it draw
// it.
const DETAILS = [8, 10, 12, 16, 20, 24];
const OUTLINE_ERROR = 0.25;
// The noise's features per sculpture size, and how fast its lumps drift along the limb.
const NOISE_SCALE = 1.3;
const LUMP_DRIFT = [0.17, 0.23, 0.11];

// A small seeded generator: the same wandering and starting fill every time.
function seededRandom(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

// Half as far past 1 as a circle's radius is past its inscribed polygon's middle.
const roundness = (segments) => 1 + (1 - Math.cos(Math.PI / segments)) / 2;

const smoothMinCPU = (a, b, k) => {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
};

const smoothMin = (a, b, k) => {
  const h = max(float(k).sub(abs(a.sub(b))), 0).div(k);
  return min(a, b).sub(h.mul(h).mul(float(k).mul(0.25)));
};

// A few hundred spheres (GrainsSimulation) held in a thick limb through points that wander at random, lumpy with a
// drifting noise. They're read back from the GPU after each fixed step and drawn between two steps.
class SphereSculpture extends THREE.InstancedMesh {
  /** How fast the shape changes: 0 holds it, 2 changes twice as fast. */
  morphSpeed = 1;
  /** How far the noise raises lumps and sinks hollows, as a share of the sculpture's size. */
  lumpiness = 0.18;
  /** The speed, m/s, the spheres outside the shape head for its surface at most. */
  pullSpeed = 2.5;
  /** That speed per metre outside the shape, below `pullSpeed`. */
  pullGain = 6;
  /** How quickly a sphere outside reaches that speed, per second. */
  pullResponse = 6;
  /** How quickly the spheres in and near the shape slow, per second. */
  holdDamping = 3;
  /** How far outside the shape, m, the damping and the noise's push reach, fading to nothing. */
  liftRange = 0.6;
  /** The slow noise's push on the mass, m/s². */
  pushStrength = 1.5;
  /** The noise's frequency, per metre: higher pushes smaller patches apart. */
  pushFrequency = 1.2;
  /** How fast the noise drifts. */
  pushSpeed = 0.15;
  /** How far from the pointer's path a swish reaches, m, fading to nothing. */
  swishRadius = 0.6;
  /** How quickly the spheres a swish reaches take up the pointer's speed, per second: 0 turns swishing off. */
  swishStrength = 60;
  /** The sculpture's centre, in world space. */
  centre = new THREE.Vector3();

  #simulation;
  /** The most segments round a sphere, up close: far off they get fewer. */
  maxDetail;
  #radius;
  #geometries = new Map(); // by segments
  #swishFrom = new THREE.Ray();
  #swishTo = new THREE.Ray();
  #swishing = false;
  #swishTime = 0; // seconds the waiting swish spans
  #uniforms;
  #size; // the radius of a ball the spheres would fill, m
  #paths; // each point's wandering: per axis, two frequencies and two phases
  #points = POINTS.map(() => new THREE.Vector4()); // from the sculpture's centre, and the limb's radius there
  #scale = 0.5; // the limb's thickness, scaled to keep the volume the spheres fill
  #morph = 0; // the shape's time: seconds × morphSpeed
  #initialCentres;
  // Read back from the GPU, oldest first, each with the step it shows: the spheres are drawn between two of them.
  #states = [];
  #pending = 0;
  #requested = -1;
  #generation = 0;
  #drawn = "";
  // Steps the drawn spheres trail the simulation: a little more than a readback takes, so the state after is there
  // to draw towards.
  #delay = 2;

  constructor({ count, radius, centre, bounds, material, detail, seed = 1 }) {
    super(undefined, material, count);
    this.frustumCulled = false; // the spheres go where the simulation takes them
    this.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.centre.copy(centre);
    this.#radius = radius;
    this.maxDetail = detail;
    this.geometry = this.#geometry(detail);

    const size = Math.cbrt((count * radius ** 3) / PACKING);
    this.#size = size;
    const random = seededRandom(seed);
    this.#paths = POINTS.map(() =>
      REACH.map(() => [
        0.35 + 0.5 * random(),
        0.35 + 0.5 * random(),
        2 * Math.PI * random(),
        2 * Math.PI * random(),
      ]),
    );
    this.#shape(0);
    this.#fit();

    const u = {
      points: this.#points.map(() => uniform(new THREE.Vector4())),
      blend: uniform(BLEND * size),
      raise: uniform(0), // lifts a shape that would reach the floor
      noiseScale: uniform(NOISE_SCALE / size),
      lumpDrift: uniform(new THREE.Vector3()),
      lumps: uniform(0),
      centre: uniform(new THREE.Vector3()),
      lift: uniform(new THREE.Vector3()), // against gravity
      pullSpeed: uniform(0),
      pullGain: uniform(0),
      pullResponse: uniform(0),
      holdDamping: uniform(0),
      liftRange: uniform(0),
      pushStrength: uniform(0),
      pushFrequency: uniform(0),
      pushSpeed: uniform(0),
      // the pointer's rays a frame apart, and 1 / the frame's seconds: 0 without a swish
      swishFrom: uniform(new THREE.Vector3()),
      swishFromDirection: uniform(new THREE.Vector3()),
      swishTo: uniform(new THREE.Vector3()),
      swishToDirection: uniform(new THREE.Vector3()),
      swishRate: uniform(0),
      swishRadius: uniform(0),
      swishStrength: uniform(0),
    };
    this.#uniforms = u;

    // A tapered tube from a to b (xyz and the radius there).
    const tube = (q, a, b) => {
      const pa = q.sub(a.xyz);
      const ba = b.xyz.sub(a.xyz);
      const t = clamp(dot(pa, ba).div(max(dot(ba, ba), 1e-8)), 0, 1);
      return length(pa.sub(ba.mul(t))).sub(mix(a.w, b.w, t));
    };
    // The limb, its tubes smoothly joined, with lumps and hollows from a noise warped by another.
    const distance = (p) => {
      const q = p
        .sub(u.centre)
        .sub(vec3(0, u.raise, 0))
        .toVar();
      const points = u.points;
      let d = tube(q, points[0], points[1]);
      for (let k = 1; k < points.length - 1; k++)
        d = smoothMin(d, tube(q, points[k], points[k + 1]), u.blend);
      const s = q.mul(u.noiseScale).toVar();
      const warped = s
        .add(u.lumpDrift)
        .add(mx_noise_vec3(s.mul(0.5).add(13.1)).mul(0.6))
        .toVar();
      const lumps = mx_noise_float(warped).add(
        mx_noise_float(warped.mul(2.2)).mul(0.35),
      );
      return d.sub(lumps.mul(u.lumps));
    };
    // The outward normal from four distances around p.
    const normalAt = (p) => {
      const e = 0.03 * size;
      const corners = [
        [1, -1, -1],
        [-1, -1, 1],
        [-1, 1, -1],
        [1, 1, 1],
      ];
      let n = vec3(0);
      for (const k of corners)
        n = n.add(vec3(...k).mul(distance(p.add(vec3(...k).mul(e)))));
      return n.div(max(length(n), 1e-6));
    };

    // The spheres float; near the shape their motion is damped and the noise pushes them; outside it they head for
    // its surface at a speed that grows with the distance, up to pullSpeed.
    const force = Fn(([p, v, time]) => {
      const result = vec3(u.lift).toVar();
      // how far the sphere's body, half a radius in from its centre, is outside the shape
      const d = distance(p)
        .add(radius * 0.5)
        .toVar();
      const near = smoothstep(u.liftRange, 0, d).toVar();
      result.subAssign(v.mul(u.holdDamping.mul(near)));
      If(d.greaterThan(0), () => {
        const toward = normalAt(p).mul(
          min(d.mul(u.pullGain), u.pullSpeed).negate(),
        );
        result.addAssign(toward.sub(v).mul(u.pullResponse));
      });
      const push = mx_noise_vec3(
        p.mul(u.pushFrequency).add(vec3(time.mul(u.pushSpeed), 0, 0)),
      );
      result.addAssign(push.mul(u.pushStrength.mul(near)));
      // a swish: the spheres near the stretch the pointer swept this frame, at their depth, speed up to its speed
      // there, along it
      If(u.swishRate.greaterThan(0), () => {
        const along = max(dot(p.sub(u.swishTo), u.swishToDirection), 0);
        const start = u.swishFrom.add(u.swishFromDirection.mul(along)).toVar();
        const path = u.swishTo
          .add(u.swishToDirection.mul(along))
          .sub(start)
          .toVar();
        const share = clamp(
          dot(p.sub(start), path).div(max(dot(path, path), 1e-9)),
          0,
          1,
        );
        const gap = length(p.sub(start.add(path.mul(share))));
        const speed = length(path).mul(u.swishRate).toVar();
        const heading = path.div(max(length(path), 1e-6));
        const lacking = max(
          min(speed, SWISH_MAX_SPEED).sub(dot(v, heading)),
          0,
        );
        const reach = float(1).sub(smoothstep(0, u.swishRadius, gap));
        result.addAssign(heading.mul(lacking.mul(u.swishStrength).mul(reach)));
      });
      return result;
    });

    this.#initialCentres = this.#startingCentres(
      count,
      radius,
      bounds.min.y,
      random,
    );
    const centres = new Float32Array(count * 3);
    for (let i = 0; i < count; i++)
      centres.set(this.#initialCentres.subarray(i * 4, i * 4 + 3), i * 3);
    this.#simulation = new GrainsSimulation(
      new THREE.BufferAttribute(centres, 3),
      {
        radius,
        bounds,
        force: (p, v, id, state, time) => force(p, v, time),
      },
    );
    this.#simulation.substeps = 3;
    this.#simulation.damping = 0.3;
    this.#simulation.stacking = 6;
    this.#states.push({ step: 0, centres: this.#initialCentres });
    this.#writeMatrices(this.#initialCentres);
  }

  /**
   * Gives the spheres as many segments as the nearest one needs to look round through `camera` on an output `height`
   * pixels tall.
   */
  fitDetail(camera, height) {
    const m = this.instanceMatrix.array;
    const { x, y, z } = camera.position;
    let nearest = Infinity;
    for (let o = 12; o < m.length; o += 16)
      nearest = Math.min(
        nearest,
        (m[o] - x) ** 2 + (m[o + 1] - y) ** 2 + (m[o + 2] - z) ** 2,
      );
    const distance = Math.max(Math.sqrt(nearest) - this.#radius, camera.near);
    const pixels =
      (this.#radius * camera.projectionMatrix.elements[5] * height) /
      (2 * distance);
    const detail = DETAILS.find(
      (n) => pixels * (roundness(n) - 1) <= OUTLINE_ERROR,
    );
    this.geometry = this.#geometry(
      Math.min(detail ?? this.maxDetail, this.maxDetail),
    );
  }

  // A sphere of `detail` segments, a little larger, so its outline strays from round as far out as in.
  #geometry(detail) {
    let geometry = this.#geometries.get(detail);
    if (!geometry) {
      geometry = new THREE.SphereGeometry(
        this.#radius * roundness(detail),
        detail,
        Math.max(3, Math.round(detail / 2)),
      );
      this.#geometries.set(detail, geometry);
    }
    return geometry;
  }

  /** Every sphere's radius, m. */
  get radius() {
    return this.#radius;
  }

  /** The GrainsSimulation moving the spheres: its settings are live. */
  get simulation() {
    return this.#simulation;
  }

  /** The walls, the simulation's: min.y is the floor. */
  get bounds() {
    return this.#simulation.bounds;
  }

  /**
   * Swishes the spheres along the pointer's path at the next update(): `from` and `to` are its rays a frame apart,
   * both from this frame's camera, so turning the camera doesn't swish. The spheres within `swishRadius` of the stretch
   * between them speed up to the pointer's speed at their depth, then the shape gathers them back.
   */
  swish(from, to) {
    // one no step has taken yet goes on from where it began
    if (!this.#swishing) {
      this.#swishFrom.copy(from);
      this.#swishTime = 0;
    }
    this.#swishTo.copy(to);
    this.#swishing = true;
    return this;
  }

  /** The speed, m/s, the last update's swish pushed the spheres `distance` m along the pointer's ray to: 0 without one. */
  swishSpeed(distance) {
    const path = this.#swishFrom
      .at(distance, swishStart)
      .distanceTo(this.#swishTo.at(distance, swishEnd));
    return Math.min(path * this.#uniforms.swishRate.value, SWISH_MAX_SPEED);
  }

  /**
   * Advances the shape and the spheres by `delta` seconds, the spheres in the simulation's fixed steps, and draws the
   * spheres between the two steps read back around a moment just behind them.
   */
  update(renderer, delta) {
    const simulation = this.#simulation;
    this.#morph += Math.max(delta, 0) * simulation.timeScale * this.morphSpeed;
    this.#setUniforms(delta);
    const { steps } = simulation;
    simulation.update(renderer, delta);
    // a swish waits for an update that steps
    if (simulation.steps !== steps || !(delta > 0)) this.#swishing = false;
    if (simulation.steps !== this.#requested)
      this.#readBack(renderer, simulation.steps);
    // how far the newest spheres read back trail the simulation, now: the delay follows its peaks, rising quickly
    // and easing down slowly
    const now = simulation.steps + simulation.alpha;
    const behind = Math.min(now - this.#states.at(-1).step + 0.25, 8);
    this.#delay +=
      (behind - this.#delay) * (behind > this.#delay ? 0.5 : 0.005);
    this.#draw(now - this.#delay);
    return this;
  }

  /**
   * Runs the spheres `seconds` on with the shape held as it is, so they've gathered into it before the first frame:
   * await it while the page loads. A simulated second takes a few milliseconds on the GPU; the page stays responsive
   * between them.
   * @returns {Promise<this>}
   */
  async settle(renderer, seconds) {
    const simulation = this.#simulation;
    this.#swishing = false;
    this.#setUniforms(0);
    const { maxSteps, timeStep } = simulation;
    const target = simulation.steps + Math.round(seconds / timeStep);
    simulation.maxSteps = SETTLE_STEPS;
    let buffer;
    try {
      // at least one update, which writes the spheres to read back; each read waits for the GPU to finish the steps
      do {
        simulation.update(
          renderer,
          Math.min(target - simulation.steps, SETTLE_STEPS) * timeStep,
        );
        buffer = await renderer.getArrayBufferAsync(simulation.spheresById);
      } while (simulation.steps < target);
    } finally {
      simulation.maxSteps = maxSteps;
    }
    // drawn from the settled spheres alone
    const centres = new Float32Array(buffer);
    this.#generation++;
    this.#requested = simulation.steps;
    this.#states = [{ step: simulation.steps, centres }];
    this.#drawn = "";
    this.#writeMatrices(centres);
    return this;
  }

  // The shape at its time and the settings and the swish, for the next steps.
  #setUniforms(delta) {
    const u = this.#uniforms;
    const simulation = this.#simulation;
    const size = this.#size;
    this.#shape(this.#morph);
    this.#fit();
    const lumps = this.lumpiness * size;
    this.#points.forEach((point, k) =>
      u.points[k].value.set(point.x, point.y, point.z, point.w * this.#scale),
    );
    u.lumpDrift.value.set(...LUMP_DRIFT.map((v) => v * this.#morph));
    u.lumps.value = lumps;
    // the shape's lowest point, lumps and all, stays two sphere diameters above the floor
    const bottom = this.#bottom() - lumps;
    const floor = this.bounds.min.y + 4 * this.#radius;
    u.raise.value = Math.max(0, floor - this.centre.y - bottom);
    u.centre.value.copy(this.centre);
    u.lift.value.copy(simulation.gravity).negate();
    u.pullSpeed.value = this.pullSpeed;
    u.pullGain.value = this.pullGain;
    u.pullResponse.value = this.pullResponse;
    u.holdDamping.value = this.holdDamping;
    u.liftRange.value = this.liftRange;
    u.pushStrength.value = this.pushStrength;
    u.pushFrequency.value = this.pushFrequency;
    u.pushSpeed.value = this.pushSpeed;
    if (this.#swishing) this.#swishTime += Math.max(delta, 0);
    u.swishRate.value =
      this.#swishing && this.#swishTime > 0 ? 1 / this.#swishTime : 0;
    u.swishFrom.value.copy(this.#swishFrom.origin);
    u.swishFromDirection.value.copy(this.#swishFrom.direction);
    u.swishTo.value.copy(this.#swishTo.origin);
    u.swishToDirection.value.copy(this.#swishTo.direction);
    u.swishRadius.value = this.swishRadius;
    u.swishStrength.value = this.swishStrength;
  }

  // The limb's points at shape time t: each wanders on two slow waves per axis, never quite repeating.
  #shape(t) {
    const size = this.#size;
    this.#paths.forEach((axes, k) => {
      const [x, y, z] = axes.map(([f0, f1, p0, p1], axis) => {
        const wave =
          0.65 * Math.sin(f0 * t + p0) + 0.35 * Math.sin(f1 * t + p1);
        return ((POINTS[k][axis] ?? 0) + wave * REACH[axis]) * size;
      });
      this.#points[k].set(x, y, z, POINTS[k][2] * size);
    });
  }

  // The limb's lowest point, without the noise, from the centre.
  #bottom() {
    return Math.min(
      ...this.#points.map((point) => point.y - point.w * this.#scale),
    );
  }

  // The limb's distance, without the noise, at (x, y, z) from the centre.
  #limbDistance(x, y, z, scale) {
    let d = Infinity;
    const points = this.#points;
    for (let k = 0; k < points.length - 1; k++) {
      const a = points[k];
      const b = points[k + 1];
      const [px, py, pz] = [x - a.x, y - a.y, z - a.z];
      const [ex, ey, ez] = [b.x - a.x, b.y - a.y, b.z - a.z];
      const t = Math.min(
        1,
        Math.max(
          0,
          (px * ex + py * ey + pz * ez) /
            Math.max(ex * ex + ey * ey + ez * ez, 1e-8),
        ),
      );
      const e =
        Math.hypot(px - ex * t, py - ey * t, pz - ez * t) -
        (a.w + (b.w - a.w) * t) * scale;
      d = d === Infinity ? e : smoothMinCPU(d, e, BLEND * this.#size);
    }
    return d;
  }

  // The box round the limb at thickness `scale`, from the centre: [lo, hi].
  #extent(scale) {
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (const point of this.#points) {
      const r = point.w * scale;
      ["x", "y", "z"].forEach((axis, k) => {
        lo[k] = Math.min(lo[k], point[axis] - r);
        hi[k] = Math.max(hi[k], point[axis] + r);
      });
    }
    return [lo, hi];
  }

  // Sets the limb's thickness to the one whose volume the spheres fill: a cone section per tube and a half ball at
  // each end, overlaps left out.
  #fit() {
    const points = this.#points;
    let sides = 0;
    for (let k = 0; k < points.length - 1; k++) {
      const a = points[k];
      const b = points[k + 1];
      const length = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
      sides += (Math.PI / 3) * length * (a.w * a.w + a.w * b.w + b.w * b.w);
    }
    const ends = (2 / 3) * Math.PI * (points[0].w ** 3 + points.at(-1).w ** 3);
    const target = (4 / 3) * Math.PI * this.#size ** 3;
    // sides × scale² + ends × scale³ = target, by Newton's method from the scale before
    let scale = this.#scale;
    for (let i = 0; i < 4; i++) {
      const volume = (sides + ends * scale) * scale * scale;
      scale -= (volume - target) / ((2 * sides + 3 * ends * scale) * scale);
    }
    this.#scale = Math.min(Math.max(scale, 0.1), 2);
  }

  // `count` centres (xyz and the radius, 4 floats each) picked at random from a cubic lattice 2.05 radii apart filling
  // the limb, each nudged off it; any left over wait above it.
  #startingCentres(count, radius, floor, random) {
    const spacing = radius * 2.05;
    const [lo, hi] = this.#extent(this.#scale);
    const candidates = [];
    for (let y = lo[1]; y <= hi[1]; y += spacing) {
      for (let z = lo[2]; z <= hi[2]; z += spacing) {
        for (let x = lo[0]; x <= hi[0]; x += spacing) {
          const d = this.#limbDistance(x, y, z, this.#scale);
          if (d < radius) candidates.push([d, x, y, z]);
        }
      }
    }
    // a random share of them, each nudged most of the way to its neighbours, so they start through the whole shape in
    // no pattern and settle in moments
    for (let i = candidates.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [candidates[i], candidates[j]] = [candidates[j], candidates[i]];
    }
    const top = hi[1];
    const bottom = this.#bottom();
    const raise = Math.max(0, floor + 4 * radius - this.centre.y - bottom);
    const centres = new Float32Array(count * 4);
    const jitter = spacing * 0.8;
    for (let i = 0; i < count; i++) {
      const [, x, y, z] = candidates[i % candidates.length];
      const above =
        i >= candidates.length
          ? top + spacing * Math.floor(i / candidates.length)
          : 0;
      centres[i * 4] = this.centre.x + x + (random() - 0.5) * jitter;
      centres[i * 4 + 1] =
        this.centre.y + raise + y + above + (random() - 0.5) * jitter;
      centres[i * 4 + 2] = this.centre.z + z + (random() - 0.5) * jitter;
      centres[i * 4 + 3] = radius;
    }
    return centres;
  }

  // Asks for the spheres in starting order as they are after `step`; they arrive in order, a frame or two later.
  #readBack(renderer, step) {
    if (this.#pending >= 4) return;
    this.#pending++;
    this.#requested = step;
    const generation = this.#generation;
    renderer
      .getArrayBufferAsync(this.#simulation.spheresById)
      .then((buffer) => {
        if (generation !== this.#generation) return;
        this.#states.push({ step, centres: new Float32Array(buffer) });
        if (this.#states.length > 8) this.#states.shift();
      })
      .finally(() => {
        this.#pending--;
      });
  }

  // Draws the spheres at `step` (fractional): between the states read back on either side, or the nearest.
  #draw(step) {
    const states = this.#states;
    let k = states.length - 1;
    while (k > 0 && states[k].step > step) k--;
    const a = states[k];
    const b = states[k + 1];
    const t = b
      ? Math.min(Math.max((step - a.step) / (b.step - a.step), 0), 1)
      : 0;
    const key = `${a.step} ${b?.step} ${t}`;
    if (key === this.#drawn) return;
    this.#drawn = key;
    // states older than the one drawn from are done with
    if (k > 0) states.splice(0, k);
    this.#writeMatrices(a.centres, b?.centres, t);
  }

  #writeMatrices(from, to = from, t = 0) {
    const m = this.instanceMatrix.array;
    for (let i = 0; i < this.count; i++) {
      const o = i * 16;
      const c = i * 4;
      m.fill(0, o, o + 16);
      m[o] = m[o + 5] = m[o + 10] = m[o + 15] = 1;
      m[o + 12] = from[c] + (to[c] - from[c]) * t;
      m[o + 13] = from[c + 1] + (to[c + 1] - from[c + 1]) * t;
      m[o + 14] = from[c + 2] + (to[c + 2] - from[c + 2]) * t;
    }
    this.instanceMatrix.needsUpdate = true;
  }
}

// ---- The room ----

const loading = document.querySelector("loading-screen");

const params = {
  debug: false, // P or ?debug: the GUI, stats-gl and the pointer's reach
  shadow: true,
  width: 1.6, // the softbox's sides, in metres: larger is softer, at the same power
  height: 1.6,
  power: 2800, // intensity × area
  // The softbox's place, in metres, outside the windows and high, and the point it faces, low by the opening:
  // its light falls in through the windows across the floor and the sculpture
  position: { x: -9.27, y: 5.05, z: 0.5 },
  target: { x: 0, y: 0.95, z: 6.5 },
  fill: 0.45, // the room's own dim light
  bounce: true, // the softbox's light bounced in screen space, by SSGI
  bounceIntensity: 20,
  bounceReach: 14, // on screen, not in metres: × about 2.4% of the scene's width
  swing: false, // the softbox travels along outside the windows, as the sun crosses
  motion: 1, // how fast the sculpture moves and changes
  // the sculpture's place, in metres
  sculpturePosition: { x: 0, y: 0, z: 5 }, // it rises on its own to keep clear of the floor
  roomWidth: 8.4, // the end's, in metres, from its windows to its right wall
  hallWidth: 4.8,
  view: "beauty",
  boxes: false,
  lightSamples: 4,
  motionLightSamples: 16, // under moving casters, whose shadows keep little history
  maxCasterBoxes: 4,
  shadowMapLayers: 2, // 2 keeps casters hidden behind others casting
  casterThickness: "backFaces", // each caster as thick as it is, not 20 cm
  resolutionScale: 0.25, // the shadow's
  accumulation: true,
  denoise: true, // the mask's blur
  exposure: 0.5,
  fov: 35,
  // What the frame costs (the Performance folder): the bounced light's and the ambient occlusion's resolution
  // (× the scene pass), the directions each searches round a pixel and its steps along each, the bounced light's
  // smoothing passes, the shadow map's size and the segments round each ball
  bounceResolution: 0.5,
  bounceDirections: 3,
  bounceSteps: 8,
  bounceSmoothing: 5,
  aoResolution: 0.5,
  aoDirections: 2,
  aoSteps: 3,
  mapSize: 512, // the sculpture's
  stillMapSize: 2048, // the walls'
  ballSegments: 24,
  // The scene's pixels per CSS pixel, which TAAU upscales to the output's
  renderPixelRatio: 1,
};
// On phones and weak GPUs (utils/demoTier.js): half the resolution for the bounced light, the ambient occlusion and
// the shadow, shadow maps of one layer and a smaller one for the walls, plainer balls, and half the simulation's
// steps, which the balls are drawn between.
const LOW = {
  bounceResolution: 0.25,
  bounceDirections: 2,
  bounceSteps: 6,
  bounceSmoothing: 3,
  aoResolution: 0.25,
  aoDirections: 1,
  resolutionScale: 0.25,
  stillMapSize: 1024,
  shadowMapLayers: 1,
  casterThickness: "rayBias",
  ballSegments: 10,
};
params.debug = ["", "1", "true"].includes(
  new URLSearchParams(location.search).get("debug"),
);

const MAX_PIXEL_RATIO = 2; // the output's pixels per CSS pixel at most
const renderer = new THREE.WebGPURenderer({ antialias: false }); // TAAU anti-aliases
renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = params.exposure;
document.body.appendChild(renderer.domElement);
await renderer.init();

const tier = await demoTier(renderer);
if (tier === "Low") Object.assign(params, LOW);
// The sculpture's, simulated while the page loads: a moment on a phone, enough as the spheres start in the shape.
const SETTLE_SECONDS = tier === "Low" ? 0.25 : 2;

const timestamps = renderer.hasFeature("timestamp-query");
// the sculpture's simulation shows as compute
const stats = new Stats({
  trackGPU: timestamps,
  trackCPT: timestamps,
  samplesLog: 3600,
});
// A 60 FPS first reading starts the FPS graph's scale at 0–60.
stats.averageFps.logs.push(60);
document.body.appendChild(stats.dom);
stats.init(renderer);
const gpuTimer = new StatsGPUTimer(renderer);

const scene = new THREE.Scene();

// ---- The room's measures, in metres: the back wall's face is z = 0, the floor y = 0, x = 0 down the middle ----

// A long hall opens at its far end into a wider, taller end, whose left wall is nearly all windows, where the
// light comes in: from the hall the end shows through the opening as through a doorway, the windows out of sight
// round its corner.
const HALL = { width: params.hallWidth, height: 4.2 };
const END = { width: params.roomWidth, height: 4.5, depth: 7 }; // the hall's opening at z = depth
const LENGTH = 25; // from the back wall to the hall's end wall
const WALL = 0.3; // the walls' and ceilings' thickness
// Three tall windows through the end's left wall, side by side from `from` to `to` along it, `post` apart: each
// one's width, and where each starts.
const WINDOW = {
  from: 0.25,
  to: 6.75,
  sill: 0.2,
  head: 4,
  count: 3,
  post: 0.3,
};
const PANE =
  (WINDOW.to - WINDOW.from - (WINDOW.count - 1) * WINDOW.post) / WINDOW.count;
const PANES = Array.from(
  { length: WINDOW.count },
  (_, i) => WINDOW.from + i * (PANE + WINDOW.post),
);
const SUBJECT = new THREE.Vector3().copy(params.sculpturePosition);
const LOOK = new THREE.Vector3(0, 1.45, 3.5); // where the camera looks: the middle of the end
const VIEW = new THREE.Vector3(0, 1.22, 16.81); // the camera's place

const aspect = window.innerWidth / window.innerHeight;
const camera = new THREE.PerspectiveCamera(params.fov, aspect, 0.05, 300);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(LOOK);
controls.enableDamping = true;
controls.minDistance = 1.3;
controls.maxDistance = LENGTH;
// Inside the room: the camera and its target held MARGIN clear of every surface, in the end's box or the hall's,
// whichever is nearer.
const MARGIN = 0.3;
const inside = [new THREE.Box3(), new THREE.Box3()];
function fitInside() {
  const [end, hall] = [END.width / 2 - MARGIN, HALL.width / 2 - MARGIN];
  inside[0].min.set(-end, MARGIN, MARGIN);
  inside[0].max.set(end, END.height - MARGIN, END.depth - MARGIN);
  inside[1].min.set(-hall, MARGIN, END.depth - MARGIN);
  inside[1].max.set(hall, HALL.height - MARGIN, LENGTH - MARGIN);
}
fitInside();
const nearest = [new THREE.Vector3(), new THREE.Vector3()];
const keepInside = (point) => {
  const [a, b] = inside.map((box, i) => box.clampPoint(point, nearest[i]));
  return point.copy(
    a.distanceToSquared(point) <= b.distanceToSquared(point) ? a : b,
  );
};

// Down the hall, the hall's sides framing the end; a screen narrower than 16:10 stands farther back on the same
// line to keep as much of the end in view, never past 2 m from the hall's end wall.
const back = THREE.MathUtils.clamp(
  1.6 / aspect,
  1,
  (LENGTH - 2 - LOOK.z) / (VIEW.z - LOOK.z),
);
camera.position.copy(VIEW).sub(LOOK).multiplyScalar(back).add(LOOK);
controls.update();

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---- The surfaces: plaster walls and ceilings, a concrete floor, uv in metres on every face ----

// ---- Noise that wraps round a tile: lattice cells hashed modulo the tile's count of them ----

// One step of a permuted congruential generator, on a uint.
const permute = (value) => {
  const state = value.mul(747796405).add(2891336453);
  const word = state
    .shiftRight(state.shiftRight(28).add(4))
    .bitXor(state)
    .mul(277803737);
  return word.shiftRight(22).bitXor(word);
};
// A lattice cell's random bits, its coordinates under 4096, `salt` the seed's own bits.
const cellBits = (cell, salt) =>
  permute(uint(cell.x).add(uint(cell.y).mul(4096)).add(salt));
// Two numbers in [0, 1) from random bits' halves, and one from all of them.
const halves = (bits) =>
  vec2(bits.bitAnd(65535).toFloat(), bits.shiftRight(16).toFloat()).mul(
    1 / 65536,
  );
const unit = (bits) => bits.toFloat().mul(1 / 2 ** 32);

// Gradient noise at p, in lattice cells, repeating every `period` cells: about −1 to 1.
const tiledNoise = Fn(([p, period, seed]) => {
  const salt = permute(uint(seed)).toVar();
  const cell = floor(p);
  const f = p.sub(cell);
  const fade = f
    .mul(f)
    .mul(f)
    .mul(f.mul(f.mul(6).sub(15)).add(10));
  const corner = (x, y) => {
    const gradient = halves(cellBits(mod(cell.add(vec2(x, y)), period), salt))
      .mul(2)
      .sub(1);
    return gradient.dot(f.sub(vec2(x, y)));
  };
  const bottom = mix(corner(0, 0), corner(1, 0), fade.x);
  const top = mix(corner(0, 1), corner(1, 1), fade.x);
  return mix(bottom, top, fade.y).mul(1.7);
}).setLayout({
  name: "tiledNoise",
  type: "float",
  inputs: [
    { name: "p", type: "vec2" },
    { name: "period", type: "vec2" },
    { name: "seed", type: "float" },
  ],
});

// The point nearest p of one jittered point per cell, repeating every `period` cells: its distance, in cells, and
// its cell's random number.
const tiledCells = Fn(([p, period, seed]) => {
  const salt = permute(uint(seed)).toVar();
  const cell = floor(p);
  const f = p.sub(cell);
  const nearest = vec2(8, 0).toVar();
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const bits = cellBits(
        mod(cell.add(vec2(x, y)).add(period), period),
        salt,
      ).toVar();
      const distance = vec2(x, y).add(halves(bits)).sub(f).length();
      If(distance.lessThan(nearest.x), () => {
        nearest.assign(vec2(distance, unit(permute(bits))));
      });
    }
  }
  return nearest;
}).setLayout({
  name: "tiledCells",
  type: "vec2",
  inputs: [
    { name: "p", type: "vec2" },
    { name: "period", type: "vec2" },
    { name: "seed", type: "float" },
  ],
});

// Overlapping strokes, one per cell, repeating every `period` cells, laid in random order: ellipses up to `radii`
// cells across (x along each one's random direction, y across it). For the topmost stroke over p: how far out
// from its centre p lies, 0 to 1 at its rim (2 where no stroke covers p), its random number, and p in its frame,
// in cells.
const tiledStrokes = Fn(([p, period, seed, radii]) => {
  const salt = permute(uint(seed)).toVar();
  const cell = floor(p);
  const f = p.sub(cell);
  const top = vec4(2, -1, 0, 0).toVar();
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const bits = cellBits(
        mod(cell.add(vec2(x, y)).add(period), period),
        salt,
      ).toVar();
      const more = permute(bits).toVar();
      const centre = vec2(x, y).add(halves(bits).mul(0.5).add(0.25));
      const angle = more
        .bitAnd(1023)
        .toFloat()
        .mul(Math.PI / 1024);
      const size = more
        .shiftRight(10)
        .bitAnd(1023)
        .toFloat()
        .mul(0.3 / 1024)
        .add(0.7);
      const order = more
        .shiftRight(20)
        .toFloat()
        .mul(1 / 4096);
      const d = f.sub(centre);
      const [c, s] = [cos(angle), sin(angle)];
      const local = vec2(
        d.x.mul(c).add(d.y.mul(s)),
        d.y.mul(c).sub(d.x.mul(s)),
      );
      const reach = local.div(radii.mul(size)).length();
      If(reach.lessThan(1).and(order.greaterThan(top.y)), () => {
        top.assign(vec4(reach, order, local));
      });
    }
  }
  return top;
}).setLayout({
  name: "tiledStrokes",
  type: "vec4",
  inputs: [
    { name: "p", type: "vec2" },
    { name: "period", type: "vec2" },
    { name: "seed", type: "float" },
    { name: "radii", type: "vec2" },
  ],
});

// 1 up to `from`, 0 from `to`.
const fall = (from, to, x) => smoothstep(from, to, x).oneMinus();

// The lesser of a and b, rounded over `k`.
const softMin = (a, b, k) => {
  const h = b.sub(a).div(k).mul(0.5).add(0.5).saturate();
  return mix(b, a, h).sub(h.mul(h.oneMinus()).mul(k));
};

// Noises over a tile `tile` metres square, features about `size` metres across, each layer its own `seed` plus
// `variant` × 1000.
function tiled(tile, variant) {
  const cells = (size) => Math.max(1, Math.round(tile / size));
  const at = (size) => uv().mul(cells(size));
  const period = (size) => vec2(cells(size));
  const salted = (seed) => seed + variant * 1000;
  return {
    noise: (size, seed) => tiledNoise(at(size), period(size), salted(seed)),
    // octaves halving in size, each `gain` × as strong, their lattice pushed by `warp` cells of the first
    fractal: (size, seed, octaves, gain = 0.5, warp = vec2(0)) => {
      let sum = float(0);
      for (let i = 0, strength = 1; i < octaves; i++, strength *= gain) {
        const n = cells(size) * 2 ** i;
        sum = sum.add(
          tiledNoise(
            uv()
              .mul(n)
              .add(warp.mul(2 ** i)),
            vec2(n),
            salted(seed + i),
          ).mul(strength),
        );
      }
      return sum;
    },
    points: (size, seed) => tiledCells(at(size), period(size), salted(seed)),
    // overlapping strokes, their outlines wobbling by up to `wobble` cells
    strokes: (size, seed, radii, wobble = 0) => {
      const warp = (s) => tiledNoise(at(size / 2), period(size / 2), salted(s));
      const shift = vec2(warp(seed + 7), warp(seed + 8)).mul(wobble);
      return tiledStrokes(
        at(size).add(shift),
        period(size),
        salted(seed),
        vec2(...radii),
      );
    },
  };
}

// ---- The bakes ----

// The steepest slope the relief holds: soft relief only, stored finely.
const MAX_SLOPE = 0.25;
// The broad bake: 16 m square, 3 cm texels.
const BROAD = { extent: 16, size: 512 };

// A colour with alpha, in sRGB, the colour space of 8 bits a channel.
const encode = (color) => vec4(sRGBTransferOETF(color.rgb), color.a);

// A repeating, mipmapped target `n` texels square.
function bakeTarget(n, options) {
  const target = new THREE.RenderTarget(n, n, {
    depthBuffer: false,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    anisotropy: 8,
    ...options,
  });
  target.texture.wrapS = target.texture.wrapT = THREE.RepeatWrapping;
  return target;
}

// Bakes a tile `tile` metres square once, at `size` texels a side, into two repeating, mipmapped targets: its
// colour with its roughness in alpha (at `colorSize`), and its relief (at `reliefSize`): the slopes along x and y
// in red and green, its occlusion in blue and `reliefAlpha(fields)` in alpha. `fields` is a vec4 node over the
// tile's uv: its height in millimetres first, then what `surface(fields, hollow)` turns into the colour and
// roughness. `hollow` is how steeply a point lies below its surroundings within `cavity` metres, the depth over
// the distance; the occlusion falls by `occlusion` × hollow. Then bakes `broad`, a vec4 node in [0, 1] over the
// broad bake's uv.
async function bake(renderer, options) {
  const {
    tile,
    size,
    colorSize,
    reliefSize,
    fields,
    surface,
    reliefAlpha,
    cavity,
    occlusion,
    broad,
  } = options;
  const scratch = new THREE.RenderTarget(size, size, {
    depthBuffer: false,
    type: THREE.HalfFloatType,
  });
  scratch.texture.wrapS = scratch.texture.wrapT = THREE.RepeatWrapping;

  // The fields `dx`, `dy` metres away.
  const at = (dx, dy) =>
    texture(scratch.texture, uv().add(vec2(dx / tile, dy / tile)));
  const here = at(0, 0);
  let around = float(0);
  for (let i = 0; i < 16; i++) {
    const angle = ((i % 8) / 8) * 2 * Math.PI + (i < 8 ? 0 : Math.PI / 8); // two rings of eight
    const reach = cavity * (i < 8 ? 0.4 : 1);
    around = around.add(at(Math.cos(angle) * reach, Math.sin(angle) * reach).r);
  }
  const hollow = around
    .div(16)
    .sub(here.r)
    .div(cavity * 1000)
    .max(0);
  // The slopes across one relief texel either side, the height in millimetres.
  const step = tile / reliefSize;
  const slope = vec2(
    at(step, 0).r.sub(at(-step, 0).r),
    at(0, step).r.sub(at(0, -step).r),
  ).div(2 * step * 1000);
  const encoded = slope.div(MAX_SLOPE).clamp(-1, 1).mul(0.5).add(0.5);

  // The colour stays sRGB-encoded, but in a target of the same format as the others, so that they compile
  // together.
  const color = bakeTarget(colorSize);
  const relief = bakeTarget(reliefSize);
  const broadTarget = bakeTarget(BROAD.size);
  const pass = (target, node) => {
    const quad = new THREE.QuadMesh(
      new THREE.MeshBasicNodeMaterial({ fragmentNode: node }),
    );
    return { target, quad };
  };
  const passes = [
    pass(scratch, fields),
    pass(color, encode(surface(here, hollow))),
    pass(
      relief,
      vec4(encoded, hollow.mul(occlusion).oneMinus().max(0), reliefAlpha(here)),
    ),
    pass(broadTarget, broad),
  ];
  await run(renderer, passes, () => scratch.dispose());
  const bytes =
    ((colorSize ** 2 + reliefSize ** 2 + BROAD.size ** 2) * 4 * 4) / 3; // 8 bits a channel, mipmaps
  return {
    color: color.texture,
    relief: relief.texture,
    broad: broadTarget.texture,
    bytes,
  };
}

// Renders each pass's quad into its target, in order, then calls `after`. Shaders compile first, all at once, a
// target format at a time, and with the passes of every bake asked for in the same task: compiled together they
// take a third of the time.
const batches = new WeakMap(); // the batch still gathering passes, by renderer
let previous = Promise.resolve();
function run(renderer, passes, after) {
  let batch = batches.get(renderer);
  if (!batch) {
    batch = { jobs: [] };
    batches.set(renderer, batch);
    batch.done = previous.then(() => {
      batches.delete(renderer);
      return compileAndRender(renderer, batch.jobs);
    });
    previous = batch.done.catch(() => {});
  }
  batch.jobs.push({ passes, after });
  return batch.done;
}

async function compileAndRender(renderer, jobs) {
  const before = renderer.getRenderTarget();
  const all = jobs.flatMap(({ passes }) => passes);
  const byFormat = Map.groupBy(
    all,
    ({ target }) => `${target.texture.type} ${target.texture.colorSpace}`,
  );
  for (const passes of byFormat.values()) {
    const quads = new THREE.Group(); // not a scene, as when a quad renders alone
    quads.add(...passes.map(({ quad }) => quad));
    renderer.setRenderTarget(passes[0].target);
    // compileAsync takes the depth buffer from the renderer, render() from the target
    const depth = renderer.depth;
    renderer.depth = false;
    const compiling = renderer.compileAsync(quads, passes[0].quad.camera);
    renderer.depth = depth;
    await compiling;
    quads.clear();
  }
  for (const { passes, after } of jobs) {
    for (const { target, quad } of passes) {
      renderer.setRenderTarget(target);
      renderer.render(quad, quad.camera); // not quad.render(), which swaps in a vertex shader of its own
      quad.material.dispose();
    }
    after?.();
  }
  renderer.setRenderTarget(before);
}

// The bakes at a surface: the tile by its uv in metres; the broad bake square on to the face's main axis, each
// face shifted by how far along that axis it lies, so that no two faces of a room read the same part. Its colour,
// roughness, occlusion, relief alpha and broad fields, and its normal in view space.
function sampleBakes(maps, tile) {
  const st = uv().div(tile);
  const surface = texture(maps.color, st);
  const decoded = sRGBTransferEOTF(surface.rgb);
  const relief = texture(maps.relief, st);
  const slope = relief.rg.mul(2).sub(1).mul(MAX_SLOPE);
  const p = positionWorld;
  const facing = normalWorldGeometry.abs();
  const floorOrCeiling = vec2(p.x, p.z).add(vec2(1.7, 2.9).mul(p.y));
  const alongX = vec2(p.z, p.y).add(vec2(2.3, 1.3).mul(p.x));
  const alongZ = vec2(p.x, p.y).add(vec2(1.1, 0.6).mul(p.z));
  const upright = facing.x.greaterThan(facing.z).select(alongX, alongZ);
  const across = facing.y
    .greaterThan(facing.x.max(facing.z))
    .select(floorOrCeiling, upright);
  return {
    color: decoded,
    roughness: surface.a,
    occlusion: relief.b,
    extra: relief.a,
    broad: texture(maps.broad, across.div(BROAD.extent)),
    normal: TBNViewMatrix.mul(vec3(slope.negate(), 1)).normalize(),
  };
}

// ---- Plaster ----

// Limewashed plaster: a near-even greige brushed on in thin coats that dry cloudy, in patches a few centimetres
// to half a metre across, the thick ones darker and glossier, the thin ones paler and chalkier; fine scratches
// and specks; under the wash, a gentle waviness and a fine stipple that a raking light picks out. `tile` metres
// repeat seamlessly, at `resolution` texels a side for the relief and half that for the colour; `relief` scales
// its depth, `mottling` its clouds and patches; `variant` picks another pattern.
async function createPlaster(
  renderer,
  {
    color = "#c3b7ac",
    roughness = 0.7,
    tile = 3,
    resolution = 2048,
    relief = 1,
    mottling = 1,
    variant = 0,
  } = {},
) {
  const n = tiled(tile, variant);

  // The wash's clouds, a decimetre down to a couple of centimetres, and how thickly it lies: ragged blotches up
  // to a few decimetres across, cut into patches where the material samples them.
  const drift = vec2(n.noise(0.4, 1), n.noise(0.4, 2)).mul(0.3);
  const cloud = n.fractal(0.1, 3, 3, 0.55, drift);
  const coat = n.fractal(0.3, 5, 5, 0.55, drift);
  // Scratches: long, thin and curving, here and there; specks.
  const scratch = n.strokes(0.25, 7, [1.2, 0.006], 0.35);
  const scratches = fall(0.3, 1, scratch.x).mul(
    smoothstep(0.55, 0.8, scratch.y),
  );
  const dots = n.points(0.03, 11);
  const specks = fall(0.06, 0.12, dots.x).mul(smoothstep(0.9, 0.97, dots.y));

  // Trowel sweeps 15 to 30 cm long: flattened inside, a faint ridge pushed up along the rim, uneven along it.
  const sweep = n.strokes(0.22, 21, [1.2, 0.65], 0.25);
  const inside = fall(0.8, 1, sweep.x).mul(sweep.y.mul(0.5).add(0.5));
  const rim = exp(sweep.x.sub(0.96).div(0.035).pow(2).negate()).mul(
    n.noise(0.06, 22).mul(0.6).add(0.6).max(0),
  );
  // Lumps and stipple, flatter inside a sweep.
  const flatten = inside.mul(0.5).add(0.4);
  const lumps = n.fractal(0.05, 25, 3, 0.55);
  const knocked = mix(lumps, softMin(lumps, float(0.12), 0.25), flatten);
  const stipple = n.fractal(0.012, 30, 3, 0.6);
  const peaks = mix(stipple, softMin(stipple, float(0.1), 0.2), flatten);
  // Waviness across the wall, and each sweep's own tilt.
  const wave = n.fractal(0.8, 40, 3);
  const tilt = sweep.z.mul(sweep.y.sub(0.5)).mul(inside).mul(0.15);

  const height = wave
    .mul(0.8)
    .add(tilt)
    .add(knocked.mul(0.4))
    .add(peaks.mul(0.1))
    .add(cloud.mul(0.3))
    .add(rim.mul(0.06))
    .sub(scratches.mul(0.03))
    .mul(relief);
  // Tone: the clouds a few percent apart, the knocked tops a touch paler, specks darker.
  const tone = cloud
    .mul(0.05)
    .add(knocked.mul(0.015))
    .add(scratches.mul(0.03))
    .sub(specks.mul(0.08))
    .mul(mottling);
  // Roughness: the clouds, the scratches rougher, the specks glossy.
  const rough = cloud
    .mul(0.05)
    .add(scratches.mul(0.08))
    .sub(specks.mul(0.1))
    .sub(smoothstep(0, 0.2, knocked).mul(flatten).mul(0.04))
    .mul(mottling);

  // Over metres: tone in clouds of metres and of decimetres, the paler ones chalkier, warmth, and how thickly the
  // wash lies, so that its patches crowd in places and thin out in others.
  const b = tiled(BROAD.extent, variant);
  const clouds = b
    .fractal(1.5, 200, 3)
    .mul(0.35)
    .add(b.fractal(0.35, 230, 3).mul(0.65));
  const chalk = clouds.mul(0.7).add(b.fractal(0.5, 220, 3).mul(0.5));
  const warmth = b.fractal(2.5, 210, 2);
  const crowd = smoothstep(-0.3, 0.3, b.fractal(2, 240, 2));
  const broad = vec4(vec3(clouds, chalk, warmth).mul(0.5).add(0.5), crowd);

  const base = new THREE.Color(color);
  const maps = await bake(renderer, {
    tile,
    size: resolution,
    colorSize: resolution / 2,
    reliefSize: resolution,
    fields: vec4(height, tone, rough, coat),
    surface: (here, hollow) => {
      const albedo = vec3(base.r, base.g, base.b)
        .mul(here.g.add(1))
        .mul(hollow.mul(0.5).oneMinus());
      return vec4(albedo, here.b.add(roughness));
    },
    reliefAlpha: (here) => here.a.mul(0.5).add(0.5), // how thickly the wash lies
    cavity: 0.01,
    occlusion: 2,
    broad,
  });

  const s = sampleBakes(maps, tile);
  const [shade, chalky, warm] = [s.broad.r, s.broad.g, s.broad.b].map((v) =>
    v.mul(2).sub(1).mul(mottling),
  );
  // Where the wash lies thick, patches darker and glossier, crowded where the broad bake says; where thin, paler
  // and chalkier.
  const thick = smoothstep(0.85, 1, s.extra.add(s.broad.a.mul(0.33))).mul(
    mottling,
  );
  const thin = fall(0.2, 0.35, s.extra).mul(mottling);
  const patches = thick.mul(-0.08).add(thin.mul(0.04)).add(1);
  const tint = mix(vec3(1), vec3(1.02, 1, 0.97), warm);
  const material = new THREE.MeshPhysicalNodeMaterial({ name: "plaster" });
  material.colorNode = s.color
    .mul(shade.mul(0.11).add(1))
    .mul(patches)
    .mul(tint);
  material.roughnessNode = s.roughness
    .add(chalky.mul(0.06))
    .sub(thick.mul(0.08))
    .add(thin.mul(0.04))
    .clamp(0.3, 1);
  material.specularColor.setScalar(2); // lime's sheen: twice the usual reflectance face on
  material.normalNode = s.normal;
  material.aoNode = s.occlusion;
  material.userData.bakedBytes = maps.bytes;
  return material;
}

// ---- Concrete ----

// A sealed, power-trowelled concrete floor: sweeps of the trowel's blades in overlapping arcs, burnished; ripples
// left by the float; sand and grit in the paste, pinholes; darker patches and paler haze; a few hairline cracks;
// a sealer whose sheen varies. `tile` metres of fine detail repeat seamlessly, at `resolution` texels a side for
// the colour and half that for the relief; everything broader is baked over 16 m. `relief` scales its depth,
// `patches` its broad variation of tone and sheen; `variant` picks another pattern.
async function createConcrete(
  renderer,
  {
    color = "#6f6a62",
    roughness = 0.45,
    tile = 3,
    resolution = 2048,
    relief = 1,
    patches = 1,
    variant = 0,
  } = {},
) {
  const n = tiled(tile, variant);

  // Waves left by the float, and ripples swirled by the trowel.
  const wave = n.fractal(0.6, 70, 3);
  const swirl = vec2(n.noise(0.3, 76), n.noise(0.3, 77)).mul(0.5);
  const ripple = n.fractal(0.08, 75, 3, 0.5, swirl);
  // Sand in the paste, pale and dark grit of a few millimetres, pinholes.
  const sand = n.fractal(0.006, 80, 2);
  const grains = n.points(0.009, 81);
  const grain = fall(0.2, 0.38, grains.x).mul(grains.y.sub(0.5).mul(2));
  const holes = n.points(0.025, 85);
  const pore = fall(0.008, holes.y.mul(0.05).add(0.012), holes.x).mul(
    fall(0.34, 0.36, holes.y),
  );
  // Hairline cracks: where a wandering field crosses zero, a texel or so wide, in long stretches here and there.
  const wander = n.fractal(1.5, 100, 4).add(n.noise(0.03, 104).mul(0.02));
  const crack = fall(0.6, 1.6, abs(wander).div(fwidth(wander))).mul(
    smoothstep(-0.2, 0.1, n.fractal(3, 105, 2)),
  );

  const height = wave
    .mul(1)
    .add(ripple.mul(0.45))
    .add(sand.mul(0.015))
    .add(grain.abs().mul(0.02))
    .sub(pore.mul(0.1))
    .sub(crack.mul(0.05))
    .mul(relief);
  const tone = sand
    .mul(0.05)
    .add(grain.mul(0.14))
    .add(ripple.mul(0.03))
    .sub(pore.mul(0.6));
  const sheen = pore.mul(0.25).add(ripple.mul(0.03)).add(grain.abs().mul(0.05));

  // Over metres: the blades' passes, overlapping discs about a metre across, each burnished its own way; darker
  // patches where the paste cured apart, paler haze between; broad clouds; stains where the sealer pooled, darker
  // and glossier; and where the tile's cracks show.
  const b = tiled(BROAD.extent, variant);
  const sweep = b.strokes(0.5, 300, [1.25, 1.25], 0.2);
  const burnish = sweep.y.sub(0.5).mul(fall(0.9, 1, sweep.x));
  const patch = smoothstep(-0.05, 0.45, b.fractal(0.7, 310, 3));
  const haze = smoothstep(0.1, 0.5, b.fractal(0.25, 320, 3));
  const clouds = b.fractal(2.5, 330, 3);
  const stain = smoothstep(0.05, 0.5, b.fractal(1.4, 340, 3, 0.6));
  const shade = clouds
    .mul(0.07)
    .sub(stain.mul(0.08))
    .sub(patch.mul(0.05))
    .add(haze.mul(0.03));
  const gloss = burnish
    .mul(0.05)
    .sub(patch.mul(0.02))
    .add(haze.mul(0.03))
    .sub(stain.mul(0.03));
  const cracks = smoothstep(0.15, 0.4, b.fractal(2, 350, 2));
  const broad = vec4(
    shade.add(0.5),
    gloss.add(b.fractal(1.2, 360, 2).mul(0.04)).add(0.5),
    cracks,
    0,
  );

  const base = new THREE.Color(color);
  const maps = await bake(renderer, {
    tile,
    size: resolution,
    colorSize: resolution,
    reliefSize: resolution / 2,
    fields: vec4(height, tone, sheen, crack),
    surface: (here, hollow) => {
      const paste = vec3(base.r, base.g, base.b)
        .mul(here.g.add(1).max(0))
        .mul(hollow.oneMinus());
      return vec4(paste, here.b.add(roughness));
    },
    reliefAlpha: (here) => here.a.oneMinus(),
    cavity: 0.006,
    occlusion: 2,
    broad,
  });

  const s = sampleBakes(maps, tile);
  const shown = s.extra.oneMinus().mul(s.broad.b); // the crack
  const material = new THREE.MeshStandardNodeMaterial({ name: "concrete" });
  material.colorNode = s.color
    .mul(s.broad.r.sub(0.5).mul(patches).add(1))
    .mul(shown.mul(0.5).oneMinus());
  material.roughnessNode = s.roughness
    .add(s.broad.g.sub(0.5).mul(patches))
    .add(shown.mul(0.1))
    .clamp(0.2, 1);
  material.normalNode = s.normal;
  material.aoNode = s.occlusion;
  material.userData.bakedBytes = maps.bytes;
  return material;
}

// ---- The fill's light on each surface, which the ambient occlusion darkens ----

const fillLight = property("vec3", "fillLight");
class FillLightingModel extends THREE.PhysicalLightingModel {
  ambientOcclusion(builder) {
    super.ambientOcclusion(builder);
    fillLight.assign(builder.context.reflectedLight.indirectDiffuse);
  }
}
const writeFillLight = (material) => {
  material.setupLightingModel = () => new FillLightingModel();
};

// Plaster on every wall and ceiling, concrete on the floor. Baked together, so their shaders compile in one
// batch.
await loading.stage("Baking the plaster and concrete…");
const [plaster, concrete] = await Promise.all([
  createPlaster(renderer),
  createConcrete(renderer, { color: "#a89f92" }), // pale, as the sunlit strip shows
]);
// the hall's right wall, which the side's glow lights
const hallPlaster = new THREE.MeshPhysicalNodeMaterial({
  name: "hall plaster",
});
hallPlaster.specularColor.copy(plaster.specularColor);
for (const key of ["colorNode", "roughnessNode", "normalNode", "aoNode"])
  hallPlaster[key] = plaster[key];
writeFillLight(plaster);
writeFillLight(hallPlaster);
writeFillLight(concrete);

// Each face's normal and its uv's axes: on a wall across it and up it, on a floor along x and away from the hall,
// on a ceiling along x and toward it. u × v is the normal, so a normal map's tangents turn with the face.
const FACES = {
  px: [
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0],
  ],
  nx: [
    [-1, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
  ],
  py: [
    [0, 1, 0],
    [1, 0, 0],
    [0, 0, -1],
  ],
  ny: [
    [0, -1, 0],
    [1, 0, 0],
    [0, 0, 1],
  ],
  pz: [
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
  ],
  nz: [
    [0, 0, -1],
    [-1, 0, 0],
    [0, 1, 0],
  ],
};
// Gathers rectangles in world space into one mesh. A rectangle on a face spans `min` to `max`, on the face's
// plane through the side of that box its normal points to.
function surfaces() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const rect = (face, min, max) => {
    const [n, u, v] = FACES[face];
    const start = positions.length / 3;
    for (const [a, b] of [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ]) {
      const p = [0, 1, 2].map((i) =>
        (n[i] || u[i] * (2 * a - 1) || v[i] * (2 * b - 1)) > 0
          ? max[i]
          : min[i],
      );
      positions.push(...p);
      normals.push(...n);
      uvs.push(
        p[0] * u[0] + p[1] * u[1] + p[2] * u[2],
        p[0] * v[0] + p[1] * v[1] + p[2] * v[2],
      );
    }
    indices.push(start, start + 1, start + 2, start, start + 2, start + 3);
  };
  const box = (min, max) => {
    for (const face in FACES) rect(face, min, max);
  };
  const mesh = (name, material) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3),
    );
    geometry.setAttribute(
      "normal",
      new THREE.Float32BufferAttribute(normals, 3),
    );
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    const result = new THREE.Mesh(geometry, material);
    result.name = name;
    room.add(result);
    return result;
  };
  return { rect, box, mesh };
}

// ---- The room: the hall, and the end with its windows ----

// Built again as its widths change, of new meshes: the shadow takes them as new casters.
const room = new THREE.Group();
scene.add(room);
const halfWidths = { end: uniform(0), hall: uniform(0) }; // for the light's view through the gaps
function buildRoom() {
  for (const mesh of room.children) mesh.geometry.dispose();
  room.clear();
  const [hall, end] = [HALL.width / 2, END.width / 2];

  const floor = surfaces();
  floor.box([-end - WALL, -WALL, -WALL], [end + WALL, 0, LENGTH + WALL]);
  floor.mesh("floor", concrete);

  // Receivers only: nothing they could shade lies between them and the softbox.
  const walls = surfaces();
  const hallWall = surfaces(); // on the right, down to the opening's edge
  walls.box([-end, 0, -WALL], [end, END.height, 0]); // the back wall
  walls.box([end, 0, -WALL], [end + WALL, END.height, END.depth + WALL]); // the end's right wall
  for (const side of [-1, 1]) {
    // across the end, from its side walls to the hall's, and the hall's sides
    const sideWalls = side < 0 ? walls : hallWall;
    sideWalls.box(
      [side < 0 ? -end : hall, 0, END.depth],
      [side < 0 ? -hall : end, END.height, END.depth + WALL],
    );
    const x = side < 0 ? [-hall - WALL, -hall] : [hall, hall + WALL];
    sideWalls.box([x[0], 0, END.depth + WALL], [x[1], HALL.height, LENGTH]);
  }
  walls.box(
    [-hall - WALL, 0, LENGTH],
    [hall + WALL, HALL.height, LENGTH + WALL],
  ); // the hall's end wall
  // the step down from the end's ceiling to the hall's, over the opening, and the hall's ceiling
  walls.box(
    [-hall - WALL, HALL.height, END.depth],
    [hall + WALL, END.height, END.depth + WALL],
  );
  walls.box(
    [-hall - WALL, HALL.height, END.depth + WALL],
    [hall + WALL, HALL.height + WALL, LENGTH + WALL],
  );
  walls.mesh("walls", plaster);
  hallWall.mesh("hall wall", hallPlaster);

  // The shapes the light comes in past, which cast: the end's left wall with its windows, and the end's ceiling,
  // which the rays to a softbox above the roof cross.
  const wall = surfaces();
  const [outer, inner] = [-end - WALL, -end];
  const [from, to] = [-WALL, END.depth + WALL];
  const { sill, head } = WINDOW;
  // Both faces: below the windows, above them, and beside and between them.
  const strips = [from, ...PANES.map((z) => [z, z + PANE]).flat(), to];
  for (const [face, x] of [
    ["px", inner],
    ["nx", outer],
  ]) {
    wall.rect(face, [x, 0, from], [x, sill, to]);
    wall.rect(face, [x, head, from], [x, END.height, to]);
    for (let i = 0; i < strips.length; i += 2)
      wall.rect(face, [x, sill, strips[i]], [x, head, strips[i + 1]]);
  }
  // Each window's sill, head and sides.
  for (const z of PANES) {
    wall.rect("py", [outer, sill, z], [inner, sill, z + PANE]);
    wall.rect("ny", [outer, head, z], [inner, head, z + PANE]);
    wall.rect("pz", [outer, sill, z], [inner, head, z]);
    wall.rect("nz", [outer, sill, z + PANE], [inner, head, z + PANE]);
  }
  // Its top, foot and ends.
  wall.rect("py", [outer, END.height, from], [inner, END.height, to]);
  wall.rect("ny", [outer, 0, from], [inner, 0, to]);
  wall.rect("nz", [outer, 0, from], [inner, END.height, from]);
  wall.rect("pz", [outer, 0, to], [inner, END.height, to]);
  wall.mesh("window wall", plaster).castShadow = true;

  const ceiling = surfaces();
  ceiling.box(
    [-end - WALL, END.height, -WALL],
    [end + WALL, END.height + WALL, END.depth + WALL],
  );
  ceiling.mesh("end ceiling", plaster).castShadow = true;

  halfWidths.end.value = end;
  halfWidths.hall.value = hall;
}
buildRoom();

// Outside: a bright, warm haze above the horizon and sunlit ground below it, seen through the windows.
{
  const material = new THREE.MeshBasicNodeMaterial({
    name: "outside",
    side: THREE.BackSide,
  });
  const haze = mix(
    color("#d9b68a"),
    color("#f4e3c4"),
    smoothstep(-0.03, 0.25, positionLocal.normalize().y),
  );
  material.colorNode = haze.mul(5);
  const outside = new THREE.Mesh(
    new THREE.SphereGeometry(100, 32, 16),
    material,
  );
  outside.name = "outside";
  outside.position.set(-END.width / 2, 0, END.depth / 2);
  scene.add(outside);
}

// ---- The fill: the room's own dim, warm light, which XeGTAO darkens in its corners ----

// The sunlit end's glow, even through the end and fading gently down the hall away from it: the walls catch the
// most of it, the ceilings less and the floor least.
const fill = uniform(params.fill);
{
  const away = positionWorld.z.sub(END.depth).max(0).div(10); // down the hall, in 10 m steps
  const downTheHall = mix(0.25, 1, away.mul(away).add(1).reciprocal());
  const facing = mix(
    1,
    normalWorld.y.greaterThan(0).select(0.45, 0.65),
    normalWorld.y.abs(),
  );
  scene.environmentNode = color("#958358")
    .mul(downTheHall)
    .mul(facing)
    .mul(fill);
}

// ---- The light: one softbox outside the windows, high, aimed in through them, like a low sun ----

const SWING = { from: 0.5, to: 6.5 }; // the softbox's travel along outside the windows, in z

const light = new FastRectAreaLight("#ffd690", 1, params.width, params.height); // a low sun's warm white
scene.add(light);
// Its face, glowing on the side it shines from, its −z, and dark on the back.
const faceMaterial = new THREE.MeshBasicNodeMaterial({
  name: "softbox face",
  side: THREE.DoubleSide,
});
faceMaterial.colorNode = frontFacing.select(materialColor, color("#111"));
const face = new THREE.Mesh(new THREE.PlaneGeometry(), faceMaterial);
face.rotation.y = Math.PI; // facing −z
const softbox = new THREE.Group(); // placed as the light is
softbox.add(face);
scene.add(softbox);

// The softbox's centre and half sides in the world, for the walls the shadow map leaves out.
const sunCentre = uniform(new THREE.Vector3());
const sunHalfWidth = uniform(new THREE.Vector3());
const sunHalfHeight = uniform(new THREE.Vector3());
const setSunSides = () => {
  sunHalfWidth.value
    .set(params.width / 2, 0, 0)
    .applyQuaternion(light.quaternion);
  sunHalfHeight.value
    .set(0, params.height / 2, 0)
    .applyQuaternion(light.quaternion);
};

function sizeLight() {
  placeLight(); // a larger softbox may reach the window wall
  light.width = params.width;
  light.height = params.height;
  light.intensity = params.power / (params.width * params.height); // the same power, spread over the face
  face.scale.set(params.width, params.height, 1);
  faceMaterial.color.copy(light.color).multiplyScalar(light.intensity);
  setBounce();
}

const target = new THREE.Vector3();
function placeLight() {
  // Outside the window wall however wide the room, its nearest corner 5 cm clear of it.
  light.position.copy(params.position);
  light.lookAt(target.copy(params.target));
  setSunSides();
  const reach =
    Math.abs(sunHalfWidth.value.x) + Math.abs(sunHalfHeight.value.x);
  light.position.x = Math.min(
    light.position.x,
    -END.width / 2 - WALL - reach - 0.05,
  );
  light.lookAt(target);
  sunCentre.value.copy(light.position);
  softbox.position.copy(light.position);
  softbox.quaternion.copy(light.quaternion);
  setSunSides();
}

// The sunlit end throws the light back: two dim softboxes without shadows, as bright as the softbox is strong.
// One over the sunlit patch on the back wall, facing out of it, lights the end and the hall's ceiling and floor,
// and the floor mirrors it. Its lower edge stays clear of the floor: at floor level it lit a bright strip along
// the wall's foot, cut off where it ended. One along the end's sunlit left side, facing across, lights only what
// faces it in the hall: its right wall, which glows by the opening as it looks into the bright end.
const BOUNCE = {
  color: new THREE.Color("#e8c79a"),
  patch: 0.00125,
  side: 0.0014,
}; // brightness per unit of power
const patchColor = uniform(new THREE.Color());
const sideColor = uniform(new THREE.Color());
const patchGlow = new FastRectAreaLight(BOUNCE.color, 1, 5, 3);
patchGlow.colorNode = patchColor;
patchGlow.position.set(-1.5, 2.1, 0.02);
patchGlow.lookAt(-1.5, 2.1, LENGTH);
const sideGlow = new FastRectAreaLight(BOUNCE.color, 1, 4, 4);
sideGlow.colorNode = sideColor
  .mul(step(END.depth, positionWorld.z))
  .mul(normalWorldGeometry.x.negate().max(0));
sideGlow.position.set(-HALL.width / 2, 2, END.depth - 2.5);
sideGlow.lookAt(LENGTH, 2, END.depth - 2.5);
scene.add(patchGlow, sideGlow);
// Only the hall's right wall faces the side's glow: every other surface leaves it out.
const withoutSideGlow = lights([light, patchGlow]);
concrete.lightsNode = withoutSideGlow;
plaster.lightsNode = withoutSideGlow;
function setBounce() {
  patchColor.value
    .copy(BOUNCE.color)
    .multiplyScalar(BOUNCE.patch * params.power);
  sideColor.value.copy(BOUNCE.color).multiplyScalar(BOUNCE.side * params.power);
}

sizeLight();
placeLight();

// The walls the shadow map leaves out: the hall's, which reach behind the softbox, the back wall and the wall
// across the end beside the opening. A point sees the softbox through two gaps, the hall's opening and the window
// wall's plane between the back wall and the opening, only along lines that pass each edge of a gap on the gap's
// side. Each edge, with the point, spans a plane that cuts the softbox along a straight line, so the part it sees
// is the softbox cut by lines: counted over a 4 × 4 grid of the softbox's cells, each as lit as its share on the
// right side of its tightest line, out of the share above the point's own horizon, which the light's shading
// leaves out already. The shadow holds the rest (the window wall, the end's ceiling, the sculpture) on both
// sides of the opening alike, and at the opening every edge of the hall's cuts the softbox along the same line as
// the window wall's: the end and the hall meet without a line, wherever the softbox is.
const CELLS = 4;
const seenThroughGaps = Fn(() => {
  const p = positionWorld;
  const unit = { x: vec3(1, 0, 0), y: vec3(0, 1, 0), z: vec3(0, 0, 1) };
  // A line as the cells' share on its lit side, where a · L + b ≤ 0 for the softbox's points L: at a cell's
  // centre (s, r), from −1 to 1 along the softbox's width and height, the share is `at + s · along + r · up`,
  // which varies by at most CELLS / 2 over the cells. Where `off` holds, the line lights every cell.
  const cut = (a, b, off = null) => {
    const [along, up] = [a.dot(sunHalfWidth), a.dot(sunHalfHeight)];
    const scale = along
      .abs()
      .add(up.abs())
      .div(CELLS)
      .max(1e-6)
      .mul(-2)
      .reciprocal(); // over a cell's spread
    const at = a.dot(sunCentre).add(b).mul(scale).add(0.5);
    return [off ? off.select(CELLS, at) : at, along.mul(scale), up.mul(scale)];
  };
  // The edge of a gap in the plane where `axis` is `plane`, at `bound` along `k`: the gap lies below it
  // (`below` 1) or above it (−1). A line to the softbox passes on the gap's side where
  // (p_k − bound)(L_axis − p_axis) + (L_k − p_k)(plane − p_axis) has the sign of −below.
  const edge = (axis, plane, k, bound, below, off) => {
    const [d, h] = [p[k].sub(bound), p[axis].negate().add(plane)];
    const a = unit[axis].mul(d).add(unit[k].mul(h)).mul(-below);
    return cut(a, d.mul(p[axis]).add(h.mul(p[k])).mul(below), off);
  };
  const [wall, hall] = [halfWidths.end.negate(), halfWidths.hall];
  const beyondWall = p.x.lessThanEqual(wall);
  const inEnd = p.z.lessThanEqual(END.depth + 1e-4); // faces in the opening's plane stay the end's
  const lines = [
    edge("x", wall, "z", END.depth, 1, beyondWall), // the window wall's plane, short of the opening
    edge("x", wall, "z", 0, -1, beyondWall), // and past the back wall
    cut(unit.z, float(-END.depth), inEnd), // from the hall, only the softbox's part past the opening's plane
    edge("z", END.depth, "x", hall, 1, inEnd),
    edge("z", END.depth, "x", hall.negate(), -1, inEnd),
    edge("z", END.depth, "y", HALL.height, 1, inEnd),
  ];
  // The cells' shares differ from `at` by at most (CELLS − 1) / 2: past that, every cell is lit, or one line
  // darkens them all, and the grid is left out.
  const lowest = lines.map(([at]) => at).reduce((a, b) => a.min(b));
  const seen = lowest.greaterThan(0).select(float(1), float(0)).toVar();
  If(
    lowest.greaterThan(-(CELLS - 1) / 2).and(lowest.lessThan((CELLS + 1) / 2)),
    () => {
      const horizon = cut(
        normalWorldGeometry.negate(),
        normalWorldGeometry.dot(p),
      );
      const share = ([at, along, up], s, r) =>
        along.mul(s).add(up.mul(r)).add(at).saturate();
      let [lit, above] = [float(0), float(0)];
      for (let i = 0; i < CELLS; i++) {
        for (let j = 0; j < CELLS; j++) {
          const [s, r] = [(2 * i + 1) / CELLS - 1, (2 * j + 1) / CELLS - 1];
          const facing = share(horizon, s, r);
          lit = lit.add(
            lines
              .map((line) => share(line, s, r))
              .reduce((a, b) => a.min(b), facing),
          );
          above = above.add(facing);
        }
      }
      seen.assign(above.greaterThan(1e-3).select(lit.div(above), 1));
    },
  );
  return seen;
});
const sunlit = seenThroughGaps();

// ---- The sculpture: hard spheres of satin plaster standing on the floor in a slowly changing form ----

// Satin plaster: a warm white lime burnished to a soft, broad sheen, clouded a few percent in tone and gloss over
// a few centimetres, with a faint trowelled waviness that breaks its highlights up. Each sphere is its own shade
// at its own place in the noise, which moves with it: the spheres never turn, so their axes are the world's.
const satinPlaster = new THREE.MeshPhysicalNodeMaterial({
  name: "satin plaster",
  color: "#eee8de",
});
satinPlaster.specularColor.setScalar(1.5); // burnished lime's sheen: half again the usual reflectance face on
{
  const own = vec3(
    hash(instanceIndex),
    hash(instanceIndex.add(7)),
    hash(instanceIndex.add(13)),
  ).mul(40);
  const cloud = mx_fractal_noise_float(positionGeometry.div(0.035).add(own), 3);
  const shade = mix(0.93, 1.03, hash(instanceIndex.add(29)));
  satinPlaster.lightsNode = withoutSideGlow;
  writeFillLight(satinPlaster);
  satinPlaster.colorNode = materialColor.mul(shade).mul(cloud.mul(0.04).add(1));
  satinPlaster.roughnessNode = cloud.mul(0.06).add(0.3);
  const wave = mx_noise_vec3(positionGeometry.div(0.07).add(own)).mul(0.035);
  satinPlaster.normalNode = normalViewGeometry
    .add(cameraViewMatrix.mul(vec4(wave, 0)).xyz)
    .normalize();
}

// the end's walls, floor and opening, which the spheres stay in
const walls = (box) => {
  box.min.set(-END.width / 2, 0, 0);
  box.max.set(END.width / 2, END.height, END.depth);
  return box;
};

// Simulated on the GPU in fixed steps (simulations/grains), read back and drawn between steps, so TAAU and the shadow
// follow each sphere.
const sculpture = new SphereSculpture({
  count: 600,
  radius: 0.1,
  detail: params.ballSegments,
  centre: SUBJECT,
  bounds: walls(new THREE.Box3()),
  material: satinPlaster,
});
if (tier === "Low") {
  sculpture.simulation.timeStep = 1 / 30;
  // a late frame runs one step, not two, which would make the next late too
  sculpture.simulation.maxSteps = 1;
}
sculpture.castShadow = true;
scene.add(sculpture);

// ---- The shadow: a screen-space mask the softbox multiplies by ----

// Rays traced exactly through pyramids of two shadow maps' depths: the sculpture's, and the still walls'.
// From anywhere in the room to past the window wall: the hall's far end can see the softbox through the opening.
const rayReach = () =>
  Math.hypot(END.width + 2 * WALL, END.height + WALL, LENGTH + WALL);
const shadow = new RectAreaLightShadow(light, {
  mapSize: params.mapSize,
  lightSamples: params.lightSamples,
  motionLightSamples: params.motionLightSamples,
  maxCasterBoxes: params.maxCasterBoxes,
  shadowMapLayers: params.shadowMapLayers,
  casterThickness: params.casterThickness,
  stillMapSize: params.stillMapSize,
  resolutionScale: params.resolutionScale,
  rayLength: rayReach(), // the rays are clipped to the casters' boxes
  enabled: params.shadow,
});
// The light's colour node, the shadow's, kept to the end.
light.colorNode = light.colorNode.mul(sunlit);
const setShadow = (key) => (value) => (shadow[key] = value);

// A new width rebuilds the room and moves what follows its walls; the hall is never wider than the end.
function resizeRoom() {
  END.width = params.roomWidth;
  HALL.width = Math.min(params.hallWidth, params.roomWidth);
  buildRoom();
  fitInside();
  sideGlow.position.x = -HALL.width / 2;
  placeLight();
  setShadow("rayLength")(rayReach());
  walls(sculpture.bounds);
}

const helper = new RectAreaLightShadowHelper(shadow); // the caster boxes and the shadow frustum
helper.visible = params.boxes;
scene.add(helper);

// ---- Ambient occlusion: XeGTAO, darkening only the fill ----

// The scene writes its normals and the fill's share of each pixel's light, and is darkened afterwards: a prepass for the
// occlusion would draw every ball once more.
const scenePass = pass(scene, camera, { samples: 0 }); // jittered for TAAU, without MSAA
const fillShare = luminance(fillLight)
  .div(max(luminance(output.rgb), 1e-4))
  .clamp(0, 1);
scenePass.setMRT(
  mrt({
    output,
    diffuseColor,
    velocity,
    surface: vec4(packNormalToRGB(normalViewGeometry), fillShare),
  }),
);
const velocityTexture = scenePass.getTexture("velocity"); // RG16F
velocityTexture.type = THREE.HalfFloatType;
velocityTexture.format = THREE.RGFormat;
scenePass.getTexture("diffuseColor").type = THREE.UnsignedByteType; // the colour that tints the bounced light
scenePass.getTexture("surface").type = THREE.UnsignedByteType;
const surface = scenePass.getTextureNode("surface");
const sceneNormal = sample((uv) => unpackRGBToNormal(surface.sample(uv)));
const sceneColor = scenePass.getTextureNode("output");
const sceneDepth = scenePass.getTextureNode("depth");
const sceneVelocity = scenePass.getTextureNode("velocity");

const occlusion = xeGTAO(sceneDepth, camera, {
  normalNode: sceneNormal,
  velocityNode: sceneVelocity,
  radius: 0.35,
  sliceCount: params.aoDirections,
  stepsPerSlice: params.aoSteps,
});
const occluded = sceneColor.rgb.mul(mix(1, occlusion.getAONode(), surface.a));

// ---- Post-processing: the bounced light, TAAU, or a view of the shadow ----

const sceneTexture = (rgb) =>
  rtt(vec4(rgb, sceneColor.a), null, null, {
    type: THREE.HalfFloatType,
    depthBuffer: false,
  });

// SSGI gathers the light the sunlit floor, back wall and balls throw onto the walls, the ceiling and each other,
// from the scene pass at half the scene's resolution, tinted by the colour of the
// surface it lands on. Its own occlusion is left out: XeGTAO already darkens the fill, and the softbox's light
// has its shadow.
// Three directions and five smoothing passes by default: the light bounced into the gaps between moving balls
// shimmers a third less than with two directions and three passes.
const bounceSource = sceneTexture(occluded); // at the resolution it is gathered at
const indirectLight = ssgi(
  bounceSource,
  sceneDepth,
  sceneNormal,
  sceneVelocity,
  camera,
  {
    resolutionScale: params.bounceResolution,
    sliceCount: params.bounceDirections,
    stepCount: params.bounceSteps,
    radius: 6,
    occlusionRadius: 0.6, // short, so the far taps read coarse depth
    indirectRadius: params.bounceReach,
    indirectIntensity: params.bounceIntensity,
    sampleDistributionPower: 1.5,
    thickness: 0.5, // metres behind each tap
    backfaceLighting: 0.4,
    atrousIterations: params.bounceSmoothing,
    motionResponse: 0, // the shorter history would shimmer between the moving balls
  },
);
const [indirect] = indirectLight.bilateralUpsample([
  indirectLight.getTextureNode(),
]);
const albedo = scenePass.getTextureNode("diffuseColor").rgb;
// At the scene pass's resolution, which TAAU's jitter steps by
const bouncedScene = sceneTexture(occluded.add(albedo.mul(indirect.rgb)));
const plainScene = sceneTexture(occluded);

// One TAAU per input, so switching the bounced light keeps each one's history
const taauBounced = taau(bouncedScene, sceneDepth, sceneVelocity, camera);
const taauPlain = taau(plainScene, sceneDepth, sceneVelocity, camera);
const taauNode = () => (params.bounce ? taauBounced : taauPlain);

const pipeline = new THREE.RenderPipeline(renderer);
pipeline.outputColorTransform = false;
function setOutput() {
  const beauty = params.view === "beauty";
  if (beauty) taauNode().resetHistory(); // back in the output graph: its history is stale
  if (beauty && params.bounce) indirectLight.resetHistory();
  pipeline.outputNode = beauty
    ? renderOutput(taauNode().getTextureNode())
    : shadow.getDebugNode(params.view);
  pipeline.needsUpdate = true;
}
setOutput();

// The scene pass at renderPixelRatio, which TAAU upscales to the output's pixel ratio; XeGTAO at
// half of it. The shadow mask, which the scene pass reads, sizes itself from the drawing buffer: its
// resolutionScale scales with the scene's.
const sceneScale = () =>
  Math.min(1, params.renderPixelRatio / renderer.getPixelRatio());
function setSampling() {
  const scale = sceneScale();
  for (const node of [scenePass, bouncedScene, plainScene])
    node.setResolutionScale(scale);
  bounceSource.setResolutionScale(params.bounceResolution * scale);
  occlusion.resolutionScale = params.aoResolution * scale;
  setShadow("resolutionScale")(params.resolutionScale * scale);
}
// The output's pixel ratio, and the scene's share of it: a move to another display changes the device's.
function setPixelRatio() {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO));
  setSampling();
}
setSampling();
window.addEventListener("resize", setPixelRatio);

// ---- GUI ----

const gui = new GUI({ title: "Living Sculpture" });
if (window.innerWidth < 720) gui.close();
const swishBall = new SwishBall();
// Debug shows the GUI, stats-gl and the pointer's reach. GPU timestamps only while the stats show.
function setDebug(enabled) {
  params.debug = enabled;
  gui.show(enabled);
  swishBall.show(enabled);
  stats.dom.style.display = enabled ? "" : "none";
  gpuTimer.enabled = timestamps && enabled;
}
const debugController = gui
  .add(params, "debug")
  .name("Debug (P)")
  .onChange(setDebug);
// Captured ahead of lil-gui's controls, which keep key events from going past them. Text fields keep their keys.
addEventListener(
  "keydown",
  (e) => {
    if (e.target.matches?.("input[type=text], input[type=number], textarea"))
      return;
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || e.code !== "KeyP")
      return;
    setDebug(!params.debug);
    debugController.updateDisplay();
  },
  { capture: true },
);
gui.add(params, "shadow").onChange((value) => (shadow.enabled = value));
gui.add(params, "bounce").name("bounced light").onChange(setOutput);
gui
  .add(params, "width", 0.1, 8, 0.05)
  .name("softbox width (m)")
  .onChange(sizeLight);
gui
  .add(params, "height", 0.1, 8, 0.05)
  .name("softbox height (m)")
  .onChange(sizeLight);
gui.add(params, "swing").name("swing the softbox").onChange(startSwing);
gui
  .add(params, "view", ["beauty", ...RectAreaLightShadow.debugViews])
  .name("debug view")
  .onChange(setOutput);
gui
  .add(params, "boxes")
  .name("caster boxes")
  .onChange((value) => (helper.visible = value));
const lightFolder = gui.addFolder("Light").close();
lightFolder.add(params, "power", 0, 30000, 10).onChange(sizeLight);
const positionFolder = lightFolder.addFolder("Position (m)");
positionFolder
  .add(params.position, "x", -18, -5, 0.01)
  .name("x, across the room")
  .onChange(placeLight);
positionFolder
  .add(params.position, "y", 3, 12, 0.01)
  .name("y, height")
  .onChange(placeLight);
positionFolder
  .add(params.position, "z", -3, 8, 0.01)
  .name("z, along the room")
  .listen()
  .onChange(placeLight);
const targetFolder = lightFolder.addFolder("Target (m)");
targetFolder
  .add(params.target, "x", -3.5, 3.5, 0.01)
  .name("x, across the room")
  .onChange(placeLight);
targetFolder
  .add(params.target, "y", 0, 4, 0.01)
  .name("y, height")
  .onChange(placeLight);
targetFolder
  .add(params.target, "z", 0, END.depth, 0.01)
  .name("z, along the room")
  .onChange(placeLight);
lightFolder
  .add(params, "fill", 0, 3, 0.01)
  .name("fill light")
  .onChange((value) => (fill.value = value));
lightFolder
  .add(params, "exposure", 0.1, 3, 0.01)
  .onChange((value) => (renderer.toneMappingExposure = value));
const bounceFolder = gui.addFolder("Bounced light").close();
bounceFolder
  .add(params, "bounceIntensity", 0, 30, 0.1)
  .name("intensity")
  .onChange((value) => (indirectLight.indirectIntensity = value));
bounceFolder
  .add(params, "bounceReach", 1, 20, 0.1)
  .name("reach")
  .onChange((value) => (indirectLight.indirectRadius = value));
const shadowFolder = gui.addFolder("Shadow").close();
shadowFolder
  .add(params, "casterThickness", {
    "measured (back faces)": "backFaces",
    "assumed (20 cm)": "rayBias",
  })
  .name("caster thickness")
  .onChange(setShadow("casterThickness"));
shadowFolder
  .add(params, "accumulation")
  .onChange(setShadow("temporalAccumulation"));
shadowFolder.add(params, "denoise").onChange(setShadow("blurEnabled"));
const sculptureFolder = gui.addFolder("Sculpture").close();
sculptureFolder.add(params, "motion", 0, 3, 0.01).name("motion speed");
sculptureFolder.add(sculpture, "morphSpeed", 0, 4, 0.05).name("change speed");
sculptureFolder.add(sculpture, "lumpiness", 0, 0.6, 0.01);
sculptureFolder
  .add(sculpture, "swishStrength", 0, 180, 1)
  .name("swish strength");
sculptureFolder
  .add(sculpture, "swishRadius", 0.1, 1.5, 0.01)
  .name("swish radius (m)");
const placeSculpture = () => {
  sculpture.centre.copy(params.sculpturePosition);
  walls(sculpture.bounds);
};
const placeFolder = sculptureFolder.addFolder("Position (m)");
placeFolder
  .add(params.sculpturePosition, "x", -5, 5, 0.01)
  .name("x, across the room")
  .onChange(placeSculpture);
placeFolder
  .add(params.sculpturePosition, "y", 0, 4, 0.01)
  .name("y, height")
  .onChange(placeSculpture);
placeFolder
  .add(params.sculpturePosition, "z", 0, 12, 0.01)
  .name("z, along the room")
  .onChange(placeSculpture);
const roomFolder = gui.addFolder("Room").close();
roomFolder
  .add(params, "roomWidth", 5, 14, 0.1)
  .name("room width (m)")
  .onChange(resizeRoom);
roomFolder
  .add(params, "hallWidth", 2.5, 8, 0.1)
  .name("hall width (m)")
  .onChange(resizeRoom);

// What the frame costs, each choice listed. Resolutions are the scene pass's share. Frame times on an M5 Pro at
// 1280 × 720 CSS pixels, 2 output pixels each, the defaults at 4.3 ms (± 0.2), one choice changed at a time:
// - bounced light resolution quarter 3.3, full 9.3; directions 1: 3.7, 4: 4.5; steps 4: 3.9, 16: 4.7; no smoothing 3.9
// - ambient occlusion resolution full 4.8; quarter within the noise
// - shadow off 3.7; resolution half 4.9, three quarters 5.6, full 6.8; light samples where moving 32: 4.6; the
//   sculpture's map at 2048: 5.0; smaller maps, the walls' map size, light samples and one layer within the noise
// - segments round each ball within the noise
const fractions = { quarter: 0.25, half: 0.5, full: 1 };
const performance = gui.addFolder("Performance").close();
const bounceCost = performance.addFolder("Bounced light");
bounceCost
  .add(params, "bounceResolution", fractions)
  .name("resolution")
  .onChange((value) => (indirectLight.resolutionScale = value));
bounceCost
  .add(params, "bounceDirections", [1, 2, 3, 4])
  .name("directions round each pixel")
  .onChange((value) => (indirectLight.sliceCount = value));
bounceCost
  .add(params, "bounceSteps", [4, 6, 8, 12, 16])
  .name("steps along each")
  .onChange((value) => (indirectLight.stepCount = value));
bounceCost
  .add(params, "bounceSmoothing", [0, 1, 2, 3, 4, 5])
  .name("smoothing passes")
  .onChange((value) => (indirectLight.atrousIterations = value));
const occlusionCost = performance.addFolder("Ambient occlusion");
occlusionCost
  .add(params, "aoResolution", fractions)
  .name("resolution")
  .onChange(setSampling);
occlusionCost
  .add(params, "aoDirections", [1, 2, 3, 4])
  .name("directions round each pixel")
  .onChange((value) => (occlusion.sliceCount = value));
occlusionCost
  .add(params, "aoSteps", [2, 3, 4, 6])
  .name("steps along each")
  .onChange((value) => (occlusion.stepsPerSlice = value));
const shadowCost = performance.addFolder("Shadow");
shadowCost
  .add(params, "resolutionScale", {
    quarter: 0.25,
    half: 0.5,
    "three quarters": 0.75,
    full: 1,
  })
  .name("resolution")
  .onChange(setSampling);
shadowCost
  .add(params, "lightSamples", 1, 16, 1)
  .name("light samples")
  .onChange(setShadow("lightSamples"));
shadowCost
  .add(params, "motionLightSamples", 1, 32, 1)
  .name("light samples where moving")
  .onChange(setShadow("motionLightSamples"));
shadowCost
  .add(params, "mapSize", [256, 512, 1024, 2048])
  .name("sculpture's shadow map size")
  .onChange(setShadow("mapSize"));
shadowCost
  .add(params, "stillMapSize", [512, 1024, 2048, 4096])
  .name("walls' shadow map size")
  .onChange(setShadow("stillMapSize"));
shadowCost
  .add(params, "shadowMapLayers", [1, 2])
  .name("shadow map layers")
  .onChange(setShadow("shadowMapLayers"));
shadowCost
  .add(params, "maxCasterBoxes", 1, 8, 1)
  .name("caster boxes, at most")
  .onChange(setShadow("maxCasterBoxes"));
const sculptureCost = performance.addFolder("Sculpture");
sculptureCost
  .add(params, "ballSegments", [8, 12, 16, 20, 24])
  .name("segments round each ball, at most")
  .onChange((value) => (sculpture.maxDetail = value));
// The camera's field of view, and its view logged and copied to the clipboard with the sculpture's place and the
// room's widths, to paste as a starting view.
const viewFolder = gui.addFolder("View").close();
viewFolder
  .add(params, "fov", 15, 90, 1)
  .name("field of view (°)")
  .onChange((value) => {
    camera.fov = value;
    camera.updateProjectionMatrix();
  });
const view = {
  log() {
    const metres = (vector) =>
      vector.toArray().map((value) => Number(value.toFixed(2)));
    const shown = {
      position: metres(camera.position),
      target: metres(controls.target),
      fov: camera.fov,
    };
    const { roomWidth, hallWidth } = params;
    const text = JSON.stringify({
      ...shown,
      sculpture: metres(sculpture.centre),
      roomWidth,
      hallWidth,
    });
    console.log(text);
    navigator.clipboard?.writeText(text).catch(() => {});
  },
};
viewFolder.add(view, "log").name("log the view");

// ---- Loop ----

await loading.stage("Compiling shaders…");
await shadow.compileAsync(renderer, scene, camera);
await scenePass.compileAsync(renderer);
await occlusion.compileAsync(renderer);
await taauBounced.compileAsync(renderer);
await taauPlain.compileAsync(renderer);
// The spheres start scattered through the shape: a moment's run settles them before the first frame.
await loading.stage("Settling the sculpture…");
await sculpture.settle(renderer, SETTLE_SECONDS);

const timer = new THREE.Timer();
timer.connect(document);
// The swing carries the softbox to and fro along outside the windows, between SWING's ends at its height and
// distance, as the sun crosses: the light slides across the back wall and the floor. It starts from where the
// softbox is.
const swingMiddle = (SWING.from + SWING.to) / 2;
const swingHalf = (SWING.to - SWING.from) / 2;
let swing = 0;
function startSwing() {
  swing = Math.asin(
    THREE.MathUtils.clamp((params.position.z - swingMiddle) / swingHalf, -1, 1),
  );
}

// Swishing the sculpture: the pointer passing through it pushes its spheres along. Hovering swishes, and so does
// a press that starts on the sculpture, instead of turning the camera, so a finger swishes too; turning the
// camera doesn't.
const pointer = {
  now: new THREE.Vector2(),
  last: new THREE.Vector2(),
  inside: false,
  moved: false,
  held: -1, // the press swishing
  turning: -1, // the press turning the camera
};
const pointerRay = new THREE.Raycaster();
const lastRay = new THREE.Ray();
const canvas = renderer.domElement;
function pointerAt(event, target) {
  const rect = canvas.getBoundingClientRect();
  return target.set(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    1 - ((event.clientY - rect.top) / rect.height) * 2,
  );
}
// Whether a ray passes through one of the sculpture's spheres, with a little to spare.
const sphereAt = new THREE.Matrix4();
const sphereCentre = new THREE.Vector3();
function hitsSculpture(ray) {
  const reach = (1.5 * sculpture.radius) ** 2;
  for (let i = 0; i < sculpture.count; i++) {
    sculpture.getMatrixAt(i, sphereAt);
    if (
      ray.distanceSqToPoint(sphereCentre.setFromMatrixPosition(sphereAt)) <
      reach
    )
      return true;
  }
  return false;
}
canvas.addEventListener("pointermove", (event) => {
  if (pointer.held !== -1 && event.pointerId !== pointer.held) return;
  pointerAt(event, pointer.now);
  if (!pointer.inside) pointer.last.copy(pointer.now); // entering: no swish from where it left
  pointer.inside = true;
  pointer.moved = true;
});
canvas.addEventListener("pointerleave", () => (pointer.inside = false));
// Before the controls see the press: one on the sculpture swishes instead of turning the camera.
canvas.addEventListener(
  "pointerdown",
  (event) => {
    pointerAt(event, pointer.now);
    pointer.last.copy(pointer.now);
    pointer.inside = true;
    pointerRay.setFromCamera(pointer.now, camera);
    if (pointer.held === -1 && hitsSculpture(pointerRay.ray)) {
      pointer.held = event.pointerId;
      controls.enabled = false;
      canvas.setPointerCapture(event.pointerId);
    } else if (pointer.held === -1) pointer.turning = event.pointerId;
  },
  { capture: true },
);
const release = (event) => {
  if (event.pointerId === pointer.turning) pointer.turning = -1;
  if (event.pointerId !== pointer.held) return;
  pointer.held = -1;
  controls.enabled = true;
  if (event.pointerType !== "mouse") pointer.inside = false; // a lifted finger leaves no hover
};
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
// Both rays from this frame's camera: the camera moving on its own doesn't swish.
function swishSculpture() {
  if (pointer.moved && pointer.inside && pointer.turning === -1) {
    pointerRay.setFromCamera(pointer.last, camera);
    lastRay.copy(pointerRay.ray);
    pointerRay.setFromCamera(pointer.now, camera);
    sculpture.swish(lastRay, pointerRay.ray);
  }
  pointer.last.copy(pointer.now);
  pointer.moved = false;
}

function frame(time) {
  timer.update(time);
  const delta = Math.min(timer.getDelta(), 1 / 20);
  swishSculpture();
  sculpture.update(renderer, delta * params.motion); // still, the shadow keeps its history
  if (params.swing) {
    swing += delta * 0.2;
    params.position.z = swingMiddle + swingHalf * Math.sin(swing);
    placeLight();
  }
  controls.update(delta);
  keepInside(controls.target);
  keepInside(camera.position);
  camera.lookAt(controls.target);
  sculpture.fitDetail(camera, renderer.domElement.height);
  shadow.render(renderer, scene, camera); // after every pose, before the beauty: the mask is in screen space
  if (helper.visible) helper.update();
  if (params.view !== "beauty") syncUnjitteredProjection(camera); // TAAU is out of the output graph
  pipeline.render();
  if (!params.debug) return;
  swishBall.update({
    camera,
    pointer: pointer.now,
    inside: pointer.inside,
    turning: pointer.turning !== -1,
    sculpture,
    middle: sculpture.centre,
  });
  stats.update();
  if (gpuTimer.enabled) gpuTimer.update();
}
setDebug(params.debug);
renderer.setAnimationLoop(frame);
loading.done();
