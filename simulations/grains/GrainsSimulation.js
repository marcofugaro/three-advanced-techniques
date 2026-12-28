/**
 * GrainsSimulation — sand on the GPU (TSL compute) for three.js WebGPURenderer: equal spheres, position-based
 * grains that gravity and a force field move and that never stay overlapped. Each substep predicts every sphere,
 * counting-sorts the spheres by grid cell (cell = one diameter, its key from utils/gridKeys.js), stores them in that
 * order so a sphere's neighbours sit near it in memory, then projects every overlap apart with Jacobi iterations and
 * Coulomb friction, and takes the velocities from the change of position. No springs: there is no stiffness to tune
 * against the time step. The spheres are a vec4 buffer (xyz centre, w radius) in that grid order, and again in their
 * starting order (`spheresById`), for drawing sphere i as instance i.
 *
 *   import { GrainsSimulation } from 'three-advanced-techniques'
 *
 *   const spheres = new GrainsSimulation(new THREE.BufferAttribute(centres, 3), {
 *     radius: 0.01,
 *     bounds: new THREE.Box3(new THREE.Vector3(-4, 0, -4), new THREE.Vector3(4, 6, 4)), // walls; min.y the floor
 *     force: (position, velocity, id, state, time) => attraction(position).sub(velocity), // TSL acceleration, m/s²
 *     state: (state, position, velocity, id, time) => state, // TSL: three floats per sphere, carried through the sort
 *   })
 *   // sphere i as instance i, its centre from the buffer in starting order
 *   material.positionNode = positionLocal.add(spheres.spheresByIdNode.element(instanceIndex).xyz)
 *
 *   renderer.setAnimationLoop(() => {
 *     spheres.update(renderer, timer.getDelta()) // seconds
 *     renderer.render(scene, camera)
 *   })
 *
 * Every setting is a live property. An update runs the frame's time in whole fixed steps of `timeStep` seconds
 * (utils/FixedTimestep.js), so the spheres move the same at any frame rate; the time left over carries to the next
 * update, and `alpha` says how far it reaches into the next step. Each step runs `substeps` substeps in one
 * renderer.compute() batch:
 *   predict   gravity and the force, damping, the speed limit (and maxStep diameters a substep); the state hook;
 *             the predicted cell's count
 *   scan      the counts' exclusive prefix sum (utils/PrefixScan.js): each cell's first slot
 *   scatter   every sphere moved to its cell's slots
 *   solve ×n  each sphere's overlaps with the spheres of the 27 cells around it (9 rows of 3 consecutive keys),
 *             averaged and over-relaxed, with static and dynamic friction from the substep's relative motion; then
 *             the walls, the floor and the colliders. The first reads the centres the spheres were sorted by, so it
 *             skips the cells that come no closer than its reach. With cohesion or viscosity, every
 *             `cohesionInterval` substeps (fewer with strong viscosity), it reaches into the 125 cells around and also
 *             measures how far to pull together the spheres within `cohesionRange`, aimed half the interval ahead, and
 *             damp their relative motion, which predict applies until the next measurement. With cohesion, a
 *             measuring first iteration also lists each sphere's neighbours
 *             within LIST_REACH diameters, and the later iterations read the list instead of the grid
 *   finalize  velocities from positions, floor friction (on the floor and on a collider's top), the speed limit
 *             and sleep, into the spheres buffer
 * With `reuseNeighbours` only a step's first substep sorts the spheres, and its first iteration lists each one's
 * neighbours within STEP_LIST_REACH diameters. The other iterations read the lists, and a single pass, proceed, takes
 * every sphere from one substep into the next, in the slot it has.
 * At last one pass copies the spheres into their starting order. The grid stays valid for the spheres buffer until the
 * next update: forEachNeighbour() reads it, in compute or in a material.
 * An overlap a pair already had when its substep began, deeper than the solver could clear, moves the pair apart
 * without speeding it up, so stacked piles settle instead of throwing their spheres back up. Cohesion turns that and
 * stacking off: it holds piles up itself. Its substeps run lean kernels, which split every pair evenly and settle
 * nothing.
 */
import { Box3, StorageInstancedBufferAttribute, Vector3 } from 'three/webgpu'
import {
  Fn,
  If,
  Loop,
  atomicAdd,
  clamp,
  dot,
  exp,
  float,
  floor,
  instanceIndex,
  instancedArray,
  int,
  invocationLocalIndex,
  ivec3,
  length,
  max,
  min,
  select,
  sqrt,
  storage,
  uint,
  uniform,
  vec3,
  vec4,
  workgroupArray,
} from 'three/tsl'
import { gridKeys } from '../../utils/gridKeys.js'
import { PrefixScan } from '../../utils/PrefixScan.js'
import { FixedTimestep } from '../../utils/FixedTimestep.js'

const OPTION_KEYS = ['radius', 'bounds', 'colliders', 'force', 'state', 'states']
const MAX_COLLIDERS = 16
const WORKGROUP = 64
// Grid keys per sphere: few keys hold more than one occupied cell.
const KEYS_PER_SPHERE = 4
// Up to this many spheres take as many keys: they and their sentinel fit one block of the prefix scan, a pass less.
const ONE_BLOCK_KEYS = 1024
// With cohesion, a measuring first iteration lists each sphere's neighbours within LIST_REACH diameters, LIST at
// most, and the later iterations of its substep read the list instead of walking the grid; a sphere with more walks it.
const LIST = 16
const LIST_REACH = 1.2
// With reuseNeighbours, a step's first iteration lists them within STEP_LIST_REACH, for all the step's other iterations.
const STEP_LIST_REACH = 1.3

// [min, max, integer]: an invalid value keeps the last valid one.
const NUMBER_SETTINGS = {
  substeps: [1, 16, true],
  iterations: [1, 16, true],
  timeStep: [1e-4, 1],
  maxSteps: [1, 64, true],
  timeScale: [0, 16],
  damping: [0, 1e6],
  relaxation: [0, 2],
  stacking: [0, 20],
  cohesion: [0, 1e4],
  cohesionRange: [1.1, 2],
  viscosity: [0, 1e6],
  cohesionInterval: [1, 4, true],
  friction: [0, 1e3],
  staticFriction: [0, 1e3],
  floorFriction: [0, 1],
  maxSpeed: [0, 1e9],
  maxStep: [0.01, 2],
  sleepSpeed: [0, 1e9],
}

// The share of space a dense random packing of spheres fills.
const PACKING = 0.64
// The most cohesion pulls a pair together in a substep, in diameters: past it, overlap outgrows the solver.
const COHESION_CEILING = 0.04
// The largest share of a pair's relative motion viscosity removes in a substep, summed over a dense packing.
const VISCOSITY_CAP = 0.5

const nextPowerOfTwo = (n) => 2 ** Math.ceil(Math.log2(Math.max(n, 2)))

// The summed falloff weight of a sphere's neighbours in a dense packing, out to `range` diameters: the touching ones
// count 1, the farther ones fall off smoothly to 0 at the range.
function referenceWeight(range) {
  const steps = 1000
  const width = (range - 1) / steps
  let band = 0
  for (let k = 0; k <= steps; k++) {
    const s = 1 + k * width
    const t = 1 - (s - 1) / (range - 1)
    band += (k === 0 || k === steps ? 1 : k % 2 ? 4 : 2) * t * t * (3 - 2 * t) * s * s
  }
  return PACKING * 24 * (1 / 3 + (band * width) / 3) - 1
}

export class GrainsSimulation {
  isGrainsSimulation = true
  type = 'GrainsSimulation'

  /** Acceleration on every sphere, m/s². */
  gravity = new Vector3(0, -9.81, 0)
  /**
   * The walls; min.y is the floor. The grid covers the bounds the simulation was made with: walls moved past them
   * still hold, with the spheres beyond sharing its edge cells.
   */
  bounds = new Box3()
  /** Boxes the spheres stay out of, world space (Box3s): a bench, a step. At most 16; change them in place. */
  colliders = []
  /** Seconds a fixed step simulates. */
  timeStep = 1 / 60
  /** Steps an update runs at most: a longer frame slows the spheres down instead of catching up (see FixedTimestep). */
  maxSteps = 2
  /** Substeps per step; each runs the whole pipeline. */
  substeps = 2
  /** Jacobi iterations per substep. */
  iterations = 2
  /** Simulated seconds per real second. */
  timeScale = 1
  /** Velocity decay per second (air drag). */
  damping = 0.2
  /** Over-relaxation of the averaged contact corrections: 1 plain Jacobi, up to 2. */
  relaxation = 1.5
  /**
   * Mass scaling by height (shock propagation): the lower sphere of a pair, along gravity, counts as heavier, by
   * e^(stacking × rise / d), and yields less, so piles carry their weight to the floor instead of sagging layer by
   * layer. Scaled per sphere by the share of gravity it bears after the force: a sphere the force holds up splits
   * evenly. 0 splits every pair evenly, as does any cohesion, which holds piles up itself.
   */
  stacking = 3
  /**
   * Pull between spheres whose centres are within `cohesionRange` diameters, touching ones included, m/s² on a sphere
   * in a dense packing: wet sand, which holds steep slopes and lands in lumps instead of splashing. About 250 damp,
   * 400 wet, 1000 sticky. Capped at 0.04 diameters per substep², with a warning: raise `substeps` past it. 0 off.
   */
  cohesion = 0
  /** How far cohesion and viscosity reach, centre to centre, in diameters: 1.1 to 2. */
  cohesionRange = 1.5
  /**
   * How quickly the spheres within `cohesionRange` of each other stop moving apart or together, per second: a falling
   * mass slumps as one. Capped at half the relative motion per substep. 0 off.
   */
  viscosity = 0
  /**
   * Substeps between measurements of cohesion and viscosity, 1 to 4: the substeps between reapply the last pulls and
   * skip the wide reach, the solver's costliest pass. 1 measures every substep; strong viscosity lowers it.
   */
  cohesionInterval = 1
  /** Dynamic friction coefficient between spheres. */
  friction = 0.4
  /** Static friction coefficient between spheres: slips below it are cancelled whole. */
  staticFriction = 0.6
  /** Fraction of a sphere's sliding on the floor removed each substep. */
  floorFriction = 0.5
  /** Speed limit, m/s. */
  maxSpeed = 20
  /** Most a sphere moves in a substep, in diameters: past about one, spheres pass through each other. */
  maxStep = 0.5
  /** Spheres slower than this, m/s, stop. */
  sleepSpeed = 0.001
  /**
   * Looks for each sphere's neighbours once a step instead of in every iteration: far cheaper, for spheres that move
   * along together. A sphere that comes from more than 0.3 diameters off within a step goes unnoticed until the next.
   * No effect with cohesion or viscosity.
   */
  reuseNeighbours = false

  #count
  #radius
  #cells
  #keys
  #keyOf // a cell's key: the cells of an x row take consecutive ones
  #uniforms
  #initial
  #initialStates
  #positions // xyz centre, w radius: the drawn buffer, in cell order
  #byId // the same, in starting order
  #velocitiesById // xyz velocity, in starting order
  #colliderBoxes // min and max of each collider
  #velocities // xyz velocity; between predict and scatter, the predicted centre
  #states // xyz the state hook's floats, w the id
  #ranks
  #predicted // the two Jacobi buffers
  #previous
  #settled // per slot: the substep's start, moved on by the overlaps it began with
  #pulls // per id: how far cohesion and viscosity move the sphere each substep until the next measurement
  #neighbours // per slot: the neighbours the measuring first iteration listed
  #packed // two 16-bit slots a list word
  #sortedStates
  #counts
  #starts
  #clock
  #scan
  #passes = null
  #needsReset = true
  #timestep = new FixedTimestep()
  #steps = 0
  #time = 0 // simulated seconds since the start or the last reset
  #ticks = 0 // substeps since then: the GPU clock's count
  #renderers = new Set()
  #settings = {}
  #referenceWeight = { range: 0, weight: 1 }
  #warnedCohesion = false
  #untilMeasure = 0 // substeps until the first iteration next measures the pulls
  #heldInterval = 1 // the interval the held pulls were measured for

  /**
   * @param {THREE.BufferAttribute} positions - The spheres' starting centres (itemSize 3); their count is fixed.
   * @param {object} options
   * @param {number} options.radius - Every sphere's radius.
   * @param {THREE.Box3} options.bounds - The walls; min.y is the floor. At most 1024 cells (2r) along each axis.
   * @param {THREE.Box3[]} [options.colliders] - Boxes the spheres stay out of; also the `colliders` property.
   * @param {(position: Node, velocity: Node, id: Node, state: Node, time: Node) => Node} [options.force] - TSL
   *   acceleration on each sphere, m/s², besides gravity. `id` is the sphere's uint index in `positions`, `state` its
   *   three floats, `time` the simulated seconds at the substep's start.
   * @param {(state: Node, position: Node, velocity: Node, id: Node, time: Node) => Node} [options.state] - TSL: each
   *   substep's new vec3 of a sphere's three floats, which follow it through the sort (colours, phases, flags).
   * @param {THREE.BufferAttribute} [options.states] - The three floats' starting values (itemSize 3); zeros without.
   */
  constructor(positions, options = {}) {
    for (const key of Object.keys(options)) {
      if (!OPTION_KEYS.includes(key)) console.warn(`GrainsSimulation: unknown option '${key}'.`)
    }
    const { radius, bounds, colliders = [], force = null, state = null, states = null } = options
    if (!(radius > 0)) throw new Error('GrainsSimulation: options.radius must be positive.')
    if (!bounds?.isBox3) throw new Error('GrainsSimulation: options.bounds must be a Box3.')
    const count = positions.count
    this.#count = count
    this.#radius = radius
    this.bounds.copy(bounds)
    this.colliders = [...colliders]
    const cells = bounds.getSize(new Vector3()).divideScalar(2 * radius).ceil()
    cells.max(new Vector3(1, 1, 1))
    if (cells.x * cells.y * cells.z >= 2 ** 32) {
      throw new Error('GrainsSimulation: options.bounds holds 2³² cells or more; enlarge the radius or shrink it.')
    }
    // a row's tag is a float: exact below 2²⁴ rows
    if (cells.y * cells.z >= 2 ** 24) {
      throw new Error(
        'GrainsSimulation: options.bounds holds 2²⁴ rows of cells or more; enlarge the radius or shrink it.',
      )
    }
    this.#cells = cells
    this.#keys = count <= ONE_BLOCK_KEYS ? ONE_BLOCK_KEYS : nextPowerOfTwo(KEYS_PER_SPHERE * count)
    this.#keyOf = gridKeys(this.#keys, cells)
    for (const key of Object.keys(NUMBER_SETTINGS)) this.#settings[key] = this[key]

    const initial = new Float32Array(count * 4)
    const initialStates = new Float32Array(count * 4)
    for (let i = 0; i < count; i++) {
      initial.set([positions.getX(i), positions.getY(i), positions.getZ(i), radius], i * 4)
      if (states) initialStates.set([states.getX(i), states.getY(i), states.getZ(i)], i * 4)
      initialStates[i * 4 + 3] = i
    }
    this.#initial = instancedArray(initial, 'vec4').setName('grainsInitial')
    this.#initialStates = instancedArray(initialStates, 'vec4').setName('grainsInitialStates')
    const attribute = new StorageInstancedBufferAttribute(new Float32Array(count * 4), 4)
    this.#positions = storage(attribute, 'vec4', count).setName('grainsPositions')
    const byId = new StorageInstancedBufferAttribute(new Float32Array(count * 4), 4)
    this.#byId = storage(byId, 'vec4', count).setName('grainsById')
    this.#velocitiesById = instancedArray(count, 'vec4').setName('grainsVelocitiesById')
    this.#colliderBoxes = instancedArray(MAX_COLLIDERS * 2, 'vec4').setName('grainsColliders')
    this.#velocities = instancedArray(count, 'vec4').setName('grainsVelocities')
    this.#states = instancedArray(count, 'vec4').setName('grainsStates')
    this.#ranks = instancedArray(count, 'uint').setName('grainsRanks')
    this.#predicted = [0, 1].map((k) => instancedArray(count, 'vec4').setName(`grainsPredicted${k}`))
    this.#previous = instancedArray(count, 'vec4').setName('grainsPrevious')
    this.#settled = instancedArray(count, 'vec4').setName('grainsSettled')
    this.#pulls = instancedArray(count, 'vec4').setName('grainsPulls')
    // each slot's list length, then word r of slot j at (r + 1) · count + j, so neighbouring slots' words sit side by
    // side
    this.#packed = count <= 65536
    const words = this.#packed ? LIST / 2 : LIST
    this.#neighbours = instancedArray((words + 1) * count, 'uint').setName('grainsNeighbours')
    this.#sortedStates = instancedArray(count, 'vec4').setName('grainsSortedStates')
    // a count per key, and a sentinel whose start is the total
    this.#counts = instancedArray(this.#keys + 1, 'uint').setName('grainsCounts')
    this.#starts = instancedArray(this.#keys + 1, 'uint').setName('grainsStarts')
    // substeps since the start or the last reset, counted on the GPU, so the substeps of one batch see their own time
    this.#clock = instancedArray(1, 'uint').setName('grainsClock')
    this.#scan = new PrefixScan(this.#counts, this.#starts, { zeroInput: true, name: 'grainsScan' })

    this.#uniforms = {
      count: uniform(count, 'uint'),
      radius: uniform(radius),
      diameter: uniform(2 * radius),
      boundsMin: uniform(bounds.min.clone()),
      boundsMax: uniform(bounds.max.clone()),
      colliderCount: uniform(0, 'int'),
      gravity: uniform(new Vector3()),
      up: uniform(new Vector3(0, 1, 0)), // against gravity
      inverseGravity: uniform(0), // 1 / |gravity|, 0 without gravity
      dt: uniform(0),
      decay: uniform(1),
      relaxation: uniform(1),
      stacking: uniform(0),
      reachSq: uniform(0), // cohesion's reach, squared
      inverseBand: uniform(1), // 1 / the width of its band past contact
      cohesionStep: uniform(0),
      viscosityStep: uniform(0),
      referenceWeight: uniform(1),
      pulling: uniform(0), // 1 where the first iteration pulls
      halfInterval: uniform(0), // (the interval in force − 1) / 2: how many substeps ahead a held pull is evaluated
      friction: uniform(0),
      staticFriction: uniform(0),
      floorFriction: uniform(0),
      maxSpeed: uniform(0),
      sleepSpeed: uniform(0),
      batchTime: uniform(0), // simulated seconds at the batch's start
      batchTicks: uniform(0, 'uint'), // the clock's count there
    }
    this.#build(force, state)
  }

  /** The number of spheres. */
  get count() {
    return this.#count
  }

  /** Every sphere's radius. */
  get radius() {
    return this.#radius
  }

  /** The spheres, xyz centre and w radius, in grid order: a StorageInstancedBufferAttribute for SphereImpostors. */
  get spheres() {
    return this.#positions.value
  }

  /** The spheres as a vec4 storage node. */
  get spheresNode() {
    return this.#positions
  }

  /**
   * The spheres in their starting order, xyz centre and w radius: sphere i at index i, for drawing it as instance i
   * or reading it back (`renderer.getArrayBufferAsync()`). Written at the end of each update.
   */
  get spheresById() {
    return this.#byId.value
  }

  /** The spheres in their starting order as a vec4 storage node. */
  get spheresByIdNode() {
    return this.#byId
  }

  /**
   * The spheres' velocities in their starting order, xyz in m/s: sphere i at index i, written with `spheresById`. For
   * drawing a sphere ahead of its last step, or where it was a frame ago (motion vectors).
   */
  get velocitiesByIdNode() {
    return this.#velocitiesById
  }

  /** The spheres' velocities as a vec4 storage node (xyz), slot for slot with `spheres`. */
  get velocitiesNode() {
    return this.#velocities
  }

  /** The id (uint) of the sphere in a slot of `spheres`: its index in the starting positions. */
  idOf(slot) {
    return uint(this.#states.element(slot).w)
  }

  /** Per slot of `spheres`: xyz the sphere's three floats, w its id (a vec4 storage node; writable between updates). */
  get statesNode() {
    return this.#states
  }

  /** The three floats of the sphere in a slot of `spheres` (vec3). */
  stateOf(slot) {
    return this.#states.element(slot).xyz
  }

  /** Fixed steps simulated since the start or the last reset. */
  get steps() {
    return this.#steps
  }

  /**
   * How far, as a share of a step, the time updates were given has run past the last step: to draw the spheres between
   * the last two steps, and so as smoothly as the frame rate.
   */
  get alpha() {
    return this.#timestep.alpha
  }

  /** Simulated seconds since the start or the last reset: the hooks' `time` at the next update's first substep. */
  get time() {
    return this.#time
  }

  /** Simulated seconds, as a float node read on the GPU (it advances inside a batch, substep by substep). */
  get timeNode() {
    return this.#timeAt(this.#clock.element(0))
  }

  // The simulated seconds at a count of the clock.
  #timeAt(ticks) {
    const u = this.#uniforms
    return u.batchTime.add(float(ticks.sub(u.batchTicks)).mul(u.dt))
  }

  /**
   * Emits a loop over the spheres in the 27 grid cells around `position`, calling `callback(slot)` with each one's
   * slot in `spheres` (a uint node): the candidates for anything within a diameter of it, also some farther. Valid for
   * the spheres buffer as the last update left it, or, with `reuseNeighbours`, as its last step's first substep found it;
   * in a compute pass or a material.
   */
  forEachNeighbour(position, callback) {
    this.#forEachCandidate(position, callback)
  }

  /** Puts every sphere back at its starting position and state at the next update. */
  reset() {
    this.#needsReset = true
    this.#timestep.reset()
    this.#steps = 0
    this.#time = 0
    this.#ticks = 0
    this.#untilMeasure = 0
    return this
  }

  /**
   * Advances the spheres by delta seconds, scaled by timeScale, in whole steps of timeStep: none, one or a few.
   * @param {THREE.WebGPURenderer} renderer
   * @param {number} delta - Seconds since the last update; 0 holds still.
   */
  update(renderer, delta) {
    this.#renderers.add(renderer)
    this.#readSettings()
    const s = this.#settings
    const u = this.#uniforms
    const passes = []
    const reset = this.#needsReset
    if (reset) {
      passes.push(this.#passes.reset)
      this.#needsReset = false
    }
    u.boundsMin.value.copy(this.bounds.min)
    u.boundsMax.value.copy(this.bounds.max)
    this.#writeColliders()
    this.#timestep.dt = s.timeStep
    this.#timestep.maxSteps = s.maxSteps
    const steps = this.#timestep.advance(delta * s.timeScale)
    this.#steps += steps
    const step = s.timeStep / s.substeps
    u.batchTime.value = this.#time
    u.batchTicks.value = this.#ticks
    this.#time += steps * s.timeStep
    this.#ticks += steps * s.substeps
    if (steps > 0) {
      u.gravity.value.copy(this.gravity)
      const g = this.gravity.length()
      if (g > 0) u.up.value.copy(this.gravity).divideScalar(-g)
      u.inverseGravity.value = g > 0 ? 1 / g : 0
      u.dt.value = step
      u.decay.value = Math.exp(-s.damping * step)
      u.relaxation.value = s.relaxation
      u.stacking.value = s.stacking / (2 * this.#radius)
      const diameter = 2 * this.#radius
      const reference = this.#referenceWeight
      if (reference.range !== s.cohesionRange) {
        reference.range = s.cohesionRange
        reference.weight = referenceWeight(s.cohesionRange)
      }
      const ceiling = (COHESION_CEILING * diameter) / (step * step)
      if (s.cohesion > ceiling && !this.#warnedCohesion) {
        console.warn(
          `GrainsSimulation: cohesion ${s.cohesion} is more than ${s.substeps} substeps can hold for this radius ` +
            `(${ceiling.toPrecision(3)}); raise substeps.`,
        )
        this.#warnedCohesion = true
      }
      u.reachSq.value = (s.cohesionRange * diameter) ** 2
      u.inverseBand.value = 1 / ((s.cohesionRange - 1) * diameter)
      u.cohesionStep.value = (Math.min(s.cohesion, ceiling) * step * step) / reference.weight
      const viscosity = Math.min(1 - Math.exp(-s.viscosity * step), VISCOSITY_CAP)
      u.viscosityStep.value = viscosity / reference.weight
      u.referenceWeight.value = reference.weight
      const pulling = s.cohesion > 0 || s.viscosity > 0
      u.pulling.value = pulling ? 1 : 0
      // a measurement acts for the interval's substeps, so viscosity held over it damps a lagging motion: the
      // interval keeps that under ln 2 of the motion measured
      let interval = s.cohesionInterval
      if (s.viscosity > 0) interval = Math.max(1, Math.min(interval, Math.floor(Math.LN2 / (s.viscosity * step))))
      u.halfInterval.value = (interval - 1) / 2
      // a new interval measures at once
      if (!pulling || interval !== this.#heldInterval) this.#untilMeasure = 0
      this.#heldInterval = interval
      u.friction.value = s.friction
      u.staticFriction.value = s.staticFriction
      u.floorFriction.value = s.floorFriction
      u.maxSpeed.value = Math.min(s.maxSpeed, (s.maxStep * 2 * this.#radius) / step)
      u.sleepSpeed.value = s.sleepSpeed
      // with cohesion, every pair splits evenly and nothing settles: the lean kernels
      const lean = s.cohesion > 0
      const { scatter } = this.#passes
      const { predict, solve, finalize, listing, listed } = lean ? this.#passes.lean : this.#passes.full
      const held = interval > 1 ? 1 : 0
      const reuse = this.reuseNeighbours && !lean && !pulling
      const { reused } = this.#passes
      for (let k = 0; k < steps * s.substeps; k++) {
        if (reuse) {
          // the step's first substep sorts the spheres and lists the neighbours; the others carry on in the same slots
          const from = k % s.substeps
          if (from === 0) passes.push(predict, ...this.#scan.passes, scatter, reused.listing)
          else passes.push(reused.proceed[s.iterations & 1], reused.first)
          for (let i = 1; i < s.iterations; i++) passes.push(reused.later[i & 1])
          if (from === s.substeps - 1) passes.push(finalize[s.iterations & 1])
          continue
        }
        // the first iteration measures the pulls every interval substeps
        const measures = pulling && this.#untilMeasure === 0
        if (pulling) this.#untilMeasure = measures ? interval - 1 : this.#untilMeasure - 1
        passes.push(predict, ...this.#scan.passes, scatter)
        if (measures && lean && s.iterations > 1) {
          // and lists the neighbours, which the later iterations read
          passes.push(listing[held])
          for (let i = 1; i < s.iterations; i++) passes.push(listed[i & 1])
        } else {
          for (let i = 0; i < s.iterations; i++) passes.push(solve[i > 0 ? 2 - (i & 1) : measures ? 3 + held : 0])
        }
        passes.push(finalize[s.iterations & 1])
      }
    }
    if (reset || steps > 0) passes.push(this.#passes.order)
    if (passes.length > 0) renderer.compute(passes)
    return this
  }

  dispose() {
    const { reset, scatter, order, full, lean, reused } = this.#passes
    const kernels = [full, lean].flatMap(({ predict, solve, finalize }) => [predict, ...solve, ...finalize])
    kernels.push(...lean.listing, ...lean.listed, reused.listing, reused.first, ...reused.later, ...reused.proceed)
    for (const pass of [reset, scatter, order, ...kernels]) pass.dispose()
    this.#scan.dispose()
    const buffers = [
      this.#initial,
      this.#initialStates,
      this.#positions,
      this.#byId,
      this.#velocitiesById,
      this.#colliderBoxes,
      this.#velocities,
      this.#states,
      this.#ranks,
      ...this.#predicted,
      this.#previous,
      this.#settled,
      this.#pulls,
      this.#neighbours,
      this.#sortedStates,
      this.#counts,
      this.#starts,
      this.#clock,
    ]
    for (const renderer of this.#renderers) {
      for (const buffer of buffers) freeAttribute(renderer, buffer.value)
    }
    this.#renderers.clear()
  }

  // Each number setting, validated: an invalid value keeps its last valid one.
  // The colliders into their buffer, when they change.
  #writeColliders() {
    if (this.colliders.length > MAX_COLLIDERS) {
      console.warn(`GrainsSimulation: ${this.colliders.length} colliders; the first ${MAX_COLLIDERS} hold.`)
    }
    const boxes = this.colliders.slice(0, MAX_COLLIDERS)
    const attribute = this.#colliderBoxes.value
    const array = attribute.array
    let changed = this.#uniforms.colliderCount.value !== boxes.length
    boxes.forEach((box, k) => {
      for (const [offset, corner] of [
        [k * 8, box.min],
        [k * 8 + 4, box.max],
      ]) {
        const [x, y, z] = [corner.x, corner.y, corner.z].map(Math.fround)
        if (array[offset] !== x || array[offset + 1] !== y || array[offset + 2] !== z) {
          array[offset] = corner.x
          array[offset + 1] = corner.y
          array[offset + 2] = corner.z
          changed = true
        }
      }
    })
    if (changed) {
      this.#uniforms.colliderCount.value = boxes.length
      attribute.needsUpdate = true
    }
  }

  #readSettings() {
    for (const [key, [lo, hi, integer]] of Object.entries(NUMBER_SETTINGS)) {
      const value = this[key]
      if (typeof value === 'number' && value >= lo && value <= hi && (!integer || Number.isInteger(value))) {
        this.#settings[key] = value
      } else if (value !== this.#settings[key]) {
        console.warn(`GrainsSimulation: ${key} ${value} is invalid; keeping ${this.#settings[key]}.`)
        this[key] = this.#settings[key]
      }
    }
  }

  // The cell of a point, clamped into the grid (centres above the bounds share the top layer).
  #cellOf(p) {
    const u = this.#uniforms
    const { x, y, z } = this.#cells
    return clamp(ivec3(floor(p.sub(u.boundsMin).div(u.diameter))), ivec3(0), ivec3(x - 1, y - 1, z - 1))
  }

  // A float naming a cell's row (y, z), exact while the rows number below 2²⁴.
  #rowTagOf(y, z) {
    return float(int(y).mul(int(this.#cells.z)).add(int(z)))
  }

  // Calls callback(slot, y, z, tag) for every sphere in the cells within `reach` cells of p's: (2 reach + 1)² rows
  // (y, z), each the slots of 2 reach + 1 consecutive keys (two runs where the row's keys wrap past the last). Two
  // rows can share keys, which visits their spheres twice: the sphere's own cell tells the row it belongs to.
  // With `within`, a distance node, only the cells whose box comes that close to p: exact for centres still in the
  // cells they were sorted into. With `tagged`, `tag` is the row's rowTagOf(y, z).
  #forEachCandidate(p, callback, { reach = 1, within = null, tagged = false } = {}) {
    const { x: nx, y: ny, z: nz } = this.#cells
    const starts = this.#starts
    const last = uint(this.#keys - 1)
    const run = (from, to, y, z, tag) => {
      const end = starts.element(to.add(uint(1)))
      Loop({ start: starts.element(from), end, type: 'uint', condition: '<', name: 'k' }, ({ k }) => {
        callback(k, y, z, tag)
      })
    }
    const row = (x0, x1, y, z) => {
      const first = this.#keyOf(ivec3(x0, y, z)).toVar()
      const final = this.#keyOf(ivec3(x1, y, z)).toVar()
      const tag = tagged ? this.#rowTagOf(y, z).toVar() : null
      If(first.lessThanEqual(final), () => {
        run(first, final, y, z, tag)
      }).Else(() => {
        run(first, last, y, z, tag)
        run(uint(0), final, y, z, tag)
      })
    }
    if (within) {
      const u = this.#uniforms
      const lo = this.#cellOf(p.sub(within)).toVar()
      const hi = this.#cellOf(p.add(within)).toVar()
      const withinSq = within.mul(within).toVar()
      // p's offset into the grid, in diameters
      const at = p.sub(u.boundsMin).div(u.diameter).toVar()
      Loop({ start: lo.z, end: hi.z.add(1), type: 'int', condition: '<', name: 'cz' }, ({ cz: z }) => {
        const gapZ = max(max(float(z).sub(at.z), at.z.sub(float(z).add(1))), 0)
        Loop({ start: lo.y, end: hi.y.add(1), type: 'int', condition: '<', name: 'cy' }, ({ cy: y }) => {
          // the top layer also holds the centres above the bounds
          const top = select(y.equal(int(ny - 1)), float(1e30), float(y).add(1))
          const gapY = max(max(float(y).sub(at.y), at.y.sub(top)), 0)
          const asideSq = gapY.mul(gapY).add(gapZ.mul(gapZ)).mul(u.diameter.mul(u.diameter)).toVar()
          If(asideSq.lessThanEqual(withinSq), () => {
            // the row's stretch within reach of p
            const half = sqrt(withinSq.sub(asideSq)).div(u.diameter)
            const x0 = clamp(int(floor(at.x.sub(half))), int(0), int(nx - 1))
            const x1 = clamp(int(floor(at.x.add(half))), int(0), int(nx - 1))
            row(x0, x1, y, z)
          })
        })
      })
      return
    }
    const cell = this.#cellOf(p).toVar()
    const x0 = max(cell.x.sub(reach), int(0))
    const x1 = min(cell.x.add(reach), int(nx - 1))
    Loop({ start: int(-reach), end: int(reach + 1), type: 'int', condition: '<', name: 'dz' }, ({ dz }) => {
      Loop({ start: int(-reach), end: int(reach + 1), type: 'int', condition: '<', name: 'dy' }, ({ dy }) => {
        const y = cell.y.add(dy).toVar()
        const z = cell.z.add(dz).toVar()
        If(y.greaterThanEqual(0).and(y.lessThan(ny)).and(z.greaterThanEqual(0)).and(z.lessThan(nz)), () => {
          row(x0, x1, y, z)
        })
      })
    })
  }

  #build(force, stateHook) {
    const N = this.#count
    const u = this.#uniforms
    const positions = this.#positions
    const velocities = this.#velocities
    const states = this.#states
    const ranks = this.#ranks
    const previous = this.#previous
    const settled = this.#settled
    const pulls = this.#pulls
    const sortedStates = this.#sortedStates
    const starts = this.#starts
    const clock = this.#clock
    const countsAtomic = storage(this.#counts.value, 'uint', this.#keys + 1).toAtomic()
    const keyOfPosition = (p) => this.#keyOf(this.#cellOf(p))
    const clampToBounds = (p) =>
      clamp(p, u.boundsMin.add(u.radius), vec3(u.boundsMax.x, 1e30, u.boundsMax.z).sub(vec3(u.radius, 0, u.radius)))
    const boxes = this.#colliderBoxes
    const forEachCollider = (callback) => {
      Loop({ start: int(0), end: u.colliderCount, type: 'int' }, ({ i }) => {
        callback(boxes.element(i.mul(2)).xyz, boxes.element(i.mul(2).add(1)).xyz)
      })
    }
    // Inside the walls and out of every collider: pushed to a radius from its nearest point, or out through the
    // nearest face when the centre got inside.
    const confine = (position) => {
      const p = clampToBounds(position).toVar()
      forEachCollider((lo, hi) => {
        const nearest = clamp(p, lo, hi)
        const away = p.sub(nearest).toVar()
        const gap = length(away).toVar()
        If(gap.lessThan(u.radius), () => {
          If(gap.greaterThan(1e-7), () => {
            p.assign(nearest.add(away.mul(u.radius.div(gap))))
          }).Else(() => {
            const below = p.sub(lo).toVar()
            const above = hi.sub(p).toVar()
            const x = min(below.x, above.x)
            const y = min(below.y, above.y)
            const z = min(below.z, above.z)
            If(y.lessThanEqual(x).and(y.lessThanEqual(z)), () => {
              p.assign(vec3(p.x, select(above.y.lessThan(below.y), hi.y.add(u.radius), lo.y.sub(u.radius)), p.z))
            })
              .ElseIf(x.lessThanEqual(z), () => {
                p.assign(vec3(select(above.x.lessThan(below.x), hi.x.add(u.radius), lo.x.sub(u.radius)), p.y, p.z))
              })
              .Else(() => {
                p.assign(vec3(p.x, p.y, select(above.z.lessThan(below.z), hi.z.add(u.radius), lo.z.sub(u.radius))))
              })
          })
        })
      })
      return p
    }

    const reset = Fn(() => {
      const i = instanceIndex
      If(i.lessThan(u.count), () => {
        positions.element(i).assign(this.#initial.element(i))
        velocities.element(i).assign(vec4(0))
        pulls.element(i).assign(vec4(0))
        states.element(i).assign(this.#initialStates.element(i))
      })
      If(i.equal(uint(0)), () => {
        clock.element(0).assign(uint(0))
      })
    })()
      .compute(N, [WORKGROUP])
      .setName('grainsReset')

    // Where a sphere's motion takes it in a substep: its velocity `v` and `state` moved on, its predicted centre and the
    // share of gravity it still bears (0 floating, 1 falling or resting), its stacking weight.
    const predictMotion = (p, v, state, time, pull = null) => {
      const id = uint(state.w)
      const acceleration = u.gravity.toVar()
      if (force) acceleration.addAssign(vec3(force(p, v, id, state.xyz, time)))
      if (stateHook) state.assign(vec4(vec3(stateHook(state.xyz, p, v, id, time)), state.w))
      v.assign(v.add(acceleration.mul(u.dt)).mul(u.decay))
      if (pull) v.addAssign(pull(id))
      const speed = length(v)
      If(speed.greaterThan(u.maxSpeed), () => {
        v.mulAssign(u.maxSpeed.div(speed))
      })
      const predicted = confine(p.add(v.mul(u.dt))).toVar()
      return { predicted, bears: clamp(dot(acceleration, u.up).negate().mul(u.inverseGravity), 0, 1) }
    }

    const predictFrom = (lean) =>
      Fn(() => {
        const i = instanceIndex
        If(i.lessThan(u.count), () => {
          const p = positions.element(i).xyz.toVar()
          const v = velocities.element(i).xyz.toVar()
          const state = states.element(i).toVar()
          // cohesion and viscosity, as the last measurement found them
          const pull = (id) => pulls.element(id).xyz.mul(u.pulling.div(u.dt))
          const { predicted, bears } = predictMotion(p, v, state, this.timeNode, pull)
          const cell = this.#cellOf(predicted).toVar()
          // the predicted centre waits in velocities until finalize writes the velocity back. In w, the stacking
          // weight; lean, its row's tag, which the first iteration tells rows by
          velocities.element(i).assign(vec4(predicted, lean ? this.#rowTagOf(cell.y, cell.z) : bears))
          states.element(i).assign(state)
          ranks.element(i).assign(atomicAdd(countsAtomic.element(this.#keyOf(cell)), uint(1)))
        })
      })()
        .compute(N, [WORKGROUP])
        .setName(lean ? 'grainsPredictLean' : 'grainsPredict')

    const scatter = Fn(() => {
      const i = instanceIndex
      If(i.lessThan(u.count), () => {
        const predicted = velocities.element(i).toVar()
        const slot = starts.element(keyOfPosition(predicted.xyz)).add(ranks.element(i)).toVar()
        this.#predicted[0].element(slot).assign(predicted)
        previous.element(slot).assign(positions.element(i))
        sortedStates.element(slot).assign(states.element(i))
      })
    })()
      .compute(N, [WORKGROUP])
      .setName('grainsScatter')

    // Jacobi contact projection, from one predicted buffer into the other.
    // The first iteration of a substep starts each sphere's settled start from its start; a wide one also measures
    // how far cohesion pulls and viscosity damps each sphere against those within cohesion's reach, which the
    // predictions add as motion until the next measurement, so that all their iterations push back where the pull
    // presses spheres in.
    // Lean, with cohesion: no stacking, whose uneven split would send touching pairs off along gravity, and no
    // settling: the pull presses pairs in every substep, and with the overlap credited nothing would stop its speed,
    // and the pile would crush. The first iteration tells a candidate's row by the tag predict left in w.
    // A `list` 'write' (lean, wide and first) also lists each sphere's neighbours within LIST_REACH diameters; 'read'
    // visits those instead of the grid's, or the grid's where they didn't fit.
    // `ahead` (wide) measures pulls held for more than a substep, where each pair will be half the interval on.
    // `reused` lists the neighbours within STEP_LIST_REACH for a whole step, or reads that list in a later substep, whose
    // spheres have moved from the cells they were sorted into; its first iteration moves the clock on.
    const neighbours = this.#neighbours
    const packed = this.#packed
    const listNames = { write: 'Listing', read: 'Listed' }
    const solveFrom = (
      source,
      target,
      { first = false, wide = false, lean = false, list = null, ahead = false, reused = false } = {},
    ) =>
      Fn(() => {
        const j = instanceIndex
        If(j.lessThan(u.count), () => {
          const self = source.element(j).toVar()
          const p = self.xyz.toVar()
          const start = previous.element(j).xyz.toVar()
          const moved = p.sub(start).toVar()
          const correction = vec3(0).toVar()
          const settling = lean ? null : vec3(0).toVar()
          const contacts = float(0).toVar()
          // cohesion and viscosity: they change the velocity, and aren't averaged over the contacts
          const pull = vec3(0).toVar()
          const crowd = float(0).toVar()
          const diameterSq = u.diameter.mul(u.diameter)
          const writes = list === 'write'
          const listReach = reused ? STEP_LIST_REACH : LIST_REACH
          const reachSq = wide ? u.reachSq : writes ? diameterSq.mul(listReach * listReach) : diameterSq
          // the list as the walk finds it, in the lane's own column of workgroup memory: no barriers
          const column = writes ? workgroupArray('uint', LIST * WORKGROUP) : null
          const staged = (n) => column.element(n.mul(WORKGROUP).add(invocationLocalIndex))
          const found = writes ? uint(0).toVar() : null
          const listWord = (r) => neighbours.element(r.add(1).mul(N).add(j))
          const visit = (k, y, z, tag) => {
            const candidate = source.element(k).toVar()
            const q = candidate.xyz
            const d = p.sub(q).toVar()
            const distanceSq = dot(d, d).toVar()
            let counts = distanceSq.lessThan(reachSq).and(distanceSq.greaterThan(1e-14)).and(k.notEqual(j))
            // the first iteration reads the centres the spheres were sorted by: each counts once, in its own row
            if (first && lean) counts = counts.and(candidate.w.equal(tag))
            else if (first && list !== 'read') {
              const own = this.#cellOf(q)
              counts = counts.and(own.y.equal(y)).and(own.z.equal(z))
            }
            If(counts, () => {
              if (writes) {
                If(distanceSq.lessThan(diameterSq.mul(listReach * listReach)), () => {
                  If(found.lessThan(uint(LIST)), () => {
                    staged(found).assign(k)
                  })
                  found.addAssign(1)
                })
              }
              const distance = sqrt(distanceSq).toVar()
              const normal = d.div(distance).toVar()
              // the higher sphere takes the larger share (stacking); evenly split without it
              let share = float(0.5)
              if (!lean) {
                const rise = dot(q.sub(p), u.up).mul(self.w)
                share = float(1).div(exp(u.stacking.mul(rise)).add(1)).toVar()
              }
              const before = previous.element(k).xyz.toVar()
              // the pair's relative motion over the substep
              const relative = moved.sub(q.sub(before)).toVar()
              if (wide) {
                // 1 in contact, falling smoothly to 0 at the reach. Split as the contact splits its push in contact,
                // so the two cancel; evenly short of it, where per-pair shares would add up to a force along gravity
                const falloffAt = (r) => {
                  const t = clamp(float(1).sub(r.sub(u.diameter).mul(u.inverseBand)), 0, 1)
                  return t.mul(t).mul(float(3).sub(t.mul(2)))
                }
                const falloff = falloffAt(distance).toVar()
                crowd.addAssign(falloff)
                const split = select(distance.lessThan(u.diameter), share.mul(2), float(1))
                if (ahead) {
                  // cohesion where the pair will be half the interval on: held from the measurement, it would lag a
                  // turning pair and spin a rotating clump up
                  const later = d.add(relative.mul(u.halfInterval)).toVar()
                  const laterSq = dot(later, later).toVar()
                  const laterDistance = sqrt(max(laterSq, 1e-30)).toVar()
                  const direction = select(laterSq.greaterThan(1e-14), later.div(laterDistance), normal)
                  const together = direction.mul(falloffAt(laterDistance).mul(u.cohesionStep))
                  const pair = together.add(relative.mul(falloff.mul(u.viscosityStep)))
                  pull.subAssign(lean ? pair : pair.mul(split))
                } else {
                  const weight = lean ? falloff : falloff.mul(split)
                  pull.subAssign(normal.mul(u.cohesionStep).add(relative.mul(u.viscosityStep)).mul(weight))
                }
              }
              If(distance.lessThan(u.diameter), () => {
                const depth = u.diameter.sub(distance).toVar()
                correction.addAssign(normal.mul(depth.mul(share)))
                if (!lean) {
                  // the part of the overlap the pair already had when the substep began, which moves them apart
                  // without speeding them up: left to count as motion, it throws the spheres of a stacked pile back up
                  const overlapBefore = max(u.diameter.sub(length(start.sub(before))), 0)
                  settling.addAssign(normal.mul(min(depth, overlapBefore).mul(share)))
                }
                // friction: the pair's tangential slip over the substep, cancelled within the cone
                const slip = relative.sub(normal.mul(dot(relative, normal))).toVar()
                const slipLength = length(slip)
                const keep = select(
                  slipLength.lessThan(u.staticFriction.mul(depth)),
                  float(1),
                  min(u.friction.mul(depth).div(max(slipLength, 1e-12)), 1),
                )
                correction.subAssign(slip.mul(keep.mul(share)))
                contacts.addAssign(1)
              })
            })
          }
          if (list === 'read') {
            const listed = neighbours.element(j).toVar()
            If(listed.greaterThan(uint(LIST)), () => {
              this.#forEachCandidate(p, visit)
            }).Else(() => {
              const word = packed ? uint(0).toVar() : null
              Loop({ start: uint(0), end: listed, type: 'uint', condition: '<', name: 'entry' }, ({ entry }) => {
                if (packed) {
                  // two slots a word, the low half first
                  If(entry.bitAnd(1).equal(uint(0)), () => {
                    word.assign(listWord(entry.shiftRight(1)))
                  })
                  visit(word.shiftRight(entry.bitAnd(1).mul(16)).bitAnd(uint(0xffff)).toVar())
                } else visit(listWord(entry).toVar())
              })
            })
          } else {
            this.#forEachCandidate(p, visit, {
              reach: wide ? 2 : 1,
              // the first iteration's centres are the sorted ones: only the cells within reach
              within: first ? (wide ? sqrt(u.reachSq) : writes ? u.diameter.mul(listReach) : u.diameter) : null,
              tagged: first && lean,
            })
          }
          if (writes) {
            neighbours.element(j).assign(found)
            const stored = min(found, uint(LIST)).toVar()
            // a SIMD group's 32 lanes write a word each side by side: one 128-byte line
            const words = packed ? stored.add(1).shiftRight(1) : stored
            Loop({ start: uint(0), end: words, type: 'uint', condition: '<', name: 'line' }, ({ line }) => {
              if (packed) {
                const n = line.mul(2)
                const high = select(n.add(1).lessThan(stored), staged(n.add(1)), uint(0))
                listWord(line).assign(staged(n).bitOr(high.shiftLeft(16)))
              } else listWord(line).assign(staged(line))
            })
          }
          const scale = u.relaxation.div(max(contacts, 1))
          p.addAssign(correction.mul(scale))
          if (wide) {
            // more neighbours than a dense packing's, as where spheres are pressed together, share the pull: crowding
            // can't make it grow
            const id = uint(sortedStates.element(j).w)
            pulls.element(id).assign(vec4(pull.mul(u.referenceWeight.div(max(crowd, u.referenceWeight))), 0))
          }
          target.element(j).assign(vec4(confine(p), self.w))
          if (!lean) {
            const shift = settling.mul(scale)
            if (first) settled.element(j).assign(vec4(start.add(shift), 0))
            else settled.element(j).addAssign(vec4(shift, 0))
          }
        })
        if (reused && first && list === 'read') {
          If(j.equal(uint(0)), () => {
            clock.element(0).addAssign(uint(1))
          })
        }
      })()
        .compute(N, [WORKGROUP])
        .setName(
          `grainsSolve${wide ? 'Cohesive' : ''}${ahead ? 'Ahead' : ''}${lean ? 'Lean' : ''}${reused ? 'Reused' : ''}` +
            (listNames[list] ?? ''),
        )

    // A substep's end for the sphere in slot j: its centre and its velocity, from the change of position, with floor
    // friction, the speed limit and sleep.
    const endMotion = (source, j, lean = false) => {
      const p = source.element(j).xyz.toVar()
      // where it started, moved on by the overlaps the substep began with: those add no speed. Lean, nothing settles
      const before = (lean ? previous : settled).element(j).xyz.toVar()
      // resting on the floor, or on a collider's top
      const resting = select(p.y.lessThan(u.boundsMin.y.add(u.radius.mul(1.01))), 1, 0).toVar()
      forEachCollider((lo, hi) => {
        const away = p.sub(clamp(p, lo, hi)).toVar()
        const gap = length(away)
        If(gap.lessThan(u.radius.mul(1.01)).and(away.y.greaterThan(gap.mul(0.7))), () => {
          resting.assign(1)
        })
      })
      If(resting.greaterThan(0.5), () => {
        const slide = p.xz.sub(before.xz).mul(u.floorFriction)
        p.assign(vec3(p.x.sub(slide.x), p.y, p.z.sub(slide.y)))
      })
      const v = p.sub(before).div(u.dt).toVar()
      const speed = length(v).toVar()
      If(speed.lessThan(u.sleepSpeed), () => {
        v.assign(vec3(0))
      }).ElseIf(speed.greaterThan(u.maxSpeed), () => {
        v.mulAssign(u.maxSpeed.div(speed))
      })
      return { p, v }
    }

    const finalizeFrom = (source, lean) =>
      Fn(() => {
        const j = instanceIndex
        If(j.lessThan(u.count), () => {
          const { p, v } = endMotion(source, j, lean)
          positions.element(j).assign(vec4(p, u.radius))
          velocities.element(j).assign(vec4(v, 0))
          states.element(j).assign(sortedStates.element(j))
        })
        If(j.equal(uint(0)), () => {
          clock.element(0).addAssign(uint(1))
        })
      })()
        .compute(N, [WORKGROUP])
        .setName(lean ? 'grainsFinalizeLean' : 'grainsFinalize')

    // One substep's end and the next's prediction in one, each sphere in the slot it has: what finalize, predict and
    // scatter do between them, without the sort. The clock still counts the substep ending here.
    const proceedFrom = (source) =>
      Fn(() => {
        const j = instanceIndex
        If(j.lessThan(u.count), () => {
          const { p, v } = endMotion(source, j)
          previous.element(j).assign(vec4(p, u.radius))
          const state = sortedStates.element(j).toVar()
          const { predicted, bears } = predictMotion(p, v, state, this.#timeAt(clock.element(0).add(uint(1))))
          this.#predicted[0].element(j).assign(vec4(predicted, bears))
          if (stateHook) sortedStates.element(j).assign(state)
        })
      })()
        .compute(N, [WORKGROUP])
        .setName('grainsProceed')

    // The spheres in their starting order.
    const order = Fn(() => {
      const j = instanceIndex
      If(j.lessThan(u.count), () => {
        const id = uint(states.element(j).w)
        this.#byId.element(id).assign(positions.element(j))
        this.#velocitiesById.element(id).assign(velocities.element(j))
      })
    })()
      .compute(N, [WORKGROUP])
      .setName('grainsOrder')

    const [a, b] = this.#predicted
    // A substep's kernels, full or lean
    const kernels = (lean) => ({
      predict: predictFrom(lean),
      // the first iteration, the later ones alternating, and the first measuring cohesion and viscosity, for every
      // substep or held for a few (ahead)
      solve: [
        solveFrom(a, b, { first: true, lean }),
        solveFrom(b, a, { lean }),
        solveFrom(a, b, { lean }),
        solveFrom(a, b, { first: true, wide: true, lean }),
        solveFrom(a, b, { first: true, wide: true, lean, ahead: true }),
      ],
      // after an even number of iterations the last result is in a, after an odd number in b
      finalize: [finalizeFrom(a, lean), finalizeFrom(b, lean)],
    })
    this.#passes = {
      reset,
      scatter,
      order,
      full: kernels(false),
      lean: {
        ...kernels(true),
        // a measuring first iteration that also lists the neighbours, and the later ones reading the list, alternating
        listing: [false, true].map((ahead) =>
          solveFrom(a, b, { first: true, wide: true, lean: true, list: 'write', ahead }),
        ),
        listed: [solveFrom(a, b, { lean: true, list: 'read' }), solveFrom(b, a, { lean: true, list: 'read' })],
      },
      // for reuseNeighbours: a step's first iteration, which lists the neighbours, a later substep's first and the other
      // iterations, alternating, which read them, and the passage from a substep to the next
      reused: {
        listing: solveFrom(a, b, { first: true, list: 'write', reused: true }),
        first: solveFrom(a, b, { first: true, list: 'read', reused: true }),
        later: [solveFrom(a, b, { list: 'read', reused: true }), solveFrom(b, a, { list: 'read', reused: true })],
        proceed: [proceedFrom(a), proceedFrom(b)],
      },
    }
  }
}

function freeAttribute(renderer, attribute) {
  const { backend } = renderer
  if (!backend.has(attribute) || backend.get(attribute).buffer === undefined) return
  if (renderer._attributes?.has(attribute)) {
    renderer._attributes.delete(attribute)
  } else {
    backend.destroyAttribute(attribute)
    renderer.info.destroyAttribute(attribute)
  }
}
