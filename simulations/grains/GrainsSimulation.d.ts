// Sand on the GPU for WebGPURenderer: equal spheres, grains that gravity and a force field move and that never stay
// overlapped, settling into piles, pouring and packing like sand or beads. They move in fixed steps, the same at any
// frame rate:
//
//   const spheres = new GrainsSimulation(new THREE.BufferAttribute(centres, 3), {
//     radius: 0.01,
//     bounds: new THREE.Box3(new THREE.Vector3(-4, 0, -4), new THREE.Vector3(4, 6, 4)), // walls; min.y the floor
//     force: (position, velocity, id, state, time) => attraction(position).sub(velocity), // TSL acceleration, m/s²
//   })
//   // sphere i as instance i, its centre from the buffer in starting order
//   material.positionNode = positionLocal.add(spheres.spheresByIdNode.element(instanceIndex).xyz)
//   renderer.setAnimationLoop(() => {
//     spheres.update(renderer, timer.getDelta()) // seconds
//     renderer.render(scene, camera)
//   })

import { Box3, BufferAttribute, Node, StorageBufferNode, StorageInstancedBufferAttribute, Vector3 } from 'three/webgpu'

export interface GrainsSimulationOptions {
  /** Every sphere's radius, m. */
  radius: number
  /**
   * The walls; min.y is the floor, and the top is open. The simulation's grid covers them, at most 1024 diameters
   * along each axis.
   */
  bounds: Box3
  /** Boxes the spheres stay out of, such as a bench or a step: at most 16. Also the `colliders` property. */
  colliders?: Box3[]
  /**
   * TSL acceleration on each sphere besides gravity, m/s². `id` is the sphere's index in the starting positions
   * (uint), `state` its three floats, `time` the simulated seconds at the step's start.
   */
  force?: (
    position: Node<'vec3'>,
    velocity: Node<'vec3'>,
    id: Node<'uint'>,
    state: Node<'vec3'>,
    time: Node<'float'>,
  ) => Node<'vec3'>
  /** TSL: each step's new three floats of a sphere (colours, phases, flags), which follow it as the spheres move. */
  state?: (
    state: Node<'vec3'>,
    position: Node<'vec3'>,
    velocity: Node<'vec3'>,
    id: Node<'uint'>,
    time: Node<'float'>,
  ) => Node<'vec3'>
  /** The three floats' starting values (itemSize 3); zeros without. */
  states?: BufferAttribute
}

export declare class GrainsSimulation {
  /** @param positions The spheres' starting centres (itemSize 3); their count is fixed. */
  constructor(positions: BufferAttribute, options: GrainsSimulationOptions)
  readonly isGrainsSimulation: true
  /** Acceleration on every sphere, m/s². Default (0, −9.81, 0). */
  gravity: Vector3
  /**
   * The walls; min.y is the floor. Walls moved past the ones the simulation was made with still hold, the spheres
   * beyond sharing the grid's edge cells, which is slower.
   */
  bounds: Box3
  /** Boxes the spheres stay out of, in world space: at most 16. Change them in place, or set a new array. */
  colliders: Box3[]
  /** Seconds a step simulates: an update runs the time it's given in whole steps and carries the rest. Default 1/60. */
  timeStep: number
  /**
   * Steps an update runs at most: a longer frame slows the spheres down instead of catching up. Default 2: about a
   * frame's steps and one more, since a frame that catches up runs late too, and the frame rate would stay down.
   */
  maxSteps: number
  /** Substeps per step: more keeps fast spheres from passing through each other. Default 2. */
  substeps: number
  /** Passes pushing overlapping spheres apart per substep: more packs them firmer. Default 2. */
  iterations: number
  /** Simulated seconds per real second. Default 1. */
  timeScale: number
  /** How quickly the air slows the spheres, per second. Default 0.2. */
  damping: number
  /** How far each push apart overshoots, from 1 to 2: higher settles faster, too high jitters. Default 1.5. */
  relaxation: number
  /**
   * How much more a sphere lower in a pile holds its place than the one on it, so piles stand instead of sagging
   * layer by layer. 0 shares every push evenly, as does any cohesion, which holds piles up itself. Default 3.
   */
  stacking: number
  /**
   * How strongly neighbouring spheres pull together, m/s² on a sphere packed among others: wet sand, which lands in a
   * soft heap and holds steeper sides instead of splashing. About 250 damp, 400 wet. The most it can hold grows with
   * the substeps and the radius (590 at 16 substeps for spheres of 8 mm): past it, it warns once and holds that.
   * 0 is dry. Default 0.
   */
  cohesion: number
  /** How far cohesion and viscosity reach, centre to centre, in diameters: 1.1 to 2. Default 1.5. */
  cohesionRange: number
  /**
   * How quickly neighbouring spheres stop moving apart or together, per second, so a falling mass slumps as one;
   * strongest near 800 at 16 substeps. 0 is off. Default 0.
   */
  viscosity: number
  /**
   * Measures the pull between neighbours (cohesion and viscosity) only every n substeps and reuses it in between:
   * faster, the pull a little less exact. The substeps in between skip the search for every sphere within
   * `cohesionRange`, the costliest part of a substep. Each pull is aimed where its pair will be halfway to the next
   * measurement, so a spinning clump doesn't speed up. Strong viscosity lowers n, since damping reused from an earlier
   * substep could overshoot: n × viscosity × the substep's length stays under ln 2 (0.69), so at 16 substeps of the
   * default 1/60 s step, viscosity above about 330 measures every substep. 1 to 4; 1 measures every substep. Default 1.
   */
  cohesionInterval: number
  /**
   * Looks for each sphere's neighbours once a step instead of in every iteration: about half the time a step takes, and
   * more with more substeps. For spheres that move along together: one that comes from more than 0.3 diameters away
   * within a step goes unnoticed until the next, so fast spheres sink deeper into each other first. It can change from
   * one update to the next. No effect with cohesion or viscosity. Default false.
   */
  reuseNeighbours: boolean
  /** Friction between sliding spheres. Default 0.4. */
  friction: number
  /** Friction holding touching spheres still: below it they stick. Default 0.6. */
  staticFriction: number
  /** The share of a sphere's sliding on the floor stopped each step, 0 to 1. Default 0.5. */
  floorFriction: number
  /** The spheres' top speed, m/s. Default 20. */
  maxSpeed: number
  /** The most a sphere moves in a step, in diameters: past about one, spheres pass through each other. Default 0.5. */
  maxStep: number
  /** Spheres slower than this, m/s, stop. Default 0.001. */
  sleepSpeed: number
  /** The number of spheres. */
  readonly count: number
  /** Every sphere's radius. */
  readonly radius: number
  /** The spheres, xyz centre and w radius, in the grid's order, which changes every step. */
  readonly spheres: StorageInstancedBufferAttribute
  /** The spheres in the grid's order, as a vec4 storage node. */
  readonly spheresNode: StorageBufferNode<'vec4'>
  /**
   * The spheres in their starting order, xyz centre and w radius: sphere i at index i, for drawing it as instance i or
   * reading it back with `renderer.getArrayBufferAsync()`. Written at the end of each update.
   */
  readonly spheresById: StorageInstancedBufferAttribute
  /** The spheres in their starting order, as a vec4 storage node. */
  readonly spheresByIdNode: StorageBufferNode<'vec4'>
  /** The spheres' velocities (xyz) as a vec4 storage node, in the grid's order. */
  readonly velocitiesNode: StorageBufferNode<'vec4'>
  /**
   * The spheres' velocities (xyz) in their starting order, as a vec4 storage node: to draw sphere i between steps
   * (`spheresById` + velocity × the time past the last step), or for its motion vectors.
   */
  readonly velocitiesByIdNode: StorageBufferNode<'vec4'>
  /** Per sphere in the grid's order: xyz its three floats, w its index in the starting positions. */
  readonly statesNode: StorageBufferNode<'vec4'>
  /** Simulated seconds, read on the GPU. */
  readonly timeNode: Node<'float'>
  /** Simulated seconds since the start or the last reset: the hooks' `time` at the next update's first step. */
  readonly time: number
  /** Steps simulated since the start or the last reset. */
  readonly steps: number
  /**
   * How far, as a share of a step, the time updates were given has run past the last step: to draw the spheres between
   * the last two steps, as smoothly as the frame rate.
   */
  readonly alpha: number
  /** The index in the starting positions (uint) of the sphere at `slot` in the grid's order. */
  idOf(slot: Node<'uint'>): Node<'uint'>
  /** The three floats of the sphere at `slot` in the grid's order. */
  stateOf(slot: Node<'uint'>): Node<'vec3'>
  /**
   * Calls `callback(slot)` for every sphere in the 27 grid cells around `position`: every sphere within a diameter of
   * it, and some farther. In a compute pass or a material, until the next update. With `reuseNeighbours` the cells are
   * the last step's first ones, so a sphere that has moved since can be missed near the edge of that diameter.
   */
  forEachNeighbour(position: Node<'vec3'>, callback: (slot: Node<'uint'>) => void): void
  /** Puts every sphere back where it started at the next update. */
  reset(): this
  /** Advances the spheres by `delta` seconds, scaled by timeScale, in whole steps of timeStep; 0 holds them still. */
  update(renderer: { compute(nodes: Node[]): unknown }, delta: number): this
  dispose(): void
}
