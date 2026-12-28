# Grains

Compute shader grain simulation in TSL. `GrainsSimulation` simulates grains that pour, pile up and pack like sand or beads and never stay overlapped, dry or wet.

## GrainsSimulation

Every sphere is moved by gravity and an optional force field, then pushed out of every sphere it overlaps, with friction, in small fixed steps, all on the GPU. After Müller et al., [_Position Based Dynamics_](https://matthias-research.github.io/pages/publications/posBasedDyn.pdf) (2007), Macklin et al., [_Unified Particle Physics for Real-Time Applications_](https://mmacklin.com/uppfrta_preprint.pdf) (2014), and Green, [_Particle Simulation using CUDA_](https://developer.download.nvidia.com/assets/cuda/files/particles.pdf) (2010).

<a href="https://three-advanced-techniques.com/simulations/grains/"><img src="index.webp" alt="Grains demo" width="600"></a>

#### Live link: https://three-advanced-techniques.com/simulations/grains/

### Usage

```js
import * as THREE from 'three/webgpu'
import { instanceIndex, positionLocal } from 'three/tsl'
import { GrainsSimulation } from 'three-advanced-techniques'

const spheres = new GrainsSimulation(new THREE.BufferAttribute(centres, 3), {
  radius: 0.02,
  bounds: new THREE.Box3(new THREE.Vector3(-1, 0, -1), new THREE.Vector3(1, 2, 1)), // walls; min.y is the floor
})

// sphere i drawn as instance i
const material = new THREE.MeshStandardNodeMaterial()
material.positionNode = positionLocal.add(spheres.spheresByIdNode.element(instanceIndex).xyz)
const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.02), material, spheres.count)
mesh.frustumCulled = false
scene.add(mesh)

const timer = new THREE.Timer()
renderer.setAnimationLoop((time) => {
  timer.update(time)
  spheres.update(renderer, timer.getDelta())
  renderer.render(scene, camera)
})
```

### How it works

- **The same at any frame rate:** the spheres move in fixed steps of `timeStep` (1/60 s): a frame runs none, one or a few, and the time left over carries to the next (`utils/FixedTimestep.js`). `alpha` says how far the frame reached into the next step, for drawing between the last two.
- **No springs:** each step moves every sphere freely, then pushes overlapping spheres apart and takes their velocity from how far they actually moved. There is no stiffness to tune, so a pile is as hard at any time step.
- **Sorted by cell:** every step sorts the spheres into a grid of cells one diameter wide, with a counting sort on the GPU, and stores them in that order. A sphere then only tests the spheres of the 27 cells around it, and they sit near it in memory. The first pass of each step skips the cells that come no closer than a diameter, and checks a sphere's distance before anything else.
- **Wet sand:** `cohesion` pulls neighbouring spheres together and `viscosity` slows them moving apart or together, both out to `cohesionRange` diameters, so a poured column lands in a soft heap with steep sides instead of splashing. The pull is measured against the spheres in reach, found in the cells around each sphere that come that close, and shared out where spheres crowd together, so pressing a pile can't make it grow. Measuring it is the costliest part of a substep, so `cohesionInterval` can measure it only every few substeps and reuse it in between: faster, the pull a little less exact. Each reused pull is aimed where its pair will be halfway to the next measurement, so a spinning clump doesn't speed up, and strong viscosity measures more often, since damping reused from an earlier substep could overshoot. While measuring, each sphere also notes its nearest neighbours, and the substep's later passes read that short list instead of searching the cells again. After Monaghan, [_On the Problem of Penetration in Particle Methods_](https://doi.org/10.1016/0021-9991(89)90032-6) (1989), for the viscosity.
- **Piles that stand:** a sphere lower in a pile holds its place more than the one resting on it (`stacking`), so a pile carries its weight down to the floor instead of sagging layer by layer. An overlap a pair already had when its step began parts without speeding the pair up, so a dry pile settles instead of throwing its spheres back up. Cohesion holds a wet pile up by itself and turns both off: with its pull, they would set the spheres moving on their own. Wet sand runs leaner passes for it.
- **Colliders:** up to 16 boxes (`colliders`), such as a bench and its legs, that the spheres stay out of and rest on, with the floor's friction on their tops.
- **Friction:** touching spheres that barely slide stick (`staticFriction`); faster ones slide with `friction`. That is what lets grains pile into slopes.
- **Forces and state:** `force` is a TSL function of each sphere's position, velocity, index and time, `state` three floats per sphere that follow it through the sort, for colours or timers.
- **Drawing:** the spheres are also written in their starting order every update (`spheresById`), so sphere i can be drawn as instance i, or read back to the CPU.
