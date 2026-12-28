# Area light

Soft shadows and faster, more flexible shading for three.js's `RectAreaLight`:

- **`RectAreaLightShadow`:** accurate ray-traced soft shadows, sharp where things touch and softer further away.
- **`FastRectAreaLight`:** a faster drop-in replacement for `RectAreaLight`.
- **`RectAreaLightWrap`:** wrap lighting that reaches further round the object to give it a softer shading look, on the materials you pick.

<a href="https://three-advanced-techniques.com/rendering/area-light/"><img src="index.webp" alt="Area light demo" width="600"></a>

#### Live link: https://three-advanced-techniques.com/rendering/area-light/

## Usage

```sh
npm install three three-advanced-techniques
```

### RectAreaLightShadow

Accurate soft shadows, ray-traced in screen space toward the light's whole area. Each pixel traces rays through a fitted shadow map toward a few points on the light, after Xie, Tabellion and Pearce, [_Soft Shadows by Ray Tracing Multilayer Transparent Shadow Maps_](https://doi.org/10.2312/EGWR/EGSR07/265-276) (2007), and the frames accumulate and filter in the order of Schied et al., [_Spatiotemporal Variance-Guided Filtering_](https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced) (2017).

```js
import * as THREE from 'three/webgpu'
import { RectAreaLightShadow } from 'three-advanced-techniques' // also gives three's RectAreaLight its LTC tables

const light = new THREE.RectAreaLight('#fff0dc', 30, 1.2, 0.7) // a softbox overhead
light.position.set(0, 3.5, 0)
light.lookAt(0.3, 0, 0.3)
scene.add(light)
character.traverse((child) => (child.castShadow = true)) // receivers need a MeshStandardNodeMaterial or MeshPhysicalNodeMaterial

const shadow = new RectAreaLightShadow(light, {
  rayLength: 6, // metres each ray reaches toward the light, 5 by default
})
await shadow.compileAsync(renderer, scene, camera)

renderer.setAnimationLoop(() => {
  mixer.update(delta) // every pose and transform first
  shadow.render(renderer, scene, camera) // then the mask, before the beauty
  renderer.render(scene, camera) // or renderPipeline.render()
})
```

The shadow takes over `light.colorNode`, multiplying the light by a screen-space mask, so it follows the light's `color`, `intensity`, `width` and `height` as they change. Call `render()` once a frame, outside any `RenderPipeline`; one shadow serves one light. `getDebugNode('mask')` shows the mask full-screen, and `RectAreaLightShadowHelper` draws the caster boxes and the fitted shadow camera.

### FastRectAreaLight

A drop-in `RectAreaLight` that looks nearly the same and costs less: two or more lights, or one on a clearcoat material, cost about half as much, and a single light on a standard material 16–20% less. It also fixes two things: rough shiny surfaces no longer lose light, and matte surfaces are no longer too bright where the light grazes them.

```js
import { FastRectAreaLight } from 'three-advanced-techniques'

scene.add(new FastRectAreaLight('#fff0dc', 30, 1.2, 0.7)) // color, intensity, width, height

// cheaper approximations of the matte light and the reflections
scene.add(new FastRectAreaLight('#fff0dc', 30, 1.2, 0.7, { diffuse: 'disk', specular: 'representativePoint' }))
```

The options are built into the shaders, so to change one, replace the light. `{ energyConservation: false, horizonClip: 'analytic' }` renders what `RectAreaLight` renders.

### RectAreaLightWrap

Light that wraps further round forms so their far side isn't black, for one rect light on the materials you pick. It layers over three's `RectAreaLight` shading and over `FastRectAreaLight`'s, which it keeps. Other materials, and other lights, keep their own shading.

```js
import { RectAreaLightWrap } from 'three-advanced-techniques'

const wrap = new RectAreaLightWrap(light, {
  amount: 0.7, // how far the light reaches round forms: 0 as three lights them, 1 all the way round
  strength: 1, // scales the light the wrap adds
})
character.traverse((child) => child.isMesh && wrap.apply(child.material))

wrap.amount = 0.4 // both are live properties; turning the amount on or off from 0 rebuilds the shaders
```

The wrap is a few instructions on the light the material already shades, with no extra pass, and compiled in only while it's on: at 0 the light renders exactly as it does without it. The wrap reads three's own diffuse falloff, which is already a wrap formula whose width is fixed by how large the light looks, and widens it inside the cut-off at the horizon rather than on top of it, so the side facing the light keeps its brightness (Green, [_Real-Time Approximations to Subsurface Scattering_](https://developer.nvidia.com/gpugems/gpugems/part-iii-materials/chapter-16-real-time-approximations-subsurface-scattering), 2004; Hill, [_Righting Wrap_](https://blog.selfshadow.com/2011/12/31/righting-wrap-part-1/), 2011). A shadow darkens a form's own far side too, so under one the wrap shows less there.

## Why the shadow is fast

Soft shadows from an area light usually take many rays per pixel, or many shadow maps. This one takes a few per pixel per frame, and only where they can hit something.

- **Rays only near objects.** A pixel traces only toward the objects that could shade it.
- **Still objects are drawn once.** Walls and furniture get a shadow map of their own, redrawn only when one of them or the light moves. What does move gets a second, smaller map fitted tightly around it. Objects change map by themselves as they start or stop moving.
- **Empty space is skipped.** A ray jumps over whole blocks of the shadow map where it can't hit anything.
- **Few rays, many frames.** Each pixel traces 4 rays a frame and averages them over up to 16 frames.
- **Half resolution.** The shadow is computed at half the screen's resolution and sharpened back along object edges.

## What the shadow improves

- **No smearing behind moving objects.** A running character's shadow keeps up with it, while still shadows stay smooth.
- **Shadows that touch their objects.** The shadow starts right at the object's outline, with no bright gap between them.
- **Hidden objects still cast.** An object behind another, seen from the light, keeps its own shadow: the shadow map stores two layers of depth.
