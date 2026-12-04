# Screen-space reflections

Cheap Screen-space Reflections found by Newton's method on the depth buffer instead of a ray march, after Mayer, Assarsson and Sintorn, [_Ultrafast Screen-Space Refractions and Caustics via Newton's Method_](https://jcgt.org/published/0015/01/03/paper.pdf) (2026).

<a href="https://three-advanced-techniques.com/rendering/screen-space-reflections/"><img src="index.webp" alt="Screen-space reflections demo" width="600"></a>

#### Live link: https://three-advanced-techniques.com/rendering/screen-space-reflections/

<a href="https://three-advanced-techniques.com/examples/neon-hallway.html"><img src="../../examples/screenshots/neon-hallway.webp" alt="Neon Hallway demo" width="600"></a>

#### Live link: https://three-advanced-techniques.com/examples/neon-hallway.html

## Usage

```js
import * as THREE from 'three/webgpu'
import { mrt, output, pass, rtt, velocity } from 'three/tsl'
import { traa } from 'three/addons/tsl/display/TRAANode.js'
import { ssr, ssrComposite, ssrGBuffer } from 'three-advanced-techniques'

const scenePass = pass(scene, camera, { samples: 0 })
scenePass.setMRT(mrt({ output, velocity, ...ssrGBuffer() }))
const velocityTexture = scenePass.getTexture('velocity')
velocityTexture.type = THREE.HalfFloatType // RG16F
velocityTexture.format = THREE.RGFormat

const color = scenePass.getTextureNode()
const reflections = ssr(color, scenePass, { thickness: 0.2, blurScale: 0.8, smear: 1.5 })
const composite = ssrComposite(color, reflections, scene.environment, {
  environmentIntensity: () => scene.environmentIntensity,
  environmentRotation: scene.environmentRotation,
})

const renderPipeline = new THREE.RenderPipeline(renderer)
renderPipeline.outputNode = traa(
  rtt(composite, null, null, { type: THREE.HalfFloatType }),
  scenePass.getTextureNode('depth'),
  scenePass.getTextureNode('velocity'),
  camera,
)
```

For a composite of your own, `ssrReflectionDelta()` gives what `ssrComposite()` adds over the Fresnel term, blurred. Both demos build theirs that way: the street projects the environment on its box and smears the road's wet film into streaks (`smear: 1.5`), and the Neon Hallway has no environment at all.

## Why it's fast

The usual ray march steps along each reflected ray, reading the depth buffer every pixel or two until it hits something: hundreds of reads for a long reflection. This one needs a few.

- **A few jumps instead of many steps.** Newton's method jumps straight to where the ray meets the surface below it: one jump on a flat floor, a few on a curved one, however long the reflection.
- **Last frame's answer first.** Each pixel starts from where its reflection landed last frame, so a reflection that hasn't changed is only checked, not searched for.
- **It skips what you won't see.** Pixels too rough or too faint to reflect take the environment map instead.
- **Optional half resolution.** `resolutionScale: 0.5` traces a quarter of the pixels.
- **Small blur passes.** The blur runs at half resolution and below, a few passes each smaller than the last.

## What it improves

- **Sharp on smooth surfaces, blurry on rough ones.** A mirror, at roughness 0, shows a crisp image. A rougher surface blurs it the way brushed or worn metal does: sharp where an object touches the floor, softer the farther it stands behind the mirror, and stretched down the floor when you look across it. The roughness sets how wide, fading in up to 0.15 so a puddle meets the wet asphalt around it without a seam, and `blurScale`, `blurShare` and `smear` shape the rest.
- **Light spreads past the outline.** Each reflected point is spread by its own blur, so a neon tube's reflection glows past its edges instead of staying a thin, softened line.
- **Still while the camera moves.** Every weight is smooth and nothing is jittered, so the blur doesn't band, crawl or flicker.
- **Steady reflections of thin lights.** Anti-aliasing shifts the camera by a fraction of a pixel every frame, so a thin, bright line such as a neon tube covers a few more or fewer pixels each time, and its blurred reflection would pulse. Blurred reflections read the scene's colour averaged over the last few frames instead, so they hold still. Where something moves, that average is checked against what the pixel shows now, so nothing trails. A light switching on or off still shows at once; a smaller change in brightness, with nothing moving, eases in over about ten frames. A mirror's sharpest detail keeps this frame's colour, which anti-aliasing smooths as it does the rest of the scene, so it stays crisp. `stableColor: false` turns it off and saves one full-screen pass, which is skipped anyway while nothing reads it.
- **Strongest at grazing angles.** Surfaces reflect more as you look across them and less as you look straight down, like real materials, and replace the environment's reflection instead of adding to it, so they don't get too bright.
- **No ghost reflections.** Each hit is checked against the surface it lands on, so nothing shows up in a reflection where it isn't.
- **No hard edges.** Reflections of what's off screen fade smoothly into the environment instead of cutting off.
- **Solid objects, when you ask.** The screen shows only the front of things, so a reflection that passes under a car or behind a pillar would show what's behind it. `backFaces: true` renders the scene's back faces too, one more pass of the scene, and such a reflection hits the object instead; a function, `backFaces: (object) => …`, picks which objects count (keep hollow ones out).
