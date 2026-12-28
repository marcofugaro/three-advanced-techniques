# Screen-space global illumination

Diffuse indirect light and ambient occlusion from a single horizon march over the depth buffer, at half resolution. Each pixel marches a slice of its hemisphere to both sides, and a 32-bit visibility bitmask records the angles each sample blocks. Newly blocked angles gather the radiance of the surface that blocks them, and the blocked share is the occlusion. Temporal reprojection and a variance-guided à-trous filter denoise both, and a bilateral upsample guided by depth and normals brings them to full resolution. After Therrien et al., [_Screen Space Indirect Lighting with Visibility Bitmask_](https://arxiv.org/abs/2301.11376) (2023), denoised as in Schied et al., [_Spatiotemporal Variance-Guided Filtering_](https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced) (2017) and [_Gradient Estimation for Real-Time Adaptive Temporal Filtering_](https://cg.ivd.kit.edu/atf.php) (2018).

<a href="https://three-advanced-techniques.com/rendering/ssgi/"><img src="index.webp" alt="Screen-space global illumination demo" width="600"></a>

#### Live link: https://three-advanced-techniques.com/rendering/ssgi/

## Usage

The scene pass writes its colour, the surfaces' own colour, their normals and their motion. The node gives back the bounced light and the occlusion: the composite multiplies the scene by the occlusion and adds the light, tinted by each surface's colour.

```js
import * as THREE from 'three/webgpu'
import { diffuseColor, mrt, normalView, output, pass, vec4, velocity } from 'three/tsl'
import { ssgi } from 'three-advanced-techniques'

const scenePass = pass(scene, camera, { samples: 0 })
scenePass.setMRT(mrt({ output, diffuseColor, normal: normalView, velocity }))
const beauty = scenePass.getTextureNode('output')
const albedo = scenePass.getTextureNode('diffuseColor')

const indirect = ssgi(
  beauty,
  scenePass.getTextureNode('depth'),
  scenePass.getTextureNode('normal'),
  scenePass.getTextureNode('velocity'),
  camera,
  { resolutionScale: 0.5 }, // half the scene pass's width and height
)
// rgb: the bounced light, a: the occlusion, at the scene pass's resolution
const [result] = indirect.bilateralUpsample([indirect.getTextureNode()])

const renderPipeline = new THREE.RenderPipeline(renderer)
renderPipeline.outputNode = vec4(beauty.rgb.mul(result.a).add(albedo.rgb.mul(result.rgb)), beauty.a)
```

With TAAU, hand it the composite as its colour, and on a camera cut call `resetHistory()` on both. The normals can also come from an opaque prepass, packed into 8 bits per channel: pass `sample((uv) => unpackRGBToNormal(prePass.getTextureNode().sample(uv)))` as the normal node.

## Why it's fast

Gathering light in screen space reads the depth and the colour many times per pixel, and cleaning up its noise reads the result many times again. This one keeps both cheap.

- **Half resolution, inputs copied once.** It runs at half resolution, on one small copy of the depth, normals and colour made per frame, so every later read touches a quarter of the pixels.
- **One search, both effects.** Each step marks the angles it hides above the pixel in a 32-bit mask: the hidden share is the occlusion, and only newly hidden angles gather light, so the same steps give both, with no light counted twice.
- **Far steps read a coarser depth.** When the light reaches further than the occlusion, its far steps read a depth averaged over 4×4 pixels, a sixteenth of the data.
- **A compact colour copy.** The colour the search gathers is packed into 4 bytes per pixel instead of 8 where the GPU can render to that format.
- **The background skips the search.** Background pixels are dropped before the search starts, which tile-based GPUs, like Apple's, skip whole.
- **A tiny map of what moves.** What's near a moving object is found on a grid of at most 24×24 cells, not pixel by pixel, so keeping its light up to date costs little.
- **Shared smoothing.** The light and the occlusion are smoothed together, sharing each blur pass's weights and reads.
- **No full-size texture.** The final upscale runs inside your composite's shader.

## What it improves

- **Bounced, tinted light.** Lit surfaces light their neighbours in their own colour, so shadows aren't flat black and colours bleed into each other as in real rooms.
- **Smooth, not grainy.** The sampling pattern shifts every frame and the frames blend together; where there's little history yet, such as just-uncovered areas, a wider blur hides the noise.
- **No trails in motion.** Past frames are kept only where they land on the same surface, and the faster an object moves, in any direction, the fewer are kept on it and on what's beside it. So light and shade don't drag behind moving objects and the camera, and a thrown object takes its tint along instead of leaving it on its neighbours. `motionResponse` sets how strongly.
- **Clean edges.** The blur and the upscale stop at changes in depth and facing, so light and shade don't bleed across outlines.
- **Lighting changes catch up.** With `antilag` on, it spots where the lighting changed and drops the history there, so a moving light doesn't leave its glow behind.
