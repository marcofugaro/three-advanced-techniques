// Screen-space ray-traced soft shadows for THREE.RectAreaLight: sharp at contact, softer with distance, from casters
// that move, deform and animate.
//
//   import { RectAreaLightShadow } from 'three-advanced-techniques'
//
//   const shadow = new RectAreaLightShadow(rectAreaLight, { rayLength: 5 })
//   await shadow.compileAsync(renderer, scene, camera) // once, after loading; no render or compile until it settles
//   renderer.setAnimationLoop(() => {
//     mixer.update(delta) // every pose and transform first
//     shadow.render(renderer, scene, camera) // then the mask: once per frame, before the beauty
//     renderer.render(scene, camera)
//   })
//
// Casters set `castShadow`. Receivers need a MeshStandardNodeMaterial or MeshPhysicalNodeMaterial: other materials take
// no rect-area light.
//
// The estimator traces rays toward `lightSamples` stratified points on the emitter (Xie, Tabellion & Pearce, EGSR
// 2007) through the shadow map, clips each segment to the casters' box, advances the sample set along R2 every frame,
// accumulates the mask over frames, blurs it, and upsamples it into the light. Where a moving caster leaves a texel
// little history, it traces up to `motionLightSamples` rays instead.
//
// The casters share two shadow maps. Those that stand still go into one of `stillMapSize` texels, redrawn only when
// something about them or the light changes. Those that move go into one of `mapSize` texels, fitted round them alone
// and redrawn every frame. A ray is traced through the moving casters' map, then through the still ones' where nothing
// moving blocks it. One map holds them all while the light moves, which redraws every shadow, and where the still ones
// are few and stand among the moving ones.
//
// Each ray is traced exactly, whatever its length: it crosses the shadow map cell by cell through a pyramid of the
// casters' depth spans (each cell holds the nearest and farthest caster depth of the texels under it, and the depths
// that all of them block), skips every cell whose span its depth misses, stops at one that blocks it wherever it
// crosses, and tests the texels it crosses only in the others. A ray is blocked exactly where some texel it crosses
// holds a caster over the depths it passes there, in either of the map's two layers: a caster that two others hide
// from the light's centre is still missed.
//
// How the passes meet the host's scene:
// - Each frame's passes run between `RendererUtils.resetRendererAndSceneState()` and its restore, as three's
//   ShadowNode does, with `autoClearColor`, `autoClearDepth` and `autoClearStencil` forced on. The host's
//   background, MRT, override material, render-object function, clear colour and clear flags never reach them, and
//   come back untouched.
// - Caster bounds are measured every frame, after `scene.updateMatrixWorld()`, over the visible `castShadow`
//   meshes, lines and points (`traverseVisible`). With `animatedBounds`, skinned, instanced and batched meshes are
//   measured in their live pose (skinnedMeshBounds.js): `Box3.expandByObject` reuses the box three cached at
//   their first use.
// - The boxes of each map's casters are packed into at most `maxCasterBoxes` slots (`mergeCasterBoxes`), and each
//   traced ray is clipped to the hull of the slots it crosses, so a floor ray beside one caster traces that caster's
//   box only.
//   A moving caster's slot also holds last frame's pose where the resolve needs it (below).
// - The casters of the first frame start in the still map, later ones in the moving map. One that moves, by the motion
//   measured with its bounds, leaves the still map at once, and comes back after STILL_FRAMES frames without moving.
//   Casters whose shadow can change without the CPU seeing it always count as moving: `dynamicCasters`, a
//   `positionNode`, a displacement map, a shadow or mask node, a `colorNode` that discards (known once the shadow map
//   has drawn it) or that an alpha test cuts, an `onBeforeShadow()` hook, buffers that compute writes or that three
//   uploads at every draw, and whatever a ClippingGroup or a BundleGroup holds.
// - The still map keeps a list of all it was drawn from (#note()): its casters, their geometry, layers and materials,
//   its camera and the settings baked into it. A frame that finds another list redraws it.
// - Each map's camera is fitted to its casters' own boxes every frame (`autoFitShadowCamera`): their union can reach
//   behind a tilted light that none of them reaches. With that or `shadowMapAutoUpdate` off, one map, `shadowCamera`'s,
//   holds every caster.
// - A shadow map draws its `castShadow` meshes, lines and points through a render-object filter that wraps each draw
//   in their `onBeforeShadow()` and `onAfterShadow()`, as three's shadow pass does, so a casting child of a
//   non-casting mesh still casts and no `visible` flag is ever written.
//   Sprites don't cast: they have no caster box, and the override would draw them without their billboarding.
//   Skinned, instanced and batched casters are drawn there unculled: three culls them by a sphere it measured at
//   their first use, which their animation can leave. The prepass draws meshes only: lines, points and sprites take
//   no rect-area light. It sees the main camera's layers, or `prepassLayers`, which can swap a costly mesh for a
//   stand-in.
// - Both passes' overrides write with blending and fog off, and take each source material's `side` (its
//   `shadowSide`, when set, in the shadow map), its alpha (`map` × `colorNode` alpha, in the shadow map only
//   of a source that uses alpha, and there × `castShadowNode` alpha) and its `maskShadowNode` (shadow map) or `maskNode`, by three's shadow-node rule, through
//   MotionVectorMaterial.js's renderObjectWithSourceAlpha(). The side rule is three's for VSM maps: three's default
//   maps flip `side` when `shadowSide` is null, and this keeps the faces the source draws. Three keys a
//   render object by the override, not by its source, so each cut-out source draws under a pass id of its own, and
//   alpha-tested sources through a copy of the override, which keeps the `alphaTest` the renderer copies over from
//   crossing 0 and rebuilding every render object. Blending stays off because the override inherits `transparent` as
//   null, which turns it on, and blending is invalid on the R8 shadow target.
// - The shadow map's colour target is R8 and never written: the trace reads its depth. With `shadowMapLayers` 2, a
//   second pass keeps the nearest caster surface past the first layer, so a caster another hides from the light's
//   centre still casts, `rayBias` thick. With `casterThickness: 'backFaces'`, a third pass keeps the casters' nearest
//   back faces, so a first-layer caster spans its real thickness, not `rayBias`. One compute pass then folds the
//   layers into the pyramid of depth spans the trace skips through.
// - A ray leaving a surface the light grazes starts past that surface's own depths in the shadow map, where the map
//   holds the surface at all: each texel stores one depth for a stretch of it, so a ray starting `rayStartOffset` off
//   would meet the surface again, in rows of dots. A receiver the map doesn't hold, such as a floor that casts
//   nothing, keeps `rayStartOffset`, so a thin caster's shadow on it still starts at the caster.
// - With `motionVectors`, the prepass writes each receiver's screen motion, previous view depth and world
//   displacement (MotionVectorMaterial, from a MotionHistory of the shadow's own), never three's `velocity`, which an
//   extra pass would corrupt for the host. With `referenceDepth: 'fragment'` it runs at the mask's resolution, and
//   the upsample takes each shaded fragment's own view depth as its reference, so the light reads no prepass texture.
// - The temporal resolve reprojects each texel by its motion and keeps the history only where it holds the same
//   surface: within `disocclusionDepthRel` of the surface's own previous depth, widened by
//   `disocclusionSlopeTolerance` × the local depth slope on grazing surfaces. A moving receiver keeps the history
//   whose lag stays under `dynamicLagTolerance`. With `edgeAwareHistory`, the history comes from 2×2 texels tested one
//   by one, and the clip box and the seed from the 3×3 texels on the centre's surface, so neither mixes the two sides
//   of a silhouette. With motion vectors, edge-aware and dynamic history all off, it reprojects by the camera alone.
// - With `dynamicHistory` and the accumulator on, the factor pass writes two things about each texel for the resolve.
//   Its rank: the rank by speed of the fastest moving box its rays cross, that of a caster that moved, appeared or
//   vanished (every box, when the light moved). Those boxes are the moving casters' own, and a vanished caster's last
//   one for a frame, packed only with one another into at most 8, not the slots, which also hold still casters: each
//   allows L = 1 + `dynamicLagTolerance` / its own caster's speed frames of history. And its mark: whether the map that
//   holds the moving casters blocked one of its rays. Only a marked texel's shadow can change: one whose rays cross the
//   box between the casters, or beside them, keeps `historyMaxLength` frames of the still casters' shadow. A caster
//   that wasn't in that map last frame left no mark where its shadow was, so its whole box marks for a frame.
//   The resolve takes the highest rank and any mark of the 3×3 texels, and remembers a mark for `dynamicMemory` times
//   the texel's history length, so a shadow that leaves fades as fast as it moved. A marked or remembered texel keeps
//   at most the L of its rank, or the length it has once no moving box is left round it, clipped at
//   `dynamicVarianceClipGamma` deviations: a moving shadow then trails its caster by at most `dynamicLagTolerance`, and
//   a slow caster's shadow keeps a longer history than a fast one's. A marked texel with no history to reproject keeps
//   its seed, this frame's own 3×3 mean, which only a moving receiver's cap shortens. A frame that restarts the history
//   ranks nothing: it holds nothing to smear.
// - Round a moving box's outline only some frames trace `motionLightSamples` rays, and which ones depends on where their
//   first rays went. The resolve weighs each frame by its rays, so the average leans to neither side of the light.
// - A caster's speed is the farthest any point of its box moved since the last frame, each instance's own box for an
//   instanced or batched mesh. Matrices that compute writes, or of a mesh past MAX_MEASURED_INSTANCES, stay unknown:
//   infinitely fast where they are known to change.
// - The history is rounded to steps a half float holds, up or down at random: the target's own rounding goes down, and
//   an average that adds 1/16 of each frame would darken by it.
// - Where a cap (`historyMaxLength`, a moving receiver's or a moving caster's) leaves a texel fewer than
//   `shortHistoryLength` frames, the frame it adds moves from its own texel toward its 3×3 mean (the texels on its
//   surface, with `edgeAwareHistory`) in proportion to the frames it lacks, as REBLUR's history fix does: the
//   neighbours' samples stand in for the missing frames. The camera-only resolve leaves this out. `shortHistoryBlurScale` widens
//   the blur there too, by the same ramp, after either resolve.
// - compileAsync() builds the shadow map's and the prepass's shaders before the first frame, for the sources they draw
//   through their overrides as they are.
// - `render()` syncs the light's colour from `light.color × light.intensity` every frame.
// - Re-enabling clears the history. A scene with no visible caster gets mask 1 and renders nothing. A reversed or
//   logarithmic depth buffer gets a warning and mask 1, since the linearisations assume standard depth. They also
//   assume a perspective main camera: under any other, which gets a warning, the upsample falls back to bilinear
//   across silhouettes and the history never accumulates.
//
// Every material that reads `light.colorNode` refreshes in full each frame: three refreshes a material with
// no node-valued property as SHARED, which rebinds neither the mask target `render()` swaps in nor the mask's
// per-object uniforms (`enabled`, the mask size). And `render()` switches a camera that hasn't rendered yet, an
// ArrayCamera's sub-cameras with it, to the renderer's clip space before copying its projection, as the renderer would
// on the camera's first render: run before the beauty's first frame, the copy would otherwise reconstruct every
// position wrong and seed the history with an unshadowed mask.
//
// With `referenceDepth: 'fragment'`, `shadowMaskNode` holds only inside a lit mesh's fragment: a post pass needs
// 'prepass'. `getDebugNode(view)` gives a full-screen view of the mask, the raw factor, the history length, the
// marks' memory or the prepass's motion and displacement, and RectAreaLightShadowHelper draws the
// caster boxes and the shadow cameras' frusta.
// The main camera must be perspective. Three keeps the colour node a light had when a material first drew it, so
// after `dispose()` a drawn light stays unshadowed at the colour and intensity of the last `render()` or `update()`:
// dispose the light with the shadow, or set `enabled = false` to keep a light that follows its own. A light no material
// has drawn gets its own `colorNode` back.

import * as THREE from 'three/webgpu'
import {
  Fn,
  If,
  Loop,
  Break,
  vec2,
  vec3,
  vec4,
  float,
  int,
  ivec2,
  all,
  mix,
  max,
  min,
  abs,
  exp,
  floor,
  fract,
  step,
  instanceIndex,
  uniform,
  uniformArray,
  storage,
  reference,
  renderGroup,
  cameraNear,
  cameraFar,
  screenCoordinate,
  screenUV,
  uv,
  positionView,
  normalViewGeometry,
  cross,
  sqrt,
  getViewPosition,
  texture as textureNode,
  interleavedGradientNoise,
  nodeObject,
  output,
} from 'three/tsl'
import {
  MotionHistory,
  MotionVectorMaterial,
  getSourceAlphaNode,
  renderObjectWithSourceAlpha,
} from './utils/MotionVectorMaterial.js'
import './utils/rectAreaLTC.js' // three's RectAreaLight, with its LTC tables
import { compileQuad } from '../../utils/compileQuad.js'
import { generateBlueNoiseTexture } from '../../utils/blueNoise.js'
import { expandByAnimatedObject, getSkinnedDisplacementBound } from './utils/skinnedMeshBounds.js'

const _quadMesh = /*@__PURE__*/ new THREE.QuadMesh()
const _size = /*@__PURE__*/ new THREE.Vector2()
const _fitBox = /*@__PURE__*/ new THREE.Box3()
const _oneBox = [null]

// Metres a caster surface must lie behind the shadow map's first layer to be kept in its second.
const PEEL_GAP = 0.01
// How far a ray must rise off its receiver before it is tested, in shadow-map texels across the surface: the map holds
// the surface's depth at each texel's centre, up to √½ texel aside.
const SELF_CLEARANCE_TEXELS = 0.75
// How far from the depth stored at its texel a receiver's plane may pass and still be the surface stored there, in
// shadow-map texels: this, plus this share of the depth the plane gains across a texel as the light grazes it.
const SELF_DEPTH_TOLERANCE = 0.25
const SELF_SLOPE_TOLERANCE = 0.1
// The sine of the angle under which a receiver turned this little toward the light's centre counts as held by the map
// whatever the test: one so near edge-on covers too few of the map's texels to find itself in them.
const SELF_EDGE_ON = 0.1

// Levels of the casters' depth-span pyramid above the shadow map's texels: its coarsest cells are 2^6 = 64 texels wide.
const SPAN_LEVELS = 6
// The level a ray's trace starts at, and the most cells it visits: past them, the rest of its segment counts as
// blocked.
const TRACE_START_LEVEL = 3
const MAX_TRACE_CELLS = 64
// The bounds of a span that holds no caster: no depth lies between them.
const EMPTY_DEPTH = 1e30
// The widest pyramid that keeps its texels' spans, read where the trace reaches a texel: a wider one's would outgrow a
// storage binding (128 MiB), and the trace reads them from the map's layers instead.
const MAX_SPAN_TEXELS_SIDE = 2048
// The span pyramid of a `mapSize` map: its side, a power of two, its levels above the texels, and where level m starts
// in its buffer, past the (side / 2^k)² cells of each level k below it, the texels' (level 0) first where it keeps them.
const pyramidSideOf = (mapSize) => 2 ** Math.ceil(Math.log2(Math.max(2, mapSize)))
const pyramidLevelsOf = (side) => Math.min(SPAN_LEVELS, Math.log2(side))
const pyramidOffsetOf = (side, m) =>
  (4 * (side * side - (side >> m) ** 2)) / 3 - (side <= MAX_SPAN_TEXELS_SIDE ? 0 : side * side)
const expandFitBox = (object) => expandByAnimatedObject(_fitBox, object)
const _corner = /*@__PURE__*/ new THREE.Vector3()
const _sphere = /*@__PURE__*/ new THREE.Sphere()
const _inverse = /*@__PURE__*/ new THREE.Matrix4()
const _union = /*@__PURE__*/ new THREE.Box3()
// Each renderer's last compileAsync(), settled either way. The next one on that renderer starts after it, since each
// holds the renderer's and the scene's state across its awaits.
const _compiles = /*@__PURE__*/ new WeakMap()
let _keys = /*@__PURE__*/ new Float64Array(64)
let _order = /*@__PURE__*/ new Int32Array(64)
const _warned = []
// What a disposed instance leaves a drawn light sampling: a white mask and a depth, 1×1, shared and never disposed.
let _disposedMask = null
let _disposedDepth = null

function pickOption(name, value, choices) {
  if (choices.includes(value)) return value
  console.warn(`RectAreaLightShadow: ${name} must be ${choices.map((c) => `'${c}'`).join(' or ')}, not "${value}"; using '${choices[0]}'.`)
  return choices[0]
}

function warnOnce(message) {
  if (_warned.includes(message)) return
  _warned.push(message)
  console.warn(`RectAreaLightShadow: ${message}`)
}

// Generators of the R2 / plastic-constant lattice the emitter samples walk.
// Also used on the CPU to advance the sequence per frame, in doubles, so the
// shader never has to `fract` a large product.
const PHI1 = 0.7548776662466927
const PHI2 = 0.5698402909980532

// Most caster boxes the trace can clip to, in each of the two shadow maps.
const MAX_CASTER_BOXES = 8
// How long a caster stands still, in frames, before the still casters' map takes it back, and the light before each map
// holds its own casters again; and how often the still casters' map takes casters: a pile that comes to rest one by one
// then redraws it now and again, not at each.
const STILL_FRAMES = 120
const STILL_INTERVAL = 60
// The still casters join the moving ones' map where one of their own would cost the rays more than it spares in draws:
// at most this many of them, with this many vertices in all, that widen the moving ones' box at most this many times.
const JOIN_CASTERS = 16
const JOIN_VERTICES = 50000
const JOIN_WIDENING = 1.25
// Most boxes the moving casters are packed into for the texels' ranks.
const MAX_MOVING_BOXES = 8

// Most instances a mesh may have room for and still have their speed measured, which compares their matrices on the CPU
// every frame they move. A larger mesh counts as infinitely fast while they do.
const MAX_MEASURED_INSTANCES = 10000

// Caster boxes `mergeCasterBoxes` pre-merges down to before its greedy pass, which is cubic in their count.
const PRE_MERGE_LIMIT = 16

const clampCasterBoxes = (count) => Math.min(MAX_CASTER_BOXES, Math.max(1, Math.round(count) || 1))
const clampLayers = (count) => (Math.round(count) === 1 ? 1 : 2)

// The empty interval a ray's slot hull starts from: wider than any `rayLength`, finite in f32.
const EMPTY_HULL = 1e6
// Half the side of the one slot a map gets with `clipCasterBounds` off: it clips nothing.
const UNCLIPPED = 1e6

// The history length a shadow moved by something moving `speed` metres a frame allows: an average over L frames of a
// shadow moving v a frame trails it by v·(L − 1), so L = 1 + tolerance / v keeps the lag under `tolerance`.
const dynamicLengthOf = (speed, tolerance, historyMaxLength) =>
  speed > 0 ? Math.min(historyMaxLength, Math.max(1, 1 + tolerance / speed)) : historyMaxLength

// With `dynamicHistory`, the factor pass writes R = visibility + RANK_STRIDE × the texel's rank. The visibility lies in
// [0, 1], so R stays at most 1 + RANK_STRIDE × MAX_CASTER_BOXES = 17, which half floats hold in steps of 1/64. Such a
// texel is read one at a time, at its centre: a filtered read would mix ranks. The decode's bounds lie half a unit of R
// outside each rank's [0, 1].
const RANK_STRIDE = 2
const rankOf = (r) =>
  r
    .mul(1 / RANK_STRIDE)
    .add(0.5 - 0.5 / RANK_STRIDE)
    .floor()
const visibilityOf = (r, rank) => r.sub(rank.mul(RANK_STRIDE))

// Half floats hold every multiple of 1 / HISTORY_STEPS in [0, 1].
const HISTORY_STEPS = 2048

// The widest `shortHistoryBlurScale`.
const MAX_SHORT_HISTORY_BLUR_SCALE = 4
const clampBlurScale = (scale) => Math.min(MAX_SHORT_HISTORY_BLUR_SCALE, Math.max(1, Number(scale) || 1))
// The slope of the short-history ramp, 1 at 1 frame and 0 at `shortHistoryLength`: 1 / (shortHistoryLength - 1).
const shortHistorySlopeOf = (length) => 1 / Math.max(length - 1, 1e-6)

// Nearest depth a fitted shadow camera's near plane takes, in metres.
const MIN_FIT_DEPTH = 0.01

// The blur's radius is `blurSize` × this ÷ the surface's depth, in metres: the same at any camera near.
const BLUR_REFERENCE_DEPTH = 0.01
// How far off the plane of the centre's surface a blur tap may lie, in inverse depth relative to the centre's: this
// share of the plane's own change out to the tap, plus a floor. The floor also bounds the upsample's taps.
const PLANE_SLOPE_TOLERANCE = 0.25
const PLANE_DEPTH_TOLERANCE = 0.004

// How far, as a fraction of its radius, a skinned, instanced or batched caster's live box may reach past the cube
// round the bounding sphere three culls it by before the sphere counts as stale. A box's corners lie outside any
// sphere round its contents, so the box is held against the sphere's cube, with slack for the box's own: a skinned
// character's boxes reach well under 1% of the radius past the cube of a sphere measured in their own pose, and tens of
// percent past one measured in another pose of the clip.
const STALE_SPHERE_SLACK = 0.1

const REFERENCE_DEPTHS = ['fragment', 'prepass']
const CASTER_THICKNESSES = ['backFaces', 'rayBias']

// renderObjectWithSourceAlpha()'s options for the shadow map: `maskShadowNode` and `shadowSide` first.
const SHADOW_MAP_SOURCE = Object.freeze({ shadow: true })

// The values the renderer copies onto an override as `transparent`: its source's own value, not a boolean.
const TRANSPARENCIES = [null, undefined, false, true]

// What the renderer copies onto an override as `transparent` (Renderer.renderObject).
const copiedTransparency = (material) =>
  material.transparent ||
  material.transmission > 0 ||
  (material.transmissionNode && material.transmissionNode.isNode) ||
  (material.backdropNode && material.backdropNode.isNode)

// compileAsync() leaves an object out: the pass doesn't draw it, or draws it otherwise than through its override as
// it is.
const NO_GROUP = -1

// The renderer.compileAsync() call a source material compiles in, for the shadow map (`shadow`) or the prepass: one per
// face side and copied transparency, the state the override takes from it. NO_GROUP for what the pass draws otherwise
// than through its override as it is: an alpha test (alphaTestedTwin()), a colorNode, a mask or, in the shadow map, a
// castShadowNode, a positionNode or a displacementMap (a pass id of its own), and an alphaMap, which the renderer copies
// onto the override and leaves there for every build after it. A material that takes no override draws as itself, in
// any call.
function compileGroupOf(material, shadow) {
  if (material.allowOverride !== true) return 0
  if (
    material.alphaTest > 0 ||
    material.alphaMap?.isTexture === true ||
    material.positionNode?.isNode === true ||
    material.displacementMap?.isTexture === true ||
    getSourceAlphaNode(material, shadow ? SHADOW_MAP_SOURCE : undefined) !== null
  ) {
    return NO_GROUP
  }
  const transparency = TRANSPARENCIES.indexOf(copiedTransparency(material))
  if (transparency < 0) return NO_GROUP
  const side = shadow ? (material.shadowSide ?? material.side) : material.side
  return side * TRANSPARENCIES.length + transparency
}

// An object's compileGroupOf() for a pass: its materials' when they share one.
function objectCompileGroupOf(object, shadow) {
  const drawn = shadow
    ? object.castShadow === true && (object.isMesh === true || object.isLine === true || object.isPoints === true)
    : object.isMesh === true
  if (!drawn) return NO_GROUP
  if (!Array.isArray(object.material)) return compileGroupOf(object.material, shadow)
  let group = NO_GROUP
  for (const material of object.material) {
    if (!material || material.visible === false) continue
    const own = compileGroupOf(material, shadow)
    if (own === NO_GROUP || (group !== NO_GROUP && own !== group)) return NO_GROUP
    group = own
  }
  return group
}

// A source the prepass draws through its override under a pass id of its own, with its alpha node (from a colorNode
// or a maskNode), its positionNode or its displacementMap: compileAsync() builds it in a call of its own. Null for any
// other, for an alpha test or an alphaMap (an override of their own) and for a transparent DoubleSide source, which
// three draws in two passes.
function ownPrepassSource(object) {
  if (object.isMesh !== true || Array.isArray(object.material)) return null
  const material = object.material
  if (material.allowOverride !== true || material.visible === false) return null
  if (material.alphaTest > 0 || material.alphaMap?.isTexture === true) return null
  const transparency = copiedTransparency(material)
  if (TRANSPARENCIES.indexOf(transparency) < 0) return null
  if (transparency && material.side === THREE.DoubleSide && material.forceSinglePass === false) return null
  const own =
    getSourceAlphaNode(material) !== null ||
    material.positionNode?.isNode === true ||
    material.displacementMap?.isTexture === true
  return own ? material : null
}

// renderer.compileAsync() queues its draws through renderer.renderObject(), whatever setRenderObjectFunction() set:
// `draw` takes its place for the call's synchronous part, and reaches the renderer's own from within.
function compileThrough(renderer, draw, compile) {
  const own = Object.hasOwn(renderer, 'renderObject') ? renderer.renderObject : undefined
  const base = renderer.renderObject
  let drawing = false
  renderer.renderObject = function (...args) {
    if (drawing) return base.apply(this, args)
    drawing = true
    try {
      draw(...args)
    } finally {
      drawing = false
    }
  }
  try {
    return compile()
  } finally {
    if (own === undefined) delete renderer.renderObject
    else renderer.renderObject = own
  }
}

// A 1×1 RGBA texture of one grey level: white is the unshadowed mask.
function makeFallback(value, alpha, name) {
  const data = new Uint8Array([value, value, value, alpha])
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.UnsignedByteType)
  tex.name = name
  tex.needsUpdate = true
  return tex
}

// A texture node with a binding of its own. Three gives texture nodes that hold the same texture when a material builds
// one binding (TextureNode.getUniformHash() is the texture's uuid), which then follows either node's later value.
class OwnBindingTextureNode extends THREE.TextureNode {
  static get type() {
    return 'RectAreaLightShadowOwnBindingTextureNode'
  }

  getUniformHash(builder) {
    return `${super.getUniformHash(builder)}:${this.getBase().id}`
  }
}

// A 1×1 history texel whose length (B) no `shortHistoryLength` reaches: the blur's length texture without a history.
function makeLongHistory(name) {
  const half = THREE.DataUtils.toHalfFloat
  const data = new Uint16Array([half(1), half(0), half(65504), half(1)])
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.HalfFloatType)
  tex.name = name
  tex.needsUpdate = true
  return tex
}

// A depth-only override. Alpha 1 keeps alpha-tested sources (an override inherits `alphaTest` and `alphaMap`);
// NoBlending because it also inherits `transparent` as null, which turns blending on, and that is invalid on the R8
// shadow target.
function makeDepthMaterial(name) {
  const material = new THREE.NodeMaterial()
  material.colorNode = vec4(0, 0, 0, 1)
  material.colorWrite = false
  material.blending = THREE.NoBlending
  material.fog = false
  material.name = name
  return material
}

// The output of the shadow map's override, unchanged: it keeps the builder of the last shader that takes it, for
// #castersOnly() to read what a source's colorNode built. One for every instance, which share the shaders.
class BuilderProbeNode extends THREE.Node {
  static get type() {
    return 'RectAreaLightShadowBuilderProbeNode'
  }

  builder = null

  constructor() {
    super('vec4')
  }

  setup(builder) {
    this.builder = builder
    return output
  }
}

const _probe = /*@__PURE__*/ new BuilderProbeNode()
// The colorNodes seen to discard: what decides which pixels they cut may be a uniform, the time or a texture.
const _discarding = /*@__PURE__*/ new WeakSet()

// Its value, read by materials that then refresh in full every frame. Three refreshes a material with no node-valued
// property (a plain MeshStandardNodeMaterial floor) as SHARED, which rebinds no texture and updates no object-group
// uniform, so such a receiver would keep the mask target it bound first, and its `enabled` and mask size, while
// `render()` swaps the target every frame and replaces it on a resize.
class FullRefreshNode extends THREE.Node {
  static get type() {
    return 'RectAreaLightShadowRefreshNode'
  }

  constructor(valueNode) {
    super()
    this.valueNode = valueNode
  }

  getNodeType(builder) {
    return this.valueNode.getNodeType(builder)
  }

  setup(builder) {
    if (builder.observer !== null) builder.observer.hasNode = true
    return this.valueNode
  }
}

// ─── Caster slots and the shadow camera's fit ───────────────────────────

function volumeOf(box) {
  return box.isEmpty() ? 0 : (box.max.x - box.min.x) * (box.max.y - box.min.y) * (box.max.z - box.min.z)
}

function unionVolumeOf(a, b) {
  return (
    (Math.max(a.max.x, b.max.x) - Math.min(a.min.x, b.min.x)) *
    (Math.max(a.max.y, b.max.y) - Math.min(a.min.y, b.min.y)) *
    (Math.max(a.max.z, b.max.z) - Math.min(a.min.z, b.min.z))
  )
}

function slotAt(out, i) {
  return out[i] ?? (out[i] = { box: new THREE.Box3(), dynamic: false, speed: 0, unmarked: false })
}

const byKey = (a, b) => _keys[a] - _keys[b] || a - b

// Merges `_order[start .. start + length)` into `slots` slots from `out[first]` on, in contiguous runs.
function mergeRuns(entries, start, length, slots, out, first) {
  for (let k = 0; k < slots; k++) {
    const slot = slotAt(out, first + k)
    slot.box.makeEmpty()
    slot.dynamic = false
    slot.speed = 0
    slot.unmarked = false
    const end = start + Math.floor(((k + 1) * length) / slots)
    for (let i = start + Math.floor((k * length) / slots); i < end; i++) {
      const entry = entries[_order[i]]
      slot.box.union(entry.box)
      slot.dynamic = slot.dynamic || entry.dynamic
      slot.speed = Math.max(slot.speed, entry.speed)
      slot.unmarked = slot.unmarked || entry.unmarked
    }
  }
  return first + slots
}

// Past PRE_MERGE_LIMIT boxes: each state's boxes sorted by centre along the longest axis of their union and merged in
// contiguous runs, the states sharing the PRE_MERGE_LIMIT slots by count.
function preMerge(entries, count, statics, out) {
  _union.makeEmpty()
  for (const entry of entries) if (!entry.box.isEmpty()) _union.union(entry.box)
  const sx = _union.max.x - _union.min.x
  const sy = _union.max.y - _union.min.y
  const sz = _union.max.z - _union.min.z
  const axis = sx >= sy && sx >= sz ? 'x' : sy >= sz ? 'y' : 'z'
  if (_order.length < count) _order = new Int32Array(count)
  if (_keys.length < entries.length) _keys = new Float64Array(entries.length)
  let nextStatic = 0
  let nextDynamic = statics
  for (let i = 0; i < entries.length; i++) {
    const { box, dynamic } = entries[i]
    if (box.isEmpty()) continue
    _keys[i] = box.min[axis] + box.max[axis]
    _order[dynamic ? nextDynamic++ : nextStatic++] = i
  }
  _order.subarray(0, statics).sort(byKey)
  _order.subarray(statics, count).sort(byKey)

  const dynamics = count - statics
  let staticSlots = Math.round((PRE_MERGE_LIMIT * statics) / count)
  if (statics > 0 && dynamics > 0) staticSlots = Math.min(PRE_MERGE_LIMIT - 1, Math.max(1, staticSlots))
  staticSlots = Math.min(statics, staticSlots)
  const dynamicSlots = Math.min(dynamics, PRE_MERGE_LIMIT - staticSlots)
  staticSlots = Math.min(statics, PRE_MERGE_LIMIT - dynamicSlots)
  const next = mergeRuns(entries, 0, statics, staticSlots, out, 0)
  return mergeRuns(entries, statics, dynamics, dynamicSlots, out, next)
}

/**
 * Packs caster boxes into at most `maxCount` slots, for a trace that clips each ray to the hull of the slots it
 * crosses. While more than `maxCount` remain, the pair with the smallest key (states differ ? 1 : 0,
 * vol(A ∪ B) − vol(A) − vol(B), i, j) merges; a pair in one state whose union adds no volume merges at any count, so
 * the meshes of one character share a slot. A merged slot is dynamic, or unmarked, when either was, at the larger
 * speed. Past PRE_MERGE_LIMIT (16) boxes, each state's boxes are first sorted along the longest axis of their union and
 * merged in runs. Empty boxes are skipped. The slots depend only on the entries and their order.
 *
 * @param {Array<{box: THREE.Box3, dynamic: boolean, speed: number, unmarked: boolean}>} entries
 * @param {number} maxCount - At least 1.
 * @param {Array<{box: THREE.Box3, dynamic: boolean, speed: number, unmarked: boolean}>} out - Receives the slots; its
 * slot objects are reused, and created where missing.
 * @return {number} The slot count: the slots are `out[0]` to `out[count - 1]`.
 */
export function mergeCasterBoxes(entries, maxCount, out) {
  const limit = Math.max(1, Math.floor(maxCount) || 1)
  let count = 0
  let statics = 0
  for (const entry of entries) {
    if (entry.box.isEmpty()) continue
    count++
    if (!entry.dynamic) statics++
  }
  if (count > PRE_MERGE_LIMIT) {
    count = preMerge(entries, count, statics, out)
  } else {
    count = 0
    for (const entry of entries) {
      if (entry.box.isEmpty()) continue
      const slot = slotAt(out, count++)
      slot.box.copy(entry.box)
      slot.dynamic = entry.dynamic
      slot.speed = entry.speed
      slot.unmarked = entry.unmarked
    }
  }

  while (count > 1) {
    let bestI = -1
    let bestJ = -1
    let bestState = 2
    let bestAdded = Infinity
    for (let i = 0; i < count; i++) {
      const a = out[i]
      const volumeA = volumeOf(a.box)
      for (let j = i + 1; j < count; j++) {
        const b = out[j]
        const state = a.dynamic === b.dynamic ? 0 : 1
        if (state > bestState) continue
        const added = unionVolumeOf(a.box, b.box) - volumeA - volumeOf(b.box)
        if (state < bestState || added < bestAdded) {
          bestState = state
          bestAdded = added
          bestI = i
          bestJ = j
        }
      }
    }
    if (count <= limit && !(bestState === 0 && bestAdded <= 0)) break
    const a = out[bestI]
    const b = out[bestJ]
    a.box.union(b.box)
    a.dynamic = a.dynamic || b.dynamic
    a.speed = Math.max(a.speed, b.speed)
    a.unmarked = a.unmarked || b.unmarked
    // Keep the order; b's slot object moves past the end for reuse.
    for (let k = bestJ; k < count - 1; k++) out[k] = out[k + 1]
    out[count - 1] = b
    count--
  }
  return count
}

/**
 * Fits a perspective camera that looks down its −z from its world position (a shadow camera: the light's child at
 * the identity) to `box` grown by `padding` on every side: the narrowest fov whose cone holds every corner, near and
 * far at the nearest and farthest corner's depth. A box reaching behind the camera (a corner nearer than 0.01) gets
 * the widest fov, 160°, near 0.01, and a warning. Reads `camera.matrixWorldInverse` as it is. Allocation-free.
 *
 * @param {THREE.PerspectiveCamera} camera
 * @param {THREE.Box3} box
 * @param {number} [padding=0]
 * @return {boolean} Whether the projection changed.
 */
export function fitPerspectiveToBox(camera, box, padding = 0) {
  _oneBox[0] = box
  return fitPerspectiveToBoxes(camera, _oneBox, padding)
}

/**
 * fitPerspectiveToBox() over every box of `boxes`, empty ones skipped: tighter than their union, whose corners can
 * reach behind a tilted light that no box reaches.
 *
 * @param {THREE.PerspectiveCamera} camera
 * @param {ArrayLike<THREE.Box3>} boxes
 * @param {number} [padding=0]
 * @return {boolean} Whether the projection changed.
 */
function fitPerspectiveToBoxes(camera, boxes, padding = 0) {
  const e = camera.matrixWorldInverse.elements
  let maxTan2 = 0
  let near = Infinity
  let far = 0
  let behind = false
  let any = false
  for (let b = 0; b < boxes.length; b++) {
    const box = boxes[b]
    if (box.isEmpty()) continue
    any = true
    for (let i = 0; i < 8; i++) {
      const x = i & 1 ? box.max.x + padding : box.min.x - padding
      const y = i & 2 ? box.max.y + padding : box.min.y - padding
      const z = i & 4 ? box.max.z + padding : box.min.z - padding
      const depth = -(e[2] * x + e[6] * y + e[10] * z + e[14])
      if (depth <= MIN_FIT_DEPTH) {
        behind = true
        continue
      }
      const vx = e[0] * x + e[4] * y + e[8] * z + e[12]
      const vy = e[1] * x + e[5] * y + e[9] * z + e[13]
      maxTan2 = Math.max(maxTan2, (vx * vx + vy * vy) / (depth * depth))
      near = Math.min(near, depth)
      far = Math.max(far, depth)
    }
  }
  if (!any) return false
  let fov
  if (behind) {
    warnOnce('a caster box reaches behind the light: the shadow camera falls back to a 160° frustum.')
    fov = 160
    near = MIN_FIT_DEPTH
    far = Math.max(far, 2 * MIN_FIT_DEPTH)
  } else {
    fov = Math.min(160, Math.max(1, 2 * Math.atan(Math.sqrt(maxTan2)) * THREE.MathUtils.RAD2DEG))
    near = Math.max(MIN_FIT_DEPTH, near)
  }
  if (fov === camera.fov && near === camera.near && far === camera.far) return false
  camera.fov = fov
  camera.near = near
  camera.far = far
  camera.updateProjectionMatrix()
  return true
}

// One of the two shadow maps: the camera it is drawn from, its layers, the pyramid of the depth spans they hold, the
// boxes of the casters in it, and what the factor pass reads of these.
class CasterMap {
  // The side of the map, in texels, as the shaders bake it, and whether its layers and its pyramid have that size: they
  // hold one texel until the map first holds a caster.
  size = 0
  allocated = false
  // Whether it shows something else than its casters as they are.
  dirty = true
  // The boxes of this frame's casters, and the slots they are packed into.
  entries = []
  boxes = []
  slots = []
  slotCount = 0
  // The casters' depth spans, every level's above the texels and the texels' up to MAX_SPAN_TEXELS_SIDE
  // (`pyramidOffsetOf`), as the map stores depth. Per texel, its two layers' (#texelSpans()). Per cell above, the span
  // of all its casters, nearest front to farthest back, then the depths each of its texels' first layer blocks,
  // farthest front to nearest back. `passes` fill it.
  pyramidSide = 0
  pyramidLevels = 0
  passes = []

  // `name` starts its textures' names.
  constructor(name, camera) {
    this.name = name
    this.camera = camera
    this.frontRT = makeLayerRT(`${name}Depth`)
    // The second layer: the nearest caster surface past the first one.
    this.peelRT = makeLayerRT(`${name}SecondLayer`)
    // The casters' nearest back faces, for their thickness.
    this.backRT = makeLayerRT(`${name}BackFaces`)
    // The pyramid's buffer, for the trace to read and for `passes` to write.
    this.pyramid = makePyramid(name, 1)
    this.pyramidNode = storage(this.pyramid, 'vec4', 1).toReadOnly()
    this.pyramidWriteNode = storage(this.pyramid, 'vec4', 1)
    // Its depth is A − B / w at distance w along the light's axis: A and B from the planes it was drawn with.
    this.depthANode = uniform(1)
    this.depthBNode = uniform(1)
    // The slots, (min.xyz, 0) and (max.xyz, 0), and their union.
    const corners = () =>
      uniformArray(
        Array.from({ length: MAX_CASTER_BOXES }, () => new THREE.Vector4()),
        'vec4',
      )
    this.slotMinNode = corners()
    this.slotMaxNode = corners()
    this.slotCountNode = uniform(0, 'int')
    this.boundsMinNode = uniform(new THREE.Vector3())
    this.boundsMaxNode = uniform(new THREE.Vector3())
  }

  setSize(size) {
    this.size = size
    this.pyramidSide = pyramidSideOf(size)
    this.pyramidLevels = pyramidLevelsOf(this.pyramidSide)
    this.dirty = true
  }

  // Gives its layers and its pyramid the map's size. Returns the pyramid's old buffer where it needs another.
  allocate() {
    const { size } = this
    this.allocated = true
    for (const rt of [this.frontRT, this.peelRT, this.backRT]) {
      rt.setSize(size, size)
      rt.depthTexture.image.width = size
      rt.depthTexture.image.height = size
      rt.depthTexture.dispose()
    }
    const old = this.pyramid
    const cells = pyramidOffsetOf(this.pyramidSide, this.pyramidLevels + 1)
    if (cells === old.count) return null
    this.pyramid = makePyramid(this.name, cells)
    this.pyramidNode.value = this.pyramid
    this.pyramidWriteNode.value = this.pyramid
    return old
  }

  // Packs this frame's boxes into at most `maxCount` slots, for the trace to clip to; with `clip` off it clips nothing.
  pack(maxCount, clip) {
    const count = mergeCasterBoxes(this.entries, maxCount, this.slots)
    this.slotCount = count
    this.slotCountNode.value = clip ? count : Math.min(1, count)
    if (count === 0) return
    const bounds = _union.makeEmpty()
    for (let i = 0; i < count; i++) {
      const { min, max } = this.slots[i].box
      this.slotMinNode.array[i].set(min.x, min.y, min.z, 0)
      this.slotMaxNode.array[i].set(max.x, max.y, max.z, 0)
      bounds.union(this.slots[i].box)
    }
    if (!clip) {
      this.slotMinNode.array[0].setScalar(-UNCLIPPED)
      this.slotMaxNode.array[0].setScalar(UNCLIPPED)
    }
    this.boundsMinNode.value.copy(bounds.min)
    this.boundsMaxNode.value.copy(bounds.max)
  }

  // Fits its camera to its casters' own boxes, not the slots' union: the trace keeps to the map, so a slot's empty
  // corners needn't be in it.
  fit(padding) {
    this.boxes.length = 0
    for (const entry of this.entries) this.boxes.push(entry.box)
    if (fitPerspectiveToBoxes(this.camera, this.boxes, padding)) this.dirty = true
  }

  dispose() {
    this.frontRT.dispose()
    this.peelRT.dispose()
    this.backRT.dispose()
    for (const node of this.passes) node.dispose()
    this.pyramid.dispose()
  }
}

function makePyramid(name, cells) {
  const pyramid = new THREE.StorageBufferAttribute(new Float32Array(cells * 4), 4)
  pyramid.name = `RectAreaLightShadow.${name}SpanPyramid`
  return pyramid
}

// One layer of a shadow map. Its colour is R8 and never written: the trace reads the depth.
function makeLayerRT(name) {
  const rt = new THREE.RenderTarget(1, 1, {
    format: THREE.RedFormat,
    type: THREE.UnsignedByteType,
    depthTexture: new THREE.DepthTexture(1, 1),
  })
  rt.depthTexture.compareFunction = null
  rt.depthTexture.minFilter = THREE.NearestFilter
  rt.depthTexture.magFilter = THREE.NearestFilter
  rt.depthTexture.name = `RectAreaLightShadow.${name}Texture`
  rt.texture.name = `RectAreaLightShadow.${name}`
  return rt
}

// The most vertex buffers three binds: past them, an InstancedMesh's matrices ride in a uniform buffer.
const MAX_VERTEX_BUFFERS = 8

const isStorage = (attribute) =>
  attribute?.isStorageBufferAttribute === true || attribute?.isStorageInstancedBufferAttribute === true
// Whether a buffer can change without its version telling: compute writes it, or three uploads it at every draw.
const isUnversioned = (attribute) =>
  isStorage(attribute) ||
  (attribute?.data ?? attribute)?.usage === THREE.DynamicDrawUsage
const isDrawnTexture = (texture) => texture?.isRenderTargetTexture === true || texture?.isStorageTexture === true

// Whether what `material` lets into a shadow map can change without the CPU seeing it: its vertices moved, or its
// surface cut out, by nodes or by textures the GPU writes, or an override it doesn't take.
function changesUnseen(material) {
  if (!material) return false
  if (Array.isArray(material)) return material.some(changesUnseen)
  return (
    material.allowOverride !== true ||
    material.positionNode?.isNode === true ||
    material.displacementMap?.isTexture === true ||
    material.castShadowNode?.isNode === true ||
    material.maskShadowNode?.isNode === true ||
    material.maskNode?.isNode === true ||
    _discarding.has(material.colorNode) ||
    (material.alphaTest > 0 &&
      (material.colorNode?.isNode === true || isDrawnTexture(material.map) || isDrawnTexture(material.alphaMap)))
  )
}

// Which shadow map draws a caster, the last frame it was seen and the last it moved.
class CasterState {
  map = null
  seen = -1
  moved = -1
  still = false
}

// What a shadow keeps of a caster from the last frame it saw it: its boxes, matrixWorld in doubles, skinning state and
// what its geometry and instances were.
class CasterRecord {
  seen = -1
  box = new THREE.Box3()
  prevBox = new THREE.Box3()
  matrix = new Float64Array(16)
  matrixValid = false
  // getSkinnedDisplacementBound()'s state.
  skin = {}
  geometry = null
  positionVersion = -1
  indexVersion = -1
  drawStart = 0
  drawCount = 0
  influences = null
  // An InstancedMesh's instanceMatrix or a BatchedMesh's matrices texture, and its version.
  instances = null
  instancesVersion = -1
  instanceCount = -1
  // The matrices it held then.
  instanceMatrices = new Float32Array(0)
  // A BatchedMesh's instances as drawn (batchedInstancesChanged()), and how many it had.
  batchStates = new Int32Array(0)
  batchCount = -1
}

// How far, in the mesh's space, any instance's box moved since the record's frame, by its matrices then and now: for a
// box of centre c and half-diagonal r, |ΔM·c| + r·‖ΔM‖, exact where the instances only travel. Infinity without
// matrices to compare, or past MAX_MEASURED_INSTANCES. `boxOf(i)` gives an instance's box, null where it draws nothing.
// Records this frame's matrices.
function instancesMotion(record, matrices, count, boxOf) {
  if (matrices.length > 16 * MAX_MEASURED_INSTANCES) return Infinity
  const previous = record.instanceMatrices
  if (previous.length !== matrices.length) {
    record.instanceMatrices = matrices.slice()
    return Infinity
  }
  let moved = 0
  for (let i = 0; i < count; i++) {
    const box = boxOf(i)
    if (box === null) continue
    const { min, max } = box
    const x = (min.x + max.x) / 2
    const y = (min.y + max.y) / 2
    const z = (min.z + max.z) / 2
    const radius = min.distanceTo(max) / 2
    const o = 16 * i
    const xx = matrices[o] - previous[o]
    const xy = matrices[o + 1] - previous[o + 1]
    const xz = matrices[o + 2] - previous[o + 2]
    const yx = matrices[o + 4] - previous[o + 4]
    const yy = matrices[o + 5] - previous[o + 5]
    const yz = matrices[o + 6] - previous[o + 6]
    const zx = matrices[o + 8] - previous[o + 8]
    const zy = matrices[o + 9] - previous[o + 9]
    const zz = matrices[o + 10] - previous[o + 10]
    const dx = xx * x + yx * y + zx * z + matrices[o + 12] - previous[o + 12]
    const dy = xy * x + yy * y + zy * z + matrices[o + 13] - previous[o + 13]
    const dz = xz * x + yz * y + zz * z + matrices[o + 14] - previous[o + 14]
    const turned = xx * xx + xy * xy + xz * xz + yx * yx + yy * yy + yz * yz + zx * zx + zy * zy + zz * zz
    const far = Math.sqrt(dx * dx + dy * dy + dz * dz) + radius * Math.sqrt(turned)
    if (far > moved) moved = far
  }
  previous.set(matrices)
  return moved
}

// The box of a BatchedMesh's instance in its geometry's space, null where it draws nothing.
function batchedInstanceBox(mesh, i) {
  const { active, visible, geometryIndex } = mesh._instanceInfo[i]
  return active && visible ? mesh.getBoundingBoxAt(geometryIndex, _fitBox) : null
}

// Whether a BatchedMesh draws other instances, or the same ones with other geometry, than at the record's frame: each
// instance's geometry id + 1 while it is active and visible, else 0, held against the record's. Records this frame's.
// Every edit that changes which instances draw (addInstance, deleteInstance, setVisibleAt, setGeometryIdAt,
// deleteGeometry) shows here, whichever pass drew the mesh since: the flag three raises for them is cleared by any
// draw.
function batchedInstancesChanged(mesh, record) {
  const instances = mesh._instanceInfo
  const count = instances.length
  let states = record.batchStates
  if (states.length < count) {
    states = new Int32Array(Math.max(count, 2 * states.length))
    states.set(record.batchStates)
    record.batchStates = states
  }
  let changed = record.batchCount < 0
  const end = Math.max(count, record.batchCount)
  for (let i = 0; i < end; i++) {
    const instance = instances[i]
    const state = i < count && instance.active && instance.visible ? instance.geometryIndex + 1 : 0
    if (states[i] !== state) {
      states[i] = state
      changed = true
    }
  }
  record.batchCount = count
  return changed
}

// Other names the constructor takes for an option.
const OPTION_ALIASES = { cameraNear: 'near', cameraFar: 'far' }

const DEFAULTS = {
  // The sides, in texels, of the two shadow maps: the moving casters', redrawn every frame, and the still casters',
  // redrawn only when something about them or the light changes (null: `mapSize`). With `autoFitShadowCamera` or
  // `shadowMapAutoUpdate` off, one map of `mapSize` holds them all. A map takes its memory once it first holds a caster:
  // 38 MB at 1024, four times that at 2048.
  mapSize: 1024,
  stillMapSize: null,
  // The shadow camera's frustum, until `autoFitShadowCamera` fits it.
  fov: 110,
  near: 0.1,
  far: 50,
  // Accepted for parity with three's LightShadow: stored, not applied to the depth
  // render. `rayBias` / `rayStartOffset` carry that role.
  bias: -0.0005,
  normalBias: 0.02,
  lightSamples: 4,
  // Rays a texel takes in all where its rays cross a moving caster's box, which leaves it little history to average,
  // and divided by the frames it has kept once the caster has gone, while its history grows back.
  motionLightSamples: 16,
  rayStartOffset: 0.05,
  rayLength: 5,
  rayBias: 0.2,
  // How far behind its surface, as the light's centre sees it, a caster reaches: to its nearest back face
  // ('backFaces'), or `rayBias` ('rayBias'). 'backFaces' falls back to `rayBias` where it finds no back face of the
  // caster's own (an open mesh, a sheet facing the light) and in the second layer.
  casterThickness: 'backFaces',
  // The thinnest a caster counts as with 'backFaces', in metres: a sheet seen edge-on still blocks.
  minCasterThickness: 0.02,
  blurEnabled: true,
  blurIterations: 4,
  blurSize: 1.0,
  blurSharp: 2.0,
  blurThreshold: 0.2,
  depthBias: 3.0,
  // Clip each traced segment to the hull of the caster boxes (`casterBoxes`) it crosses: outside them the shadow map
  // holds nothing to hit. The trace is exact either way; the clip only spares it cells.
  clipCasterBounds: true,
  // World-space slack around each caster box, in metres: too tight leaks light at a rim, too loose costs cells.
  casterBoundsMargin: 0.1,
  // Advance the whole sample set along R2 once per frame, so the accumulator
  // below averages different realisations rather than copies of one.
  noiseFrameJitter: true,
  // Progressive mask-space accumulator between the factor pass and the blur: reproject each texel by its own motion
  // (the camera's alone with `motionVectors` off), keep only same-surface history, variance-clip it into this frame's
  // 3×3 statistics, and blend at 1/min(length, the length caps).
  temporalAccumulation: true,
  historyMaxLength: 16,
  // Reject history whose stored depth differs from where the current surface
  // should have been last frame by more than this fraction of its distance.
  disocclusionDepthRel: 0.02,
  // Half-width of the variance clip box, in local standard deviations, and never under 1/lightSamples. Lower
  // clips harder: less lag behind a moving light, more noise.
  varianceClipGamma: 2,
  // Fraction of the drawing buffer the mask and blur run at.
  resolutionScale: 0.5,
  // Edge-stopping strength of the joint-bilateral upsample, in inverse world
  // units of linear depth.
  upsampleDepthBias: 8.0,
  enabled: true,
  noiseType: 'blue',
  blueNoiseSize: 64,
  // A tile to sample instead of generating one: shared between instances, or
  // the same tile across an A/B. Square, its own noise in red and in green,
  // RepeatWrapping on both axes and NoColorSpace, since it tiles the screen as
  // raw values; give `blueNoiseSize` too while its image is still loading. Read at texel centres, so its
  // filters don't matter. Not disposed by `dispose()`; unused with 'ign' noise.
  blueNoiseTexture: null,
  // Animated content.
  animatedBounds: true,
  // Most boxes the casters of each shadow map are packed into.
  maxCasterBoxes: 4,
  // Depth layers of the shadow map: the second keeps a caster that another hides from the light's centre casting.
  shadowMapLayers: 2,
  shadowMapAutoUpdate: true,
  autoFitShadowCamera: true,
  shadowFitPadding: 0.05,
  // The upsample's reference depth: the shaded fragment's own ('fragment'; the prepass then runs at the mask's
  // resolution), or the full-resolution prepass's ('prepass', which a post pass reading `shadowMaskNode` needs).
  // Constructor only.
  referenceDepth: 'fragment',
  // The layers the prepass draws, in place of the main camera's (null): see `prepassLayers`.
  prepassLayers: null,
  // Reproject the history by each surface's own motion (object, instance and skinning), not the camera's alone.
  motionVectors: true,
  // Fetch the history from 2×2 texels each tested for the same surface, and clip it to the 3×3 texels on the centre's
  // surface.
  edgeAwareHistory: true,
  // Widens the disocclusion test by this many local depth slopes, so grazing surfaces keep their history.
  disocclusionSlopeTolerance: 1.5,
  // Hold the history of the texels a moving caster shadows, now or a few frames ago, to what its speed allows. Needs
  // `temporalAccumulation`.
  dynamicHistory: true,
  // Metres a shadow may lag behind what moves it: where something moves v metres a frame, the history holds at most
  // 1 + dynamicLagTolerance / v frames.
  dynamicLagTolerance: 0.02,
  // How many frames a texel stays held after a moving shadow has left it, in multiples of the history length it keeps;
  // one at least.
  dynamicMemory: 0,
  // `varianceClipGamma` of the texels held.
  dynamicVarianceClipGamma: 1.5,
  // Where a history cap leaves a texel fewer frames than this, the frame it adds moves from its own texel toward its 3×3
  // mean (the texels on its surface with `edgeAwareHistory`): all the way at 1 frame, none from this length on. 1 or
  // less is off. The camera-only resolve (`motionVectors`, `edgeAwareHistory` and `dynamicHistory` all off) ignores
  // it.
  shortHistoryLength: 3,
  // How much wider the blur is where the history is short, by `shortHistoryLength`'s ramp: this many times at 1 frame,
  // at most 4. It reads the history length either resolve writes, and costs the blur passes an extra fetch each; 1 is
  // off.
  shortHistoryBlurScale: 1,
}

export class RectAreaLightShadow {
  /** The views `getDebugNode()` draws. */
  static debugViews = Object.freeze(['mask', 'raw', 'historyLength', 'dynamic', 'motion', 'displacement'])

  isRectAreaLightShadow = true
  type = 'RectAreaLightShadow'

  /**
   * What the last `render()` did, updated in place. `frame` counts the frames whose passes ran; `shadowMapRendered`
   * tells whether it redrew a shadow map, and `stillMapRendered` the still casters'; `casterCount` counts the
   * visible `castShadow` meshes, lines and points, and `stillCasterCount` those in the still casters' map; `slotCount`
   * the caster boxes the trace was clipped to, and `dynamicSlotCount` those holding a caster that moved. With
   * `dynamicHistory` and the accumulator on (else 0): `dynamicHistoryLength`, the most frames of reprojected history
   * the fastest moving caster allows where it casts a shadow (slower casters' shadows keep more), and
   * `dynamicMemoryLength`, the frames that shadow is remembered for where it was, its own included.
   */
  info = {
    frame: 0,
    shadowMapRendered: false,
    stillMapRendered: false,
    casterCount: 0,
    stillCasterCount: 0,
    slotCount: 0,
    dynamicSlotCount: 0,
    dynamicHistoryLength: 0,
    dynamicMemoryLength: 0,
  }

  /**
   * Casters taken as moving, at an unknown speed, on every frame: those deformed on the GPU (a `positionNode` or a
   * displacement map), which the CPU can't see. A plain array of Object3D.
   */
  dynamicCasters = []

  /**
   * The THREE.Layers the main-camera prepass draws, in place of the camera's own, or null for the camera's: the
   * receivers, and a cheaper stand-in for a costly mesh on a layer the camera doesn't see. The prepass's depth is the
   * surface the mask is traced from and the depth the upsample weighs each texel by, so a stand-in keeps the
   * silhouette the mask stops at. Read at each `render()` and by `compileAsync()`.
   */
  prepassLayers = null

  /**
   * @param {THREE.RectAreaLight} light
   * @param {object} [options] - See DEFAULTS; unknown keys warn.
   */
  constructor(light, options = {}) {
    const given = { ...options }
    for (const [alias, key] of Object.entries(OPTION_ALIASES)) {
      if (Object.hasOwn(given, alias)) given[key] ??= given[alias]
      delete given[alias]
    }
    for (const key of Object.keys(given)) {
      if (!Object.hasOwn(DEFAULTS, key)) console.warn(`RectAreaLightShadow: unknown option "${key}"`)
    }
    const opts = { ...DEFAULTS, ...given }
    this.light = light

    // These three objects come first and the blue-noise tile right after them: their uuids are the only
    // `Math.random` calls before the tile, so a seeded `Math.random` gives the same tile.
    this.shadowCamera = new THREE.PerspectiveCamera(opts.fov, 1, opts.near, opts.far)
    this.shadowCamera.name = 'RectAreaLightShadow.shadowCamera'
    light.add(this.shadowCamera)

    // Placeholders, as a shadow-casting light's, kept for compatibility: nothing reads them.
    this.shadowLight = new THREE.Object3D()
    this.shadowLight.name = 'RectAreaLightShadow.shadowLight (placeholder)'
    this.target = new THREE.Object3D()
    this.target.name = 'RectAreaLightShadow.target (placeholder)'

    this.#bias = opts.bias
    this.#normalBias = opts.normalBias

    // Compile-time params (baked into Fn: a change requires reconstruction).
    this.#lightSamples = opts.lightSamples
    this.#motionLightSamples = Math.max(1, Math.round(opts.motionLightSamples) || 1)
    this.#noiseType = opts.noiseType
    this.#blueNoiseSize = opts.blueNoiseSize
    this.#mapSize = opts.mapSize | 0
    this.#stillMapSize = opts.stillMapSize == null ? null : opts.stillMapSize | 0

    this.enabledNode = uniform(opts.enabled ? 1 : 0)
    this.rayStartOffsetNode = uniform(opts.rayStartOffset)
    this.rayLengthNode = uniform(opts.rayLength)
    this.rayBiasNode = uniform(opts.rayBias)
    this.blurSizeNode = uniform(opts.blurSize)
    this.blurSharpNode = uniform(opts.blurSharp)
    this.blurThresholdNode = uniform(opts.blurThreshold)
    this.depthBiasNode = uniform(opts.depthBias)
    this.upsampleDepthBiasNode = uniform(opts.upsampleDepthBias)
    this.clipCasterBoundsNode = uniform(opts.clipCasterBounds ? 1 : 0)
    this.#casterBoundsMargin = opts.casterBoundsMargin
    this.#noiseFrameJitter = !!opts.noiseFrameJitter
    this.#noiseOffsetNode = uniform(new THREE.Vector2())
    this.#motionNoiseOffsetNode = uniform(new THREE.Vector2(0.5, 0.5))
    this.historyMaxLengthNode = uniform(opts.historyMaxLength)
    this.disocclusionDepthRelNode = uniform(opts.disocclusionDepthRel)
    this.varianceClipGammaNode = uniform(opts.varianceClipGamma)
    this.#clipFloorNode = uniform(1 / this.#lightSamples)
    this.#temporalAccumulation = !!opts.temporalAccumulation
    this.#prevViewProjNode = uniform(new THREE.Matrix4())
    this.#prevViewNode = uniform(new THREE.Matrix4())
    // The moving casters' own boxes, merged only with one another: (min.xyz, 1) and (max.xyz, rank by speed, 1 for the
    // slowest). The texels' ranks come from these, not from the slots, which also hold still casters.
    this.#movingMinNode = uniformArray(
      Array.from({ length: MAX_MOVING_BOXES }, () => new THREE.Vector4()),
      'vec4',
    )
    this.#movingMaxNode = uniformArray(
      Array.from({ length: MAX_MOVING_BOXES }, () => new THREE.Vector4()),
      'vec4',
    )
    this.#movingCountNode = uniform(0, 'int')
    this.#blurIterations = Math.max(0, opts.blurIterations | 0)
    this.#blurEnabled = !!opts.blurEnabled
    this.#resolutionScale = Math.min(1, Math.max(0.05, opts.resolutionScale))

    this.#animatedBounds = !!opts.animatedBounds
    this.#maxCasterBoxes = clampCasterBoxes(opts.maxCasterBoxes)
    this.#shadowMapLayers = clampLayers(opts.shadowMapLayers)
    this.#casterThickness = pickOption('casterThickness', opts.casterThickness, CASTER_THICKNESSES)
    this.minCasterThicknessNode = uniform(opts.minCasterThickness)
    this.#shadowMapAutoUpdate = !!opts.shadowMapAutoUpdate
    this.#autoFitShadowCamera = !!opts.autoFitShadowCamera
    this.#shadowFitPadding = opts.shadowFitPadding
    if (!REFERENCE_DEPTHS.includes(opts.referenceDepth)) {
      console.warn(
        `RectAreaLightShadow: referenceDepth must be ${REFERENCE_DEPTHS.map((d) => `'${d}'`).join(' or ')}, not "${opts.referenceDepth}"; using '${DEFAULTS.referenceDepth}'.`,
      )
    }
    this.#referenceDepth = REFERENCE_DEPTHS.includes(opts.referenceDepth)
      ? opts.referenceDepth
      : DEFAULTS.referenceDepth
    this.#motionVectors = !!opts.motionVectors
    this.prepassLayers = opts.prepassLayers ?? null
    this.#edgeAwareHistory = !!opts.edgeAwareHistory
    this.disocclusionSlopeToleranceNode = uniform(opts.disocclusionSlopeTolerance)
    this.#dynamicHistory = !!opts.dynamicHistory
    this.dynamicLagToleranceNode = uniform(opts.dynamicLagTolerance)
    this.dynamicMemoryNode = uniform(opts.dynamicMemory)
    this.dynamicVarianceClipGammaNode = uniform(opts.dynamicVarianceClipGamma)
    // Written every frame from the casters' speeds: by rank (1 to the moving slots' count), the most frames of history
    // a texel of that rank keeps.
    // A read-only storage buffer: a uniform array indexed per texel costs the resolve about 5% more.
    this.#dynamicLengths = new THREE.StorageBufferAttribute(
      new Float32Array(MAX_CASTER_BOXES + 1).fill(opts.historyMaxLength),
      1,
    )
    this.#dynamicLengths.name = 'RectAreaLightShadow.dynamicLengths'
    this.#dynamicLengthsNode = storage(this.#dynamicLengths, 'float', MAX_CASTER_BOXES + 1).toReadOnly()
    this.#shortHistoryLengthNode = uniform(opts.shortHistoryLength)
    this.#shortHistorySlopeNode = uniform(shortHistorySlopeOf(opts.shortHistoryLength))
    this.#shortHistoryBlurScaleNode = uniform(clampBlurScale(opts.shortHistoryBlurScale))

    this.#mainCameraProjMatrixInverse = uniform(new THREE.Matrix4())
    this.#mainCameraWorldMatrix = uniform(new THREE.Matrix4())
    this.#mainCameraNearNode = uniform(0.1)
    this.#mainCameraFarNode = uniform(1000)
    this.#blurDirectionNode = uniform(new THREE.Vector2(1, 0))
    this.#blurResolutionNode = uniform(new THREE.Vector2(1, 1))
    // Size of the low-resolution mask, in texels. Drives both the blur's
    // radius floor and the upsample's texel grid.
    this.#maskSizeNode = uniform(new THREE.Vector2(1, 1))

    if (this.#noiseType === 'blue') {
      if (opts.blueNoiseTexture) {
        this.#blueNoiseTexture = opts.blueNoiseTexture
        this.#blueNoiseSize = opts.blueNoiseTexture.image?.width || opts.blueNoiseSize
        this.#checkBlueNoiseTile(opts.blueNoiseTexture, Object.hasOwn(given, 'blueNoiseSize'))
      } else {
        this.#blueNoiseTexture = generateBlueNoiseTexture(opts.blueNoiseSize, Math.random, 2)
        this.#blueNoiseTexture.minFilter = THREE.NearestFilter
        this.#blueNoiseTexture.magFilter = THREE.NearestFilter
        this.#ownsBlueNoise = true
      }
    } else if (opts.blueNoiseTexture) {
      console.warn(`RectAreaLightShadow: blueNoiseTexture is unused with noiseType '${this.#noiseType}'.`)
    }

    // The still casters' camera follows the moving casters': same place, a frustum of its own.
    this.stillShadowCamera = new THREE.PerspectiveCamera(opts.fov, 1, opts.near, opts.far)
    this.stillShadowCamera.name = 'RectAreaLightShadow.stillShadowCamera'
    this.shadowCamera.add(this.stillShadowCamera)
    this.#still = new CasterMap('stillShadow', this.stillShadowCamera)
    this.#moving = new CasterMap('shadow', this.shadowCamera)
    this.#maps = [this.#still, this.#moving]
    this.#resizeMaps()

    // The main camera's prepass: depth, and with `motionVectors` the RGBA16F motion the temporal resolve reprojects
    // by. At the mask's resolution with `referenceDepth: 'fragment'`, else the drawing buffer's, where the upsample
    // reads its depth as the reference: then it is resized, never replaced, since `light.colorNode` binds it.
    // Point-sampled (NearestFilter), so a mask texel reads one real texel rather than a silhouette-straddling average.
    this.#prepassRT = new THREE.RenderTarget(1, 1, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      depthTexture: new THREE.DepthTexture(1, 1),
    })
    this.#prepassRT.texture.minFilter = THREE.NearestFilter
    this.#prepassRT.texture.magFilter = THREE.NearestFilter
    this.#prepassRT.depthTexture.compareFunction = null
    this.#prepassRT.depthTexture.minFilter = THREE.NearestFilter
    this.#prepassRT.depthTexture.magFilter = THREE.NearestFilter
    this.#prepassRT.depthTexture.name = 'RectAreaLightShadow.prepassDepth'
    this.#prepassRT.texture.name = 'RectAreaLightShadow.prepass'

    this.#factorRTs = [this.#makeFactorRT(1, 1), this.#makeFactorRT(1, 1)]
    this.#historyRTs = [this.#makeHistoryRT(1, 1), this.#makeHistoryRT(1, 1)]

    this.#fallbackTexture = makeFallback(255, 255, 'RectAreaLightShadow.white')
    this.#blackTexture = makeFallback(0, 255, 'RectAreaLightShadow.black')
    // No motion and no displacement.
    this.#stillTexture = makeFallback(0, 0, 'RectAreaLightShadow.still')
    this.#longHistoryTexture = makeLongHistory('RectAreaLightShadow.longHistory')
    this.#blurInputTextureNode = textureNode(this.#fallbackTexture)
    // Its own binding: the blur's first pass reads the same history as its input.
    this.#blurLengthTextureNode = nodeObject(new OwnBindingTextureNode(this.#longHistoryTexture))
    this.#factorForLightNode = textureNode(this.#fallbackTexture)
    this.#debugMaskTextureNode = textureNode(this.#fallbackTexture)
    this.#debugRawTextureNode = textureNode(this.#fallbackTexture)
    this.#debugHistoryTextureNode = textureNode(this.#blackTexture)
    this.#debugDynamicTextureNode = textureNode(this.#stillTexture)
    this.#debugMotionTextureNode = textureNode(this.#stillTexture)

    // The prepass's depth-only override (`motionVectors` off), and the shadow map's: one per pass, so the version bump
    // that re-keys one pass's render objects for a changed source leaves the other's alone.
    this.#depthMaterial = makeDepthMaterial('RectAreaLightShadow.depth')
    this.#shadowDepthMaterial = makeDepthMaterial('RectAreaLightShadow.shadowDepth')
    this.#shadowDepthMaterial.outputNode = _probe
    this.#shadowBackMaterial = makeDepthMaterial('RectAreaLightShadow.shadowBackFaces')
    this.#shadowBackMaterial.side = THREE.BackSide
    // Nothing reads it here: it keeps the two on the same shaders.
    this.#shadowBackMaterial.outputNode = _probe
    // Keeps only what lies past the first layer, by the first layer's depth under the same texel.
    this.#shadowPeelMaterial = makeDepthMaterial('RectAreaLightShadow.shadowSecondLayer')
    {
      this.#peelFrontNode = textureNode(this.#moving.frontRT.depthTexture)
      const first = this.#peelFrontNode.sample(screenUV).r
      const firstLinear = cameraNear.mul(cameraFar).div(cameraFar.sub(first.mul(cameraFar.sub(cameraNear))))
      this.#shadowPeelMaterial.maskNode = positionView.z.negate().greaterThan(firstLinear.add(PEEL_GAP))
    }

    this.#shadowFactorMaterial = new THREE.NodeMaterial()
    this.#shadowFactorMaterial.depthWrite = false
    this.#shadowFactorMaterial.depthTest = false
    this.#shadowFactorMaterial.name = 'RectAreaLightShadow.shadowFactor'

    this.#blurMaterial = new THREE.NodeMaterial()
    this.#blurMaterial.depthWrite = false
    this.#blurMaterial.depthTest = false
    this.#blurMaterial.name = 'RectAreaLightShadow.blur'

    this.#temporalMaterial = new THREE.NodeMaterial()
    this.#temporalMaterial.depthWrite = false
    this.#temporalMaterial.depthTest = false
    this.#temporalMaterial.name = 'RectAreaLightShadow.temporal'

    // Both are swapped per frame rather than baked, because `render()` does not
    // `setSize()` these targets: it REPLACES them, so a binding captured at
    // build time would survive as a handle to a disposed texture.
    this.#historyReadNode = textureNode(this.#fallbackTexture)
    // Last frame's resolved history, for the factor pass to read each texel's length from.
    this.#lastHistoryNode = textureNode(this.#fallbackTexture)
    this.#factorReadNode = textureNode(this.#fallbackTexture)

    this.#buildShadowFactorMaterial()
    this.#buildBlurMaterial()
    this.#buildTemporalMaterial()

    this.#baseColorNode = uniform(new THREE.Color()).setGroup(renderGroup)
    this.shadowMaskNode = nodeObject(new FullRefreshNode(mix(float(1), this.#buildUpsampleNode(), this.enabledNode)))
    this.#previousLightColorNode = this.light.colorNode
    this.#lightColorNode = this.#baseColorNode.mul(this.shadowMaskNode)
    this.light.colorNode = this.#lightColorNode

    this.update()
  }

  // The light's colorNode before this instance's, and this instance's.
  #previousLightColorNode = null
  #lightColorNode = null
  // The prepass depth the light samples with `referenceDepth: 'prepass'`.
  #prepassDepthForLightNode = null

  // No initializer below may create a texture, material, geometry or Object3D: their uuids would draw on
  // `Math.random` before the blue-noise tile.
  #baseColorNode
  #lightSamples
  // The shadow maps: the still casters', and the moving casters', drawn from `shadowCamera`.
  #still
  #moving
  #maps
  // Per caster, its map; whether the first casters have come; the map that holds them all, if one does this frame; and
  // what the still map was last drawn from, item by item (#note()).
  #states = new WeakMap()
  #started = false
  #shared = null
  #joined = false
  #noted = []
  #noteCount = 0
  // The map being drawn, for the render-object filters, and its first layer, for its second's.
  #drawing = null
  #peelFrontNode
  #blurIterations
  #blurEnabled
  #noiseType
  #blueNoiseTexture = null
  #ownsBlueNoise = false
  #blueNoiseSize
  #mapSize
  #stillMapSize
  #bias
  #normalBias
  #resolutionScale
  #casterBoundsMargin
  #casterBounds = new THREE.Box3()
  #casterBoxes = []
  // One Box3 per slot for `casterBoxes`, reused frame to frame, and whether it held a moving caster.
  #slotBoxes = Array.from({ length: 2 * MAX_CASTER_BOXES }, () => new THREE.Box3())
  #slotDynamic = []
  #movingMinNode
  #movingMaxNode
  #movingCountNode
  #movingEntries = []
  #movingSlots = []
  // The frame's caster entries, drawn from a pool.
  #entries = []
  #entryPool = []
  // Per caster, what it was in the last frame it was seen: boxes, matrixWorld, geometry and instance state.
  #records = new WeakMap()
  #seen = []
  #lastSeen = []
  #casterFrame = 0
  // The emitter's four corners last frame, and how far the farthest moved since.
  #emitterCorners = new Float64Array(12)
  #emitterValid = false
  #emitterSpeed = 0
  // The last frame it moved.
  #emitterMoved = -Infinity
  // Visible skinned, instanced and batched casters three would cull by a cached sphere: drawn unculled into the
  // shadow map.
  #unculled = []
  // Whether this frame's factor pass ranks the texels by the moving casters' boxes.
  #ranking = false
  // The map whose blocked rays mark their texels, the one that holds the moving casters, this frame and the last; and
  // whether it is the still casters' own.
  #markingMap = null
  #lastMarkingMap = null
  #stillMarksNode = uniform(0)
  #warnedStale = new WeakSet()
  #noiseFrameJitter
  #noiseOffsetNode
  // The motion samples' own R2 stream, half a period from the first one's.
  #motionNoiseOffsetNode
  #motionLightSamples
  #frame = 0
  #temporalAccumulation
  #prevViewProjNode
  #prevViewNode
  #historyRTs
  #historyReadNode
  #lastHistoryNode
  #factorReadNode
  #historyPing = 0
  #historyNeedsClear = true
  #temporalMaterial
  // What the prepass drew last frame, for its motion vectors.
  #motionHistory = new MotionHistory()
  // The prepass's override while `motionVectors` is on, made at its first use.
  #motionMaterial = null

  #animatedBounds
  #maxCasterBoxes
  #shadowMapAutoUpdate
  #autoFitShadowCamera
  #shadowFitPadding
  #referenceDepth
  #motionVectors
  #edgeAwareHistory
  #dynamicHistory
  #dynamicLengths
  #dynamicLengthsNode
  // The moving slots' indices by ascending speed, for their ranks.
  #rankOrder = new Int32Array(MAX_CASTER_BOXES)
  // The clip box's least half-width: one light sample's share of the visibility.
  #clipFloorNode
  #shortHistoryLengthNode
  #shortHistorySlopeNode
  #shortHistoryBlurScaleNode
  // The history this frame's blur reads its lengths from: the resolve's, or the long fallback.
  #blurLengthTextureNode
  #longHistoryTexture

  #mainCameraProjMatrixInverse
  #mainCameraWorldMatrix
  #mainCameraNearNode
  #mainCameraFarNode
  #blurDirectionNode
  #blurResolutionNode
  #maskSizeNode

  #shadowMapLayers
  #casterThickness
  #prepassRT
  #factorRTs
  // The factor pass's own target while a 'raw' debug node exists, so the blur never overwrites it.
  #rawFactorRT = null
  #fallbackTexture
  #blackTexture
  #stillTexture
  #blurInputTextureNode
  #factorForLightNode
  #debugMaskTextureNode
  #debugRawTextureNode
  #debugHistoryTextureNode
  #debugDynamicTextureNode
  #debugMotionTextureNode
  #debugNodes = {}

  #depthMaterial
  #shadowDepthMaterial
  #shadowPeelMaterial
  #shadowBackMaterial
  #shadowFactorMaterial
  #blurMaterial

  #wasDisabled = false
  #warnedDepthBuffer = false
  #rendererState = {}
  // The renderer of the `render()` in progress, for the render-object filters.
  #renderer = null
  // Every renderer `render()` has drawn with: dispose() destroys the GPU buffer each holds of `#dynamicLengths`.
  #renderers = []

  // Three's shadow-pass filter, over the casters `#updateCasters` measures: drawn without touching `visible`, so a
  // casting child of a non-casting mesh still casts, and between the caster's shadow hooks. The renderer copies a
  // source's `side` and alpha onto an override only in its own shadow pass, so the shadow map's override takes them per
  // draw: the faces the source draws, or its `shadowSide`, cast, and its cut-outs stay cut out.
  #castersOnly = (object, scene, camera, geometry, material, group, lightsNode, clippingContext, passId) => {
    if (object.castShadow !== true || this.#mapOf(object) !== this.#drawing) return
    if (object.isMesh !== true && object.isLine !== true && object.isPoints !== true) return
    const renderer = this.#renderer
    const override = scene.overrideMaterial
    object.onBeforeShadow(renderer, object, camera, camera, geometry, override, group)
    _probe.builder = null
    renderObjectWithSourceAlpha(
      renderer,
      object,
      scene,
      camera,
      geometry,
      material,
      group,
      lightsNode,
      clippingContext,
      passId,
      SHADOW_MAP_SOURCE,
    )
    // This frame's map is right either way: from the next one on, its caster counts as moving.
    if (material.colorNode?.isNode === true && /\bdiscard\b/.test(_probe.builder?.fragmentShader)) {
      _discarding.add(material.colorNode)
    }
    object.onAfterShadow(renderer, object, camera, camera, geometry, override, group)
  }

  // `#castersOnly` for the back-face map: the override's BackSide kept, which renderObjectWithSourceAlpha() would
  // replace with the source's side. Cut-out sources draw solid here.
  #castersBackOnly = (object, scene, camera, geometry, material, group, lightsNode, clippingContext, passId) => {
    if (object.castShadow !== true || this.#mapOf(object) !== this.#drawing) return
    if (object.isMesh !== true) return
    const renderer = this.#renderer
    const override = scene.overrideMaterial
    object.onBeforeShadow(renderer, object, camera, camera, geometry, override, group)
    renderer.renderObject(object, scene, camera, geometry, material, group, lightsNode, clippingContext, passId)
    object.onAfterShadow(renderer, object, camera, camera, geometry, override, group)
  }

  // Measures the visible casters from `object` down, in `traverseVisible()`'s order. `unseen` below a node that changes
  // what they draw: a clipping group cuts them, a bundle replays what it drew first.
  #visit(object, unseen) {
    if (object.visible === false) return
    // The level the shadow maps will draw: the renderer picks it by the camera's distance, the same for both maps.
    if (object.isLOD === true && object.autoUpdate === true) object.update(this.shadowCamera)
    if (
      object.castShadow === true &&
      (object.isMesh === true || object.isLine === true || object.isPoints === true) &&
      object.geometry
    ) {
      this.#addCaster(object, unseen)
    }
    unseen ||= (object.isClippingGroup === true && object.enabled === true) || object.isBundleGroup === true
    const { children } = object
    for (let i = 0; i < children.length; i++) this.#visit(children[i], unseen)
  }

  // Lines, points and sprites take no rect-area light, so they never become the receiver depth. Each mesh draws the
  // faces and cut-outs its own material draws, as in the beauty.
  #meshesOnly = (object, scene, camera, geometry, material, group, lightsNode, clippingContext, passId) => {
    if (object.isMesh !== true) return
    renderObjectWithSourceAlpha(
      this.#renderer,
      object,
      scene,
      camera,
      geometry,
      material,
      group,
      lightsNode,
      clippingContext,
      passId,
    )
  }

  // Mask target: RG16F. R = visibility, G = linear main-camera depth, carried so the blur's edge-stopping term costs no
  // extra fetch. With `dynamicHistory`, the factor pass's output also holds each texel's rank in R
  // (RANK_STRIDE) and its mark in G's sign; its only readers then, the resolve and the 'raw' view, read texel centres.
  // LinearFilter for the blur's bilinear taps; the upsample reads texel centres and weights them itself.
  #makeFactorRT(w, h) {
    const rt = new THREE.RenderTarget(w, h, {
      format: THREE.RGFormat,
      type: THREE.HalfFloatType,
      depthBuffer: false,
    })
    rt.texture.minFilter = THREE.LinearFilter
    rt.texture.magFilter = THREE.LinearFilter
    rt.texture.wrapS = THREE.ClampToEdgeWrapping
    rt.texture.wrapT = THREE.ClampToEdgeWrapping
    rt.texture.name = 'RectAreaLightShadow.factor'
    return rt
  }

  // History target: RGBA16F. R = accumulated visibility, G = the linear main-camera depth it was written at (the next
  // frame's disocclusion test, and the blur's edge-stopping term), B = the accumulated frame count driving the
  // progressive `1/n` average, A = the mark's memory (1 with `dynamicHistory` off). LinearFilter for the single
  // bilinear history fetch with `edgeAwareHistory` off; the edge-aware fetch gathers the 2×2 texels and weights them
  // itself.
  #makeHistoryRT(w, h) {
    const rt = new THREE.RenderTarget(w, h, {
      format: THREE.RGBAFormat,
      type: THREE.HalfFloatType,
      depthBuffer: false,
    })
    rt.texture.minFilter = THREE.LinearFilter
    rt.texture.magFilter = THREE.LinearFilter
    rt.texture.wrapS = THREE.ClampToEdgeWrapping
    rt.texture.wrapT = THREE.ClampToEdgeWrapping
    rt.texture.name = 'RectAreaLightShadow.history'
    return rt
  }

  // ─── Param getters / setters ───────────────────────────────────────────

  get enabled() {
    return this.enabledNode.value === 1
  }
  set enabled(v) {
    const next = v ? 1 : 0
    // Off then on: the history, its reprojection and the casters' last poses are as old as the last enabled frame.
    if (next === 1 && this.enabledNode.value !== 1) this.resetHistory()
    this.enabledNode.value = next
  }

  get rayStartOffset() {
    return this.rayStartOffsetNode.value
  }
  set rayStartOffset(v) {
    this.rayStartOffsetNode.value = v
  }

  get rayLength() {
    return this.rayLengthNode.value
  }
  set rayLength(v) {
    this.rayLengthNode.value = v
  }

  get rayBias() {
    return this.rayBiasNode.value
  }
  // Baked into the span pyramid: a change redraws the map.
  set rayBias(v) {
    if (v === this.rayBiasNode.value) return
    this.rayBiasNode.value = v
    this.markShadowDirty()
  }

  get blurIterations() {
    return this.#blurIterations
  }
  set blurIterations(v) {
    this.#blurIterations = Math.max(0, v | 0)
  }

  get blurEnabled() {
    return this.#blurEnabled
  }
  set blurEnabled(v) {
    this.#blurEnabled = !!v
  }

  get blurSize() {
    return this.blurSizeNode.value
  }
  set blurSize(v) {
    this.blurSizeNode.value = v
  }

  get blurSharp() {
    return this.blurSharpNode.value
  }
  set blurSharp(v) {
    this.blurSharpNode.value = v
  }

  get blurThreshold() {
    return this.blurThresholdNode.value
  }
  set blurThreshold(v) {
    this.blurThresholdNode.value = v
  }

  get depthBias() {
    return this.depthBiasNode.value
  }
  set depthBias(v) {
    this.depthBiasNode.value = v
  }

  get upsampleDepthBias() {
    return this.upsampleDepthBiasNode.value
  }
  set upsampleDepthBias(v) {
    this.upsampleDepthBiasNode.value = v
  }

  get clipCasterBounds() {
    return this.clipCasterBoundsNode.value === 1
  }
  set clipCasterBounds(v) {
    this.clipCasterBoundsNode.value = v ? 1 : 0
  }

  get casterBoundsMargin() {
    return this.#casterBoundsMargin
  }
  set casterBoundsMargin(v) {
    this.#casterBoundsMargin = v
  }

  // The union of `casterBoxes`, margin included: the one-slot caster box. Read-only, updated in place by `render()`, and the
  // cheap diagnostic for `casterBoundsMargin`.
  get casterBounds() {
    return this.#casterBounds
  }

  // The slots the trace was clipped to on the last frame, margin included: up to `maxCasterBoxes` Box3s for each shadow
  // map, the still casters' first, none while no caster is visible. Read-only, updated in place by `render()`.
  get casterBoxes() {
    return this.#casterBoxes
  }

  /**
   * Whether `casterBoxes[index]` was dynamic on the last frame: it held a caster that moved, appeared or is listed in
   * `dynamicCasters`, or the light moved. False past the last box.
   *
   * @param {number} index
   * @return {boolean}
   */
  isCasterBoxDynamic(index) {
    return index >= 0 && index < this.#casterBoxes.length && this.#slotDynamic[index] === true
  }

  get temporalAccumulation() {
    return this.#temporalAccumulation
  }
  set temporalAccumulation(v) {
    const next = !!v
    if (next === this.#temporalAccumulation) return
    this.#temporalAccumulation = next
    // The factor pass writes ranks and marks only for the resolve: the blur and the upsample read its depth unsigned.
    if (this.#dynamicHistory) this.#rebuildShadowFactorMaterial()
    // Whatever is in there was accumulated under different rules.
    this.#historyNeedsClear = true
  }

  get historyMaxLength() {
    return this.historyMaxLengthNode.value
  }
  set historyMaxLength(v) {
    this.historyMaxLengthNode.value = v
  }

  get disocclusionDepthRel() {
    return this.disocclusionDepthRelNode.value
  }
  set disocclusionDepthRel(v) {
    this.disocclusionDepthRelNode.value = v
  }

  get varianceClipGamma() {
    return this.varianceClipGammaNode.value
  }
  set varianceClipGamma(v) {
    this.varianceClipGammaNode.value = v
  }

  // Drops the accumulated mask, the motion history, the casters' last poses and the emitter's: the next frame takes
  // every caster as new, ranks no texel, and seeds each from its 3×3 mean. Call on a cut: a camera teleport, or a
  // caster that moved far enough that reprojection cannot connect the two poses.
  resetHistory() {
    this.#historyNeedsClear = true
    this.#motionHistory.reset()
    this.#records = new WeakMap()
    this.#lastSeen.length = 0
    this.#emitterValid = false
    // The casters' new poses are measured against nothing.
    this.markShadowDirty()
  }

  get noiseFrameJitter() {
    return this.#noiseFrameJitter
  }
  set noiseFrameJitter(v) {
    this.#noiseFrameJitter = !!v
    // Park the sequence back at its authored phase, so toggling off is an
    // exact return to the un-jittered mask rather than a freeze on whatever
    // frame happened to be current.
    if (!this.#noiseFrameJitter) {
      this.#noiseOffsetNode.value.set(0, 0)
      this.#motionNoiseOffsetNode.value.set(0.5, 0.5)
    }
  }

  // Live: `render()` re-allocates the mask targets when the derived size
  // changes. The upsample reads the mask's texel grid from a uniform, so there
  // is no rebuild: `light.colorNode` is compiled into the lighting shader, and
  // three caches that by light id, not by node graph.
  get resolutionScale() {
    return this.#resolutionScale
  }
  set resolutionScale(v) {
    this.#resolutionScale = Math.min(1, Math.max(0.05, v))
  }

  get bias() {
    return this.#bias
  }
  set bias(v) {
    this.#bias = v
  }

  get normalBias() {
    return this.#normalBias
  }
  set normalBias(v) {
    this.#normalBias = v
  }

  get fov() {
    return this.shadowCamera.fov
  }
  set fov(v) {
    this.shadowCamera.fov = v
    this.shadowCamera.updateProjectionMatrix()
    this.markShadowDirty()
  }

  get near() {
    return this.shadowCamera.near
  }
  set near(v) {
    this.shadowCamera.near = v
    this.shadowCamera.updateProjectionMatrix()
    this.markShadowDirty()
  }

  get far() {
    return this.shadowCamera.far
  }
  set far(v) {
    this.shadowCamera.far = v
    this.shadowCamera.updateProjectionMatrix()
    this.markShadowDirty()
  }

  get mapSize() {
    return this.#mapSize
  }
  set mapSize(size) {
    const s = size | 0
    if (s === this.#mapSize) return
    this.#mapSize = s
    if (this.#resizeMaps()) this.#rebuildShadowFactorMaterial()
  }

  // `mapSize` until it is given one of its own, and again once set to null.
  get stillMapSize() {
    return this.#stillMapSize ?? this.#mapSize
  }
  set stillMapSize(size) {
    this.#stillMapSize = size == null ? null : size | 0
    if (this.#resizeMaps()) this.#rebuildShadowFactorMaterial()
  }

  // Baked into the factor pass: a change rebuilds its material and restarts the history.
  get lightSamples() {
    return this.#lightSamples
  }
  set lightSamples(v) {
    const n = Math.max(1, Math.round(v) || 1)
    if (n === this.#lightSamples) return
    this.#lightSamples = n
    this.#clipFloorNode.value = 1 / n
    this.#rebuildShadowFactorMaterial()
    this.#rebuildTemporalMaterial()
    this.#historyNeedsClear = true
  }

  // Baked into the factor pass: a change rebuilds its material.
  get motionLightSamples() {
    return this.#motionLightSamples
  }
  set motionLightSamples(v) {
    const n = Math.max(1, Math.round(v) || 1)
    if (n === this.#motionLightSamples) return
    this.#motionLightSamples = n
    this.#rebuildShadowFactorMaterial()
    this.#rebuildTemporalMaterial()
  }

  get noiseType() {
    return this.#noiseType
  }

  // Live per-pose boxes for skinned, instanced and batched casters, and their un-culling in the shadow map; off,
  // `Box3.expandByObject`'s boxes, cached at first use.
  get animatedBounds() {
    return this.#animatedBounds
  }
  set animatedBounds(v) {
    this.#animatedBounds = !!v
  }

  // The span pyramids and the factor pass bake whether they read the back faces: a change rebuilds them.
  get casterThickness() {
    return this.#casterThickness
  }
  set casterThickness(v) {
    const next = pickOption('casterThickness', v, CASTER_THICKNESSES)
    if (next === this.#casterThickness) return
    this.#casterThickness = next
    for (const map of this.#maps) this.#buildSpanPyramid(map)
    this.#rebuildShadowFactorMaterial()
    this.markShadowDirty()
  }

  get minCasterThickness() {
    return this.minCasterThicknessNode.value
  }
  // Baked into the span pyramid: a change redraws the map.
  set minCasterThickness(v) {
    this.minCasterThicknessNode.value = v
    this.markShadowDirty()
  }

  // The span pyramids and the factor pass bake whether they read the second layer: a change rebuilds them.
  get shadowMapLayers() {
    return this.#shadowMapLayers
  }
  set shadowMapLayers(v) {
    const n = clampLayers(v)
    if (n === this.#shadowMapLayers) return
    this.#shadowMapLayers = n
    for (const map of this.#maps) this.#buildSpanPyramid(map)
    this.#rebuildShadowFactorMaterial()
    this.markShadowDirty()
  }

  // 1 to 8, for each shadow map.
  get maxCasterBoxes() {
    return this.#maxCasterBoxes
  }
  set maxCasterBoxes(v) {
    this.#maxCasterBoxes = clampCasterBoxes(v)
  }

  // Re-render the moving casters' map every frame, and the still casters' when something about them changes. Off, as
  // three's `LightShadow.autoUpdate`, one map holds them all and re-renders only when dirtied: `update()`, `lookAt()`,
  // a fit that moved the shadow camera, a camera or map-size setter, or `markShadowDirty()`.
  get shadowMapAutoUpdate() {
    return this.#shadowMapAutoUpdate
  }
  set shadowMapAutoUpdate(v) {
    const next = !!v
    if (next === this.#shadowMapAutoUpdate) return
    this.#shadowMapAutoUpdate = next
    this.markShadowDirty()
  }

  // Fit each shadow map's camera to its casters' boxes every frame: the trace keeps to its frustum, which then holds
  // every caster. Off, one map holds them all, drawn from `shadowCamera` as it is, which starts fitted to them. Overrides
  // `fitShadowCamera()`, `fov`, `near` and `far`.
  get autoFitShadowCamera() {
    return this.#autoFitShadowCamera
  }
  set autoFitShadowCamera(v) {
    const next = !!v
    if (next === this.#autoFitShadowCamera) return
    this.#autoFitShadowCamera = next
    // The one map it leaves holds every caster, where `shadowCamera` was fitted to the moving ones.
    if (!next) this.#fitToAll()
    this.markShadowDirty()
  }

  // Metres the fitted frustum keeps round its box.
  get shadowFitPadding() {
    return this.#shadowFitPadding
  }
  set shadowFitPadding(v) {
    this.#shadowFitPadding = v
  }

  // Constructor-only: three caches the light's shader by light id.
  get referenceDepth() {
    return this.#referenceDepth
  }

  // A change swaps the prepass's override, rebuilds the temporal resolve and restarts the history: the first frame
  // back has no motion of the frame before to reproject by.
  get motionVectors() {
    return this.#motionVectors
  }
  set motionVectors(v) {
    const next = !!v
    if (next === this.#motionVectors) return
    this.#motionVectors = next
    this.#rebuildTemporalMaterial()
    this.#historyNeedsClear = true
    this.#motionHistory.reset()
  }

  // Rebuilds the temporal resolve.
  get edgeAwareHistory() {
    return this.#edgeAwareHistory
  }
  set edgeAwareHistory(v) {
    const next = !!v
    if (next === this.#edgeAwareHistory) return
    this.#edgeAwareHistory = next
    this.#rebuildTemporalMaterial()
  }

  get disocclusionSlopeTolerance() {
    return this.disocclusionSlopeToleranceNode.value
  }
  set disocclusionSlopeTolerance(v) {
    this.disocclusionSlopeToleranceNode.value = v
  }

  // While on with the accumulator, a moving caster's slot also holds last frame's pose, and a vanished caster's box
  // stays one frame. A change rebuilds the factor pass (with the accumulator on) and the temporal resolve, and restarts
  // the history.
  get dynamicHistory() {
    return this.#dynamicHistory
  }
  set dynamicHistory(v) {
    const next = !!v
    if (next === this.#dynamicHistory) return
    this.#dynamicHistory = next
    if (this.#temporalAccumulation) this.#rebuildShadowFactorMaterial()
    this.#rebuildTemporalMaterial()
    this.#historyNeedsClear = true
  }

  get dynamicLagTolerance() {
    return this.dynamicLagToleranceNode.value
  }
  set dynamicLagTolerance(v) {
    this.dynamicLagToleranceNode.value = v
  }

  get dynamicMemory() {
    return this.dynamicMemoryNode.value
  }
  set dynamicMemory(v) {
    this.dynamicMemoryNode.value = v
  }

  get dynamicVarianceClipGamma() {
    return this.dynamicVarianceClipGammaNode.value
  }
  set dynamicVarianceClipGamma(v) {
    this.dynamicVarianceClipGammaNode.value = v
  }

  // Live; turning it on or off (crossing 1) rebuilds the temporal resolve and the blur.
  get shortHistoryLength() {
    return this.#shortHistoryLengthNode.value
  }
  set shortHistoryLength(v) {
    const was = this.#shortHistoryLengthNode.value > 1
    this.#shortHistoryLengthNode.value = v
    this.#shortHistorySlopeNode.value = shortHistorySlopeOf(v)
    if (v > 1 === was) return
    this.#rebuildTemporalMaterial()
    this.#rebuildBlurMaterial()
  }

  // Live, 1 to 4; turning it on or off (crossing 1) rebuilds the blur.
  get shortHistoryBlurScale() {
    return this.#shortHistoryBlurScaleNode.value
  }
  set shortHistoryBlurScale(v) {
    const was = this.#shortHistoryBlurScaleNode.value > 1
    const scale = clampBlurScale(v)
    this.#shortHistoryBlurScaleNode.value = scale
    if (scale > 1 !== was) this.#rebuildBlurMaterial()
  }

  // ─── Lifecycle ─────────────────────────────────────────────────────────

  // Syncs the light's colour and marks the shadow map dirty, which matters with `shadowMapAutoUpdate` off.
  update() {
    this.#baseColorNode.value.copy(this.light.color).multiplyScalar(this.light.intensity)
    this.markShadowDirty()
  }

  markShadowDirty() {
    for (const map of this.#maps) map.dirty = true
  }

  lookAt(x, y, z) {
    this.light.lookAt(x, y, z)
    if (typeof x === 'number') this.target.position.set(x, y, z)
    else this.target.position.copy(x)
    this.markShadowDirty()
  }

  /**
   * Aims the shadow camera's frustum at `target`: the fov whose cone holds the box's corners, near and far
   * `padding` beyond them. With `autoFitShadowCamera` on, the next `render()` fits it again. With `animatedBounds` on,
   * each target object's subtree is measured in its live pose, so call it after `scene.updateMatrixWorld()`.
   *
   * @param {THREE.Object3D|THREE.Object3D[]|THREE.Box3} target
   * @param {number} [padding=0.5]
   */
  fitShadowCamera(target, padding = 0.5) {
    const box = _fitBox.makeEmpty()
    if (target.isBox3) box.copy(target)
    else if (this.#animatedBounds) {
      if (Array.isArray(target)) {
        for (const object of target) {
          object.updateWorldMatrix(true, true)
          object.traverse(expandFitBox)
        }
      } else {
        target.updateWorldMatrix(true, true)
        target.traverse(expandFitBox)
      }
    } else if (Array.isArray(target)) {
      for (const obj of target) box.expandByObject(obj)
    } else {
      box.setFromObject(target)
    }
    if (box.isEmpty()) return

    this.light.updateMatrixWorld(true)
    const cam = this.shadowCamera

    let maxAngle = 0
    let near = Infinity
    let far = 0
    const v = _corner
    for (let i = 0; i < 8; i++) {
      v.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).applyMatrix4(
        cam.matrixWorldInverse,
      )
      const depth = -v.z
      if (depth > 0) {
        const lateral = Math.sqrt(v.x * v.x + v.y * v.y)
        maxAngle = Math.max(maxAngle, Math.atan2(lateral, depth))
        near = Math.min(near, depth)
        far = Math.max(far, depth)
      }
    }
    if (maxAngle <= 0) return

    cam.fov = THREE.MathUtils.radToDeg(maxAngle * 2)
    cam.near = Math.max(0.01, near - padding)
    cam.far = far + padding
    cam.updateProjectionMatrix()

    this.markShadowDirty()
  }

  /**
   * The frame's passes, after measuring the casters and fitting the shadow cameras to them: the shadow maps (the moving
   * casters' every frame, the still casters' when something about them changed), the main camera's prepass (depth, and
   * motion with `motionVectors`), then the mask at `resolutionScale`, its temporal resolve and its blur.
   *
   * Call it once per frame, after every animation and BEFORE the beauty (`renderer.render()` or
   * `renderPipeline.render()`), outside any RenderPipeline. The light reads the mask as a screen-space texture
   * during the beauty, so a mask built after it is a frame late on anything that moves.
   *
   * @param {THREE.WebGPURenderer} renderer
   * @param {THREE.Scene} scene
   * @param {THREE.Camera} mainCamera
   */
  render(renderer, scene, mainCamera) {
    // `light.colorNode` replaces the light's own colour and intensity.
    this.#baseColorNode.value.copy(this.light.color).multiplyScalar(this.light.intensity)
    this.info.shadowMapRendered = false
    this.info.stillMapRendered = false

    if (!this.enabled) {
      // Also caught here: a host may switch `enabledNode` directly, past the setter.
      this.#wasDisabled = true
      return
    }
    if (this.#wasDisabled) {
      // The history, its reprojection and the casters' last poses are as old as the last enabled frame.
      this.#wasDisabled = false
      this.resetHistory()
    }

    if (renderer.reversedDepthBuffer === true || renderer.logarithmicDepthBuffer === true) {
      if (!this.#warnedDepthBuffer) {
        this.#warnedDepthBuffer = true
        console.warn(
          'RectAreaLightShadow: a reversed or logarithmic depth buffer is not supported (the depth linearisations assume standard depth); the mask is 1.',
        )
      }
      this.info.casterCount = 0
      this.#showUnshadowed()
      return
    }
    if (mainCamera.isPerspectiveCamera !== true) {
      warnOnce(
        'the main camera is not a PerspectiveCamera: the depth tests assume perspective depth, so the upsample falls back to bilinear across silhouettes and the history never accumulates.',
      )
    }

    this.#prepare(renderer, scene, mainCamera)

    // One step along R2 per enabled frame, with or without a caster, so the phase
    // follows the frame count. `lightSamples` apart, so a frame's bundle continues the
    // sequence instead of re-covering it. Folded on the CPU in doubles and
    // wrapped, so the shader adds a small fraction rather than taking `fract` of
    // a number that grows without bound.
    this.#frame = (this.#frame + 1) % 4096
    if (this.#noiseFrameJitter) {
      const n = this.#frame * this.#lightSamples
      this.#noiseOffsetNode.value.set((PHI1 * n) % 1, (PHI2 * n) % 1)
      const m = this.#frame * Math.max(0, this.#motionLightSamples - this.#lightSamples)
      this.#motionNoiseOffsetNode.value.set((PHI1 * m + 0.5) % 1, (PHI2 * m + 0.5) % 1)
    }

    // Nothing casts: the mask is 1 and the history restarts with the next caster.
    if (this.info.slotCount === 0) {
      this.#showUnshadowed()
      return
    }

    this.#renderer = renderer
    if (!this.#renderers.includes(renderer)) this.#renderers.push(renderer)
    const state = (this.#rendererState = this.#beginPasses(renderer, scene, this.#rendererState))
    try {
      // ── 0. The shadow maps: the still casters' when it is out of date, the moving casters' every frame. ──
      if (this.#still.slotCount > 0 && this.#still.dirty) {
        this.#drawMap(renderer, scene, this.#still)
        this.info.shadowMapRendered = this.info.stillMapRendered = true
      }
      if (this.#moving.slotCount > 0 && (this.#shadowMapAutoUpdate || this.#moving.dirty)) {
        this.#drawMap(renderer, scene, this.#moving)
        this.info.shadowMapRendered = true
      }

      // ── 1. Main-camera prepass: depth, and motion with `motionVectors`. Meshes only, on `prepassLayers`. ──
      const motionVectors = this.#motionVectors
      if (motionVectors) this.#motionHistory.beginFrame(mainCamera)
      scene.overrideMaterial = this.#prepassMaterial()
      renderer.setRenderObjectFunction(this.#meshesOnly)
      // The sky: no motion, no displacement.
      renderer.setClearColor(0x000000, 0)
      renderer.setRenderTarget(this.#prepassRT)
      const layers = mainCamera.layers.mask
      if (this.prepassLayers != null) mainCamera.layers.mask = this.prepassLayers.mask
      try {
        renderer.render(scene, mainCamera)
      } finally {
        mainCamera.layers.mask = layers
      }
      if (motionVectors) this.#motionHistory.endFrame()
      renderer.setRenderObjectFunction(null)
      scene.overrideMaterial = null
      this.#debugMotionTextureNode.value = motionVectors ? this.#prepassRT.texture : this.#stillTexture

      // ── 2. Shadow factor pass, at resolutionScale. ──
      const factorRT = this.#rawFactorRT ?? this.#factorRTs[0]
      this.#lastHistoryNode.value = this.#temporalAccumulation
        ? this.#historyRTs[1 - this.#historyPing].texture
        : this.#fallbackTexture
      renderer.setRenderTarget(factorRT)
      _quadMesh.material = this.#shadowFactorMaterial
      _quadMesh.name = 'RectAreaLightShadow.shadowQuad'
      _quadMesh.render(renderer)

      // ── 3. Temporal resolve into the write side of the history ping-pong. ──
      // Before the blur, not after: accumulation reduces the variance and the
      // spatial filter then cleans up what is left, which is the SVGF order.
      let source = factorRT.texture
      this.#blurLengthTextureNode.value = this.#longHistoryTexture
      this.#debugHistoryTextureNode.value = this.#blackTexture
      this.#debugDynamicTextureNode.value = this.#stillTexture
      if (this.#temporalAccumulation) {
        if (this.#historyNeedsClear) {
          // (factor 0, depth 0, length 0). First read then fails the depth test,
          // which seeds from the 3x3 spatial mean rather than a single raw texel.
          renderer.setClearColor(0x000000, 0)
          for (const rt of this.#historyRTs) {
            renderer.setRenderTarget(rt)
            renderer.clear(true, false, false)
          }
          this.#historyNeedsClear = false
        }

        const writeIdx = this.#historyPing
        this.#factorReadNode.value = factorRT.texture
        this.#historyReadNode.value = this.#historyRTs[1 - writeIdx].texture
        renderer.setRenderTarget(this.#historyRTs[writeIdx])
        _quadMesh.material = this.#temporalMaterial
        _quadMesh.name = 'RectAreaLightShadow.temporalQuad'
        _quadMesh.render(renderer)
        source = this.#historyRTs[writeIdx].texture
        this.#blurLengthTextureNode.value = source
        this.#debugHistoryTextureNode.value = source
        if (this.#dynamicHistory) this.#debugDynamicTextureNode.value = source
        this.#historyPing = 1 - writeIdx
      }

      // ── 4. Separable blur iterations, ping-pong, same resolution. ──
      // `outIdx` starts on the target the source is NOT, so no pass ever reads
      // and writes the same attachment: with the resolve on, the source is a
      // history target and factorRTs[0] is free; with it off, the source is
      // the factor pass's own target.
      let outIdx = this.#temporalAccumulation ? 0 : 1
      if (this.#blurEnabled && this.#blurIterations > 0) {
        _quadMesh.material = this.#blurMaterial
        _quadMesh.name = 'RectAreaLightShadow.blurQuad'
        for (let i = 0; i < this.#blurIterations; i++) {
          for (let axis = 0; axis < 2; axis++) {
            this.#blurInputTextureNode.value = source
            this.#blurDirectionNode.value.set(1 - axis, axis)
            renderer.setRenderTarget(this.#factorRTs[outIdx])
            _quadMesh.render(renderer)
            source = this.#factorRTs[outIdx].texture
            outIdx = 1 - outIdx
          }
        }
      }
      this.#factorForLightNode.value = source
      this.#debugMaskTextureNode.value = source
      // Without its own target the factor is overwritten by the blur: white until the next frame writes one.
      this.#debugRawTextureNode.value = this.#rawFactorRT ? factorRT.texture : this.#fallbackTexture

      // Snapshot AFTER the resolve, so next frame reprojects against this one.
      this.#prevViewProjNode.value.copy(mainCamera.projectionMatrix).multiply(mainCamera.matrixWorldInverse)
      this.#prevViewNode.value.copy(mainCamera.matrixWorldInverse)
    } finally {
      this.#endPasses(renderer, scene, state)
      this.#renderer = null
    }
    this.info.frame++
  }

  /**
   * Builds what every pass of `render()` draws with, so the first frame doesn't: measures the casters as `render()`
   * does, compiles each pass's override for the sources it draws, from the shadow camera and from `camera`, then the
   * mask's quads, with the options as they are. Call it once, after loading and before the first `render()`. The
   * passes' renderer and scene state holds until it settles, so until then render nothing and run no
   * `renderer.compileAsync()`. Calls on one renderer, from any instance, run one after another. A source with
   * an alpha test or an `alphaMap` or, in the shadow map, a `colorNode` whose alpha it uses, a `maskNode`, a
   * `castShadowNode`, a `positionNode` or a `displacementMap` still builds at its first draw, as do the pipelines of a
   * transparent DoubleSide source, which three draws in two passes.
   *
   * @param {THREE.WebGPURenderer} renderer
   * @param {THREE.Scene} scene
   * @param {THREE.Camera} camera
   * @return {Promise<void>}
   */
  async compileAsync(renderer, scene, camera) {
    const compiling = this.#compile(renderer, scene, camera, _compiles.get(renderer))
    const settled = compiling.catch(() => {})
    _compiles.set(renderer, settled)
    return compiling
  }

  // compileAsync() once `previous`, the renderer's last one, has settled.
  async #compile(renderer, scene, camera, previous) {
    await previous
    await renderer.init()
    this.#prepare(renderer, scene, camera)
    // Either map may come to draw any caster, through the same overrides: `shadowCamera` sees them all until the next
    // render() fits it.
    if (this.#autoFitShadowCamera) this.#fitToAll()
    // Held across the awaits: three builds what renderer.compileAsync() queues after the call returns, reading the
    // renderer's target and MRT as they are then.
    const state = this.#beginPasses(renderer, scene, {})
    try {
      renderer.setRenderTarget(this.#moving.frontRT)
      await this.#compilePass(renderer, scene, this.shadowCamera, this.#shadowDepthMaterial, true)
      if (this.#shadowMapLayers > 1) {
        renderer.setRenderTarget(this.#moving.peelRT)
        await this.#compilePass(renderer, scene, this.shadowCamera, this.#shadowPeelMaterial, true)
      }
      if (this.#casterThickness === 'backFaces') {
        renderer.setRenderTarget(this.#moving.backRT)
        scene.overrideMaterial = this.#shadowBackMaterial
        try {
          await renderer.compileAsync(scene, this.shadowCamera)
        } finally {
          scene.overrideMaterial = null
        }
      }
      await renderer.compileComputeAsync(this.#maps.flatMap((map) => map.passes))
      renderer.setRenderTarget(this.#prepassRT)
      const layers = camera.layers.mask
      if (this.prepassLayers != null) camera.layers.mask = this.prepassLayers.mask
      try {
        await this.#compilePass(renderer, scene, camera, this.#prepassMaterial(), false)
      } finally {
        camera.layers.mask = layers
      }
      // The mask's quads, reading and writing the targets render() binds them to: their formats pick the shaders
      const factorRT = this.#rawFactorRT ?? this.#factorRTs[0]
      await compileQuad(renderer, _quadMesh, this.#shadowFactorMaterial, factorRT)
      let source = factorRT.texture
      this.#blurLengthTextureNode.value = this.#longHistoryTexture
      if (this.#temporalAccumulation) {
        this.#factorReadNode.value = factorRT.texture
        this.#historyReadNode.value = this.#historyRTs[1].texture
        await compileQuad(renderer, _quadMesh, this.#temporalMaterial, this.#historyRTs[0])
        source = this.#historyRTs[0].texture
        this.#blurLengthTextureNode.value = source
      }
      if (this.#blurEnabled && this.#blurIterations > 0) {
        this.#blurInputTextureNode.value = source
        await compileQuad(renderer, _quadMesh, this.#blurMaterial, this.#factorRTs[this.#temporalAccumulation ? 0 : 1])
      }
    } finally {
      this.#endPasses(renderer, scene, state)
    }
  }

  // One pass of compileAsync(): `override` compiled from `camera` for the objects the pass draws through it as it is,
  // one renderer.compileAsync() per objectCompileGroupOf(). Its synchronous part copies each source's alphaTest,
  // alphaMap and transparent onto the override, and every build after it reads the last ones copied, so each call
  // sees one group's objects, the others taken off every layer meanwhile, and the override keeps the group's side until
  // the call settles. In the prepass, then, each ownPrepassSource() in a call of its own, drawn as render() draws it,
  // the override keeping its positionNode and displacement until the call settles.
  async #compilePass(renderer, scene, camera, override, shadow) {
    const objects = []
    const groups = []
    const masks = []
    scene.traverse((object) => {
      if (object.isMesh === true || object.isLine === true || object.isPoints === true || object.isSprite === true) {
        objects.push(object)
        groups.push(objectCompileGroupOf(object, shadow))
        masks.push(object.layers.mask)
      }
    })
    const unculled = shadow ? this.#unculled : []
    const { side, transparent } = override
    const compiled = []
    scene.overrideMaterial = override
    try {
      for (const group of groups) {
        if (group === NO_GROUP || compiled.includes(group)) continue
        compiled.push(group)
        let compiling
        try {
          for (let i = 0; i < objects.length; i++) objects[i].layers.mask = groups[i] === group ? masks[i] : 0
          for (const mesh of unculled) mesh.frustumCulled = false
          override.side = Math.floor(group / TRANSPARENCIES.length)
          compiling = renderer.compileAsync(scene, camera)
        } finally {
          for (let i = 0; i < objects.length; i++) objects[i].layers.mask = masks[i]
          for (const mesh of unculled) mesh.frustumCulled = true
        }
        await compiling
      }
      if (!shadow) await this.#compileOwnSources(renderer, scene, camera, override, objects, masks)
    } finally {
      override.side = side
      override.transparent = transparent
    }
  }

  // #compilePass()'s ownPrepassSource()s, one call each
  async #compileOwnSources(renderer, scene, camera, override, objects, masks) {
    const { colorNode, positionNode, displacementMap, displacementScale, displacementBias } = override
    // as #meshesOnly draws
    const draw = (object, ...args) => {
      if (object.isMesh === true) renderObjectWithSourceAlpha(renderer, object, ...args)
    }
    for (let k = 0; k < objects.length; k++) {
      const material = ownPrepassSource(objects[k])
      if (material === null) continue
      let compiling
      try {
        for (let i = 0; i < objects.length; i++) objects[i].layers.mask = i === k ? masks[i] : 0
        override.side = material.side
        override.colorNode = getSourceAlphaNode(material) ?? colorNode
        override.positionNode = material.positionNode?.isNode === true ? material.positionNode : positionNode
        override.displacementMap = material.displacementMap
        override.displacementScale = material.displacementScale
        override.displacementBias = material.displacementBias
        compiling = compileThrough(renderer, draw, () => renderer.compileAsync(scene, camera))
      } finally {
        for (let i = 0; i < objects.length; i++) objects[i].layers.mask = masks[i]
      }
      try {
        await compiling
      } finally {
        override.colorNode = colorNode
        override.positionNode = positionNode
        override.displacementMap = displacementMap
        override.displacementScale = displacementScale
        override.displacementBias = displacementBias
      }
    }
  }

  // Resets the renderer and the scene for the passes, as three's ShadowNode does: the reset saves every clear flag and
  // turns it on, so a host's `autoClearDepth = false` doesn't keep last frame's depth. Returns what to restore.
  #beginPasses(renderer, scene, state) {
    return THREE.RendererUtils.resetRendererAndSceneState(renderer, scene, state)
  }

  #endPasses(renderer, scene, state) {
    THREE.RendererUtils.restoreRendererAndSceneState(renderer, scene, state)
  }

  // What a frame's passes draw with, and `compileAsync()` compiles for: the targets sized, the scene, camera and
  // light up to date, the casters measured and the shadow cameras fitted to them.
  #prepare(renderer, scene, mainCamera) {
    const size = renderer.getDrawingBufferSize(_size)
    const fullW = size.width
    const fullH = size.height
    const lowW = Math.max(1, Math.round(fullW * this.#resolutionScale))
    const lowH = Math.max(1, Math.round(fullH * this.#resolutionScale))

    const atMaskSize = this.#referenceDepth === 'fragment'
    const prepassW = atMaskSize ? lowW : fullW
    const prepassH = atMaskSize ? lowH : fullH
    if (this.#prepassRT.width !== prepassW || this.#prepassRT.height !== prepassH) {
      this.#prepassRT.setSize(prepassW, prepassH)
    }
    if (this.#factorRTs[0].width !== lowW || this.#factorRTs[0].height !== lowH) {
      // Allocate fresh rather than `setSize()`. `setSize` disposes the GPU
      // texture eagerly, but the frames already submitted sample this exact
      // texture through `light.colorNode` and may not have executed yet:
      // that fires "Destroyed texture used in a submit". The old targets are
      // disposed once `queue.onSubmittedWorkDone()` resolves, after every
      // frame submitted so far.
      const old = [...this.#factorRTs, ...this.#historyRTs]
      this.#factorRTs = [this.#makeFactorRT(lowW, lowH), this.#makeFactorRT(lowW, lowH)]
      // Same deferred dispose: with the blur off, `light.colorNode` samples a
      // history target directly, so it is under the same in-flight hazard.
      this.#historyRTs = [this.#makeHistoryRT(lowW, lowH), this.#makeHistoryRT(lowW, lowH)]
      if (this.#rawFactorRT) {
        old.push(this.#rawFactorRT)
        this.#rawFactorRT = this.#makeFactorRT(lowW, lowH)
      }
      this.#historyNeedsClear = true
      const device = renderer.backend?.device
      if (device?.queue?.onSubmittedWorkDone) {
        device.queue.onSubmittedWorkDone().then(() => {
          for (const rt of old) rt.dispose()
        })
      }
      // Else: leak rather than risk the validation error. Not reachable on
      // a conforming WebGPU implementation.
    }
    this.#blurResolutionNode.value.set(lowW, lowH)
    this.#maskSizeNode.value.set(lowW, lowH)

    // Every pose first: the casters' bounds read bones and matrixWorld, and a camera may ride a moving parent.
    if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld()

    // The renderer switches a camera to its clip space on the camera's first render. Before the beauty's first frame
    // that hasn't happened yet, and the projection copied below would reconstruct every position wrong. An
    // ArrayCamera's sub-cameras switch here too: the renderer switches them only along with a camera it switches itself.
    if (mainCamera.coordinateSystem !== renderer.coordinateSystem) {
      mainCamera.coordinateSystem = renderer.coordinateSystem
      mainCamera.updateProjectionMatrix()
      if (mainCamera.isArrayCamera) {
        for (const camera of mainCamera.cameras) {
          camera.coordinateSystem = renderer.coordinateSystem
          camera.updateProjectionMatrix()
        }
      }
    }
    mainCamera.updateMatrixWorld()
    if (mainCamera.projectionMatrixInverse) {
      this.#mainCameraProjMatrixInverse.value.copy(mainCamera.projectionMatrixInverse)
    } else {
      this.#mainCameraProjMatrixInverse.value.copy(mainCamera.projectionMatrix).invert()
    }
    this.#mainCameraWorldMatrix.value.copy(mainCamera.matrixWorld)
    this.#mainCameraNearNode.value = mainCamera.near
    this.#mainCameraFarNode.value = mainCamera.far

    this.light.updateMatrixWorld(true)

    // Measured every frame, outside the shadow map's dirty gate, so the clip
    // never uses a stale box.
    this.#updateCasters(scene)

    for (const map of this.#maps) {
      if (map.slotCount === 0) continue
      if (!map.allocated) this.#allocateMap(map)
      if (this.#autoFitShadowCamera) map.fit(this.#shadowFitPadding)
    }
    this.#noteStillMap(renderer)
  }

  /**
   * A vec4 node of a debug view, for a full-screen quad (`new THREE.MeshBasicNodeMaterial({ colorNode })`) drawn
   * after `render()`. It reads this frame's targets through texture nodes `render()` updates, so it stays valid across
   * resizes. Views (`RectAreaLightShadow.debugViews`):
   * - 'mask': the mask the light multiplies by, at mask resolution (1 while disabled);
   * - 'raw': this frame's factor pass, before the temporal resolve and the blur, one mask texel per block. Asking for
   *   it gives the factor pass a target of its own, so it reads white until the next `render()`;
   * - 'historyLength': the accumulated frame count over `historyMaxLength` (0 with the accumulator off);
   * - 'dynamic': 1 where the moving casters blocked a ray of the texel or of a neighbour this frame, fading to 0 while
   *   that is remembered (0 with `dynamicHistory` or the accumulator off);
   * - 'motion': the prepass's screen motion, |x| in red and |y| in green, in mask texels per frame over 4 (0 with
   *   `motionVectors` off);
   * - 'displacement': how far each surface moved since the last frame in the world, its own motion and not the
   *   camera's, white at 0.1 m (0 with `motionVectors` off).
   *
   * @param {string} [view='mask']
   * @return {Node<vec4>}
   */
  getDebugNode(view = 'mask') {
    const views = RectAreaLightShadow.debugViews
    if (!views.includes(view)) {
      console.warn(
        `RectAreaLightShadow: unknown debug view "${view}"; views: ${views.join(', ')}. Showing 'mask'.`,
      )
      view = 'mask'
    }
    let node = this.#debugNodes[view]
    if (node) return node
    if (view === 'mask') {
      const mask = mix(float(1), this.#debugMaskTextureNode.sample(screenUV).r, this.enabledNode)
      node = vec4(vec3(mask), 1)
    } else if (view === 'raw') {
      if (!this.#rawFactorRT) {
        this.#rawFactorRT = this.#makeFactorRT(this.#factorRTs[0].width, this.#factorRTs[0].height)
      }
      // Each texel as written, its dynamic rank taken out of R.
      const texelCentre = screenUV.mul(this.#maskSizeNode).floor().add(0.5).div(this.#maskSizeNode)
      const written = this.#debugRawTextureNode.sample(texelCentre).r
      node = vec4(vec3(visibilityOf(written, rankOf(written))), 1)
    } else if (view === 'historyLength') {
      node = vec4(vec3(this.#debugHistoryTextureNode.sample(screenUV).b.div(this.historyMaxLengthNode)), 1)
    } else if (view === 'dynamic') {
      node = vec4(vec3(this.#debugDynamicTextureNode.sample(screenUV).a), 1)
    } else if (view === 'motion') {
      node = vec4(abs(this.#debugMotionTextureNode.sample(screenUV).xy).mul(this.#maskSizeNode).div(4), 0, 1)
    } else {
      node = vec4(vec3(this.#debugMotionTextureNode.sample(screenUV).a.div(0.1)), 1)
    }
    this.#debugNodes[view] = node
    return node
  }

  dispose() {
    if (this.shadowCamera.parent) {
      this.shadowCamera.parent.remove(this.shadowCamera)
    }
    for (const map of this.#maps) map.dispose()
    this.#prepassRT.dispose()
    this.#factorRTs[0].dispose()
    this.#factorRTs[1].dispose()
    this.#historyRTs[0].dispose()
    this.#historyRTs[1].dispose()
    this.#rawFactorRT?.dispose()
    this.#fallbackTexture.dispose()
    this.#blackTexture.dispose()
    this.#stillTexture.dispose()
    this.#longHistoryTexture.dispose()
    this.#depthMaterial.dispose()
    this.#shadowDepthMaterial.dispose()
    this.#shadowPeelMaterial.dispose()
    this.#shadowBackMaterial.dispose()
    this.#motionMaterial?.dispose()
    this.#motionHistory.dispose()
    this.#shadowFactorMaterial.dispose()
    this.#blurMaterial.dispose()
    this.#temporalMaterial.dispose()
    // Three frees a storage buffer only with a geometry, and the resolve alone binds this one.
    for (const { backend, info } of this.#renderers) {
      if (backend?.has?.(this.#dynamicLengths) && backend.get(this.#dynamicLengths).buffer) {
        backend.destroyAttribute(this.#dynamicLengths)
        info.destroyAttribute(this.#dynamicLengths)
      }
    }
    this.#renderers.length = 0
    if (this.#ownsBlueNoise) this.#blueNoiseTexture.dispose()
    // Three keeps the colour node a light had when a material first drew it, so the light may read this graph after
    // this: it reads 1 from here on, through stand-ins that outlive the instance, where a freed target would come back
    // empty and black the light out.
    if (this.light.colorNode === this.#lightColorNode) this.light.colorNode = this.#previousLightColorNode
    this.enabledNode.value = 0
    _disposedMask ??= makeFallback(255, 255, 'RectAreaLightShadow.disposed')
    this.#factorForLightNode.value = _disposedMask
    if (this.#prepassDepthForLightNode !== null) {
      _disposedDepth ??= new THREE.DepthTexture(1, 1)
      this.#prepassDepthForLightNode.value = _disposedDepth
    }
  }

  // ─── Internal ──────────────────────────────────────────────────────────

  // The factor pass reads the tile at `screenCoordinate / blueNoiseSize`, wrapping every `blueNoiseSize` pixels, as
  // raw values.
  #checkBlueNoiseTile(tile, sized) {
    const warn = (problem) => console.warn(`RectAreaLightShadow: blueNoiseTexture ${problem}`)
    const width = tile.image?.width || 0
    if (width === 0) {
      if (!sized) warn(`has no image yet, so it is assumed ${this.#blueNoiseSize} texels wide: pass blueNoiseSize.`)
    } else if (tile.image.height !== width) {
      warn(`is ${width}×${tile.image.height}, but it is read as a square tile.`)
    }
    if (tile.format === THREE.RedFormat) {
      warn('needs two channels of noise, in red and green: it has red alone.')
    }
    if (tile.wrapS !== THREE.RepeatWrapping || tile.wrapT !== THREE.RepeatWrapping) {
      warn('needs RepeatWrapping on both axes: it tiles the screen.')
    }
    if (THREE.ColorManagement.getTransfer(tile.colorSpace) === THREE.SRGBTransfer) {
      warn('needs NoColorSpace: an sRGB transfer skews the noise values.')
    }
  }

  // The factor pass bakes `lightSamples`, the maps' sizes and the layers it reads.
  #rebuildShadowFactorMaterial() {
    this.#buildShadowFactorMaterial()
    this.#shadowFactorMaterial.needsUpdate = true
  }

  // The blur bakes whether it widens on short histories.
  #rebuildBlurMaterial() {
    this.#buildBlurMaterial()
    this.#blurMaterial.needsUpdate = true
  }

  // The temporal resolve bakes which of its features are on.
  #rebuildTemporalMaterial() {
    this.#buildTemporalMaterial()
    this.#temporalMaterial.needsUpdate = true
  }

  // The prepass's override: motion vectors, or depth alone.
  #prepassMaterial() {
    if (!this.#motionVectors) return this.#depthMaterial
    this.#motionMaterial ??= new MotionVectorMaterial(this.#motionHistory, {
      name: 'RectAreaLightShadow.motion',
    })
    return this.#motionMaterial
  }

  // The mask is 1 and the history restarts, the motion history with it: this frame draws no prepass.
  #showUnshadowed() {
    this.#factorForLightNode.value = this.#fallbackTexture
    this.#debugMaskTextureNode.value = this.#fallbackTexture
    this.#debugRawTextureNode.value = this.#fallbackTexture
    this.#debugHistoryTextureNode.value = this.#blackTexture
    this.#debugDynamicTextureNode.value = this.#stillTexture
    this.#debugMotionTextureNode.value = this.#stillTexture
    this.#historyNeedsClear = true
    this.#motionHistory.reset()
    this.#casterBoxes.length = 0
    this.#casterBounds.makeEmpty()
    this.info.slotCount = 0
    this.info.dynamicSlotCount = 0
    this.info.dynamicHistoryLength = 0
    this.info.dynamicMemoryLength = 0
  }

  // The frame's casters, packed into the slots the trace clips to: each visible caster's box (its live pose with
  // `animatedBounds`) and how far it moved since last frame; on a frame that ranks the texels, a moving
  // caster's previous pose and the last box of a caster that vanished, which the ranks alone need. Then each shadow
  // map's slots, the dynamic history's length and memory, and `info`. Not `fitShadowCamera`'s targets: those may
  // include receivers. Reads matrixWorld as it is.
  #updateCasters(scene) {
    this.#casterFrame++
    // The ranks serve the resolve alone, and a frame that restarts the history holds nothing for a caster to smear.
    this.#ranking = this.#dynamicHistory && this.#temporalAccumulation && !this.#historyNeedsClear
    this.#emitterSpeed = this.#emitterMotion()
    if (this.#emitterSpeed > 0) this.#emitterMoved = this.#casterFrame
    this.#shared = this.#sharedMap()
    // What moves in it is not among what it notes.
    if (this.#shared === this.#still) this.#still.dirty = true
    this.#lastMarkingMap = this.#markingMap
    this.#markingMap = this.#shared ?? this.#moving
    this.#stillMarksNode.value = this.#markingMap === this.#still ? 1 : 0
    this.#entries.length = 0
    this.#seen.length = 0
    this.#unculled.length = 0
    this.#noteCount = 0
    for (const map of this.#maps) map.entries.length = 0
    this.#visit(scene, false)
    if (this.#seen.length > 0) this.#started = true
    if (this.#casterFrame % STILL_INTERVAL === 0) this.#joined = this.#joinMoving()

    // A caster seen last frame and missing now leaves its last box for one frame, where its shadow was: for the ranks
    // alone, neither map holds it.
    if (this.#ranking) {
      for (const object of this.#lastSeen) {
        const record = this.#records.get(object)
        if (record === undefined || record.seen === this.#casterFrame || record.box.isEmpty()) continue
        const entry = this.#nextEntry()
        entry.box.copy(record.box).expandByScalar(this.#casterBoundsMargin)
        entry.dynamic = true
        entry.speed = Infinity
        entry.unmarked = !this.#markedLast(object)
        entry.still = false
      }
    }
    const seen = this.#seen
    this.#seen = this.#lastSeen
    this.#lastSeen = seen
    this.info.casterCount = seen.length

    const union = this.#casterBounds.makeEmpty()
    const boxes = this.#casterBoxes
    boxes.length = 0
    let dynamicSlots = 0
    for (const map of this.#maps) {
      map.pack(this.#maxCasterBoxes, this.clipCasterBounds)
      for (let i = 0; i < map.slotCount; i++) {
        const { box, dynamic } = map.slots[i]
        this.#slotDynamic[boxes.length] = dynamic
        boxes.push(this.#slotBoxes[boxes.length].copy(box))
        union.union(box)
        if (dynamic) dynamicSlots++
      }
    }
    const tolerance = this.dynamicLagToleranceNode.value
    const historyMaxLength = this.historyMaxLengthNode.value

    // Where the factor pass ranks the texels, the moving casters' own boxes, merged only with one another and ranked by
    // speed, 1 for the slowest: a box's max.w is its rank, the factor pass gives each texel the highest rank its rays
    // crossed, and the resolve holds a marked texel to the history length of that rank's box, the fastest it crossed,
    // from the table. A slot would also rank the still casters packed with a moving one. A box's min.w is 1 where every
    // ray that crosses it marks its texel.
    let ranked = 0
    if (this.#ranking) {
      const entries = this.#movingEntries
      entries.length = 0
      for (const entry of this.#entries) if (entry.dynamic && !entry.box.isEmpty()) entries.push(entry)
      ranked = entries.length === 0 ? 0 : mergeCasterBoxes(entries, MAX_MOVING_BOXES, this.#movingSlots)
    }
    const order = this.#rankOrder
    const lengths = this.#dynamicLengths.array
    const movingMin = this.#movingMinNode.array
    const movingMax = this.#movingMaxNode.array
    for (let i = 0; i < ranked; i++) {
      const { speed } = this.#movingSlots[i]
      let k = i
      for (; k > 0 && this.#movingSlots[order[k - 1]].speed > speed; k--) order[k] = order[k - 1]
      order[k] = i
    }
    for (let r = 0; r < ranked; r++) {
      const { box, speed, unmarked } = this.#movingSlots[order[r]]
      movingMin[r].set(box.min.x, box.min.y, box.min.z, unmarked ? 1 : 0)
      movingMax[r].set(box.max.x, box.max.y, box.max.z, r + 1)
      lengths[r + 1] = dynamicLengthOf(speed, tolerance, historyMaxLength)
    }
    this.#movingCountNode.value = ranked
    if (ranked > 0) this.#dynamicLengths.needsUpdate = true

    let fastest = 0
    if (boxes.length > 0) for (const entry of this.#entries) fastest = Math.max(fastest, entry.speed)
    const length = dynamicLengthOf(fastest, tolerance, historyMaxLength)
    const memory = 1 + Math.round(Math.max(1, this.dynamicMemory * length))
    const dynamicHistory = this.#dynamicHistory && this.#temporalAccumulation

    this.info.stillCasterCount = this.#still.entries.length
    this.info.slotCount = boxes.length
    this.info.dynamicSlotCount = dynamicSlots
    this.info.dynamicHistoryLength = dynamicHistory ? length : 0
    this.info.dynamicMemoryLength = dynamicHistory ? memory : 0
  }

  // One visible caster: its record, its map, its entry, and with `animatedBounds` its un-culling and stale-sphere
  // check. `unseen` where something above it changes what it draws past the CPU's sight.
  #addCaster(object, unseen) {
    let record = this.#records.get(object)
    if (record === undefined) {
      record = new CasterRecord()
      this.#records.set(object, record)
    }
    const appeared = record.seen !== this.#casterFrame - 1
    record.seen = this.#casterFrame
    this.#seen.push(object)
    record.prevBox.copy(record.box)
    record.box.makeEmpty()
    this.#expandBy(record.box, object)

    let speed = this.#motionOf(object, record)
    const unmarked = !appeared && !this.#markedLast(object)
    const listed = this.dynamicCasters.includes(object)
    const map = this.#assignMap(object, !appeared && speed !== 0, unseen || listed || this.#changesUnseen(object))
    if (map === this.#still) this.#noteCaster(object)
    if (appeared || listed) speed = Infinity
    // A moving light moves every shadow.
    speed += this.#emitterSpeed

    if (record.box.isEmpty()) return
    // The fit follows the live box, which can leave the sphere three culls these by: a BatchedMesh drawn unculled
    // still culls each instance by its live sphere.
    if (
      this.#animatedBounds &&
      object.frustumCulled === true &&
      (object.isSkinnedMesh === true || object.isInstancedMesh === true || object.isBatchedMesh === true)
    ) {
      this.#unculled.push(object)
      this.#warnIfStaleSphere(object, record.box)
    }
    const entry = this.#nextEntry()
    entry.box.copy(record.box)
    if (this.#ranking && speed > 0 && !appeared) entry.box.union(record.prevBox)
    entry.box.expandByScalar(this.#casterBoundsMargin)
    entry.dynamic = speed > 0
    entry.speed = speed
    entry.unmarked = unmarked
    entry.still = this.#states.get(object).still
    entry.vertices = (object.geometry.attributes.position?.count ?? 0) * (object.count ?? 1)
    map.entries.push(entry)
  }

  // Whether last frame's map drew `object` among the moving casters, whose blocked rays marked their texels. Read before
  // #assignMap().
  #markedLast(object) {
    const state = this.#states.get(object)
    return state !== undefined && state.seen === this.#casterFrame - 1 && state.map === this.#lastMarkingMap
  }

  // The map that draws `object` this frame. The casters of the first frame start in the still map, later ones in the
  // moving map. One that moves leaves the still map at once, and comes back once it has stood still for STILL_FRAMES.
  #assignMap(object, moved, unseen) {
    const frame = this.#casterFrame
    let state = this.#states.get(object)
    if (state === undefined) {
      state = new CasterState()
      state.still = !this.#started
      state.moved = frame
      this.#states.set(object, state)
    } else if (state.seen !== frame - 1) moved = true
    state.seen = frame
    if (moved || unseen) {
      state.still = false
      state.moved = frame
    } else if (frame % STILL_INTERVAL === 0 && frame - state.moved >= STILL_FRAMES) state.still = true
    state.map = this.#shared ?? (state.still ? this.#still : this.#moving)
    return state.map
  }

  // The map that holds every caster this frame, or null where each holds its own. A moving light would have both redrawn
  // every frame: the finer one takes them all, until the light has stood still for STILL_FRAMES.
  #sharedMap() {
    if (!this.#autoFitShadowCamera || !this.#shadowMapAutoUpdate) return this.#moving
    const finer = this.#still.size > this.#moving.size && this.#entries.some((entry) => entry.still)
    if (this.#casterFrame - this.#emitterMoved < STILL_FRAMES) return finer ? this.#still : this.#moving
    return this.#joined && !finer ? this.#moving : null
  }

  // Whether the still casters are few and light, and stand among the moving ones (JOIN_CASTERS).
  #joinMoving() {
    const moving = _fitBox.makeEmpty()
    const all = _union.makeEmpty()
    let casters = 0
    let vertices = 0
    for (const { box, still, vertices: own } of this.#entries) {
      all.union(box)
      if (still) {
        casters++
        vertices += own
      } else moving.union(box)
    }
    if (moving.isEmpty() || casters > JOIN_CASTERS || vertices > JOIN_VERTICES) return false
    return all.min.distanceTo(all.max) <= JOIN_WIDENING * moving.min.distanceTo(moving.max)
  }

  #mapOf(object) {
    const state = this.#states.get(object)
    return state !== undefined && state.seen === this.#casterFrame ? state.map : this.#moving
  }

  // Whether `object` can cast another shadow without #motionOf() or #noteCaster() telling: its hook may change
  // anything, compute may write its geometry or its instances, and its material may move or cut it on the GPU.
  #changesUnseen(object) {
    const { geometry } = object
    const hook = (object.isBatchedMesh === true ? THREE.BatchedMesh : THREE.Object3D).prototype.onBeforeShadow
    if (object.onBeforeShadow !== hook || geometry.indirect || isUnversioned(object.instanceMatrix)) return true
    let buffers = object.instanceColor ? 2 : 1
    for (const name in geometry.attributes) {
      if (isUnversioned(geometry.attributes[name])) return true
      buffers++
    }
    // Every draw uploads those matrices.
    if (object.isInstancedMesh === true && buffers > MAX_VERTEX_BUFFERS) return true
    return isUnversioned(geometry.index) || changesUnseen(object.material)
  }

  // The next item the still map is drawn from: a frame whose items differ from the last one's redraws it.
  #note(item) {
    const i = this.#noteCount++
    if (this.#noted[i] === item) return
    this.#noted[i] = item
    this.#still.dirty = true
  }

  // What the still map draws of a caster past what #motionOf() measures, which would take it out of the map.
  #noteCaster(object) {
    const { geometry, material } = object
    this.#note(object)
    this.#note(object.layers.mask)
    this.#note(object.frustumCulled)
    this.#note(object.count)
    this.#note(object.skeleton)
    this.#note(object.morphTexture?.version)
    this.#note(geometry)
    this.#note(geometry.instanceCount)
    this.#note(geometry.index)
    for (const name in geometry.attributes) {
      const attribute = geometry.attributes[name]
      this.#note(attribute)
      this.#note(attribute.isInterleavedBufferAttribute === true ? attribute.data.version : attribute.version)
    }
    if (Array.isArray(material)) {
      for (const { start, count, materialIndex } of geometry.groups) {
        this.#note(start)
        this.#note(count)
        this.#note(materialIndex)
      }
      for (const one of material) this.#noteMaterial(one, object)
    } else this.#noteMaterial(material, object)
  }

  #noteMaterial(material, object) {
    this.#note(material)
    if (!material) return
    this.#note(material.version)
    this.#note(material.visible)
    this.#note(material.shadowSide ?? material.side)
    this.#note(material.alphaTest)
    if (!(material.alphaTest > 0)) return
    // A BatchedMesh's colours carry an alpha.
    this.#note(object._colorsTexture?.version)
    for (const texture of [material.map, material.alphaMap]) {
      this.#note(texture)
      if (!texture) continue
      this.#note(texture.version)
      if (texture.matrixAutoUpdate === true) texture.updateMatrix()
      for (const element of texture.matrix.elements) this.#note(element)
    }
  }

  // The rest of what the still map is drawn from, past its casters: once they are noted and its camera is fitted.
  #noteStillMap(renderer) {
    const { camera } = this.#still
    camera.layers.mask = this.shadowCamera.layers.mask
    this.#note(renderer)
    this.#note(camera.layers.mask)
    this.#note(camera.fov)
    this.#note(camera.near)
    this.#note(camera.far)
    for (const element of camera.matrixWorldInverse.elements) this.#note(element)
    this.#note(this.rayBiasNode.value)
    this.#note(this.minCasterThicknessNode.value)
    if (this.#noted.length === this.#noteCount) return
    this.#noted.length = this.#noteCount
    this.#still.dirty = true
  }

  // Fits `shadowCamera` to the last frame's casters, whichever map holds them.
  #fitToAll() {
    fitPerspectiveToBoxes(this.shadowCamera, this.#entries.map((entry) => entry.box), this.#shadowFitPadding)
  }

  #nextEntry() {
    const i = this.#entries.length
    if (i === this.#entryPool.length) {
      this.#entryPool.push({
        box: new THREE.Box3(),
        dynamic: false,
        speed: 0,
        unmarked: false,
        still: false,
        vertices: 0,
      })
    }
    const entry = this.#entryPool[i]
    this.#entries.push(entry)
    return entry
  }

  // Expands `box` by `object`: its own live box with `animatedBounds`, else `Box3.expandByObject()`, which
  // takes the subtree by the boxes three cached.
  #expandBy(box, object) {
    if (this.#animatedBounds) expandByAnimatedObject(box, object)
    else box.expandByObject(object)
  }

  // How far, in metres, any vertex of `object` moved since the record's frame; Infinity where the CPU can't bound
  // it: new geometry data or draw range, other instances, instances compute moves or that morph, or (outside skinning)
  // changed morph influences. Records this frame's state.
  #motionOf(object, record) {
    const geometry = object.geometry
    const position = geometry.attributes.position
    const positionVersion =
      position === undefined
        ? -1
        : position.isInterleavedBufferAttribute === true
          ? position.data.version
          : position.version
    const indexVersion = geometry.index === null ? -1 : geometry.index.version
    const { start, count } = geometry.drawRange
    let unbounded =
      record.geometry !== geometry ||
      record.positionVersion !== positionVersion ||
      record.indexVersion !== indexVersion ||
      record.drawStart !== start ||
      record.drawCount !== count
    record.geometry = geometry
    record.positionVersion = positionVersion
    record.indexVersion = indexVersion
    record.drawStart = start
    record.drawCount = count

    // Bones, matrixWorld and morph influences.
    if (object.isSkinnedMesh === true) {
      const bound = getSkinnedDisplacementBound(object, record.skin)
      return unbounded ? Infinity : bound
    }

    const influences = object.morphTargetInfluences
    if (influences !== undefined) {
      if (record.influences === null || record.influences.length !== influences.length) {
        record.influences = new Float64Array(influences.length)
        unbounded = true
      }
      for (let i = 0; i < influences.length; i++) {
        if (record.influences[i] !== influences[i]) unbounded = true
        record.influences[i] = influences[i]
      }
    }
    let instancesMoved = 0
    if (object.isInstancedMesh === true) {
      const { instanceMatrix, count: instanceCount } = object
      if (record.instances !== instanceMatrix || record.instanceCount !== instanceCount) unbounded = true
      if (unbounded || record.instancesVersion !== instanceMatrix.version) {
        if (geometry.boundingBox === null) geometry.computeBoundingBox()
        instancesMoved =
          isStorage(instanceMatrix) || object.morphTexture
            ? Infinity
            : instancesMotion(record, instanceMatrix.array, instanceCount, () => geometry.boundingBox)
      }
      record.instances = instanceMatrix
      record.instancesVersion = instanceMatrix.version
      record.instanceCount = instanceCount
    } else if (object.isBatchedMesh === true) {
      // setMatrixAt() moves its matrices texture's version, and setInstanceCount() replaces the texture.
      const matrices = object._matricesTexture ?? null
      const instancesChanged = batchedInstancesChanged(object, record)
      if (matrices === null || record.instances !== matrices || instancesChanged) unbounded = true
      if (matrices !== null && (unbounded || record.instancesVersion !== matrices.version)) {
        instancesMoved = instancesMotion(record, matrices.image.data, object._instanceInfo.length, (i) =>
          batchedInstanceBox(object, i),
        )
      }
      record.instances = matrices
      record.instancesVersion = matrices?.version ?? -1
    }
    const moved = this.#rigidMotion(object, record)
    if (unbounded || instancesMoved === Infinity) return Infinity
    return moved + instancesMoved * object.matrixWorld.getMaxScaleOnAxis()
  }

  // The farthest any point of the box `object` draws in moved under its matrixWorld alone since the record's frame: 0
  // when the matrix is unchanged. Plain meshes, lines and points hold their local box's corners to both matrices;
  // instanced and batched meshes, whose local box isn't kept, their world box's corners carried back through this
  // frame's inverse. Records this frame's matrix.
  #rigidMotion(object, record) {
    const m = object.matrixWorld.elements
    const p = record.matrix
    let moved = 0
    let same = record.matrixValid
    for (let k = 0; same && k < 16; k++) same = m[k] === p[k]
    if (!same && record.matrixValid) {
      if (object.isInstancedMesh === true || object.isBatchedMesh === true) {
        const n = _inverse.copy(object.matrixWorld).invert().elements
        const { min, max } = record.box
        for (let i = 0; i < 8; i++) {
          const qx = i & 1 ? max.x : min.x
          const qy = i & 2 ? max.y : min.y
          const qz = i & 4 ? max.z : min.z
          const x = n[0] * qx + n[4] * qy + n[8] * qz + n[12]
          const y = n[1] * qx + n[5] * qy + n[9] * qz + n[13]
          const z = n[2] * qx + n[6] * qy + n[10] * qz + n[14]
          const dx = qx - (p[0] * x + p[4] * y + p[8] * z + p[12])
          const dy = qy - (p[1] * x + p[5] * y + p[9] * z + p[13])
          const dz = qz - (p[2] * x + p[6] * y + p[10] * z + p[14])
          moved = Math.max(moved, Math.sqrt(dx * dx + dy * dy + dz * dz))
        }
      } else {
        const { min, max } = object.boundingBox ?? object.geometry.boundingBox
        for (let i = 0; i < 8; i++) {
          const x = i & 1 ? max.x : min.x
          const y = i & 2 ? max.y : min.y
          const z = i & 4 ? max.z : min.z
          const dx = (m[0] - p[0]) * x + (m[4] - p[4]) * y + (m[8] - p[8]) * z + (m[12] - p[12])
          const dy = (m[1] - p[1]) * x + (m[5] - p[5]) * y + (m[9] - p[9]) * z + (m[13] - p[13])
          const dz = (m[2] - p[2]) * x + (m[6] - p[6]) * y + (m[10] - p[10]) * z + (m[14] - p[14])
          moved = Math.max(moved, Math.sqrt(dx * dx + dy * dy + dz * dz))
        }
      }
    }
    for (let k = 0; k < 16; k++) p[k] = m[k]
    record.matrixValid = true
    return moved
  }

  // How far the farthest of the emitter's four corners moved since last frame, its size included.
  #emitterMotion() {
    const light = this.light
    const e = light.matrixWorld.elements
    const corners = this.#emitterCorners
    const halfWidth = light.width / 2
    const halfHeight = light.height / 2
    let moved = 0
    for (let k = 0; k < 4; k++) {
      const x = k & 1 ? halfWidth : -halfWidth
      const y = k & 2 ? halfHeight : -halfHeight
      const px = e[0] * x + e[4] * y + e[12]
      const py = e[1] * x + e[5] * y + e[13]
      const pz = e[2] * x + e[6] * y + e[14]
      const o = 3 * k
      if (this.#emitterValid) {
        const dx = px - corners[o]
        const dy = py - corners[o + 1]
        const dz = pz - corners[o + 2]
        moved = Math.max(moved, Math.sqrt(dx * dx + dy * dy + dz * dz))
      }
      corners[o] = px
      corners[o + 1] = py
      corners[o + 2] = pz
    }
    this.#emitterValid = true
    return moved
  }

  // Three culls a skinned, instanced or batched mesh by the bounding sphere it measured at first use. Warns once per
  // mesh when its live box leaves that sphere: the beauty may cull a visible character or instance.
  #warnIfStaleSphere(mesh, box) {
    if (mesh.boundingSphere === null || this.#warnedStale.has(mesh)) return
    const { center, radius } = _sphere.copy(mesh.boundingSphere).applyMatrix4(mesh.matrixWorld)
    const reach = Math.max(
      center.x - box.min.x,
      box.max.x - center.x,
      center.y - box.min.y,
      box.max.y - center.y,
      center.z - box.min.z,
      box.max.z - center.z,
    )
    if (!(reach > radius * (1 + STALE_SPHERE_SLACK))) return
    this.#warnedStale.add(mesh)
    const refresh =
      mesh.isSkinnedMesh === true
        ? 'call updateSkinnedMeshBounds(mesh) every frame'
        : 'call computeBoundingSphere() after moving its instances'
    console.warn(
      `RectAreaLightShadow: culling bounds are stale for "${mesh.name}": set frustumCulled = false or ${refresh}.`,
    )
  }

  // Draws a map's casters and folds its layers into its pyramid. Runs inside `render()`'s state reset: no background,
  // MRT or host render-object function reaches it.
  #drawMap(renderer, scene, map) {
    const { camera } = map
    this.#drawing = map
    this.#peelFrontNode.value = map.frontRT.depthTexture
    const unculled = this.#unculled
    for (const mesh of unculled) mesh.frustumCulled = false
    try {
      scene.overrideMaterial = this.#shadowDepthMaterial
      renderer.setRenderObjectFunction(this.#castersOnly)
      renderer.setClearColor(0x000000, 1)
      renderer.setRenderTarget(map.frontRT)
      renderer.render(scene, camera)
      if (this.#shadowMapLayers > 1) {
        scene.overrideMaterial = this.#shadowPeelMaterial
        renderer.setRenderTarget(map.peelRT)
        renderer.render(scene, camera)
      }
      if (this.#casterThickness === 'backFaces') {
        scene.overrideMaterial = this.#shadowBackMaterial
        renderer.setRenderObjectFunction(this.#castersBackOnly)
        renderer.setRenderTarget(map.backRT)
        renderer.render(scene, camera)
      }
      renderer.setRenderObjectFunction(null)
      scene.overrideMaterial = null
    } finally {
      for (const mesh of unculled) mesh.frustumCulled = true
    }
    const { near, far } = camera
    map.depthANode.value = far / (far - near)
    map.depthBNode.value = (far * near) / (far - near)
    renderer.compute(map.passes)
    map.dirty = false
  }

  // Sizes both maps. Returns whether one changed: the factor pass, which bakes their sizes, then rebuilds.
  #resizeMaps() {
    let resized = false
    for (const map of this.#maps) {
      const size = map === this.#still ? this.stillMapSize : this.#mapSize
      if (size === map.size) continue
      resized = true
      map.setSize(size)
      if (map.allocated) this.#allocateMap(map)
      this.#buildSpanPyramid(map)
    }
    return resized
  }

  // Frames in flight may still read the old pyramid, so it is freed once they are done.
  #allocateMap(map) {
    const old = map.allocate()
    if (old === null) return
    const device = this.#renderers[0]?.backend?.device
    if (device?.queue?.onSubmittedWorkDone) device.queue.onSubmittedWorkDone().then(() => old.dispose())
    else old.dispose()
  }

  // One dispatch per level above the texels, in one compute pass: level 1's also writes the texels' spans it merges,
  // where the pyramid keeps them, each level above merges the one below. Bakes the map's size, `shadowMapLayers` and
  // `casterThickness`.
  #buildSpanPyramid(map) {
    for (const node of map.passes) node.dispose()
    const { size, pyramidSide: side, pyramidLevels: levels, pyramidWriteNode: pyramid } = map
    const texelSpans = this.#texelSpans(map)
    const empty = vec4(EMPTY_DEPTH, -EMPTY_DEPTH, EMPTY_DEPTH, -EMPTY_DEPTH)
    const unionOf = (a, b) => vec2(min(a.x, b.x), max(a.y, b.y))
    const sharedOf = (a, b) => vec2(max(a.x, b.x), min(a.y, b.y))
    map.passes = []
    for (let m = 1; m <= levels; m++) {
      const width = side >> m
      const offset = pyramidOffsetOf(side, m)
      const below = side >> (m - 1)
      const belowOffset = pyramidOffsetOf(side, m - 1)
      const node = Fn(() => {
        const i = int(instanceIndex)
        const x = i.mod(width)
        const y = i.div(width)
        const child = (dx, dy) => {
          const tx = x.mul(2).add(dx)
          const ty = y.mul(2).add(dy)
          const at = ty.mul(below).add(tx).add(belowOffset)
          if (m > 1) return pyramid.element(at).toVar()
          // Past a map narrower than the pyramid: no caster.
          const narrower = size !== side
          const texel = narrower ? ivec2(tx.min(size - 1), ty.min(size - 1)) : ivec2(tx, ty)
          const inside = tx.lessThan(size).and(ty.lessThan(size))
          const spans = (narrower ? inside.select(texelSpans(texel), empty) : texelSpans(texel)).toVar()
          if (side <= MAX_SPAN_TEXELS_SIDE) pyramid.element(at).assign(spans)
          return spans
        }
        const children = [child(0, 0), child(1, 0), child(0, 1), child(1, 1)]
        const span = children.map((c) => (m > 1 ? c.xy : unionOf(c.xy, c.zw))).reduce(unionOf)
        const shared = children.map((c) => (m > 1 ? c.zw : c.xy)).reduce(sharedOf).toVar()
        // No depth they all block: a span no depth lies in, as an empty one's.
        const front = shared.x.greaterThan(shared.y).select(float(EMPTY_DEPTH), shared.x)
        pyramid.element(i.add(offset)).assign(vec4(span, front, shared.y))
      })().compute(width * width)
      node.name = `RectAreaLightShadow.${map.name}SpanPyramid${m}`
      map.passes.push(node)
    }
  }

  // The casters' depth spans in one texel of a map, as the map stores depth: raw = A − B / w, with w the distance
  // along the light's axis and A, B from its camera's planes (`depthANode`, `depthBNode`). (First layer's front, its
  // back, second layer's front, its back), each pair (EMPTY_DEPTH, −EMPTY_DEPTH) where its layer holds no caster. A
  // first-layer caster reaches its own nearest back face, at least `minCasterThickness` on, or `rayBias` without one; a
  // second-layer caster `rayBias`.
  #texelSpans(map) {
    const depthNode = textureNode(map.frontRT.depthTexture)
    const peelNode = this.#shadowMapLayers > 1 ? textureNode(map.peelRT.depthTexture) : null
    const backNode = this.#casterThickness === 'backFaces' ? textureNode(map.backRT.depthTexture) : null
    const rayBias = this.rayBiasNode
    const minThickness = this.minCasterThicknessNode
    const depthA = map.depthANode
    const depthB = map.depthBNode
    // The raw depth `distance` metres behind raw depth `raw`.
    const behind = (raw, distance) => {
      const gap = depthA.sub(raw)
      return depthA.sub(depthB.mul(gap).div(depthB.add(distance.mul(gap))))
    }
    const none = float(EMPTY_DEPTH)
    return (texel) => {
      const spans = vec4(none, none.negate(), none, none.negate()).toVar()
      const front = depthNode.load(texel).r.toVar()
      // A cleared texel holds no caster, in either layer: its other layers go unread.
      If(front.lessThan(1), () => {
        const back = behind(front, rayBias).toVar()
        let peel = null
        let peelThere = null
        if (peelNode !== null) {
          peel = peelNode.load(texel).r.toVar()
          peelThere = peel.lessThan(1)
        }
        if (backNode !== null) {
          // A back face past the second layer's front belongs to another caster.
          const backFace = backNode.load(texel).r
          let own = backFace.lessThan(1).and(backFace.greaterThanEqual(front))
          if (peel !== null) own = own.and(peelThere.not().or(backFace.lessThanEqual(peel)))
          back.assign(own.select(max(backFace, behind(front, minThickness)), back))
        }
        spans.assign(
          vec4(
            front,
            back,
            peel === null ? none : peelThere.select(peel, none),
            peel === null ? none.negate() : peelThere.select(behind(peel, rayBias), none.negate()),
          ),
        )
      })
      return spans
    }
  }

  // Joint-bilateral upsample of the low-res mask, evaluated inside the
  // lighting shader at full resolution.
  //
  // Exact at `resolutionScale === 1`: the pixel centre then lands on a
  // texel centre, so `fract` is 0, the bilinear weights collapse to
  // (1,0,0,0) and the result is the centre texel unfiltered — no blur is
  // introduced by having this in the path.
  //
  // The depth term is what keeps the contact shadow from bleeding across
  // the caster's silhouette when the mask is coarser than the screen: each
  // tap carries the linear depth it was computed at in its G channel, so
  // rejecting a tap costs no extra fetch. The centre reference depth is the
  // shaded fragment's own ('fragment'), which also gives each surface of an
  // MSAA edge pixel its own mask and holds under a jittered beauty, or the
  // full-resolution prepass's ('prepass'), which a post pass needs. With the
  // fragment's own depth, a tap also counts only as far as it lies on the
  // fragment's plane: beside a contact, the receiver lies as near in depth as
  // the caster standing on it.
  #buildUpsampleNode() {
    const maskNode = this.#factorForLightNode
    const prepassDepthNode = this.#referenceDepth === 'prepass' ? textureNode(this.#prepassRT.depthTexture) : null
    this.#prepassDepthForLightNode = prepassDepthNode
    const maskSize = this.#maskSizeNode
    const sigma = this.upsampleDepthBiasNode
    const mainNearU = this.#mainCameraNearNode
    const mainFarU = this.#mainCameraFarNode
    const projInvU = this.#mainCameraProjMatrixInverse

    return Fn(() => {
      const linearize = (d) => mainNearU.mul(mainFarU).div(mainFarU.sub(d.mul(mainFarU.sub(mainNearU))))
      // The plane from the fragment's geometric normal. The view ray through a tap, at unit depth, is the fragment's
      // plus the screen offset times the ray's change across the screen.
      const onPlane = prepassDepthNode === null
      const planeSum = float(0).toVar()
      const planeW = float(0).toVar()
      let rayFacing = null
      let rayFacingStep = null
      let pointFacing = null
      if (onPlane) {
        rayFacing = normalViewGeometry.dot(positionView.div(positionView.z.negate())).toVar()
        rayFacingStep = normalViewGeometry.xy.mul(vec2(projInvU.element(0).x, projInvU.element(1).y.negate()).mul(2)).toVar()
        pointFacing = normalViewGeometry.dot(positionView).toVar()
      }

      const uvFull = screenUV
      const centerDepth =
        prepassDepthNode === null
          ? positionView.z.negate().toVar()
          : linearize(prepassDepthNode.sample(uvFull).r).toVar()

      const texel = vec2(1).div(maskSize)
      const st = uvFull.mul(maskSize).sub(0.5)
      const base = floor(st)
      const f = fract(st).toVar()

      const sum = float(0).toVar()
      const wSum = float(0).toVar()
      const fallback = float(0).toVar()
      const fallbackW = float(0).toVar()

      for (let j = 0; j < 2; j++) {
        for (let i = 0; i < 2; i++) {
          const tapUV = base.add(vec2(i + 0.5, j + 0.5)).mul(texel)
          const tap = maskNode.sample(tapUV).toVar()
          const bilinear = (i === 0 ? float(1).sub(f.x) : f.x).mul(j === 0 ? float(1).sub(f.y) : f.y)
          const w = bilinear.mul(exp(abs(tap.g.sub(centerDepth)).mul(sigma).negate()))
          sum.addAssign(tap.r.mul(w))
          wSum.addAssign(w)
          if (onPlane) {
            const tapFacing = rayFacing.add(rayFacingStep.dot(tapUV.sub(uvFull)))
            const offPlane = abs(tapFacing.mul(tap.g).sub(pointFacing))
            const wp = w.mul(exp(offPlane.div(centerDepth.mul(PLANE_DEPTH_TOLERANCE)).negate()))
            planeSum.addAssign(tap.r.mul(wp))
            planeW.addAssign(wp)
          }
          fallback.addAssign(tap.r.mul(bilinear))
          fallbackW.addAssign(bilinear)
        }
      }

      // Every tap rejected (the reference depth matches none of them —
      // a one-pixel sliver of geometry, typically) — fall back to plain
      // bilinear rather than returning 0 and punching a black hole.
      const ok = wSum.greaterThan(1e-4)
      const result = ok.select(sum.div(wSum), fallback.div(max(fallbackW, float(1e-4))))
      // No tap on the fragment's plane (a normal that bends off its geometry): the depth weights alone.
      if (onPlane) return planeW.greaterThan(1e-4).select(planeSum.div(planeW), result).clamp(0, 1)
      return result.clamp(0, 1)
    })()
  }

  // The estimator: each ray's segment projected into a shadow map once, then traced through the map's span pyramid,
  // the moving casters' first and the still casters' only where the moving ones let it through: the rays that take the
  // most samples are those near a moving caster.
  #buildShadowFactorMaterial() {
    const lightSamples = this.#lightSamples
    const noiseType = this.#noiseType
    const blueNoiseTexture = this.#blueNoiseTexture
    const blueNoiseSize = this.#blueNoiseSize
    const rayStartOffsetU = this.rayStartOffsetNode
    const maskSize = this.#maskSizeNode
    const rayLengthU = this.rayLengthNode
    const noiseOffsetU = this.#noiseOffsetNode
    const motionNoiseOffsetU = this.#motionNoiseOffsetNode
    const motionLightSamples = this.#motionLightSamples
    const lightRef = this.light
    const shadowCamera = this.shadowCamera
    const mainProjInv = this.#mainCameraProjMatrixInverse
    const mainWorld = this.#mainCameraWorldMatrix
    const mainNearU = this.#mainCameraNearNode
    const mainFarU = this.#mainCameraFarNode
    // The prepass's depth: each texel's own at the mask's resolution ('fragment'), else the drawing buffer's texel
    // under the texel's centre.
    const mainDepthNode = textureNode(this.#prepassRT.depthTexture)
    // For the temporal resolve alone: the highest rank of the moving casters' boxes that a ray crossed, in R above the
    // visibility (RANK_STRIDE), and whether the moving casters' map blocked one, in G's sign. The blur and the
    // upsample read R as a visibility and G as a depth, so without the resolve both stay plain.
    const dynamicBit = this.#dynamicHistory && this.#temporalAccumulation
    const movingMinU = this.#movingMinNode
    const movingMaxU = this.#movingMaxNode
    const movingCountU = this.#movingCountNode
    const stillMarksU = this.#stillMarksNode
    const lastHistoryNode = this.#lastHistoryNode
    const motionNode = this.#motionVectors ? textureNode(this.#prepassRT.texture) : null

    const factor = Fn(() => {
      const uvNode = uv()
      const sceneDepth = mainDepthNode.sample(uvNode).r.toVar()
      const isSky = sceneDepth.greaterThanEqual(float(0.99999))

      // Written to G for the blur and the upsample to weight against.
      const mainLinear = mainNearU
        .mul(mainFarU)
        .div(mainFarU.sub(sceneDepth.mul(mainFarU.sub(mainNearU))))
        .toVar()

      const result = float(1).toVar()
      // Outside the sky's branch: the output reads it.
      const dynamic = dynamicBit ? float(0).toVar() : null
      const marked = dynamicBit ? float(0).toVar() : null
      If(isSky.equal(0), () => {
        const viewPos = getViewPosition(uvNode, sceneDepth, mainProjInv).toVar()
        const worldPos = mainWorld.mul(vec4(viewPos, 1)).xyz.toVar()

        // The emitter: its centre and its sides. Both maps' cameras sit at its centre and look the same way.
        const lightMatrix = reference('matrixWorld', 'mat4', lightRef).setGroup(renderGroup)
        const lightX = lightMatrix.element(0).xyz.mul(reference('width', 'float', lightRef).setGroup(renderGroup))
        const lightY = lightMatrix.element(1).xyz.mul(reference('height', 'float', lightRef).setGroup(renderGroup))
        const toCentre = lightMatrix.element(3).xyz.sub(worldPos).toVar()
        const shadowView = reference('matrixWorldInverse', 'mat4', shadowCamera).setGroup(renderGroup)
        const shadowPos = shadowView.mul(vec4(worldPos, 1)).xyz.toVar()

        // The receiver's normal, from the prepass's depth around it: on each axis the side whose next two texels better
        // predict this one's inverse depth, which is linear along a plane, so a crease or an outline doesn't tilt it.
        // Turned toward the camera.
        const texel = vec2(1).div(maskSize).toVar()
        const rawAt = (dx, dy) => mainDepthNode.sample(uvNode.add(texel.mul(vec2(dx, dy)))).r
        const inverseOf = (raw) => mainFarU.sub(raw.mul(mainFarU.sub(mainNearU))).div(mainNearU.mul(mainFarU))
        const centreInverse = float(1).div(mainLinear)
        const tangent = (x, y) => {
          const ahead = rawAt(x, y).toVar()
          const behind = rawAt(-x, -y).toVar()
          const aheadMiss = abs(inverseOf(ahead).mul(2).sub(inverseOf(rawAt(2 * x, 2 * y))).sub(centreInverse))
          const behindMiss = abs(inverseOf(behind).mul(2).sub(inverseOf(rawAt(-2 * x, -2 * y))).sub(centreInverse))
          const side = aheadMiss.lessThan(behindMiss).select(float(1), float(-1)).toVar()
          const neighbour = getViewPosition(
            uvNode.add(texel.mul(vec2(x, y)).mul(side)),
            side.greaterThan(0).select(ahead, behind),
            mainProjInv,
          )
          return neighbour.sub(viewPos).mul(side)
        }
        const viewNormal = cross(tangent(1, 0), tangent(0, 1)).normalize().toVar()
        viewNormal.assign(viewNormal.dot(viewPos).greaterThan(0).select(viewNormal.negate(), viewNormal))
        const normal = mainWorld.mul(vec4(viewNormal, 0)).xyz.toVar()

        // How far a ray must rise off the receiver before it is tested against `map`. A surface the light grazes shadows
        // itself in rows of dots: the map holds its depth at texel centres up to √½ texel aside, nearer the light by up
        // to that times the surface's slope as the light's centre sees it. A ray clears it once it has risen
        // SELF_CLEARANCE_TEXELS texels × the sine of that slope off the surface.
        // Only a receiver the map holds can shadow itself: one inside the boxes of the map's casters whose plane, on the
        // lines from the shadow camera through texel centres, meets the depths stored there, in either layer, at its own
        // texel and at one beside it along the plane's slope (where a caster stands on a receiver, the two meet at a
        // single texel's centre); or one turned from the light's centre, or edge-on to it, which the map holds at its
        // outline. A receiver the map doesn't hold, such as a floor that casts nothing, keeps `rayStartOffset`, so a thin
        // caster's shadow on it starts at the caster.
        const centreFacing = normal.dot(toCentre.normalize()).toVar()
        const grazing = sqrt(float(1).sub(centreFacing.mul(centreFacing)).max(0)).toVar()
        // It matters only where a ray toward some corner of the light rises so little off the receiver that its
        // clearance would start it past `rayStartOffset`.
        const riseTo = (x, y) => normal.dot(toCentre.add(lightX.mul(x)).add(lightY.mul(y)).normalize())
        const lowestRise = min(min(riseTo(-0.5, -0.5), riseTo(0.5, -0.5)), min(riseTo(-0.5, 0.5), riseTo(0.5, 0.5))).toVar()
        const clearanceOf = (map, proj) => {
          const { size } = map
          const frontNode = textureNode(map.frontRT.depthTexture)
          const peelNode = this.#shadowMapLayers > 1 ? textureNode(map.peelRT.depthTexture) : null
          const clearance = float(0).toVar()
          const texelSize = shadowPos.z.mul(-2 / size).div(proj.element(1).y).toVar()
          const inside = all(worldPos.greaterThan(map.boundsMinNode.sub(texelSize))).and(
            all(worldPos.lessThan(map.boundsMaxNode.add(texelSize))),
          )
          If(map.slotCountNode.greaterThan(0).and(inside), () => {
            clearance.assign(texelSize.mul(grazing).mul(SELF_CLEARANCE_TEXELS))
            If(clearance.greaterThan(rayStartOffsetU.mul(max(lowestRise, 0.05))).and(centreFacing.greaterThanEqual(SELF_EDGE_ON)), () => {
              const projScale = vec2(proj.element(0).x, proj.element(1).y.negate())
              const projShift = vec2(proj.element(2).x, proj.element(2).y.negate())
              const last = float(size - 1)
              const mapAt = shadowPos.xy
                .mul(projScale)
                .div(shadowPos.z.negate())
                .sub(projShift)
                .add(1)
                .mul(size / 2)
                .floor()
                .clamp(0, last)
                .toVar()
              const shadowNormal = shadowView.mul(vec4(normal, 0)).xyz.toVar()
              const planeFacing = shadowNormal.dot(shadowPos).toVar()
              // The plane's depth on the line through texel `at`'s centre.
              const planeAt = (at) => {
                const through = vec3(at.add(0.5).mul(2 / size).sub(1).add(projShift).div(projScale), -1)
                return planeFacing.div(shadowNormal.dot(through))
              }
              // The plane's depth across a texel grows as 1 / tan of the angle the light's centre meets it at.
              const tolerance = texelSize
                .mul(grazing.div(max(abs(centreFacing), 0.05)).mul(SELF_SLOPE_TOLERANCE).add(SELF_DEPTH_TOLERANCE))
                .toVar()
              const holdsAt = (at, depth) => {
                const matches = (raw) => {
                  const stored = map.depthBNode.div(map.depthANode.sub(raw))
                  return raw.lessThan(1).and(abs(stored.sub(depth)).lessThan(tolerance))
                }
                const texelCoord = ivec2(at)
                let held = matches(frontNode.load(texelCoord).r)
                if (peelNode !== null) held = held.or(matches(peelNode.load(texelCoord).r))
                return held
              }
              const ownDepth = planeAt(mapAt).toVar()
              const inMap = float(0).toVar()
              If(holdsAt(mapAt, ownDepth), () => {
                const slopeX = abs(planeAt(mapAt.add(vec2(1, 0))).sub(ownDepth))
                const alongX = slopeX.greaterThan(abs(planeAt(mapAt.add(vec2(0, 1))).sub(ownDepth)))
                const stride = alongX.select(vec2(1, 0), vec2(0, 1)).toVar()
                const ahead = mapAt.add(stride).min(last).toVar()
                const behind = mapAt.sub(stride).max(0).toVar()
                inMap.assign(
                  holdsAt(ahead, planeAt(ahead)).or(holdsAt(behind, planeAt(behind))).select(float(1), float(0)),
                )
              })
              clearance.mulAssign(inMap)
            })
          })
          return clearance
        }
        const [still, moving] = this.#maps.map((map) => {
          const proj = reference('projectionMatrix', 'mat4', map.camera).setGroup(renderGroup)
          return { map, proj, clearance: clearanceOf(map, proj) }
        })

        let baseNoise
        if (noiseType === 'blue') {
          const noiseUv = screenCoordinate.xy.div(blueNoiseSize)
          baseNoise = textureNode(blueNoiseTexture, noiseUv).rg
        } else {
          const ign1 = interleavedGradientNoise(screenCoordinate.xy)
          const ign2 = interleavedGradientNoise(screenCoordinate.xy.yx.add(vec2(7.13, 13.71)))
          baseNoise = vec2(ign1, ign2)
        }

        // Advanced once per frame (0 when `noiseFrameJitter` is off), so a
        // host's temporal AA integrates the estimator instead of averaging
        // one frozen realisation.
        const rotated = baseNoise.add(noiseOffsetU).toVar()

        // The rays: `lightSamples`, then, where a short history averages few frames, more to stand in for them, from a
        // stream of their own. All of `motionLightSamples` while a moving caster's box is crossed; after,
        // motionLightSamples / the frames kept, so a shadow a mover has just left stays as smooth while its history grows
        // back. One loop takes both, so the trace is in the shader once for each map.
        const maxExtra = dynamic === null ? 0 : Math.max(0, motionLightSamples - lightSamples)
        const samples = int(lightSamples).toVar()
        let motionRotated = null
        let forKept = null
        if (maxExtra > 0) {
          motionRotated = baseNoise.add(motionNoiseOffsetU).toVar()
          const lastUV = motionNode === null ? uvNode : uvNode.sub(motionNode.sample(uvNode).xy)
          const kept = lastHistoryNode.sample(lastUV).b.max(1)
          forKept = int(float(motionLightSamples).div(kept).ceil().sub(lightSamples).clamp(0, maxExtra)).toVar()
        }

        const hits = float(0).toVar()
        Loop({ start: int(0), end: samples, type: 'int', condition: '<', name: 'ray' }, ({ ray }) => {
          // The ray goes toward the emitter point at `r`, in the unit square.
          let r
          if (maxExtra > 0) {
            const first = ray.lessThan(lightSamples).toVar()
            const k = float(first.select(ray, ray.sub(lightSamples)))
            r = first.select(rotated, motionRotated).add(vec2(PHI1, PHI2).mul(k)).fract().toVar()
          } else {
            r = rotated.add(vec2(PHI1, PHI2).mul(float(ray))).fract().toVar()
          }
          const toLight = toCentre.add(lightX.mul(r.x.sub(0.5))).add(lightY.mul(r.y.sub(0.5))).normalize().toVar()
          const shadowDir = shadowView.mul(vec4(toLight, 0)).xyz.toVar()
          const rise = normal.dot(toLight).toVar()
          // Past the receiver's own depths in the map: where the ray has risen `clearance` off it, far along it at a
          // grazing angle. A ray heading into its surface is blocked by it.
          const startOf = (clearance) =>
            max(rayStartOffsetU, rise.greaterThan(0).select(clearance.div(max(rise, 0.05)), float(0)))

          // Branch-free slab test with a
          // SIGNED reciprocal built from `step`, not from `sign` (sign(0) is 0,
          // which would make the divisor exactly zero and push a NaN into the
          // mask) and not from a vec3 `select` (that collapses to one scalar
          // decision and flips whole slabs). A zero direction component gives
          // a +-1e6 reciprocal, which correctly leaves that axis unconstrained
          // when the origin is inside the slab and rejects the ray when it is
          // not.
          const sgn = step(vec3(0), toLight).mul(2).sub(1)
          const invD = sgn.div(abs(toLight).max(float(1e-6))).toVar()
          // The segment's entry and exit distances through a box, and whether the part of it past `start` and short of
          // `rayLength` meets the box.
          const slab = (lo, hi) => {
            const tA = lo.sub(worldPos).mul(invD)
            const tB = hi.sub(worldPos).mul(invD)
            const tLo = min(tA, tB)
            const tHi = max(tA, tB)
            return [max(max(tLo.x, tLo.y), tLo.z), min(min(tHi.x, tHi.y), tHi.z)]
          }
          const meets = (near, far, start) => far.greaterThan(max(near, start)).and(near.lessThan(rayLengthU))

          // The rank: the highest of the moving casters' boxes the segment meets. WGSL select()s (uniformFlow), not
          // an if/else.
          if (dynamic !== null) {
            const rankRay = () => {
              const start = startOf(max(still.clearance, moving.clearance)).toVar()
              Loop({ start: int(0), end: movingCountU, type: 'int', condition: '<', name: 'box' }, ({ box }) => {
                const lo = movingMinU.element(box)
                const hi = movingMaxU.element(box)
                const [near, far] = slab(lo.xyz, hi.xyz)
                const crossed = meets(near, far, start).toVar()
                dynamic.assign(crossed.select(max(dynamic, hi.w), dynamic).uniformFlow())
                marked.assign(crossed.select(max(marked, lo.w), marked).uniformFlow())
              })
            }
            if (maxExtra > 0) If(ray.lessThan(lightSamples), rankRay)
            else rankRay()
          }

          const blocked = float(0).toVar()
          const trace = ({ map, proj, clearance }) =>
            this.#traceRay(map, { proj, start: startOf(clearance), slab, meets, rayLengthU, shadowPos, shadowDir, blocked })
          trace(moving)
          if (marked !== null) marked.assign(max(marked, blocked))
          If(blocked.equal(0), () => {
            trace(still)
            if (marked !== null) marked.assign(max(marked, blocked.mul(stillMarksU)))
          })
          hits.addAssign(blocked)

          if (maxExtra > 0) {
            If(ray.equal(lightSamples - 1), () => {
              samples.addAssign(dynamic.greaterThan(0.5).select(int(maxExtra), forKept))
            })
          }
        })

        result.assign(float(1).sub(hits.div(float(samples))))
      })

      if (dynamic === null) return vec4(result, mainLinear, 0, 1)
      // The rank rides in R above the visibility (RANK_STRIDE). G is a depth, positive on every texel, so its sign is
      // free to carry the mark.
      const signed = marked.greaterThan(0.5).select(mainLinear.negate(), mainLinear).uniformFlow()
      return vec4(result.add(dynamic.mul(RANK_STRIDE)), signed, 0, 1)
    })()

    // A signed G goes through fragmentNode: the colour path clamps its output to ≥ 0.
    this.#shadowFactorMaterial.colorNode = dynamicBit ? null : factor
    this.#shadowFactorMaterial.fragmentNode = dynamicBit ? factor : null
  }

  // Sets `blocked` to 1 where the ray meets a caster of `map`: the factor pass's inner loop, in its shader once for each
  // map. `start` is how far along the ray it is tested from, `shadowPos` and `shadowDir` are the receiver and the ray's
  // direction before the shadow cameras.
  #traceRay(map, { proj, start, slab, meets, rayLengthU, shadowPos, shadowDir, blocked }) {
    const { size, pyramidSide, pyramidLevels, pyramidNode, depthANode: depthA, depthBNode: depthB } = map
    const near = reference('near', 'float', map.camera).setGroup(renderGroup)
    const far = reference('far', 'float', map.camera).setGroup(renderGroup)
    const texelSpans = pyramidSide <= MAX_SPAN_TEXELS_SIDE ? null : this.#texelSpans(map)

    // `rayStartOffset` stays the self-hit guard and `rayLength` a safety cap: the hull of the slots the segment meets can
    // only shorten it. Meeting none leaves the hull empty (start past end), and the ray traces nothing: the map holds
    // nothing for it to hit.
    const from = start.toVar()
    const hullNear = float(EMPTY_HULL).toVar()
    const hullFar = float(-EMPTY_HULL).toVar()
    Loop({ start: int(0), end: map.slotCountNode, type: 'int', condition: '<', name: 'slot' }, ({ slot }) => {
      const [enter, leave] = slab(map.slotMinNode.element(slot).xyz, map.slotMaxNode.element(slot).xyz)
      const crossed = meets(enter, leave, from).toVar()
      hullNear.assign(crossed.select(min(hullNear, enter), hullNear))
      hullFar.assign(crossed.select(max(hullFar, leave), hullFar))
    })
    const tStart = max(hullNear, from).toVar()
    const tEnd = min(hullFar, rayLengthU).toVar()

    // The segment in the shadow map: texel x · w, texel y · w and w, the distance along the light's axis, are
    // each affine in s ∈ [0, 1] from the segment's start to its end.
    If(tEnd.greaterThan(tStart), () => {
      const toMap = (p) =>
        vec3(
          p.x.mul(proj.element(0).x).add(p.z.mul(proj.element(2).x.sub(1))).mul(size / 2),
          p.y.mul(proj.element(1).y).add(p.z.mul(proj.element(2).y.add(1))).mul(-size / 2),
          p.z.negate(),
        )
      const a = toMap(shadowPos.add(shadowDir.mul(tStart))).toVar()
      const d = toMap(shadowDir.mul(tEnd.sub(tStart))).toVar()

      // The part inside the shadow frustum, where the casters are: each side keeps the s where f0 + s·df ≥ 0.
      const sIn = float(0).toVar()
      const sOut = float(1).toVar()
      const keep = (f0, df) => {
        const cross = f0.negate().div(df)
        sIn.assign(df.greaterThan(0).select(max(sIn, cross), sIn))
        sOut.assign(df.lessThan(0).select(min(sOut, cross), sOut))
        sOut.assign(df.equal(0).and(f0.lessThan(0)).select(float(-1), sOut))
      }
      keep(a.x, d.x)
      keep(a.z.mul(size).sub(a.x), d.z.mul(size).sub(d.x))
      keep(a.y, d.y)
      keep(a.z.mul(size).sub(a.y), d.z.mul(size).sub(d.y))
      keep(a.z.sub(near), d.z)
      keep(far.sub(a.z), d.z.negate())

      If(sOut.greaterThan(sIn), () => {
        // Over k = s / w instead, both the texel the segment reaches, x0 + k · v, and its depth as the map
        // stores it, r0 + k · r1, are affine: where it leaves a cell and the depths it spans there take no
        // division.
        const invZ = float(1).div(a.z)
        const x0 = a.xy.mul(invZ).toVar()
        const v = d.xy.sub(x0.mul(d.z)).toVar()
        const r0 = depthA.sub(depthB.mul(invZ)).toVar()
        const r1 = depthB.mul(d.z).mul(invZ).toVar()
        const kOut = sOut.div(a.z.add(d.z.mul(sOut))).toVar()
        const k = sIn.div(a.z.add(d.z.mul(sIn))).toVar()
        // Along each axis the texel moves one way: `toward` is +1 where it grows. The nudge puts a point on a
        // cell's edge in the cell it moves into.
        const toward = step(vec2(0), v).mul(2).sub(1).toVar()
        const ahead = toward.mul(0.5).add(0.5).toVar()
        const nudge = toward.mul(1e-3).toVar()
        const invV = vec2(1).div(abs(v).max(1e-20).mul(toward)).toVar()

        // Cell by cell, from a cell TRACE_START_LEVEL levels up: a cell whose span the segment's depths there miss is
        // crossed whole and the next one tested a level up. One they meet blocks the ray where they meet the depths all
        // its texels block, or at a texel. Otherwise the segment, whose depth only falls toward the light, moves on to
        // where it reaches the cell's farthest caster, and is tested there a level down. A level's cells lie `width` to
        // a row from `offset` in the pyramid.
        const startLevel = Math.min(TRACE_START_LEVEL, pyramidLevels)
        const level = int(startLevel).toVar()
        const cell = float(2 ** startLevel).toVar()
        const width = int(pyramidSide >> startLevel).toVar()
        const offset = int(pyramidOffsetOf(pyramidSide, startLevel)).toVar()
        const depth = r0.add(r1.mul(k)).toVar()
        const invR1 = float(1).div(r1.min(-1e-20)).toVar()
        Loop({ start: int(0), end: int(MAX_TRACE_CELLS), type: 'int', condition: '<' }, () => {
          If(k.greaterThanEqual(kOut), () => {
            Break()
          })
          const c = floor(x0.add(v.mul(k)).add(nudge).div(cell)).toVar()
          // Where the segment leaves the cell: through the edge ahead on either axis, or at its end.
          const kEdge = c.add(ahead).mul(cell).sub(x0).mul(invV)
          const kExit = min(
            min(kEdge.x.greaterThan(k).select(kEdge.x, kOut), kEdge.y.greaterThan(k).select(kEdge.y, kOut)),
            kOut,
          ).toVar()
          const depthExit = r0.add(r1.mul(kExit)).toVar()
          const nearest = min(depth, depthExit)
          const farthest = max(depth, depthExit)
          const index = ivec2(c).clamp(ivec2(0, 0), ivec2(width.sub(1), width.sub(1)))
          const readSpan = () => pyramidNode.element(offset.add(index.y.mul(width)).add(index.x))
          const span = vec4(0).toVar()
          if (pyramidSide <= MAX_SPAN_TEXELS_SIDE) span.assign(readSpan())
          else {
            If(level.equal(0), () => {
              span.assign(texelSpans(index.min(ivec2(size - 1, size - 1))))
            }).Else(() => {
              span.assign(readSpan())
            })
          }
          // A texel's second layer, or the depths all of a cell's texels block.
          const meetsSecond = farthest.greaterThan(span.z).and(nearest.lessThan(span.w)).toVar()
          If(farthest.greaterThan(span.x).and(nearest.lessThan(span.y)).or(meetsSecond), () => {
            If(level.equal(0).or(meetsSecond), () => {
              blocked.assign(1)
              Break()
            })
            k.assign(max(k, span.y.sub(r0).mul(invR1)))
            depth.assign(r0.add(r1.mul(k)))
            level.subAssign(1)
            cell.mulAssign(0.5)
            width.assign(width.shiftLeft(1))
            offset.subAssign(width.mul(width))
          }).Else(() => {
            k.assign(kExit)
            depth.assign(depthExit)
            If(level.lessThan(pyramidLevels), () => {
              offset.addAssign(width.mul(width))
              width.assign(width.shiftRight(1))
              level.addAssign(1)
              cell.mulAssign(2)
            })
          })
        })

        // A ray still short of its end when the cells run out counts as blocked.
        If(k.lessThan(kOut), () => {
          blocked.assign(1)
        })
      })
    })
  }

  // Progressive mask-space accumulator, over the (visibility, linear depth) mask
  // layout: every comparison is against a positive distance.
  //
  // Two builders. With motion vectors, edge-aware and dynamic history all off,
  // the camera-only one: the world position from the current depth is pushed through the
  // PREVIOUS view-projection, exact for a static scene only, and only the depth
  // reject and the variance clip stand between a moving caster and a smear.
  // Otherwise the motion-aware one: each texel follows its surface's own motion, keeps history
  // of that same surface only, and takes its clip box from its own surface;
  // where a moving caster's shadow falls, or just did, it keeps a short one.
  #buildTemporalMaterial() {
    const factorNode = this.#factorReadNode
    const historyTex = this.#historyReadNode
    const mainProjInv = this.#mainCameraProjMatrixInverse
    const mainWorld = this.#mainCameraWorldMatrix
    const prevViewProj = this.#prevViewProjNode
    const prevView = this.#prevViewNode
    const historyMaxU = this.historyMaxLengthNode
    const disoccRelU = this.disocclusionDepthRelNode
    const varianceGammaU = this.varianceClipGammaNode
    const clipFloorU = this.#clipFloorNode
    const noiseOffsetU = this.#noiseOffsetNode
    const material = this.#temporalMaterial

    // A visibility on the steps the history holds, rounded up or down at random, so the average keeps its level.
    const toHistory = (visibility) => {
      const noise = interleavedGradientNoise(screenCoordinate.xy).add(noiseOffsetU.x).fract()
      return visibility.mul(HISTORY_STEPS).add(noise).floor().div(HISTORY_STEPS)
    }

    if (!this.#motionVectors && !this.#edgeAwareHistory && !this.#dynamicHistory) {
      const mainDepthNode = textureNode(this.#prepassRT.depthTexture)
      const maskSize = this.#blurResolutionNode

      material.fragmentNode = null
      material.colorNode = Fn(() => {
        const uvNode = uv()
        const current = factorNode.sample(uvNode).toVar()
        const currentFactor = current.r.toVar()
        const currentLinear = current.g.toVar()

        // 3x3 mean and standard deviation of THIS frame's factor. Two jobs: the
        // clip box below, and the seed value on a disocclusion — a single raw
        // texel is quantised to {0, 1/4, 1/2, 3/4, 1} at 4 light samples, so
        // seeding from it would show that quantisation for the whole ramp.
        const texel = vec2(1).div(maskSize).toVar()
        const sumF = currentFactor.toVar()
        const sumF2 = currentFactor.mul(currentFactor).toVar()
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue
            const nF = factorNode.sample(uvNode.add(vec2(dx, dy).mul(texel))).r
            sumF.addAssign(nF)
            sumF2.addAssign(nF.mul(nF))
          }
        }
        const N = float(9)
        const meanF = sumF.div(N).toVar()
        const stdF = sumF2.div(N).sub(meanF.mul(meanF)).max(float(0)).sqrt().mul(varianceGammaU).toVar()

        const sceneDepth = mainDepthNode.sample(uvNode).r
        const viewPos = getViewPosition(uvNode, sceneDepth, mainProjInv).toVar()
        const worldPos = mainWorld.mul(vec4(viewPos, 1)).xyz.toVar()

        const prevClip = prevViewProj.mul(vec4(worldPos, 1))
        const prevNdc = prevClip.xyz.div(prevClip.w)
        const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), prevNdc.y.mul(-0.5).add(0.5)).toVar()
        const inBounds = prevUV.x
          .greaterThanEqual(0)
          .and(prevUV.x.lessThanEqual(1))
          .and(prevUV.y.greaterThanEqual(0))
          .and(prevUV.y.lessThanEqual(1))

        const history = historyTex.sample(prevUV).toVar()

        // Disocclusion. The texel we reprojected onto stored the depth of
        // whatever surface it held last frame; this pixel's surface, pushed
        // through last frame's VIEW, should sit at `expectedPrev`. Disagreement
        // beyond a relative threshold means this pixel was hidden last frame.
        // `prevView.z` is negative-forward, so negate it to match the positive
        // linear depth the mask carries.
        const expectedPrev = prevView.mul(vec4(worldPos, 1)).z.negate().toVar()
        const threshold = max(abs(expectedPrev).mul(disoccRelU), float(0.005))
        const sameSurface = abs(history.g.sub(expectedPrev)).lessThan(threshold)
        const validHistory = inBounds.and(sameSurface)

        // The clip is what absorbs a MOVING LIGHT: geometry has not moved, so
        // the depth test passes and the history is stale, and clamping it into
        // the current frame's local distribution is the only thing pulling it
        // forward. It also catches sub-pixel reprojection landing on a
        // same-depth-but-differently-shadowed neighbour. At least one light sample's share wide: a 3×3 that reads all
        // lit or all shadowed has no spread, and a box of width 0 would pin the history to it.
        const clipWidth = max(stdF, clipFloorU)
        const clipped = min(meanF.add(clipWidth), max(meanF.sub(clipWidth), history.r))

        // Treat the spatial seed as 9 frames of accumulation, so the first frame
        // after a reset is not blown away by a fresh alpha = 1.
        const seedFactor = validHistory.select(clipped, meanF)
        const seedLength = validHistory.select(history.b, float(9))
        const newLength = seedLength.add(1).min(historyMaxU).toVar()

        const blended = mix(seedFactor, currentFactor, float(1).div(newLength)).clamp(0, 1)
        return vec4(toHistory(blended), currentLinear, newLength, 1)
      })()
      return
    }

    const motionVectors = this.#motionVectors
    const edgeAware = this.#edgeAwareHistory
    // The resolve runs only with the accumulator on, so the factor pass writes ranks and marks exactly when this is on.
    const dynamic = this.#dynamicHistory
    const lightSamples = this.#lightSamples
    const motionLightSamples = Math.max(this.#motionLightSamples, lightSamples)
    const prepassRT = this.#prepassRT
    const maskSize = this.#maskSizeNode
    const slopeToleranceU = this.disocclusionSlopeToleranceNode
    const lagToleranceU = this.dynamicLagToleranceNode
    const dynamicLengthsU = this.#dynamicLengthsNode
    const dynamicMemoryU = this.dynamicMemoryNode
    const dynamicGammaU = this.dynamicVarianceClipGammaNode
    const shortLengthU = this.#shortHistoryLengthNode
    const shortSlopeU = this.#shortHistorySlopeNode
    const shortHistory = shortLengthU.value > 1

    // Through fragmentNode: the colour path clamps its output to ≥ 0 and sets an opaque material's alpha to 1.
    material.colorNode = null
    material.fragmentNode = Fn(() => {
      // A factor texel: its visibility f and linear depth z, and with dynamic history its signed depth g, whose sign
      // marks it, and R as written, which on a ranked texel also holds its rank (RANK_STRIDE, decoded below).
      const tapAt = (dx, dy) => {
        const tap = factorNode
          .sample(dx === 0 && dy === 0 ? uvNode : uvNode.add(vec2(dx, dy).mul(texel)))
          .toVar()
        if (!dynamic) return { dx, dy, f: tap.r, z: tap.g }
        return { dx, dy, f: tap.r.toVar(), z: abs(tap.g), g: tap.g, r: tap.r }
      }
      const uvNode = uv()
      const texel = vec2(1).div(maskSize).toVar()
      const current = tapAt(0, 0)
      const currentFactor = current.f
      const currentLinear = current.z.toVar()

      // The 8 neighbours, fetched once for the statistics and the depth slope.
      const neighbours = []
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue
          neighbours.push(tapAt(dx, dy))
        }
      }
      const depthAt = (dx, dy) => neighbours.find((n) => n.dx === dx && n.dy === dy).z

      // Marked: the moving casters blocked a ray of this texel or of a neighbour. Ranked: such a ray crossed a moving
      // caster's box. The 3×3 dilation widens the rays a texel samples of its light pyramid ninefold, and takes the
      // highest rank among them. Only a ranked texel's taps can hold a rank, so only it decodes them: decoding every
      // texel's costs this pass 5–8% more. The taps are read at texel centres, so each holds one texel.
      let marked = null
      let ranked = null
      let rank = null
      let crossings = null
      if (dynamic) {
        let lowest = current.g
        let highest = current.r
        for (const tap of neighbours) {
          lowest = min(lowest, tap.g)
          highest = max(highest, tap.r)
        }
        marked = lowest.lessThan(0).toVar()
        ranked = highest.greaterThan(RANK_STRIDE - 0.5).toVar()
        rank = float(0).toVar()
        // Whether the texel's own rays crossed a moving box, and the share of its neighbours whose rays did.
        crossings = vec2(0).toVar()
        If(ranked, () => {
          for (const tap of [current, ...neighbours]) {
            const tapRank = rankOf(tap.r).toVar()
            tap.f.assign(visibilityOf(tap.r, tapRank))
            rank.assign(max(rank, tapRank))
            crossings.addAssign(vec2(...(tap === current ? [1, 0] : [0, 1 / 8])).mul(min(tapRank, 1)))
          }
        })
      }

      // The depth slope: on each axis the smaller step to either side, so the far side of an edge doesn't count, and
      // none where the depth turns back across the texel (both neighbours nearer, or both farther), as on a feature or
      // a gap one texel wide, whose neighbours both lie on another surface. A texel of a grazing surface spans a depth
      // range that the relative test alone would take for another surface.
      const axisSlope = (before, after) => {
        const ahead = after.sub(currentLinear).toVar()
        const behind = currentLinear.sub(before).toVar()
        return ahead
          .mul(behind)
          .greaterThan(0)
          .select(min(abs(ahead), abs(behind)), float(0))
      }
      const slope = axisSlope(depthAt(-1, 0), depthAt(1, 0))
        .add(axisSlope(depthAt(0, -1), depthAt(0, 1)))
        .toVar()
      // How far from `depth` a depth may lie and still be the same surface.
      const sameSurfaceTolerance = (depth) =>
        max(max(depth.mul(disoccRelU), slope.mul(slopeToleranceU)), float(0.005)).toVar()

      // 3x3 mean and standard deviation of this frame's factor: the clip box, and the seed on a disocclusion, where a
      // single raw texel would show the 1/lightSamples quantisation for the whole ramp. With `edgeAwareHistory`, over
      // the texels on the centre's surface only: across a silhouette the other surface, or the sky's 1, would widen
      // the box and pull the seed.
      const sumF = currentFactor.toVar()
      const sumF2 = currentFactor.mul(currentFactor).toVar()
      let count = float(9)
      if (edgeAware) {
        const tolerance = sameSurfaceTolerance(currentLinear)
        const accepted = float(1).toVar()
        for (const { f, z } of neighbours) {
          const w = abs(z.sub(currentLinear)).lessThan(tolerance).select(float(1), float(0))
          accepted.addAssign(w)
          sumF.addAssign(f.mul(w))
          sumF2.addAssign(f.mul(f).mul(w))
        }
        count = accepted
      } else {
        for (const { f } of neighbours) {
          sumF.addAssign(f)
          sumF2.addAssign(f.mul(f))
        }
      }
      const meanF = sumF.div(count).toVar()
      const sigma = sumF2.div(count).sub(meanF.mul(meanF)).max(float(0)).sqrt().toVar()

      // Where this surface was last frame, and its view depth there.
      let prevUV
      let expectedPrev
      let receiverSpeed = null
      if (motionVectors) {
        // The prepass texel the factor pass read its depth from: its motion, previous depth and displacement.
        const motion = textureNode(prepassRT.texture).sample(uvNode).toVar()
        prevUV = uvNode.sub(motion.xy).toVar()
        expectedPrev = motion.z.toVar()
        receiverSpeed = motion.w
      } else {
        const sceneDepth = textureNode(prepassRT.depthTexture).sample(uvNode).r
        const viewPos = getViewPosition(uvNode, sceneDepth, mainProjInv).toVar()
        const worldPos = mainWorld.mul(vec4(viewPos, 1)).xyz.toVar()
        const prevClip = prevViewProj.mul(vec4(worldPos, 1))
        const prevNdc = prevClip.xyz.div(prevClip.w)
        prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), prevNdc.y.mul(-0.5).add(0.5)).toVar()
        expectedPrev = prevView.mul(vec4(worldPos, 1)).z.negate().toVar()
      }
      const historyTolerance = sameSurfaceTolerance(expectedPrev)

      // The history of this surface at prevUV: its factor, length and mark's memory.
      const historyFactor = float(0).toVar()
      const historyLength = float(0).toVar()
      const historyMemory = dynamic ? float(0).toVar() : null
      let validHistory
      if (edgeAware) {
        // Bilinear over the 2×2 texels round prevUV, with f32 weights (Apple GPUs filter with 8-bit ones), each texel
        // kept only inside the target and on the same surface. The texels come from one gather per channel at their
        // shared corner, half a texel from any footprint edge, so the hardware picks exactly them, as x (base.x,
        // base.y + 1), y (base + 1), z (base.x + 1, base.y) and w (base): cheaper than four loads.
        const st = prevUV.mul(maskSize).sub(0.5)
        const base = floor(st).toVar()
        const f = st.sub(base).toVar()
        const g = vec2(1).sub(f).toVar()
        const last = maskSize.sub(1).toVar()
        const corner = historyTex.sample(base.add(1).div(maskSize))
        const factors = corner.gather(int(0)).toVar()
        const depths = corner.gather(int(1)).toVar()
        const lengths = corner.gather(int(2)).toVar()
        const memories = dynamic ? corner.gather(int(3)).toVar() : null
        const x1 = base.x.add(1)
        const y1 = base.y.add(1)
        const insideX0 = base.x.greaterThanEqual(0).and(base.x.lessThanEqual(last.x))
        const insideX1 = x1.greaterThanEqual(0).and(x1.lessThanEqual(last.x))
        const insideY0 = base.y.greaterThanEqual(0).and(base.y.lessThanEqual(last.y))
        const insideY1 = y1.greaterThanEqual(0).and(y1.lessThanEqual(last.y))
        const taps = [
          ['w', insideX0.and(insideY0), g.x.mul(g.y)],
          ['z', insideX1.and(insideY0), f.x.mul(g.y)],
          ['x', insideX0.and(insideY1), g.x.mul(f.y)],
          ['y', insideX1.and(insideY1), f.x.mul(f.y)],
        ]
        const weights = float(0).toVar()
        for (const [c, inside, bilinear] of taps) {
          const kept = inside.and(abs(depths[c].sub(expectedPrev)).lessThanEqual(historyTolerance))
          const w = kept.select(bilinear, float(0))
          historyFactor.addAssign(factors[c].mul(w))
          historyLength.addAssign(lengths[c].mul(w))
          if (dynamic) historyMemory.addAssign(memories[c].mul(w))
          weights.addAssign(w)
        }
        validHistory = weights.greaterThan(1e-3)
        historyFactor.assign(historyFactor.div(max(weights, float(1e-4))))
        historyLength.assign(historyLength.div(max(weights, float(1e-4))))
        if (dynamic) historyMemory.assign(historyMemory.div(max(weights, float(1e-4))))
      } else {
        const inBounds = prevUV.x
          .greaterThanEqual(0)
          .and(prevUV.x.lessThanEqual(1))
          .and(prevUV.y.greaterThanEqual(0))
          .and(prevUV.y.lessThanEqual(1))
        const history = historyTex.sample(prevUV).toVar()
        validHistory = inBounds.and(abs(history.g.sub(expectedPrev)).lessThan(historyTolerance))
        historyFactor.assign(history.r)
        historyLength.assign(history.b)
        if (dynamic) historyMemory.assign(history.a)
      }

      // The mark's memory: 1 where marked, else its history's less a step; the texel is held while it lasts, for
      // dynamicMemory × its history length frames. The threshold is half a step, since each step's 16-bit rounding adds
      // up. The dynamic choices are WGSL select()s (uniformFlow); TSL's if/else costs this pass about 15%. Read each
      // select once or through a var: r186 returns an unassigned variable when a uniformFlow select is built twice.
      let memory = null
      let isDynamic = null
      if (dynamic) {
        const step = float(1).div(max(historyLength.mul(dynamicMemoryU), 1).add(1)).toVar()
        memory = marked
          .select(float(1), validHistory.select(historyMemory.sub(step), float(0)).max(0))
          .uniformFlow()
          .toVar()
        isDynamic = memory.greaterThan(step.mul(0.5)).toVar()
      }

      // The longest history a texel keeps. An average over L frames of a shadow moving v a frame trails it by
      // v·(L − 1), so a texel held keeps the L of its rank, the fastest box its rays crossed, and a receiver moving
      // v > 0 through a still shadow at most 1 + dynamicLagTolerance / v. Out of every moving box, a marked texel's
      // caster stands still, and a remembered one keeps the length it has while the shadow that left fades. A marked
      // texel with no history to reproject keeps its seed, this frame's own mean, which lags nothing; only a moving
      // receiver's cap shortens it.
      let maxLength = historyMaxU
      if (dynamic) {
        const rankLength = dynamicLengthsU.element(int(rank.min(MAX_CASTER_BOXES)))
        const unrankedLength = marked.select(historyMaxU, historyLength).uniformFlow().toVar()
        const dynamicLength = ranked.select(rankLength, unrankedLength).uniformFlow().toVar()
        maxLength = isDynamic.and(validHistory).select(dynamicLength, historyMaxU).uniformFlow()
      }
      if (motionVectors) {
        // A still receiver keeps `historyMaxLength` at any tolerance, as dynamicLengthOf() gives at speed 0.
        const receiverLength = float(1)
          .add(lagToleranceU.div(max(receiverSpeed, float(1e-6))))
          .clamp(float(1), historyMaxU)
        maxLength = min(maxLength, receiverSpeed.greaterThan(0).select(receiverLength, historyMaxU).uniformFlow())
      }

      // Clipped into this frame's local distribution, `varianceClipGamma` deviations either side of the mean
      // (`dynamicVarianceClipGamma` on a texel held), which absorbs a moving light, and at least one light sample's
      // share wide: a 3×3 that reads all lit or all shadowed has no spread, and a box of width 0 would pin the history
      // to it. The spatial seed counts as 9 frames, so the first frame after a reset is not blown away by alpha = 1.
      const gamma = dynamic ? isDynamic.select(dynamicGammaU, varianceGammaU).uniformFlow() : varianceGammaU
      const clipWidth = max(sigma.mul(gamma), clipFloorU).toVar()
      const clipped = min(meanF.add(clipWidth), max(meanF.sub(clipWidth), historyFactor))
      const seedFactor = validHistory.select(clipped, meanF)
      const seedLength = validHistory.select(historyLength, float(9))
      const newLength = seedLength.add(1).min(maxLength).toVar()

      // REBLUR's history fix: a short history adds the frame's 3×3 mean (the taps on its surface, with
      // `edgeAwareHistory`) in place of its own texel, in proportion to the frames it lacks.
      let frameFactor = currentFactor
      if (shortHistory) {
        const toMean = shortLengthU.sub(newLength).mul(shortSlopeU).clamp(0, 1)
        frameFactor = mix(currentFactor, meanF, toMean)
      }
      // A frame counts by its rays against its neighbours'. Round a moving box's outline, only the frames whose first
      // rays cross it take `motionLightSamples`, and those hold more of the rays toward one side of the light: counted
      // alike, they would tilt the average.
      let weight = float(1)
      if (dynamic) {
        const all = float(motionLightSamples)
        const beside = all.div(max(historyLength, 1)).clamp(lightSamples, motionLightSamples).toVar()
        const raysOf = (crossed) => mix(beside, all, crossed)
        weight = raysOf(crossings.x).div(raysOf(crossings.y)).toVar()
      }
      const blended = mix(seedFactor, frameFactor, weight.div(newLength.sub(1).add(weight))).clamp(0, 1)
      // A: the mark's memory, or 1, as the camera-only resolve writes.
      return vec4(toHistory(blended), currentLinear, newLength, dynamic ? memory : 1)
    })()
  }

  // A depth-aware separable blur. The edge-stopping depth rides in the
  // input's G channel, so a tap is one fetch rather than two plus a divide,
  // and each pass forwards the depth it read. A tap also counts only as far as it lies on the plane of the centre's
  // surface, so a caster's lit face and the shadowed floor beside its outline don't mix, however near in depth.
  //
  // Possible improvement: cap the reach at each shadow's soft-edge width, from how far its rays travel before a caster
  // blocks them. The width narrows to nothing where a caster touches its receiver, so the thin contact shadow there,
  // which this reach washes out, would stay sharp. On its own it shows the shadow map's texels as steps along sharp
  // edges, and they flicker: it needs a finer map near contacts, or smoothing along the edges, as well.
  #buildBlurMaterial() {
    const inputNode = this.#blurInputTextureNode
    const dirNode = this.#blurDirectionNode
    const resNode = this.#blurResolutionNode
    const blurSizeU = this.blurSizeNode
    const blurSharpU = this.blurSharpNode
    const blurThresholdU = this.blurThresholdNode
    const depthBiasU = this.depthBiasNode
    const lengthNode = this.#blurLengthTextureNode
    const shortLengthU = this.#shortHistoryLengthNode
    const shortSlopeU = this.#shortHistorySlopeNode
    const blurScaleU = this.#shortHistoryBlurScaleNode
    const widened = shortLengthU.value > 1 && blurScaleU.value > 1

    this.#blurMaterial.colorNode = Fn(() => {
      const uvNode = uv()
      const weights = [0.051, 0.0918, 0.12245, 0.1531, 0.1633, 0.1531, 0.12245, 0.0918, 0.051]

      const center = inputNode.sample(uvNode).toVar()
      const centerFactor = center.r.toVar()
      const centerDepthLin = center.g.toVar()

      const axisRes = mix(resNode.x, resNode.y, dirNode.y).toVar()

      // The centre's surface along the axis, from the neighbour on its flatter side: the inverse depth relative to the
      // centre's, which is linear along a plane, per texel.
      const relativeAt = (depth) => centerDepthLin.div(max(depth, float(1e-4))).sub(1)
      const texelStep = dirNode.div(axisRes).toVar()
      const ahead = relativeAt(inputNode.sample(uvNode.add(texelStep)).g).toVar()
      const behind = relativeAt(inputNode.sample(uvNode.sub(texelStep)).g).toVar()
      const slope = abs(ahead).lessThan(abs(behind)).select(ahead, behind.negate()).toVar()

      // Narrower with depth, as a penumbra of a fixed width in metres narrows on screen.
      const depthTerm = float(BLUR_REFERENCE_DEPTH).div(max(centerDepthLin, float(BLUR_REFERENCE_DEPTH)))
      const sharpTerm = float(1).sub(blurSharpU.mul(centerFactor.sub(0.5).mul(centerFactor.sub(0.5))))
      const radius = max(
        blurSizeU.mul(resNode.y).div(axisRes).mul(depthTerm).mul(sharpTerm),
        blurThresholdU.div(axisRes),
      ).toVar()
      if (widened) {
        // Up to `shortHistoryBlurScale` times wider where this frame's history is short, by shortHistoryLength's ramp.
        const length = lengthNode.sample(uvNode).b
        const shortness = shortLengthU.sub(length).mul(shortSlopeU).clamp(0, 1)
        radius.mulAssign(mix(float(1), blurScaleU, shortness))
      }

      const tapTexels = radius.mul(axisRes).toVar()
      const sum = float(0).toVar()
      const wSum = float(0).toVar()
      for (let i = -4; i <= 4; i++) {
        const offset = dirNode.mul(radius).mul(float(i))
        const s = inputNode.sample(uvNode.add(offset))
        // How far off the centre's plane, against a tolerance that grows with the plane's own change out to the tap.
        const onPlane = slope.mul(tapTexels).mul(i)
        const tolerance = abs(onPlane).mul(PLANE_SLOPE_TOLERANCE).add(PLANE_DEPTH_TOLERANCE)
        const offPlane = abs(relativeAt(s.g).sub(onPlane)).div(tolerance)
        const w = float(weights[i + 4]).mul(exp(abs(s.g.sub(centerDepthLin)).mul(depthBiasU).add(offPlane).negate()))
        sum.addAssign(s.r.mul(w))
        wSum.addAssign(w)
      }

      return vec4(sum.div(wSum), centerDepthLin, 0, 1)
    })()
  }
}

// The 12 edges of a box as pairs of corner indices. Corner bits: 1 = max x, 2 = max y, 4 = max z.
const BOX_EDGES = [0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 1, 3, 4, 6, 5, 7, 0, 4, 1, 5, 2, 6, 3, 7]

/**
 * Draws a RectAreaLightShadow's caster boxes, each in `dynamicColor` when it held a moving caster and
 * `staticColor` otherwise, and its fitted shadow cameras' frusta (CameraHelper children). World-space lines: add it
 * to the scene's root. Lines don't cast and aren't meshes, so the shadow's own passes skip it.
 *
 *   const helper = new RectAreaLightShadowHelper(shadow)
 *   scene.add(helper)
 *   // every frame
 *   shadow.render(renderer, scene, camera)
 *   helper.update()
 */
export class RectAreaLightShadowHelper extends THREE.LineSegments {
  isRectAreaLightShadowHelper = true

  /**
   * @param {RectAreaLightShadow} shadow
   * @param {object} [options]
   * @param {THREE.ColorRepresentation} [options.staticColor=0x00c8ff] - Colour of a box whose casters are still.
   * @param {THREE.ColorRepresentation} [options.dynamicColor=0xff8800] - Colour of a box whose casters move.
   */
  constructor(shadow, options = {}) {
    const { staticColor = 0x00c8ff, dynamicColor = 0xff8800, ...rest } = options
    for (const key of Object.keys(rest)) {
      console.warn(`RectAreaLightShadowHelper: unknown option "${key}"`)
    }
    const vertices = 2 * MAX_CASTER_BOXES * BOX_EDGES.length
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertices * 3), 3))
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vertices * 3), 3))
    geometry.setDrawRange(0, 0)
    const material = new THREE.LineBasicNodeMaterial({
      name: 'RectAreaLightShadowHelper',
      vertexColors: true,
      toneMapped: false,
      fog: false,
    })
    super(geometry, material)
    this.type = 'RectAreaLightShadowHelper'
    this.name = 'RectAreaLightShadowHelper'
    this.shadow = shadow
    this.staticColor = new THREE.Color(staticColor)
    this.dynamicColor = new THREE.Color(dynamicColor)
    // World-space vertices, like three's helpers.
    this.matrixAutoUpdate = false
    this.frustumCulled = false

    this.cameraHelper = new THREE.CameraHelper(shadow.shadowCamera)
    this.cameraHelper.name = 'RectAreaLightShadowHelper.frustum'
    this.cameraHelper.material.name = 'RectAreaLightShadowHelper.frustum'
    this.add(this.cameraHelper)
    this.stillCameraHelper = new THREE.CameraHelper(shadow.stillShadowCamera)
    this.stillCameraHelper.name = 'RectAreaLightShadowHelper.stillFrustum'
    this.stillCameraHelper.material.name = 'RectAreaLightShadowHelper.stillFrustum'
    this.add(this.stillCameraHelper)

    this.update()
  }

  // Redraws the boxes of the shadow's last `render()` and the frusta of the shadow cameras it drew from.
  update() {
    const boxes = this.shadow.casterBoxes
    const position = this.geometry.getAttribute('position')
    const color = this.geometry.getAttribute('color')
    let vertex = 0
    for (let i = 0; i < boxes.length; i++) {
      const { min, max } = boxes[i]
      const { r, g, b } = this.shadow.isCasterBoxDynamic(i) ? this.dynamicColor : this.staticColor
      for (const corner of BOX_EDGES) {
        position.setXYZ(vertex, corner & 1 ? max.x : min.x, corner & 2 ? max.y : min.y, corner & 4 ? max.z : min.z)
        color.setXYZ(vertex, r, g, b)
        vertex++
      }
    }
    this.geometry.setDrawRange(0, vertex)
    // No boxes, no draw: WebGPU warns on an empty one. The frustum still draws.
    this.material.visible = vertex > 0
    position.needsUpdate = true
    color.needsUpdate = true
    // The frustum of a map that holds no caster is fitted to none.
    const { casterCount, stillCasterCount } = this.shadow.info
    this.cameraHelper.visible = stillCasterCount === 0 || stillCasterCount < casterCount
    this.stillCameraHelper.visible = stillCasterCount > 0
    this.cameraHelper.update()
    this.stillCameraHelper.update()
  }

  dispose() {
    super.dispose()
    this.geometry.dispose()
    this.material.dispose()
    this.cameraHelper.dispose()
    this.stillCameraHelper.dispose()
  }
}
