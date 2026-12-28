/**
 * SSGINode - screen-space global illumination and ambient occlusion, denoised by A-SVGF
 *
 * Global illumination is the light that bounces off nearby surfaces onto others; ambient occlusion darkens what its
 * surroundings hide from the sky. One march over the depth buffer gives both: per pixel, a slice through the scene is
 * walked a few steps each way, and a 32-sector bitfield of the horizon records the angles each step hides. Newly hidden
 * sectors gather the light the step's surface reflects, and the hidden share is the occlusion. A-SVGF (adaptive
 * spatiotemporal variance-guided filtering) denoises both: temporal accumulation with a plane-distance disocclusion
 * test, variance estimation and an edge-stopping à-trous filter, optionally with adaptive antilag.
 *
 * Passes, per frame, at the internal resolution (`resolutionScale` × the gbuffer):
 * 1. Prepass: per internal texel, the foreground gbuffer texel of its footprint: R32F signed view Z (sky -1e30) and
 *    RGBA16F (normal, offset of that texel in the footprint; -1 on sky); and the beauty averaged over the footprint
 *    (RG11B10 where renderable).
 * 2. Coarse depth, when the occlusion reaches less far than the indirect light: the mean view Z of each 4×4 block's
 *    centre, for the march's far taps, which gather light only.
 * 3. March: `(indirect.rgb, occlusion)`.
 * 4. Antilag, with `antilag`: the march re-run once per D×D stratum with last frame's noise at the reprojected texel,
 *    compared with last frame's sample there (Schied 2018 §3.5), filtered, then dilated to one weight per stratum.
 * 5. Motion, with `motionResponse`: per cell of a grid 24 cells along its longer side, the largest motion of the
 *    objects in it, across the picture and in depth, then of those within the march's reach, fading with distance.
 * 6. Temporal: reprojection of the history, each tap accepted by its distance to the current tangent plane, and
 *    shorter the faster the surface, or one near it, moves.
 * 7. Variance: temporal variance, or a spatial estimate and filter while the history is short (ReBLUR's history fix).
 * 8. À-trous × `atrousIterations`.
 * With `denoise` false only the prepass, the coarse depth and the march run.
 *
 *   const scenePass = pass(scene, camera)
 *   scenePass.setMRT(mrt({ output, diffuseColor, normal: normalView, velocity }))
 *   const beauty = scenePass.getTextureNode('output')
 *   const depth = scenePass.getTextureNode('depth')
 *   const normal = scenePass.getTextureNode('normal')
 *   const ssgiPass = ssgi(beauty, depth, normal, scenePass.getTextureNode('velocity'), camera, {
 *     resolutionScale: 0.5,
 *   })
 *   const [result] = ssgiPass.bilateralUpsample([ssgiPass.getTextureNode()]) // (indirect light, occlusion)
 *   const albedo = scenePass.getTextureNode('diffuseColor').rgb
 *   renderPipeline.outputNode = vec4(beauty.rgb.mul(result.a).add(albedo.mul(result.rgb)), beauty.a)
 *
 * The normals may come from a prepass instead, as a sample() that returns the view-space normal at a uv:
 *
 *   const normal = sample((uv) => unpackRGBToNormal(prePass.getTextureNode().sample(uv)))
 *
 * The numeric settings are uniforms: changing them never recompiles. `atrousKernelRadius`, `varianceKernelRadius`,
 * `antilag`, `gradientDownsample`, `gradientFilterRadius` and `debugView` rebuild their passes on the next frame.
 *
 * The depth texture sets the gbuffer size; the normal and velocity inputs may be at other sizes.
 *
 * One instance per view and camera. Camera cuts are not detected: call `resetHistory()` on one, together with TAAU's
 * reset; otherwise reprojection keeps the history wherever the point was in view.
 *
 * References:
 * - Therrien et al., "Screen Space Indirect Lighting with Visibility Bitmask" (2023): the march
 * - Jimenez et al., "Practical Realtime Strategies for Accurate Indirect Occlusion" (Activision, 2016): the fast acos
 *   and the per-frame slice rotations
 * - Schied et al., "Spatiotemporal Variance-Guided Filtering" (2017) and "Gradient Estimation for Real-Time Adaptive
 *   Temporal Filtering" (2018): the denoiser and its antilag
 * - ReBLUR (NVIDIA Real-Time Denoisers): the history fix
 */
import {
  RenderTarget,
  Vector2,
  Matrix4,
  HalfFloatType,
  FloatType,
  RedFormat,
  RGFormat,
  RGBFormat,
  RGBAFormat,
  UnsignedInt101111Type,
  NearestFilter,
  LinearFilter,
  Node,
  QuadMesh,
  NodeMaterial,
  RendererUtils,
  NodeUpdateType,
  WebGPUCoordinateSystem,
} from 'three/webgpu'
import {
  Fn,
  uniform,
  vec2,
  vec3,
  vec4,
  ivec2,
  uv,
  texture,
  luminance,
  mix,
  max,
  min,
  abs,
  pow,
  dot,
  float,
  int,
  uint,
  bool,
  If,
  Break,
  exp,
  exp2,
  log2,
  sqrt,
  floor,
  ceil,
  round,
  fract,
  sin,
  cos,
  clamp,
  convertToTexture,
  passTexture,
  mrt,
  struct,
  reference,
  normalize,
  logarithmicDepthToViewZ,
  Loop,
  mul,
  PI,
  cross,
  acos,
  sign,
  HALF_PI,
  div,
  shiftRight,
  countOneBits,
} from 'three/tsl'
import { generateBlueNoiseTexture } from '../../utils/blueNoise.js'

const _size = /*@__PURE__*/ new Vector2()

// Activision GTAO's per-frame slice rotations. The six equispaced rotations spread the shared per-frame seed over
// six lattice lines in (direction, step).
const _temporalRotations = [60, 300, 180, 240, 120, 0]
// Golden-ratio Cranley-Patterson rotation of the blue-noise tile per frame.
const _goldenRatio = 0.61803398875

// View Z of a texel whose whole footprint is sky. Every pass tests `viewZ < SKY_TEST`.
const SKY_VIEW_Z = -1e30
const SKY_TEST = -1e29
// A one-sided depth difference with no usable neighbour.
const _noSlope = 1e30
// Internal texels per side of a coarse-depth block.
const _coarseBlock = 4
// Cells of the motion grid along the picture's longer side; they are about square.
const _motionCells = 24
// The object motion a second, as a share of the picture's shorter side, at which a pixel averages the last
// `_motionHistory` seconds. It averages less with the square of the motion, down to `_leastHistory` frames: slow
// surfaces stay smooth, fast ones up to date.
const _motionSpeed = 0.1
const _motionHistory = 0.2
const _leastHistory = 2
// An object's motion in depth counts up to this many times its shift across the picture, which comes with it everywhere
// but around one point: a static surface has none, so one the camera uncovers doesn't pass for moving.
const _depthMotionGate = 20
// The rounding of a half-float motion vector, as a share of its length.
const _motionPrecision = 1 / 1024
// The cosine between a surface's normals in two frames above which their depths compare.
const _sameSurface = 0.95
// Multiplier on `historyLengthThreshold` where motion shortened the history.
const _motionFallback = 3
// The history's view Z is stored scaled into a half float: a power of two leaves the rounding unchanged and stretches
// the range to 65504 · 256 ≈ 1.7e7 units. Below about 0.016 units it goes subnormal, a 1.5e-5 step, still inside the
// plane test's tolerance down to about 1e-3 units.
const _historyZScale = 1 / 256

// The 64×64 void-and-cluster tile, shared by every instance and generated from a fixed seed so the noise is the same
// on every page load.
const _blueNoiseSize = 64
const _blueNoiseSeed = 0x55c1
let _blueNoise = null
let _blueNoiseUsers = 0

function mulberry32(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function acquireBlueNoise() {
  if (_blueNoise === null) {
    _blueNoise = generateBlueNoiseTexture(_blueNoiseSize, mulberry32(_blueNoiseSeed), 2)
    _blueNoise.name = 'SSGI.BlueNoise'
  }
  _blueNoiseUsers++
  return _blueNoise
}

function releaseBlueNoise() {
  _blueNoiseUsers--
  if (_blueNoiseUsers === 0) {
    _blueNoise.dispose()
    _blueNoise = null
  }
}

// The uniform-backed settings and their defaults. Each is an option and a property whose getter returns the uniform
// node and whose setter sets its value.
const SETTINGS = {
  // ---- the march ----
  // horizon slices per pixel (0 runs 1)
  sliceCount: 1,
  // steps per side of each slice
  stepCount: 12,
  // Screen-relative, not world units: the march spans about `R · width · (stepCount − 1) / (32 · (stepCount + 1))`
  // internal texels whatever the depth, R the larger of the effective `occlusionRadius` and `indirectRadius` (each
  // 0 = follow `radius`). Each channel is gated to its share of R, so `radius` has no effect when both are set.
  radius: 12,
  occlusionRadius: 0,
  indirectRadius: 0,
  // step spacing along a slice, as a power of the step's fraction: above 1 packs the steps near the pixel
  sampleDistributionPower: 2,
  // the depth assumed behind each tap, in view-space units
  thickness: 1,
  // scales the thickness by `clamp(−viewZ / far) · 100`
  linearThickness: false,
  // the weight of light off a tap's back face
  backfaceLighting: 0,
  // the exponent on the unoccluded share; 0 turns the occlusion off
  occlusionIntensity: 1,
  // the indirect light's multiplier
  indirectIntensity: 10,
  // Taps past the occlusion's reach gather light only: those further than this many internal texels read view Z from
  // a level holding one value per 4×4 block, a 16× smaller depth stream for the far, scattered taps.
  coarseDepthDistance: 40,

  // ---- temporal ----
  // Floor on the colour blend weight, `max(minColorAlpha, 1 / historyLength)`: the slowest a converged pixel adapts.
  minColorAlpha: 0.05,
  // the same floor for the moments
  minMomentsAlpha: 0.2,
  // Below this history length the variance pass replaces the temporal variance with a spatial estimate and filters
  // the pixel spatially.
  historyLengthThreshold: 4,
  maxHistoryLength: 32,
  // Multiplier on the object motion that shortens the history, a pixel's own or that of the objects near it, whose
  // light on it changes; 0 disables it.
  motionResponse: 1,
  // the normal edge-stop exponent of that spatial fallback
  historyFixNormalPower: 128,
  // Its geometric edge stop: a tap's distance to the centre's tangent plane as a fraction of |viewZ|, on top of one
  // texel's footprint (Gaussian falloff).
  historyFixPlaneTolerance: 0.02,
  // A history tap is accepted within this fraction of |viewZ| of the current tangent plane, on top of one internal
  // texel's footprint (the prepass's sub-texel offset).
  disocclusionPlaneTolerance: 0.02,
  // Extra plane tolerance per unit of object motion: the anchor follows the motion vector, which absorbs an object's
  // motion across the screen but not in depth. Capped at the base tolerance; static geometry adds 0.
  disocclusionMotionSlack: 1,
  // the cosine threshold between the stored normal and the current one carried into the previous view
  reprojectionNormalThreshold: 0.5,

  // ---- à-trous ----
  // the luminance edge stop, in units of the prefiltered standard deviation
  phiColor: 10,
  // the normal edge-stop exponent, also the antilag gradient filter's
  phiNormal: 128,
  // multiplier on the local view-Z slope that scales the depth edge stop
  depthTolerance: 1,

  // ---- antilag ----
  // multiplier on the normalised gradient
  antilagAmplitude: 1,
  // Multiplier on the stratum's noise floor (its standard deviation) subtracted from the luminance difference before
  // normalising (Schied 2018 §3.5); 0 disables the subtraction.
  antilagNoiseFloor: 1,

  // ---- bilateral upsample ----
  // the relative view-Z tolerance of the depth weight
  upsampleDepthTolerance: 0.05,
  // the exponent on the normal weight
  upsamplePhiNormal: 8,
}

// The settings whose uniforms aren't floats.
const SETTING_TYPES = { sliceCount: 'uint', stepCount: 'uint', linearThickness: 'bool' }

// Applied in this order, after the uniform settings.
const OPTIONS = [
  'resolutionScale',
  'denoise',
  'atrousIterations',
  'atrousKernelRadius',
  'varianceKernelRadius',
  'antilag',
  'gradientDownsample',
  'gradientFilterRadius',
  'gradientAtrousIterations',
  'debugView',
  'animateNoise',
  'resetOnFrameGap',
]

const _materialKeys = [
  'prepass',
  'coarseDepth',
  'march',
  'gradientSample',
  'atrousGradient',
  'antilagDilate',
  'motion',
  'nearbyMotion',
  'temporal',
  'variance',
  'atrous',
]
const _antilagKeys = ['gradientSample', 'atrousGradient', 'antilagDilate']

function warnUnsupported(name, value, expected) {
  console.warn(`SSGINode: ${name} = ${value} is unsupported, expected ${expected}; keeping the previous value`)
}

// Uniforms inverting a projection's x/y rows, from normalized device coordinates: view-space
// `xy = (ndc * scale + offset) * distance` for a perspective projection (`isPerspective = 1`), `ndc * scale + offset`
// for an orthographic one. The offset carries the view-offset skew (TAAU's jitter), so no matrix inverse is needed per
// tap.
function createUnprojection() {
  return { scale: uniform(new Vector2(1, 1)), offset: uniform(new Vector2()), isPerspective: uniform(1) }
}

// Decided from the matrix rather than the camera class: a PerspectiveCamera can hold an orthographic projection.
// `scaleMatrix` lends its scale: the previous projection's, with the current skew, unprojects a motion-vector position
// (which carries this frame's jitter) at a depth measured in the previous view; equal to the plain set while the
// intrinsics hold.
function setUnprojection(unprojection, projectionMatrix, scaleMatrix = projectionMatrix) {
  const s = scaleMatrix.elements
  const e = projectionMatrix.elements
  const perspective = e[11] !== 0
  unprojection.scale.value.set(1 / s[0], 1 / s[5])
  if (perspective) unprojection.offset.value.set(e[8] / s[0], e[9] / s[5])
  else unprojection.offset.value.set(-e[12] / s[0], -e[13] / s[5])
  unprojection.isPerspective.value = perspective ? 1 : 0
}

const isSky = (viewZ) => viewZ.lessThan(SKY_TEST)
// On a raw depth sample: the cleared far plane.
const isSkyDepth = (depth, reversed) => (reversed ? depth.lessThanEqual(0) : depth.greaterThanEqual(1))

const inBounds = (p, size) =>
  p.x
    .greaterThanEqual(int(0))
    .and(p.y.greaterThanEqual(int(0)))
    .and(p.x.lessThan(int(size.x)))
    .and(p.y.lessThan(int(size.y)))

// An integer hash (a permuted congruential generator, pcg-random.org), exact for any frame count and the same in every
// pipeline.
const integerHash = (v) => {
  const s = v.mul(uint(747796405)).add(uint(2891336453))
  const w = s
    .shiftRight(s.shiftRight(uint(28)).add(uint(4)))
    .bitXor(s)
    .mul(uint(277803737))
  return w.shiftRight(uint(22)).bitXor(w)
}

// Lagarde's fast acos per component ([-1, 1] → [0, π]), as Activision's GTAO uses it.
const fastAcos = /*@__PURE__*/ Fn(([value]) => {
  const av = abs(value)
  const outVal = av.mul(float(-0.156583)).add(HALF_PI)
  outVal.mulAssign(sqrt(max(float(0), av.oneMinus())))
  return vec2(
    value.x.greaterThanEqual(0).select(outVal.x, PI.sub(outVal.x)),
    value.y.greaterThanEqual(0).select(outVal.y, PI.sub(outVal.y)),
  )
}).setLayout({
  name: 'fastAcos',
  type: 'vec2',
  inputs: [{ name: 'value', type: 'vec2' }],
})

function buildAtrousTaps(radius) {
  const k1d = radius === 1 ? [1, 0.5] : [1, 2 / 3, 1 / 6]
  const taps = []
  for (let y = -radius; y <= radius; y++) {
    for (let x = -radius; x <= radius; x++) {
      if (x === 0 && y === 0) continue
      taps.push([x, y, k1d[Math.abs(x)] * k1d[Math.abs(y)]])
    }
  }
  return taps
}

function nearestTarget(options) {
  return new RenderTarget(1, 1, { depthBuffer: false, minFilter: NearestFilter, magFilter: NearestFilter, ...options })
}

class SSGINode extends Node {
  static get type() {
    return 'SSGINode'
  }

  static {
    for (const name of Object.keys(SETTINGS)) {
      const expected = SETTING_TYPES[name] === 'bool' ? 'boolean' : 'number'
      Object.defineProperty(this.prototype, name, {
        configurable: true,
        get() {
          return this.#u[name]
        },
        set(value) {
          if (typeof value !== expected) {
            console.warn(`SSGINode: ${name} takes a ${expected}; drive its uniform with onFrameUpdate() instead.`)
            return
          }
          this.#u[name].value = value
        },
      })
    }
  }

  /** Values accepted by `debugView`. */
  static debugViews = ['off', 'historyLength', 'antilagAlpha', 'acceptMask', 'planeDistance', 'objectShift']

  isSSGINode = true

  #u = Object.fromEntries(
    Object.entries(SETTINGS).map(([name, value]) => [name, uniform(value, SETTING_TYPES[name] ?? 'float')]),
  )

  // Inputs
  #beautyNode
  #depthNode
  #normalNode
  #velocityNode
  #camera

  // Camera-derived uniforms
  #cameraProjectionMatrix
  #cameraNear
  #cameraFar
  #viewZFromDepthFn
  #upsampleViewZFn

  // Whether the occlusion reaches less far than the indirect light, so far taps read the coarse depth: decided on the
  // CPU each frame and passed to the march, so the pass and its reader agree.
  #occlusionLimited

  // Sizes: the gbuffer, the internal grid, the coarse depth, the motion grid, the antilag strata (floor) and their
  // dilated weight (ceil)
  #sourceSize = new Vector2()
  #sizeDirty = true
  #resolution
  #coarseResolution
  #motionResolution
  #gradientResolution
  #antilagResolution
  #gradientFits = false

  // Noise: the current frame's, and the previous frame's for the antilag re-evaluation
  #frameIndex = null
  #curTemporalDirection
  #curNoiseSeed
  #prevTemporalDirection
  #prevNoiseSeed
  #frameCounter
  #blueNoiseTexture
  #blueNoiseTex

  // Reprojection: this frame's view into the previous one, and the unprojections of this frame, of the stored history
  // and of the motion-vector anchor
  #viewToPrevView
  #curUnprojection
  #prevUnprojection
  #anchorUnprojection
  #prevViewMatrix = new Matrix4()
  #prevProjectionMatrix = new Matrix4()
  #hasPrevCamera = false
  #lastFrameId = null
  #needsHistoryReset = false

  // The seconds a frame lasts, smoothed, and the factor from a motion squared to the newest frame's weight at that rate
  #frameSeconds = 1 / 60
  #lastTime = 0
  #motionWeight

  // Settings
  #resolutionScale = 0.5
  #denoise = true
  #atrousIterations = 5
  #atrousKernelRadius = 1
  #varianceKernelRadius = 3
  #antilag = false
  #gradientDownsample = 3
  #gradientFilterRadius = 2
  #gradientAtrousIterations = 4
  #debugView = 0

  // Per-pass state
  #atrousStepSize
  #gradientAtrousStepSize
  #marchWrite = 0
  #pingPong = 0

  // Render targets
  #prepassRT
  #coarseDepthRT
  #marchRTs
  #gradientSampleRT
  #gradientRTs
  #antilagRT
  #motionRT
  #nearbyMotionRT
  #temporalRTs
  #varianceRT
  #atrousRTs

  // Materials, keyed as in `_materialKeys`
  #materials = {}

  // Texture nodes: fixed ones and ones rebound each frame
  #viewZTex
  #normalTex
  #radianceTex
  #coarseViewZTex
  #marchTex
  #prevNoisyTex
  #prevColorTex
  #prevMomentsTex
  #prevNormalTex
  #prevOcclusionTex
  #curColorTex
  #curMomentsTex
  #curOcclusionTex
  #atrousColorTex
  #atrousVarianceTex
  #slopeTex
  #prevViewZTex
  #strataGeometryTex
  #gradientInputTex
  #filteredGradientTex
  #antilagTex
  #motionTex
  #nearbyMotionTex

  // Outputs
  #outputTextureNode
  #rawTextureNode
  #debugTextureNode

  // The renderer the passes are built for, the passes to rebuild before the next frame, and per-instance draw state
  #renderer = null
  #dirtyMaterials = []
  #quadMesh = new QuadMesh()
  #rendererState

  /**
   * @param {TextureNode} beautyNode - The lit scene, the light the march gathers.
   * @param {TextureNode} depthNode - The scene's depth texture.
   * @param {TextureNode|SampleNode} normalNode - View-space normals: a texture node, or a sample() that returns the
   *   normal at a uv.
   * @param {TextureNode} velocityNode - Motion vectors, as three's `velocity` writes them.
   * @param {Camera} camera - The scene camera.
   * @param {object} [options] - Any of the settings, e.g. `{ resolutionScale: 0.5, indirectIntensity: 4 }`.
   */
  constructor(beautyNode, depthNode, normalNode, velocityNode, camera, options = {}) {
    super('vec4')

    if (normalNode === null || normalNode === undefined) {
      throw new Error('SSGINode: normalNode is required (view-space normals, a texture node or a sample())')
    }

    this.updateBeforeType = NodeUpdateType.FRAME

    // An explicit uv: reads cloned from these skip the texture-matrix transform whatever kind of node was passed.
    this.#beautyNode = texture(beautyNode, uv())
    this.#depthNode = texture(depthNode, uv())
    this.#normalNode = normalNode.isSampleNode === true ? normalNode : texture(normalNode, uv())
    this.#velocityNode = texture(velocityNode, uv())
    this.#camera = camera

    // Rotate the per-pixel noise each frame so the accumulation integrates new samples; false freezes one pattern.
    this.animateNoise = true
    // Drop the history when the node misses a frame. three advances the frame id on every animation tick, rendered
    // or not: an app that renders on only some ticks sets this false and calls `resetHistory()` itself when the node
    // re-enters the graph.
    this.resetOnFrameGap = true

    // ---- internal uniforms ----

    this.#resolution = uniform(new Vector2(1, 1))
    this.#coarseResolution = uniform(new Vector2(1, 1))
    this.#motionResolution = uniform(new Vector2(1, 1))
    this.#gradientResolution = uniform(new Vector2(1, 1))
    this.#antilagResolution = uniform(new Vector2(1, 1))
    this.#cameraProjectionMatrix = uniform(camera.projectionMatrix)
    this.#cameraNear = reference('near', 'float', camera)
    this.#cameraFar = reference('far', 'float', camera)

    this.#curTemporalDirection = uniform(0)
    this.#curNoiseSeed = uniform(0)
    this.#prevTemporalDirection = uniform(0)
    this.#prevNoiseSeed = uniform(0)
    this.#frameCounter = uniform(0, 'uint')
    this.#blueNoiseTexture = acquireBlueNoise()
    this.#blueNoiseTex = texture(this.#blueNoiseTexture, uv())

    this.#atrousStepSize = uniform(1, 'int')
    this.#gradientAtrousStepSize = uniform(1, 'int')
    this.#occlusionLimited = uniform(0)
    this.#motionWeight = uniform(0)

    // Explicit copies, refreshed per frame: a uniform built on `camera.matrixWorldInverse` would bind by reference
    // and make "previous" alias "current".
    this.#viewToPrevView = uniform(new Matrix4())
    this.#curUnprojection = createUnprojection()
    this.#prevUnprojection = createUnprojection()
    this.#anchorUnprojection = createUnprojection()

    // ---- render targets ----

    // Prepass: R32F signed view Z, RGBA16F (normal, footprint offset of the foreground texel), and the radiance,
    // Linear (the march samples it between texels): RG11B10 where it is renderable, else RGBA16F.
    this.#prepassRT = nearestTarget({ count: 3, type: FloatType, format: RedFormat })
    this.#prepassRT.textures[0].name = 'viewZ'
    this.#prepassRT.textures[1].name = 'normal'
    this.#prepassRT.textures[2].name = 'radiance'
    for (const t of this.#prepassRT.textures.slice(1)) {
      t.type = HalfFloatType
      t.format = RGBAFormat
    }
    this.#prepassRT.textures[2].minFilter = LinearFilter
    this.#prepassRT.textures[2].magFilter = LinearFilter

    // Coarse depth: R32F, per 4×4 block of internal texels the mean signed view Z of its central 2×2 geometry texels
    // (sky only when all four are).
    this.#coarseDepthRT = nearestTarget({ type: FloatType, format: RedFormat })
    this.#coarseDepthRT.texture.name = 'SSGI.CoarseDepth'

    // The march, `(indirect.rgb, occlusion)`, cleared to alpha 1 so sky reads no occlusion. Linear for the raw output's
    // consumers; the passes read it with `.load()`. The second slot holds last frame's sample for antilag.
    this.#marchRTs = [0, 1].map((i) => {
      const rt = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType })
      rt.texture.name = `SSGI.March${i}`
      return rt
    })

    // Antilag: per stratum the sample's luminance (larger of the two, difference, stratum mean, stratum variance) and
    // the measured texel's (raw normal, signed view Z) for the filter's edge stops (32-bit: the depth stop needs view Z
    // exact); the filter's ping-pong; and the dilated weight per stratum.
    this.#gradientSampleRT = nearestTarget({ count: 2, type: HalfFloatType })
    this.#gradientSampleRT.textures[0].name = 'gradient'
    this.#gradientSampleRT.textures[1].name = 'geometry'
    this.#gradientSampleRT.textures[1].type = FloatType
    this.#gradientRTs = [0, 1].map((i) => {
      const rt = nearestTarget({ type: HalfFloatType })
      rt.texture.name = `SSGI.Gradient${i}`
      return rt
    })
    this.#antilagRT = nearestTarget({ type: FloatType, format: RedFormat })
    this.#antilagRT.texture.name = 'SSGI.Antilag'

    // Motion: R16F, the object motion per frame, as a share of the picture's shorter side. The nearby one is Linear:
    // the temporal pass reads it between cells.
    this.#motionRT = nearestTarget({ type: HalfFloatType, format: RedFormat })
    this.#motionRT.texture.name = 'SSGI.Motion'
    this.#nearbyMotionRT = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType, format: RedFormat })
    this.#nearbyMotionRT.texture.name = 'SSGI.NearbyMotion'

    this.#temporalRTs = [this.#createTemporalRT(), this.#createTemporalRT()]

    // Variance pass and à-trous ping-pong: `(indirect.rgb, occlusion)` and RG16F `(indirectVariance,
    // occlusionVariance)`, Linear: the output is upsampled from them, and the standard deviation's prefilter reads the
    // variance bilinearly. The variance pass also writes the R16F depth slope, which every iteration reads at the
    // centre, and the view Z in R32F for the next frame's motion in depth, too small for the history's half float.
    const denoiseTarget = (count) => {
      const rt = new RenderTarget(1, 1, { count, depthBuffer: false, type: HalfFloatType })
      rt.textures[0].name = 'denoised'
      rt.textures[1].name = 'variance'
      rt.textures[1].format = RGFormat
      for (const t of rt.textures) {
        t.minFilter = LinearFilter
        t.magFilter = LinearFilter
      }
      if (count === 4) {
        rt.textures[2].name = 'slope'
        rt.textures[3].name = 'viewZ'
        rt.textures[3].type = FloatType
        for (const t of rt.textures.slice(2)) {
          t.format = RedFormat
          t.minFilter = NearestFilter
          t.magFilter = NearestFilter
        }
      }
      return rt
    }
    this.#varianceRT = denoiseTarget(4)
    this.#atrousRTs = [denoiseTarget(2), denoiseTarget(2)]

    for (const key of _materialKeys) {
      const material = new NodeMaterial()
      material.name = `SSGI.${key[0].toUpperCase()}${key.slice(1)}`
      this.#materials[key] = material
    }
    this.#quadMesh.name = 'SSGI'

    // ---- texture nodes: an explicit uv keeps the texture-matrix multiply off every fetch ----

    const rtTexture = (t) => texture(t, uv())
    this.#viewZTex = rtTexture(this.#prepassRT.textures[0])
    this.#normalTex = rtTexture(this.#prepassRT.textures[1])
    this.#radianceTex = rtTexture(this.#prepassRT.textures[2])
    this.#coarseViewZTex = rtTexture(this.#coarseDepthRT.texture)
    this.#marchTex = rtTexture(this.#marchRTs[0].texture)
    this.#prevNoisyTex = rtTexture(this.#marchRTs[0].texture)
    this.#prevColorTex = rtTexture(this.#temporalRTs[0].textures[0])
    this.#prevMomentsTex = rtTexture(this.#temporalRTs[0].textures[1])
    this.#prevNormalTex = rtTexture(this.#temporalRTs[0].textures[2])
    this.#prevOcclusionTex = rtTexture(this.#temporalRTs[0].textures[3])
    this.#curColorTex = rtTexture(this.#temporalRTs[0].textures[0])
    this.#curMomentsTex = rtTexture(this.#temporalRTs[0].textures[1])
    this.#curOcclusionTex = rtTexture(this.#temporalRTs[0].textures[3])
    this.#atrousColorTex = rtTexture(this.#atrousRTs[0].textures[0])
    this.#atrousVarianceTex = rtTexture(this.#atrousRTs[0].textures[1])
    this.#slopeTex = rtTexture(this.#varianceRT.textures[2])
    this.#prevViewZTex = rtTexture(this.#varianceRT.textures[3])
    this.#strataGeometryTex = rtTexture(this.#gradientSampleRT.textures[1])
    this.#gradientInputTex = rtTexture(this.#gradientRTs[0].texture)
    this.#filteredGradientTex = rtTexture(this.#gradientRTs[0].texture)
    this.#antilagTex = rtTexture(this.#antilagRT.texture)
    this.#motionTex = rtTexture(this.#motionRT.texture)
    this.#nearbyMotionTex = rtTexture(this.#nearbyMotionRT.texture)

    this.#outputTextureNode = passTexture(this, this.#atrousRTs[0].textures[0])
    this.#rawTextureNode = passTexture(this, this.#marchRTs[0].texture)
    this.#debugTextureNode = passTexture(this, this.#temporalRTs[0].textures[3])

    for (const key of Object.keys(options)) {
      if (!OPTIONS.includes(key) && !(key in SETTINGS)) console.warn(`SSGINode: unknown option '${key}'`)
    }
    for (const key of Object.keys(SETTINGS)) {
      if (options[key] !== undefined) this[key] = options[key]
    }
    for (const key of OPTIONS) {
      if (options[key] !== undefined) this[key] = options[key]
    }
  }

  // Temporal targets: `output` (indirect.rgb, history length, negative where motion shortened it), `moments`
  // (luminance m1, m2, occlusion m1, m2), `prevNormal` (normal.rgb, signed view Z · _historyZScale; zero on sky) and
  // `occlusion`: R32F occlusion, or RGBA16F (debug.rgb, occlusion) while a debug view is on. Read with `.load()`. The
  // occlusion is 32-bit because the running average re-stores it every frame: a GPU that truncates on store (Apple's)
  // would bias a 16-bit history by −ulp / (2·minColorAlpha), about −0.005.
  #createTemporalRT() {
    const rt = nearestTarget({ count: 4, type: HalfFloatType })
    rt.textures[0].name = 'output'
    rt.textures[1].name = 'moments'
    rt.textures[2].name = 'prevNormal'
    rt.textures[3].name = 'occlusion'
    if (this.#debugView === 0) {
      rt.textures[3].format = RedFormat
      rt.textures[3].type = FloatType
    }
    return rt
  }

  // The occlusion of a texel read from the temporal `occlusion` attachment.
  #occlusionOf(texel) {
    return this.#debugView === 0 ? texel.r : texel.a
  }

  /** The camera the node was built for. */
  get camera() {
    return this.#camera
  }

  /**
   * `(indirect.rgb, occlusion)` at the internal resolution, Linear: denoised, or the raw single-frame buffer while
   * `denoise` is false. Upsample it with `bilateralUpsample()`.
   */
  getTextureNode() {
    return this.#outputTextureNode
  }

  /** The raw single-frame march, `(indirect.rgb, occlusion)`, at the internal resolution. */
  getRawTextureNode() {
    return this.#rawTextureNode
  }

  /**
   * The view `debugView` selects, in `.rgb`, at the internal resolution; read it with `.load()` and display it raw.
   * While `debugView` is 'off' it holds the R32F occlusion, not a view. It is written only while `denoise` is on:
   * turning `denoise` off frees the denoiser's targets. Switching between 'off' and a view changes the texture's
   * format, so rebuild a material that reads it after the switch.
   *   - `historyLength`: red at the history length / `historyLengthThreshold` (three times that where motion
   *     shortened it) while below it (the spatial fallback's range), grey at the history length / `maxHistoryLength`
   *     above it.
   *   - `antilagAlpha`: the antilag reset weight (0 without antilag).
   *   - `acceptMask`: accepted share of the bilinear footprint, green = kept, red = rejected.
   *   - `planeDistance`: plane distance over its tolerance (≥ 1 = rejected).
   *   - `objectShift`: distance between the motion vector's anchor and where the camera delta puts the point, in
   *     internal texels (white ≥ 1). Black on static geometry; anything else there means the motion vectors and the
   *     camera disagree.
   */
  getDebugTextureNode() {
    return this.#debugTextureNode
  }

  /** Drops the accumulated history on the next frame, e.g. for a camera cut. */
  resetHistory() {
    this.#needsHistoryReset = true
  }

  // ---- settings ----

  /** Internal resolution relative to the gbuffer (the depth texture), `floor(gbuffer × scale)`, 1/32–1. */
  get resolutionScale() {
    return this.#resolutionScale
  }
  set resolutionScale(v) {
    if (v === this.#resolutionScale) return
    if (!(Number.isFinite(v) && v >= 1 / 32 && v <= 1)) return warnUnsupported('resolutionScale', v, 'a number 1/32–1')
    this.#resolutionScale = v
    this.#sizeDirty = true
  }

  /**
   * false: only the prepass, the coarse depth and the march run, `getTextureNode()` holds the raw buffer, and the
   * denoiser's targets are freed. Turning it back on resets history.
   */
  get denoise() {
    return this.#denoise
  }
  set denoise(v) {
    if (typeof v !== 'boolean') return warnUnsupported('denoise', v, 'a boolean')
    if (v === this.#denoise) return
    this.#denoise = v
    if (v) this.#needsHistoryReset = true
    else for (const rt of [...this.#temporalRTs, this.#varianceRT, ...this.#atrousRTs]) rt.dispose()
  }

  /** À-trous iterations, 0–16; the step doubles each iteration. */
  get atrousIterations() {
    return this.#atrousIterations
  }
  set atrousIterations(v) {
    if (!(Number.isInteger(v) && v >= 0 && v <= 16)) return warnUnsupported('atrousIterations', v, 'an integer 0–16')
    this.#atrousIterations = v
  }

  /** Antilag gradient à-trous iterations, 0–16. */
  get gradientAtrousIterations() {
    return this.#gradientAtrousIterations
  }
  set gradientAtrousIterations(v) {
    if (!(Number.isInteger(v) && v >= 0 && v <= 16)) {
      return warnUnsupported('gradientAtrousIterations', v, 'an integer 0–16')
    }
    this.#gradientAtrousIterations = v
  }

  // The settings below are unrolled into their shaders: each queues its passes for a rebuild before the next frame.

  /** À-trous kernel radius, 1 (3×3) or 2 (5×5). */
  get atrousKernelRadius() {
    return this.#atrousKernelRadius
  }
  set atrousKernelRadius(r) {
    if (r === this.#atrousKernelRadius) return
    if (r !== 1 && r !== 2) return warnUnsupported('atrousKernelRadius', r, '1 or 2')
    this.#atrousKernelRadius = r
    this.#invalidate('atrous')
  }

  /** Radius of the variance pass's spatial fallback kernel. */
  get varianceKernelRadius() {
    return this.#varianceKernelRadius
  }
  set varianceKernelRadius(r) {
    if (r === this.#varianceKernelRadius) return
    if (!(Number.isInteger(r) && r >= 1)) return warnUnsupported('varianceKernelRadius', r, 'an integer ≥ 1')
    this.#varianceKernelRadius = r
    this.#invalidate('variance')
  }

  /**
   * Adaptive antilag: the march re-run per stratum with last frame's noise detects lighting changes and shortens the
   * history there. Off by default: the screen-space re-evaluation also fires under camera motion over static
   * lighting. Builds or drops the antilag passes and their targets.
   */
  get antilag() {
    return this.#antilag
  }
  set antilag(v) {
    if (typeof v !== 'boolean') return warnUnsupported('antilag', v, 'a boolean')
    if (v === this.#antilag) return
    this.#antilag = v
    this.#marchWrite = 0
    if (v) {
      this.#resizeAntilag()
      this.#invalidate(..._antilagKeys)
    } else {
      this.#marchRTs[1].dispose()
      this.#gradientSampleRT.dispose()
      for (const rt of this.#gradientRTs) rt.dispose()
      this.#antilagRT.dispose()
    }
    this.#invalidate('temporal')
  }

  /** Antilag stratum size D: one re-evaluation per D×D internal texels. */
  get gradientDownsample() {
    return this.#gradientDownsample
  }
  set gradientDownsample(v) {
    if (v === this.#gradientDownsample) return
    if (!(Number.isInteger(v) && v >= 1)) return warnUnsupported('gradientDownsample', v, 'an integer ≥ 1')
    this.#gradientDownsample = v
    this.#resizeAntilag()
    this.#invalidate(..._antilagKeys, 'temporal')
  }

  /** Radius, in strata, of the max-dilation of the antilag weight. */
  get gradientFilterRadius() {
    return this.#gradientFilterRadius
  }
  set gradientFilterRadius(v) {
    if (v === this.#gradientFilterRadius) return
    if (!(Number.isInteger(v) && v >= 0)) return warnUnsupported('gradientFilterRadius', v, 'an integer ≥ 0')
    this.#gradientFilterRadius = v
    this.#invalidate('antilagDilate')
  }

  /** One of `debugViews`, shown by `getDebugTextureNode()`. Switching a view on or off resets history. */
  get debugView() {
    return SSGINode.debugViews[this.#debugView]
  }
  set debugView(name) {
    const index = SSGINode.debugViews.indexOf(name)
    if (index === -1) {
      console.warn(`SSGINode: unknown debugView '${name}', expected one of ${SSGINode.debugViews}`)
      return
    }
    if (index === this.#debugView) return
    const toggled = (index === 0) !== (this.#debugView === 0)
    this.#debugView = index
    this.#invalidate('temporal')
    if (toggled) {
      // the occlusion attachment changes format, and the passes reading it its channel
      for (const rt of this.#temporalRTs) rt.dispose()
      this.#temporalRTs = [this.#createTemporalRT(), this.#createTemporalRT()]
      const { x, y } = this.#resolution.value
      for (const rt of this.#temporalRTs) rt.setSize(x, y)
      // the target the next frame writes: a reader built before that frame gets the new format
      this.#debugTextureNode.value = this.#temporalRTs[1 - this.#pingPong].textures[3]
      this.#needsHistoryReset = true
      this.#invalidate('variance')
    }
  }

  #invalidate(...keys) {
    for (const key of keys) {
      if (this.#dirtyMaterials.includes(key) === false) this.#dirtyMaterials.push(key)
    }
  }

  // ---- sizing ----

  #setSize(width, height) {
    this.#sourceSize.set(width, height)
    const iw = Math.max(1, Math.floor(width * this.#resolutionScale))
    const ih = Math.max(1, Math.floor(height * this.#resolutionScale))
    this.#resolution.value.set(iw, ih)
    this.#prepassRT.setSize(iw, ih)
    const cw = Math.ceil(iw / _coarseBlock)
    const ch = Math.ceil(ih / _coarseBlock)
    this.#coarseResolution.value.set(cw, ch)
    this.#coarseDepthRT.setSize(cw, ch)
    const [mw, mh] = [iw, ih].map((side) => Math.max(1, Math.round((_motionCells * side) / Math.max(iw, ih))))
    this.#motionResolution.value.set(mw, mh)
    this.#motionRT.setSize(mw, mh)
    this.#nearbyMotionRT.setSize(mw, mh)
    this.#marchRTs[0].setSize(iw, ih)
    for (const rt of this.#temporalRTs) rt.setSize(iw, ih)
    this.#varianceRT.setSize(iw, ih)
    for (const rt of this.#atrousRTs) rt.setSize(iw, ih)
    this.#resizeAntilag()
  }

  // The gradient strata cover whole D×D blocks (floor); the dilated weight covers every texel (ceil), its last
  // column and row taking the last stratum's window.
  #resizeAntilag() {
    const { x: iw, y: ih } = this.#resolution.value
    const D = this.#gradientDownsample
    this.#gradientFits = iw >= D && ih >= D
    const gw = Math.max(1, Math.floor(iw / D))
    const gh = Math.max(1, Math.floor(ih / D))
    const aw = Math.ceil(iw / D)
    const ah = Math.ceil(ih / D)
    this.#gradientResolution.value.set(gw, gh)
    this.#antilagResolution.value.set(aw, ah)
    if (this.#antilag === false) return
    this.#marchRTs[1].setSize(iw, ih)
    this.#gradientSampleRT.setSize(gw, gh)
    for (const rt of this.#gradientRTs) rt.setSize(gw, gh)
    this.#antilagRT.setSize(aw, ah)
  }

  // From the gbuffer (the depth texture), or the drawing buffer before the gbuffer has its size.
  #updateSize(renderer) {
    const image = this.#depthNode.value?.image
    let width = image?.width ?? 0
    let height = image?.height ?? 0
    if (width * height <= 1) {
      renderer.getDrawingBufferSize(_size)
      width = _size.width
      height = _size.height
    }
    if (this.#sizeDirty || width !== this.#sourceSize.x || height !== this.#sourceSize.y) {
      this.#sizeDirty = false
      this.#setSize(width, height)
      this.#needsHistoryReset = true
    }
  }

  // ---- frame ----

  updateBefore(frame) {
    const { renderer } = frame
    const quad = this.#quadMesh
    const materials = this.#materials

    this.#rebuildMaterials()
    setUnprojection(this.#curUnprojection, this.#camera.projectionMatrix)
    this.#updateSize(renderer)
    this.#updateNoise(frame)
    this.#updateMotionWeight(frame)

    // History from before a gap is older than the one-frame motion vectors.
    const frameGap = this.#lastFrameId === null || frame.frameId !== this.#lastFrameId + 1
    if (frameGap && this.resetOnFrameGap === true) this.#needsHistoryReset = true
    this.#lastFrameId = frame.frameId

    this.#rendererState = RendererUtils.resetRendererState(renderer, this.#rendererState)
    // The march discards sky texels, which keep the clear: no indirect light, no occlusion.
    const autoClearColor = renderer.autoClearColor
    renderer.autoClearColor = true

    quad.material = materials.prepass
    renderer.setRenderTarget(this.#prepassRT)
    quad.render(renderer)

    if (this.#updateOcclusionLimited()) {
      quad.material = materials.coarseDepth
      renderer.setRenderTarget(this.#coarseDepthRT)
      quad.render(renderer)
    }

    // With antilag the march alternates slots, so last frame's sample stays readable.
    const marchRead = this.#marchWrite
    const marchWrite = this.#antilag ? 1 - marchRead : 0
    this.#marchWrite = marchWrite
    const marchTexture = this.#marchRTs[marchWrite].texture
    this.#marchTex.value = marchTexture
    this.#prevNoisyTex.value = this.#marchRTs[marchRead].texture
    this.#rawTextureNode.value = marchTexture

    quad.material = materials.march
    renderer.setClearColor(0x000000, 1)
    renderer.setRenderTarget(this.#marchRTs[marchWrite])
    quad.render(renderer)
    renderer.setClearColor(0x000000, 0)

    if (this.#denoise === false) {
      this.#outputTextureNode.value = marchTexture
      renderer.autoClearColor = autoClearColor
      RendererUtils.restoreRendererState(renderer, this.#rendererState)
      return
    }

    const readIdx = this.#pingPong
    const writeIdx = 1 - readIdx
    const history = this.#temporalRTs[readIdx]
    const current = this.#temporalRTs[writeIdx]

    if (this.#needsHistoryReset) {
      // Cleared history has history length 0 in output.a; the other attachments clear to (0, 0, 0, 1), so taps are
      // rejected by the history length and the zero normal.
      this.#needsHistoryReset = false
      this.#hasPrevCamera = false
      renderer.setRenderTarget(history)
      renderer.clear()
    }

    if (this.#antilag) {
      if (this.#gradientFits) {
        quad.material = materials.gradientSample
        renderer.setRenderTarget(this.#gradientSampleRT)
        quad.render(renderer)

        let source = this.#gradientSampleRT.textures[0]
        let write = 0
        for (let iter = 0; iter < this.#gradientAtrousIterations; iter++) {
          this.#gradientAtrousStepSize.value = 1 << iter
          this.#gradientInputTex.value = source
          quad.material = materials.atrousGradient
          renderer.setRenderTarget(this.#gradientRTs[write])
          quad.render(renderer)
          source = this.#gradientRTs[write].texture
          write = 1 - write
        }
        this.#filteredGradientTex.value = source

        quad.material = materials.antilagDilate
        renderer.setRenderTarget(this.#antilagRT)
        quad.render(renderer)
      } else {
        // the internal grid is smaller than one stratum: no antilag
        renderer.setRenderTarget(this.#antilagRT)
        renderer.clear()
      }
    }

    // After the passes above drew this frame's gbuffer: rendering it brings `camera.matrixWorld` up to date.
    this.#updateReprojection()

    this.#prevColorTex.value = history.textures[0]
    this.#prevMomentsTex.value = history.textures[1]
    this.#prevNormalTex.value = history.textures[2]
    this.#prevOcclusionTex.value = history.textures[3]

    if (this.motionResponse.value > 0) {
      quad.material = materials.motion
      renderer.setRenderTarget(this.#motionRT)
      quad.render(renderer)
      quad.material = materials.nearbyMotion
      renderer.setRenderTarget(this.#nearbyMotionRT)
      quad.render(renderer)
    }

    quad.material = materials.temporal
    renderer.setRenderTarget(current)
    quad.render(renderer)

    this.#curColorTex.value = current.textures[0]
    this.#curMomentsTex.value = current.textures[1]
    this.#curOcclusionTex.value = current.textures[3]
    quad.material = materials.variance
    renderer.setRenderTarget(this.#varianceRT)
    quad.render(renderer)

    let source = this.#varianceRT
    let write = 0
    for (let iter = 0; iter < this.#atrousIterations; iter++) {
      this.#atrousStepSize.value = 1 << iter
      this.#atrousColorTex.value = source.textures[0]
      this.#atrousVarianceTex.value = source.textures[1]
      quad.material = materials.atrous
      renderer.setRenderTarget(this.#atrousRTs[write])
      quad.render(renderer)
      source = this.#atrousRTs[write]
      write = 1 - write
    }

    this.#outputTextureNode.value = source.textures[0]
    this.#debugTextureNode.value = current.textures[3]
    this.#pingPong = writeIdx

    renderer.autoClearColor = autoClearColor
    RendererUtils.restoreRendererState(renderer, this.#rendererState)
  }

  // Whether the occlusion reaches less far than the indirect light, as the march's per-channel gates decide it
  // (radius 0 compares false): only then can a tap read the coarse depth.
  #updateOcclusionLimited() {
    const radius = this.radius.value
    const occlusion = this.occlusionRadius.value > 0 ? this.occlusionRadius.value : radius
    const indirect = this.indirectRadius.value > 0 ? this.indirectRadius.value : radius
    const limited = occlusion < 0.999 * indirect
    this.#occlusionLimited.value = limited ? 1 : 0
    return limited
  }

  // A frame counter of this node's own, so a loop that skips ticks still walks every rotation; it starts at the
  // frame id, which keeps two nodes driven together in phase.
  #updateNoise(frame) {
    this.#frameIndex = this.#frameIndex === null ? frame.frameId : this.#frameIndex + 1
    const n = this.#frameIndex

    this.#prevTemporalDirection.value = this.#curTemporalDirection.value
    this.#prevNoiseSeed.value = this.#curNoiseSeed.value
    if (this.animateNoise === true) {
      this.#curTemporalDirection.value = _temporalRotations[n % 6] / 360
      const seed = n * _goldenRatio
      this.#curNoiseSeed.value = seed - Math.floor(seed)
    } else {
      this.#curTemporalDirection.value = 1
      this.#curNoiseSeed.value = 0
    }
    this.#frameCounter.value = n >>> 0
  }

  // The history's length follows the speed, whatever the frame rate. Smoothed, as the clock is read at less even times
  // than frames are shown at, and bounded against pauses.
  #updateMotionWeight(frame) {
    const seconds = Math.min(Math.max(frame.time - this.#lastTime, 1 / 240), 1 / 20)
    this.#lastTime = frame.time
    this.#frameSeconds += (seconds - this.#frameSeconds) / 10
    this.#motionWeight.value = 1 / (_motionSpeed ** 2 * _motionHistory * this.#frameSeconds)
  }

  // The camera for the plane-distance test. The projection keeps any view-offset jitter: it is the one this
  // frame's gbuffer, and so next frame's history, was rasterised with.
  #updateReprojection() {
    const camera = this.#camera
    if (this.#hasPrevCamera === false) {
      this.#prevViewMatrix.copy(camera.matrixWorldInverse)
      this.#prevProjectionMatrix.copy(camera.projectionMatrix)
      this.#hasPrevCamera = true
    }
    this.#viewToPrevView.value.multiplyMatrices(this.#prevViewMatrix, camera.matrixWorld)
    setUnprojection(this.#prevUnprojection, this.#prevProjectionMatrix)
    setUnprojection(this.#anchorUnprojection, camera.projectionMatrix, this.#prevProjectionMatrix)
    this.#prevViewMatrix.copy(camera.matrixWorldInverse)
    this.#prevProjectionMatrix.copy(camera.projectionMatrix)
  }

  // ---- building ----

  // Queues every pass for the first updateBefore of a new renderer, so the pass graphs are built outside the
  // consumer's builder and stack; the setters queue rebuilds the same way, which assign fresh fragment nodes (new ids,
  // so new programs).
  setup(builder) {
    const { renderer } = builder
    if (this.#renderer !== renderer) {
      this.#renderer = renderer
      this.#setRadianceFormat(renderer.hasFeature('rg11b10ufloat-renderable'))
      this.#invalidate(..._materialKeys)
    }
    // The inputs as children: their producers (the scene pass) update before this node.
    const properties = builder.getNodeProperties(this)
    properties.beautyNode = this.#beautyNode
    properties.depthNode = this.#depthNode
    properties.normalNode = this.#normalNode
    properties.velocityNode = this.#velocityNode
    return this.#outputTextureNode
  }

  // RG11B10 radiance halves the bytes the march's scattered light taps fetch.
  #setRadianceFormat(packed) {
    const t = this.#prepassRT.textures[2]
    const [format, type] = packed ? [RGBFormat, UnsignedInt101111Type] : [RGBAFormat, HalfFloatType]
    if (t.format === format && t.type === type) return
    t.format = format
    t.type = type
    this.#prepassRT.dispose()
  }

  #rebuildMaterials() {
    if (this.#dirtyMaterials.length === 0 || this.#renderer === null) return
    this.#buildMaterials(this.#dirtyMaterials)
    this.#dirtyMaterials.length = 0
  }

  #buildMaterials(keys) {
    const renderer = this.#renderer
    const builders = {
      prepass: () => this.#buildPrepass(renderer),
      coarseDepth: () => this.#buildCoarseDepthPass(),
      march: () => this.#buildMarchPass(),
      gradientSample: () => this.#buildGradientSamplePass(),
      atrousGradient: () => this.#buildAtrousGradientPass(),
      antilagDilate: () => this.#buildAntilagDilatePass(),
      motion: () => this.#buildMotionPass(),
      nearbyMotion: () => this.#buildNearbyMotionPass(),
      temporal: () => this.#buildTemporalPass(),
      variance: () => this.#buildVariancePass(),
      atrous: () => this.#buildAtrousPass(),
    }
    for (const key of keys) {
      if (this.#antilag === false && _antilagKeys.includes(key)) continue
      const material = this.#materials[key]
      material.fragmentNode = builders[key]()
      material.needsUpdate = true
    }
  }

  // ---- shared helpers ----

  #texelUV(texel) {
    return vec2(texel).add(0.5).div(this.#resolution)
  }

  // View-space position of screen `uvS` at signed distance `distance` (−viewZ) along the view axis. Screen uvs are
  // y-down, normalized device coordinates y-up.
  #viewPosition(uvS, distance, unprojection) {
    const { scale, offset, isPerspective } = unprojection
    const ndc = vec2(uvS.x, uvS.y.oneMinus()).mul(2).sub(1)
    return vec3(
      ndc
        .mul(scale)
        .add(offset)
        .mul(mix(float(1), distance, isPerspective)),
      distance.negate(),
    )
  }

  // View-space height of one internal texel at distance `viewZ` (|viewZ|).
  #texelFootprint(viewZ) {
    const { scale, isPerspective } = this.#curUnprojection
    return mix(float(1), viewZ, isPerspective).mul(scale.y.mul(2).div(this.#resolution.y))
  }

  // View-space length of the picture's shorter side at distance `viewZ` (|viewZ|).
  #pictureSize(viewZ) {
    return this.#texelFootprint(viewZ).mul(min(this.#resolution.x, this.#resolution.y))
  }

  // The gbuffer footprint of internal texel `texel`: texels [floor(x·G), ceil((x + 1)·G) − 1] per axis, with G =
  // gbuffer / internal size. Integer maths: a fast-math float ratio of 2 can come out as 1.9999999.
  #footprint(texel) {
    const gbufferSize = ivec2(this.#depthNode.size(int(0)))
    const internalSize = ivec2(this.#resolution)
    const start = texel.mul(gbufferSize).div(internalSize)
    const end = texel.add(ivec2(1)).mul(gbufferSize).add(internalSize).sub(ivec2(1)).div(internalSize)
    // the widest footprint, a uniform loop bound: G at an integer ratio, floor(G) + 2 otherwise
    const span = gbufferSize.div(internalSize).add(min(gbufferSize.mod(internalSize), ivec2(1)).mul(ivec2(2)))
    return { gbufferSize, internalSize, start, end, span }
  }

  // The texel of `textureNode` that a nearest read at the centre of gbuffer texel `texel` returns, whatever its size.
  #gbufferTexelIn(textureNode, texel, gbufferSize) {
    const size = vec2(textureNode.size(int(0)))
    return ivec2(vec2(texel).add(0.5).div(vec2(gbufferSize)).mul(size))
  }

  // The normal at gbuffer texel `texel`: a texel load from a texture, or a sample() called at the texel's centre.
  #gbufferNormal(texel, gbufferSize) {
    const normalNode = this.#normalNode
    if (normalNode.isSampleNode === true) return normalNode.sample(vec2(texel).add(0.5).div(vec2(gbufferSize))).rgb
    return normalNode.load(this.#gbufferTexelIn(normalNode, texel, gbufferSize)).rgb
  }

  // The view-Z slope at a texel for the depth edge stops: per axis the smaller one-sided difference to a neighbour
  // (the other side when one is unusable, 0 when both are), the larger of the two axes. Unlike a quad derivative it
  // never spans a silhouette. `neighbour(dx, dy)` returns `{ z, ok }`.
  #oneSidedSlope(centerZ, neighbour) {
    const axis = (dx, dy) => {
      const a = neighbour(dx, dy)
      const b = neighbour(-dx, -dy)
      const da = a.ok.select(abs(a.z.sub(centerZ)), float(_noSlope))
      const db = b.ok.select(abs(b.z.sub(centerZ)), float(_noSlope))
      const d = min(da, db).toVar()
      return d.lessThan(_noSlope).select(d, float(0))
    }
    return max(axis(1, 0), axis(0, 1))
  }

  // Motion of internal texel `texel`, fetched at the gbuffer texel that won its prepass (`code` = its footprint
  // offset, di + span.x · dj), so depth, normal and motion describe one surface.
  #loadMotion(texel, code) {
    const { gbufferSize, start, span } = this.#footprint(texel)
    const c = int(code)
    const winner = start.add(ivec2(c.mod(span.x), c.div(span.x)))
    return this.#velocityNode.load(this.#gbufferTexelIn(this.#velocityNode, winner, gbufferSize)).xy
  }

  // Where the point at `uvN` and signed view Z `viewZ` was last frame. The anchor, in the previous view, is where the
  // motion vector says, at the depth the camera delta predicts: where the camera delta puts static geometry; for a
  // moving object only its motion in depth is unaccounted for. `objectShift` is how far apart the two are.
  #reproject(uvN, viewZ, motion) {
    const historyUV = uvN.sub(motion.mul(vec2(0.5, -0.5))).toVar()
    const viewPos = this.#viewPosition(uvN, viewZ.negate(), this.#curUnprojection)
    const prevPos = this.#viewToPrevView.mul(vec4(viewPos, 1)).xyz.toVar()
    const anchor = this.#viewPosition(historyUV, prevPos.z.negate(), this.#anchorUnprojection).toVar()
    const objectShift = anchor.xy.sub(prevPos.xy).length().toVar()
    return { historyUV, anchor, objectShift }
  }

  // The history length under which the variance pass filters a pixel spatially: longer where motion shortened the
  // history, but one the history can reach.
  #fallbackLength(shortened) {
    const { historyLengthThreshold: threshold, maxHistoryLength } = this
    return shortened.select(max(threshold, min(threshold.mul(_motionFallback), maxHistoryLength)), threshold)
  }

  // Signed view Z of a raw depth sample for whichever renderer builds it. A log depth buffer holds log depth for a
  // perspective camera only (three writes linear depth for any other), decoded through near/far. Otherwise, with
  // the projection's z and w rows `zClip = zScale·z + zOffset`, `wClip = wScale·z + wOffset`: `z = (zOffset −
  // ndcZ·wOffset) / (ndcZ·wScale − zScale)`, for perspective and orthographic alike. Reversed depth uses a [0, 1]
  // device depth on every backend.
  #viewZFromDepth(depth) {
    if (this.#viewZFromDepthFn === undefined) {
      // `element(column).element(row)`
      const P = this.#cameraProjectionMatrix
      const zScale = P.element(2).element(2)
      const zOffset = P.element(3).element(2)
      const wScale = P.element(2).element(3)
      const wOffset = P.element(3).element(3)
      this.#viewZFromDepthFn = Fn(([d], builder) => {
        const { coordinateSystem, logarithmicDepthBuffer, reversedDepthBuffer } = builder.renderer
        if (logarithmicDepthBuffer === true && this.#camera.isPerspectiveCamera === true) {
          return logarithmicDepthToViewZ(d, this.#cameraNear, this.#cameraFar)
        }
        const ndcZ = coordinateSystem === WebGPUCoordinateSystem || reversedDepthBuffer === true ? d : d.mul(2).sub(1)
        return zOffset.sub(ndcZ.mul(wOffset)).div(ndcZ.mul(wScale).sub(zScale))
      })
    }
    return this.#viewZFromDepthFn(depth)
  }

  // ---- prepass: the foreground gbuffer texel of each internal texel's footprint ----

  #buildPrepass(renderer) {
    const reversed = renderer.reversedDepthBuffer === true
    const packed = this.#prepassRT.textures[2].type === UnsignedInt101111Type
    // RG11B10 keeps 6-bit mantissas (5 for blue) and a GPU may truncate on store: round to the nearest stored value
    const toFloat11 = (v, bits) => {
      const ulp = exp2(floor(log2(max(v, float(1e-30)))).sub(bits))
      return round(v.div(ulp)).mul(ulp)
    }
    // strict, column-major: the first of equal depths wins
    const isForeground = reversed ? (a, b) => a.greaterThan(b) : (a, b) => a.lessThan(b)
    const prepassStruct = struct({ viewZ: 'vec4', normal: 'vec4', radiance: 'vec4' })

    const prepass = Fn(() => {
      const uvN = uv()
      const texel = ivec2(uvN.mul(this.#resolution)).toVar()
      const footprint = this.#footprint(texel)
      const { gbufferSize, internalSize } = footprint
      const first = footprint.start.toVar()
      const last = footprint.end.toVar()
      const span = footprint.span.toVar()

      const winnerDepth = this.#depthNode.load(first).r.toVar()
      const winnerOffset = ivec2(0).toVar()
      Loop({ start: int(0), end: span.x, type: 'int', condition: '<' }, ({ i }) => {
        Loop({ start: int(0), end: span.y, type: 'int', condition: '<', name: 'j' }, ({ j }) => {
          const p = first.add(ivec2(i, j)).toVar()
          If(p.x.lessThan(last.x).and(p.y.lessThan(last.y)), () => {
            const d = this.#depthNode.load(p).r.toVar()
            If(isForeground(d, winnerDepth), () => {
              winnerDepth.assign(d)
              winnerOffset.assign(ivec2(i, j))
            })
          })
        })
      })

      const sky = isSkyDepth(winnerDepth, reversed).toVar()
      const winner = first.add(winnerOffset)
      const normal = this.#gbufferNormal(winner, gbufferSize)
      // exact in a half float while span.x · span.y ≤ 2048; -1 marks sky, whatever normal the background left there
      const code = sky.select(float(-1), float(winnerOffset.x.add(winnerOffset.y.mul(span.x))))
      const viewZ = sky.select(float(SKY_VIEW_Z), this.#viewZFromDepth(winnerDepth))

      // The beauty averaged over the footprint: N × N bilinear taps spread across it, N = round(G / 2) per axis. One
      // tap at the texel centre while G < 3, the footprint's 2×2 average at scale 0.5.
      const radiance = texture(this.#beautyNode, uvN, 0).rgb.toVar()
      const taps = gbufferSize.add(internalSize).div(internalSize.mul(2)).toVar()
      If(taps.x.greaterThan(1).or(taps.y.greaterThan(1)), () => {
        const sum = vec3(0).toVar()
        Loop({ start: int(0), end: taps.x, type: 'int', condition: '<' }, ({ i }) => {
          Loop({ start: int(0), end: taps.y, type: 'int', condition: '<', name: 'j' }, ({ j }) => {
            const offset = vec2(ivec2(i, j)).add(0.5).div(vec2(taps)).sub(0.5).div(this.#resolution)
            sum.addAssign(texture(this.#beautyNode, uvN.add(offset), 0).rgb)
          })
        })
        radiance.assign(sum.div(float(taps.x.mul(taps.y))))
      })
      const stored = packed
        ? vec3(toFloat11(radiance.r, 6), toFloat11(radiance.g, 6), toFloat11(radiance.b, 5))
        : radiance
      return prepassStruct(vec4(viewZ, 0, 0, 0), vec4(normal, code), vec4(stored, 1))
    })

    const result = prepass().toVar()
    return mrt({ viewZ: result.get('viewZ'), normal: result.get('normal'), radiance: result.get('radiance') })
  }

  // Per 4×4 block, the mean view Z of its central 2×2 geometry texels, sky only when all four are. A far tap lands
  // anywhere in the block and is unprojected at its own uv: the block's middle keeps it near the surface, where the
  // block's foreground would raise its horizon. An occluder thinner than about 2 internal texels can vanish for
  // these taps.
  #buildCoarseDepthPass() {
    const coarse = Fn(() => {
      const first = ivec2(uv().mul(this.#coarseResolution)).mul(int(_coarseBlock)).toVar()
      const last = ivec2(this.#resolution).sub(ivec2(1)).toVar()
      const sum = float(0).toVar()
      const count = float(0).toVar()
      for (const [i, j] of [
        [1, 1],
        [2, 1],
        [1, 2],
        [2, 2],
      ]) {
        const z = this.#viewZTex.load(min(first.add(ivec2(i, j)), last)).r.toVar()
        If(isSky(z).not(), () => {
          sum.addAssign(z)
          count.addAssign(1)
        })
      }
      return vec4(count.greaterThan(0).select(sum.div(max(count, 1)), float(SKY_VIEW_Z)), 0, 0, 1)
    })
    return coarse()
  }

  // ---- the march ----

  // Radiance the march gathers at `uvS`, from the internal-resolution copy: a smaller stream for scattered taps.
  #sampleRadiance(uvS) {
    return this.#radianceTex.sample(uvS).level(0).rgb
  }

  // Emits the march into the current Fn and returns vec4(indirect, occlusion) at internal texel `texel` (screen
  // `evalUV`), with the noise of tile texel `noiseTexel` and the given per-frame rotation and seed. `discardSky`
  // discards sky texels; otherwise the caller has excluded them.
  #gather({ evalUV, texel, noiseTexel, temporalDirection, noiseSeed, discardSky }) {
    const MAX_RAY = uint(32)
    const res = this.#resolution
    const cur = this.#curUnprojection

    const viewZ = this.#viewZTex.load(texel).r.toVar()
    // A discard, not a branch: Apple GPUs retire fully discarded quads early, so sky skips the march.
    if (discardSky) isSky(viewZ).discard()

    const viewPosition = this.#viewPosition(evalUV, viewZ.negate(), cur).toVar()
    const viewNormal = this.#normalTex.load(texel).rgb.normalize().toVar()
    // Toward the eye: −P under a perspective projection, +z under an orthographic one.
    const viewDir = cur.isPerspective
      .greaterThan(0.5)
      .select(normalize(viewPosition.negate()), vec3(0, 0, 1))
      .toVar()

    // Two independent tiles in one read, rotated per frame.
    const noise = this.#blueNoiseTex.load(noiseTexel.bitAnd(ivec2(_blueNoiseSize - 1))).rg.toVar()
    const noiseDirection = fract(noise.r.add(noiseSeed)).toVar()
    const initialRayStep = fract(noise.g.add(noiseSeed)).toVar()

    const ROTATION_COUNT = max(this.sliceCount, uint(1)).toConst()
    const STEP_COUNT = this.stepCount.toConst()
    const DISTRIBUTION_POWER = this.sampleDistributionPower.toConst()
    const THICKNESS = this.thickness.toConst()
    const BACKFACE_LIGHTING = this.backfaceLighting.toConst()
    const EPSILON = float(1e-6).toConst()
    const OCCLUSION_INTENSITY = this.occlusionIntensity
    const INDIRECT_INTENSITY = this.indirectIntensity
    // Effective per-channel radii (0 = follow `radius`); the march covers the larger.
    const OCCLUSION_RADIUS = this.occlusionRadius.greaterThan(0).select(this.occlusionRadius, this.radius).toConst()
    const INDIRECT_RADIUS = this.indirectRadius.greaterThan(0).select(this.indirectRadius, this.radius).toConst()
    const RADIUS = max(OCCLUSION_RADIUS, INDIRECT_RADIUS).toConst()

    const stepRadius = RADIUS.mul(res.x.div(2)).div(float(16)).div(float(STEP_COUNT).add(1)).toConst()
    const radiusVS = max(1, float(STEP_COUNT.sub(1)))
      .mul(stepRadius)
      .toConst()
    // Per-channel reach in the march's offset space; a channel at the march radius is never gated. Whether the
    // occlusion is gated comes from the CPU, which also decides whether the coarse depth is drawn.
    const occlusionShare = OCCLUSION_RADIUS.div(RADIUS).toConst()
    const indirectShare = INDIRECT_RADIUS.div(RADIUS).toConst()
    const occlusionOffsetLimit = this.#occlusionLimited
      .greaterThan(0.5)
      .select(radiusVS.mul(occlusionShare), float(1e9))
      .toConst()
    const indirectOffsetLimit = indirectShare.lessThan(0.999).select(radiusVS.mul(indirectShare), float(1e9)).toConst()
    // Beyond the occlusion's reach a tap only gathers light, so its depth may come from the coarse level; the occlusion
    // is unchanged.
    const coarseOffset = max(this.coarseDepthDistance, occlusionOffsetLimit).toConst()

    const globalOccludedBitfield = uint(0).toVar()
    // The bitfield up to the occlusion's reach, so the occlusion can reach less far than the indirect light.
    const occlusionBitfield = uint(0).toVar()
    const occlusion = float(0).toVar()
    const color = vec3(0).toVar()
    const sliceColor = vec3(0).toVar()

    const sampleHorizon = (sampleUV, isForward, curOffset, halfPiOffset) => {
      If(
        sampleUV.x
          .greaterThan(0)
          .and(sampleUV.y.greaterThan(0))
          .and(sampleUV.x.lessThan(1))
          .and(sampleUV.y.lessThan(1)),
        () => {
          const tapTexel = ivec2(sampleUV.mul(res)).toVar()
          const tapZ = float(0).toVar()
          If(curOffset.greaterThan(coarseOffset), () => {
            tapZ.assign(this.#coarseViewZTex.load(tapTexel.div(ivec2(_coarseBlock))).r)
          }).Else(() => {
            tapZ.assign(this.#viewZTex.load(tapTexel).r)
          })

          If(isSky(tapZ).not(), () => {
            const sampleViewPosition = this.#viewPosition(sampleUV, tapZ.negate(), cur).toConst()
            const delta = sampleViewPosition.sub(viewPosition).toConst()

            If(dot(delta, delta).toConst().greaterThan(EPSILON), () => {
              const pixelToSample = delta.normalize().toConst()

              const linearThicknessMultiplier = this.linearThickness
                .equal(true)
                .select(sampleViewPosition.z.negate().div(this.#cameraFar).clamp().mul(100), float(1))

              const backfaceDelta = sampleViewPosition
                .sub(linearThicknessMultiplier.mul(viewDir).mul(THICKNESS))
                .sub(viewPosition)
              const pixelToSampleBackface = dot(backfaceDelta, backfaceDelta)
                .greaterThan(float(1e-6))
                .select(backfaceDelta.normalize(), pixelToSample)

              let frontBackHorizon = vec2(dot(pixelToSample, viewDir), dot(pixelToSampleBackface, viewDir))
              frontBackHorizon = fastAcos(clamp(frontBackHorizon, -0.99999, 0.99999))

              if (isForward) {
                frontBackHorizon = clamp(div(frontBackHorizon.negate().sub(halfPiOffset), PI))
                frontBackHorizon = frontBackHorizon.yx.toVar()
              } else {
                frontBackHorizon = clamp(div(frontBackHorizon.sub(halfPiOffset), PI))
                frontBackHorizon = frontBackHorizon.xy.toVar()
              }

              const minHorizon = frontBackHorizon.x.toConst()
              const maxHorizon = frontBackHorizon.y.toConst()

              const startHorizonInt = uint(minHorizon.mul(float(MAX_RAY))).toConst()
              const angleHorizonInt = min(
                uint(ceil(maxHorizon.sub(minHorizon).mul(float(MAX_RAY)))).toConst(),
                MAX_RAY.sub(startHorizonInt),
              ).toConst()
              const angleHorizonBitfield = angleHorizonInt
                .greaterThan(uint(0))
                .select(uint(shiftRight(uint(0xffffffff), uint(32).sub(angleHorizonInt))), uint(0))
                .toConst()
                .shiftLeft(startHorizonInt)

              const currentOccludedBitfield = angleHorizonBitfield.bitAnd(globalOccludedBitfield.bitNot())
              globalOccludedBitfield.assign(globalOccludedBitfield.bitOr(currentOccludedBitfield))

              const numOccludedZones = countOneBits(currentOccludedBitfield)

              // The light gathers only within its reach; the bitfield above updates regardless.
              If(currentOccludedBitfield.notEqual(uint(0)).and(curOffset.lessThanEqual(indirectOffsetLimit)), () => {
                const lightColor = this.#sampleRadiance(sampleUV).toConst()
                const lightLum = luminance(lightColor).toConst()

                // NaN and Inf fail the upper bound.
                If(lightLum.greaterThan(0.001).and(lightLum.lessThan(1e30)), () => {
                  const normalDotLightDirection = clamp(dot(viewNormal, pixelToSample))

                  If(normalDotLightDirection.greaterThan(0.001), () => {
                    const tapNormal = this.#normalTex.load(tapTexel).toVar()
                    // A far tap's own texel can be sky inside a coarse block that holds geometry: it emits nothing.
                    If(tapNormal.a.greaterThanEqual(0), () => {
                      const lightNormalVS = tapNormal.rgb.normalize()
                      let lightNormalDotLightDirection = dot(lightNormalVS, pixelToSample.negate())
                      const d = lightNormalDotLightDirection
                        .lessThan(0)
                        .select(
                          abs(lightNormalDotLightDirection).mul(BACKFACE_LIGHTING),
                          abs(lightNormalDotLightDirection),
                        )
                      lightNormalDotLightDirection = BACKFACE_LIGHTING.greaterThan(0)
                        .and(dot(lightNormalVS, viewDir).greaterThan(0))
                        .select(d, clamp(lightNormalDotLightDirection))

                      sliceColor.addAssign(
                        float(numOccludedZones)
                          .div(float(MAX_RAY))
                          .mul(lightColor)
                          .mul(normalDotLightDirection)
                          .mul(lightNormalDotLightDirection),
                      )
                    })
                  })
                })
              })
            })
          })
        },
      )
    }

    Loop({ start: uint(0), end: ROTATION_COUNT, type: 'uint', condition: '<' }, ({ i }) => {
      const rotationAngle = mul(
        float(i).add(noiseDirection).add(temporalDirection),
        PI.div(float(ROTATION_COUNT)),
      ).toConst()
      const sliceDir = vec3(vec2(cos(rotationAngle), sin(rotationAngle)), 0).toConst()
      const slideDirTexelSize = sliceDir.xy.mul(float(1).div(res)).toConst()

      const planeNormal = normalize(cross(sliceDir, viewDir)).toConst()
      const tangent = cross(viewDir, planeNormal).toConst()
      const projectedNormal = viewNormal.sub(planeNormal.mul(dot(viewNormal, planeNormal))).toConst()

      const cosN = clamp(
        dot(normalize(projectedNormal.add(vec3(1e-6))).toConst(), viewDir),
        -0.99999,
        0.99999,
      ).toConst()
      const n = sign(dot(projectedNormal, tangent)).negate().mul(acos(cosN)).toConst()
      const halfPiOffset = n.sub(HALF_PI).toConst()

      globalOccludedBitfield.assign(0)
      occlusionBitfield.assign(0)
      sliceColor.assign(vec3(0))

      Loop({ start: uint(0), end: STEP_COUNT, type: 'uint', condition: '<' }, ({ i: step }) => {
        If(globalOccludedBitfield.equal(uint(0xffffffff)), () => {
          Break()
        })

        const offset = pow(abs(mul(stepRadius, float(step).add(initialRayStep)).div(radiusVS)), DISTRIBUTION_POWER)
          .mul(radiusVS)
          .toConst()
        // at least one texel per step; the reach gates test this, the tap's real distance
        const tapDistance = max(offset, float(step).add(1)).toConst()
        const uvOffset = slideDirTexelSize.mul(tapDistance).toConst()

        sampleHorizon(evalUV.add(uvOffset.mul(vec2(1, -1))).toConst(), true, tapDistance, halfPiOffset)
        sampleHorizon(evalUV.add(uvOffset.mul(vec2(-1, 1))).toConst(), false, tapDistance, halfPiOffset)

        // The bitfield only grows: snapshot it while within the occlusion's reach.
        If(tapDistance.lessThanEqual(occlusionOffsetLimit), () => {
          occlusionBitfield.assign(globalOccludedBitfield)
        })
      })

      color.addAssign(sliceColor)
      occlusion.addAssign(float(countOneBits(occlusionBitfield)).div(float(MAX_RAY)))
    })

    occlusion.divAssign(float(ROTATION_COUNT))
    // occlusionIntensity 0 gives no occlusion (1), not pow(0, 0).
    occlusion.assign(
      OCCLUSION_INTENSITY.greaterThan(0)
        .select(pow(occlusion.clamp().oneMinus(), OCCLUSION_INTENSITY), float(1))
        .clamp(),
    )
    color.divAssign(float(ROTATION_COUNT))
    color.mulAssign(INDIRECT_INTENSITY)

    // Soft luminance limiter: keeps fireflies out of the accumulation.
    const maxLuminance = float(7).toConst()
    const limiterOffset = maxLuminance.mul(0.15)
    const scale = maxLuminance.add(limiterOffset).div(luminance(color).add(limiterOffset)).min(float(1))
    color.mulAssign(scale)

    return vec4(color, occlusion)
  }

  #buildMarchPass() {
    const main = Fn(() => {
      const uvN = uv()
      const texel = ivec2(uvN.mul(this.#resolution)).toVar()
      return this.#gather({
        evalUV: uvN,
        texel,
        noiseTexel: texel,
        temporalDirection: this.#curTemporalDirection,
        noiseSeed: this.#curNoiseSeed,
        discardSky: true,
      })
    })
    return main()
  }

  // ---- antilag ----

  // The texel each stratum measures this frame, in [0, D)²: an integer hash of the stratum and the frame.
  #strataTile(strataPos) {
    const D = this.#gradientDownsample
    const stratum = uint(strataPos.y).mul(uint(this.#gradientResolution.x)).add(uint(strataPos.x))
    const index = integerHash(stratum.add(integerHash(this.#frameCounter))).mod(uint(D * D))
    return ivec2(int(index.mod(uint(D))), int(index.div(uint(D))))
  }

  // Per stratum: the march re-run at the hashed texel's current surface with last frame's noise at its reprojected
  // texel (the same counts as the gather), compared with last frame's sample there. Equal noise leaves only real
  // lighting change in the difference. Outputs `gradient`, the luminance's (larger of the two, difference, stratum
  // mean, stratum variance), zero on sky, and `geometry`, the measured texel's (raw normal, signed view Z) for the
  // gradient à-trous.
  #buildGradientSamplePass() {
    const D = this.#gradientDownsample
    const res = this.#resolution
    const gradientStruct = struct({ gradient: 'vec4', geometry: 'vec4' })

    const gradient = Fn(() => {
      const strataPos = ivec2(uv().mul(this.#gradientResolution)).toVar()
      const tile = this.#strataTile(strataPos).toVar()
      const texelPos = strataPos.mul(int(D)).add(tile).toVar()
      const measuredZ = this.#viewZTex.load(texelPos).r.toVar()
      const measuredNormal = this.#normalTex.load(texelPos).toVar()
      const result = vec4(0).toVar()

      If(isSky(measuredZ).not(), () => {
        const sampleUV = this.#texelUV(texelPos).toVar()
        const motion = this.#loadMotion(texelPos, measuredNormal.a).toVar()
        const historyUV = sampleUV.sub(motion.mul(vec2(0.5, -0.5))).toVar()
        const historyTexel = ivec2(floor(historyUV.mul(res))).toVar()

        const reEvaluated = this.#gather({
          evalUV: sampleUV,
          texel: texelPos,
          noiseTexel: historyTexel,
          temporalDirection: this.#prevTemporalDirection,
          noiseSeed: this.#prevNoiseSeed,
          discardSky: false,
        }).toVar()
        const currLum = luminance(reEvaluated.rgb).toVar()

        // Off screen: no signal here; the temporal test rejects the history anyway.
        const prevLum = currLum.toVar()
        If(inBounds(historyTexel, res), () => {
          prevLum.assign(luminance(this.#prevNoisyTex.load(historyTexel).rgb))
        })

        // The stratum's moments from this frame's samples, for the gradient filter's edge stop and noise floor.
        const momSum = vec2(currLum, currLum.mul(currLum)).toVar()
        for (let yy = 0; yy < D; yy++) {
          for (let xx = 0; xx < D; xx++) {
            If(tile.x.notEqual(int(xx)).or(tile.y.notEqual(int(yy))), () => {
              const l = luminance(this.#marchTex.load(strataPos.mul(int(D)).add(ivec2(xx, yy))).rgb).toVar()
              momSum.addAssign(vec2(l, l.mul(l)))
            })
          }
        }
        const moments = momSum.div(D * D).toVar()
        const variance = max(float(0), moments.y.sub(moments.x.mul(moments.x)))
        result.assign(vec4(max(currLum, prevLum), currLum.sub(prevLum), moments.x, variance))
      })

      return gradientStruct(result, vec4(measuredNormal.rgb, measuredZ))
    })

    const out = gradient().toVar()
    return mrt({ gradient: out.get('gradient'), geometry: out.get('geometry') })
  }

  // One à-trous iteration on the strata, edge-stopped at the texel each stratum measured.
  #buildAtrousGradientPass() {
    const gradRes = this.#gradientResolution
    const input = this.#gradientInputTex
    const geometry = this.#strataGeometryTex

    const atrousGrad = Fn(() => {
      const strataPos = ivec2(uv().mul(gradRes)).toVar()
      const centerGeometry = geometry.load(strataPos).toVar()
      const centerData = input.load(strataPos).toVar()
      const centerZ = centerGeometry.w.toVar()

      const sumLumMaxDiff = centerData.rg.toVar()
      const sumLum = centerData.b.toVar()
      const sumVar = centerData.a.toVar()
      const sumW = float(1).toVar()

      If(isSky(centerZ).not(), () => {
        const centerNormal = centerGeometry.xyz.normalize().toVar()
        const last = ivec2(gradRes).sub(ivec2(1))
        // per stratum, between the texels the neighbouring strata measured
        const centerZGradient = this.#oneSidedSlope(centerZ, (dx, dy) => {
          const sp = strataPos.add(ivec2(dx, dy))
          const z = geometry.load(clamp(sp, ivec2(0), last)).w.toVar()
          return { z, ok: inBounds(sp, gradRes).and(isSky(z).not()) }
        }).toVar()

        const gWeights = [
          [1 / 16, 2 / 16, 1 / 16],
          [2 / 16, 4 / 16, 2 / 16],
          [1 / 16, 2 / 16, 1 / 16],
        ]
        const sigmaLVar = centerData.a.mul(4 / 16).toVar()
        for (let yy = -1; yy <= 1; yy++) {
          for (let xx = -1; xx <= 1; xx++) {
            if (xx === 0 && yy === 0) continue
            const sp = clamp(strataPos.add(ivec2(xx, yy)), ivec2(0), last)
            sigmaLVar.addAssign(input.load(sp).a.mul(gWeights[yy + 1][xx + 1]))
          }
        }
        const sigmaL = sqrt(max(float(0), sigmaLVar)).toVar()

        for (const [xo, yo, kw] of buildAtrousTaps(1)) {
          const sp = strataPos.add(ivec2(xo, yo).mul(this.#gradientAtrousStepSize)).toVar()
          If(inBounds(sp, gradRes), () => {
            const sampleGeometry = geometry.load(sp).toVar()
            const sampleZ = sampleGeometry.w.toVar()
            If(isSky(sampleZ).not(), () => {
              const sampleData = input.load(sp).toVar()
              const sampleNormal = sampleGeometry.xyz.normalize()
              const offsetLen = float(Math.hypot(xo, yo)).mul(float(this.#gradientAtrousStepSize))
              const wL = abs(sampleData.b.sub(centerData.b)).div(sigmaL.add(1e-10))
              const wZ = abs(sampleZ.sub(centerZ)).div(
                this.depthTolerance.mul(centerZGradient).mul(offsetLen).add(1e-2),
              )
              const wN = pow(max(float(0), dot(sampleNormal, centerNormal)), this.phiNormal)
              const w = exp(wL.mul(wL).negate().sub(wZ)).mul(wN).mul(kw).toVar()
              sumLumMaxDiff.addAssign(sampleData.rg.mul(w))
              sumLum.addAssign(sampleData.b.mul(w))
              sumVar.addAssign(w.mul(w).mul(sampleData.a))
              sumW.addAssign(w)
            })
          })
        }
      })

      return vec4(sumLumMaxDiff.div(sumW), sumLum.div(sumW), sumVar.div(sumW.mul(sumW)))
    })

    return atrousGrad()
  }

  // The antilag weight of each stratum, max-dilated over (2R + 1)² strata once, for every pixel of the stratum.
  #buildAntilagDilatePass() {
    const R = this.#gradientFilterRadius
    const gradRes = this.#gradientResolution

    const dilate = Fn(() => {
      const p = ivec2(uv().mul(this.#antilagResolution))
      // the last column and row, past the whole strata, take the last stratum's window
      const center = min(p, ivec2(gradRes).sub(ivec2(1))).toVar()
      const alpha = float(0).toVar()
      for (let yy = -R; yy <= R; yy++) {
        for (let xx = -R; xx <= R; xx++) {
          const sp = center.add(ivec2(xx, yy)).toVar()
          If(inBounds(sp, gradRes), () => {
            const g = this.#filteredGradientTex.load(sp).toVar()
            // Differences below `antilagNoiseFloor` standard deviations of the stratum are noise, not a lighting
            // change.
            const noiseFloor = sqrt(max(float(0), g.a)).mul(this.antilagNoiseFloor)
            const signal = max(float(0), abs(g.g).sub(noiseFloor))
            const norm = clamp(signal.div(max(g.r, float(1e-4))).mul(this.antilagAmplitude), float(0), float(1))
            alpha.assign(max(alpha, norm))
          })
        }
      }
      return vec4(alpha, 0, 0, 1)
    })

    return dilate()
  }

  // ---- motion ----

  // Per cell of the motion grid, the object motion at 4×4 texels spread over it: the largest across the picture, from
  // the motion vectors, and the third largest in depth, from last frame's view Z. Texels just uncovered find another
  // surface there, and are rarely three in a cell.
  #buildMotionPass() {
    const motionPass = Fn(() => {
      const cell = floor(uv().mul(this.#motionResolution)).toVar()
      const across = float(0).toVar()
      const inDepth = vec3(0).toVar() // the three largest, in order
      Loop({ start: int(0), end: int(16), type: 'int', condition: '<' }, ({ i }) => {
        const tapUV = cell.add(vec2(i.mod(int(4)), i.div(int(4))).add(0.5).div(4)).div(this.#motionResolution)
        const texel = ivec2(tapUV.mul(this.#resolution)).toVar()
        const viewZ = this.#viewZTex.load(texel).r.toVar()
        If(isSky(viewZ).not(), () => {
          const normal = this.#normalTex.load(texel).toVar()
          const motion = this.#loadMotion(texel, normal.a).toVar()
          const { historyUV, anchor, objectShift } = this.#reproject(this.#texelUV(texel).toVar(), viewZ, motion)
          const prevNormal = this.#viewToPrevView.mul(vec4(normal.rgb, 0)).xyz.normalize().toVar()
          const pictureSize = this.#pictureSize(abs(viewZ)).toVar()
          const shift = objectShift.div(pictureSize).toVar()
          across.assign(max(across, shift))
          const gate = max(shift.sub(motion.length().mul(_motionPrecision)), 0).mul(_depthMotionGate)
          const depthShift = min(this.#depthShift(historyUV, anchor, prevNormal).div(pictureSize), gate)
          inDepth.assign(max(inDepth, min(vec3(1e30, inDepth.xy), depthShift)))
        })
      })
      return vec4(vec2(across, inDepth.z).length(), 0, 0, 1)
    })
    return motionPass()
  }

  // How far last frame's surface at `historyUV` lies from the plane through `anchor` facing `prevNormal`, 0 where it
  // faces another way.
  #depthShift(historyUV, anchor, prevNormal) {
    const texel = ivec2(floor(historyUV.mul(this.#resolution))).toVar()
    const tapZ = this.#prevViewZTex.load(texel).r
    const tapPos = this.#viewPosition(this.#texelUV(texel), tapZ.negate(), this.#prevUnprojection)
    // zero on sky and without history
    const facing = dot(this.#prevNormalTex.load(texel).rgb, prevNormal)
    const sameSurface = inBounds(texel, this.#resolution).and(facing.greaterThan(_sameSurface))
    return sameSurface.select(abs(dot(tapPos.sub(anchor), prevNormal)), float(0))
  }

  // Per cell, the largest motion within the march's reach, less with the square of the distance's share of it, as the
  // light an object sends.
  #buildNearbyMotionPass() {
    const nearby = Fn(() => {
      const cell = ivec2(uv().mul(this.#motionResolution)).toVar()
      const effective = (radius) => radius.greaterThan(0).select(radius, this.radius)
      const steps = float(this.stepCount)
      const reach = max(effective(this.occlusionRadius), effective(this.indirectRadius))
        .mul(this.#motionResolution.x.div(32))
        .mul(steps.sub(1).div(steps.add(1)))
        .max(1)
        .toVar()
      const from = max(cell.sub(int(reach)), ivec2(0)).toVar()
      const to = min(cell.add(int(reach)), ivec2(this.#motionResolution).sub(1)).toVar()
      const largest = float(0).toVar()
      Loop({ start: from.y, end: to.y, type: 'int', condition: '<=' }, ({ i: y }) => {
        Loop({ start: from.x, end: to.x, type: 'int', condition: '<=', name: 'x' }, ({ x }) => {
          const p = ivec2(x, y).toVar()
          const motion = this.#motionTex.load(p).r.toVar()
          If(motion.greaterThan(largest), () => {
            const closeness = max(vec2(p.sub(cell)).length().div(reach).oneMinus(), 0).toVar()
            largest.assign(max(largest, motion.mul(closeness).mul(closeness)))
          })
        })
      })
      return vec4(largest, 0, 0, 1)
    })
    return nearby()
  }

  // ---- temporal ----

  // Reprojects the history through the motion vectors and accepts each bilinear tap by its distance to the current
  // tangent plane, point and normal carried into the previous view by the camera delta.
  #buildTemporalPass() {
    const view = SSGINode.debugViews[this.#debugView]
    const debug = view !== 'off'
    const antilag = this.#antilag
    const D = this.#gradientDownsample
    const res = this.#resolution

    const temporalStruct = struct({ output: 'vec4', moments: 'vec4', prevNormal: 'vec4', occlusion: 'vec4' })

    const temporal = Fn(() => {
      const uvN = uv()
      const texel = ivec2(uvN.mul(res)).toVar()

      const currentSample = this.#marchTex.load(texel).toVar()
      // A non-finite sample would stay in the history: NaN·0 is NaN.
      const currentColor = luminance(currentSample.rgb).lessThan(1e30).select(currentSample.rgb, vec3(0)).toVar()
      const currentOcclusion = currentSample.a.toVar()
      const currentLum = luminance(currentColor).toVar()
      const currentMoments = vec2(currentLum, currentLum.mul(currentLum)).toVar()
      const currentOcclusionMoments = vec2(currentOcclusion, currentOcclusion.mul(currentOcclusion)).toVar()

      // Sky: this frame's sample, and a zero normal so the next frame rejects it.
      const outColor = vec4(currentColor, 1).toVar()
      const outMoments = vec4(currentMoments, currentOcclusionMoments).toVar()
      const outPrevNormal = vec4(0).toVar()
      const outOcclusion = (debug ? vec4(0, 0, 0, currentOcclusion) : vec4(currentOcclusion)).toVar()

      const centerZ = this.#viewZTex.load(texel).r.toVar()

      If(isSky(centerZ).not(), () => {
        const normalTexel = this.#normalTex.load(texel).toVar()
        const centerNormal = normalTexel.rgb.normalize().toVar()
        const motion = this.#loadMotion(texel, normalTexel.a).toVar()
        const centerViewZ = abs(centerZ).toVar()
        const prevNormal = this.#viewToPrevView.mul(vec4(centerNormal, 0)).xyz.normalize().toVar()
        const { historyUV, anchor, objectShift } = this.#reproject(uvN, centerZ, motion)
        const texelFootprint = this.#texelFootprint(centerViewZ).toVar()
        const baseTolerance = centerViewZ.max(this.#cameraNear).mul(this.disocclusionPlaneTolerance).toVar()
        // capped, so motion vectors that disagree with the camera cannot switch the test off
        const planeTolerance = baseTolerance
          .add(texelFootprint)
          .add(min(objectShift.mul(this.disocclusionMotionSlack), baseTolerance))
          .toVar()

        const prevColor = vec3(0).toVar()
        const prevHistoryLength = float(0).toVar()
        const prevMoments = vec2(0).toVar()
        const prevOcclusionMoments = vec2(0).toVar()
        const prevOcclusion = float(0).toVar()
        const sumW = float(0).toVar()
        // Whether motion shortened the history, and it hasn't grown past the spatial fallback since.
        const shortened = bool(false).toVar()
        const planeRatioSum = view === 'planeDistance' ? float(0).toVar() : null
        const inBoundsW = view === 'planeDistance' ? float(0).toVar() : null

        const pixelPosPrev = historyUV.mul(res).toVar()
        const floorPos = floor(pixelPosPrev.sub(0.5)).toVar()
        const bilinearFrac = pixelPosPrev.sub(0.5).sub(floorPos).toVar()

        const tap = (xx, yy, w) => {
          const ipos = ivec2(floorPos).add(ivec2(xx, yy)).toVar()
          If(inBounds(ipos, res), () => {
            // the previous normal and signed view Z; zero normal on sky, cleared and first-frame texels. The history
            // loads issue together, so their latencies overlap; rejected taps are rare.
            const prevNormalZ = this.#prevNormalTex.load(ipos).toVar()
            const sampleColor = this.#prevColorTex.load(ipos).toVar()
            const sampleMoments = this.#prevMomentsTex.load(ipos).toVar()
            const sampleOcclusion = this.#occlusionOf(this.#prevOcclusionTex.load(ipos)).toVar()
            const tapZ = prevNormalZ.a.mul(1 / _historyZScale)
            const tapPos = this.#viewPosition(this.#texelUV(ipos), tapZ.negate(), this.#prevUnprojection)
            const planeRatio = dot(prevNormalZ.rgb, prevNormalZ.rgb)
              .greaterThan(0)
              .select(abs(dot(tapPos.sub(anchor), prevNormal)).div(planeTolerance), float(1e3))
              .toVar()
            if (planeRatioSum !== null) {
              planeRatioSum.addAssign(min(planeRatio, float(1)).mul(w))
              inBoundsW.addAssign(w)
            }
            const normalAccept = dot(prevNormalZ.rgb, prevNormal).greaterThan(this.reprojectionNormalThreshold)

            If(planeRatio.lessThan(1).and(normalAccept), () => {
              const historyLength = abs(sampleColor.a).toVar()
              // the only guard independent of how the other attachments clear
              If(historyLength.greaterThan(0), () => {
                prevColor.addAssign(sampleColor.rgb.mul(w))
                prevMoments.addAssign(sampleMoments.xy.mul(w))
                prevOcclusionMoments.addAssign(sampleMoments.zw.mul(w))
                prevOcclusion.addAssign(sampleOcclusion.mul(w))
                prevHistoryLength.addAssign(historyLength.mul(w))
                shortened.assign(shortened.or(sampleColor.a.lessThan(0)))
                sumW.addAssign(w)
              })
            })
          })
        }

        tap(0, 0, float(1).sub(bilinearFrac.x).mul(float(1).sub(bilinearFrac.y)))
        tap(1, 0, bilinearFrac.x.mul(float(1).sub(bilinearFrac.y)))
        tap(0, 1, float(1).sub(bilinearFrac.x).mul(bilinearFrac.y))
        tap(1, 1, bilinearFrac.x.mul(bilinearFrac.y))

        const antilagAlpha = antilag ? this.#antilagTex.load(texel.div(ivec2(D))).r.toVar() : null

        const outputColor = currentColor.toVar()
        const outputHistoryLength = float(1).toVar()
        const outputMoments = currentMoments.toVar()
        const outputOcclusionMoments = currentOcclusionMoments.toVar()
        const outputOcclusion = currentOcclusion.toVar()

        If(sumW.greaterThan(0.01), () => {
          prevColor.divAssign(sumW)
          prevMoments.divAssign(sumW)
          prevOcclusionMoments.divAssign(sumW)
          prevOcclusion.divAssign(sumW)
          prevHistoryLength.divAssign(sumW)

          // The newest frame's least weight where things move: one over the frames motion leaves.
          const ownMotion = objectShift.div(this.#pictureSize(centerViewZ))
          const pace = max(ownMotion, this.#nearbyMotionTex.sample(uvN).level(0).r).mul(this.motionResponse)
          const motionAlpha = min(pace.mul(pace).mul(this.#motionWeight), 1 / _leastHistory).toVar()
          shortened.assign(shortened.or(motionAlpha.mul(this.#fallbackLength(bool(true))).greaterThan(1)))

          const inverseHistoryLength = max(float(1).div(prevHistoryLength.add(1)), motionAlpha)
          let colorAlpha = max(this.minColorAlpha, inverseHistoryLength)
          let momentsAlpha = max(this.minMomentsAlpha, inverseHistoryLength)
          // The history length counts frames exactly. With antilag it records the window antilag leaves,
          // `1 / mix(1 / (historyLength + 1), 1, alpha)`, so a detected change persists into the next frame. The alpha
          // floors stay out of it, or historyLength would pin at `1 / minColorAlpha`.
          let historyLength = min(prevHistoryLength.add(1), float(1).div(max(motionAlpha, 1e-6)))
          if (antilag) {
            colorAlpha = mix(colorAlpha, float(1), antilagAlpha)
            momentsAlpha = mix(momentsAlpha, float(1), antilagAlpha)
            historyLength = float(1).div(mix(inverseHistoryLength, float(1), antilagAlpha))
          }
          colorAlpha = colorAlpha.toVar()
          momentsAlpha = momentsAlpha.toVar()

          outputColor.assign(mix(prevColor, currentColor, colorAlpha))
          outputMoments.assign(mix(prevMoments, currentMoments, momentsAlpha))
          outputOcclusionMoments.assign(mix(prevOcclusionMoments, currentOcclusionMoments, momentsAlpha))
          // The occlusion shares the colour's (antilag-shortened) window.
          outputOcclusion.assign(mix(prevOcclusion, currentOcclusion, colorAlpha))
          outputHistoryLength.assign(clamp(historyLength, float(1), this.maxHistoryLength))
        })

        const fallbackLength = this.#fallbackLength(shortened).toVar()
        const inFallback = outputHistoryLength.lessThan(fallbackLength)
        const lengthSign = shortened.and(inFallback).select(float(-1), float(1))
        outColor.assign(vec4(outputColor, outputHistoryLength.mul(lengthSign)))
        outMoments.assign(vec4(outputMoments, outputOcclusionMoments))
        outPrevNormal.assign(vec4(centerNormal, centerZ.mul(_historyZScale)))

        if (debug) {
          let debugColor
          if (view === 'historyLength') {
            // red while the variance pass's spatial fallback handles the pixel
            debugColor = inFallback.select(
              vec3(outputHistoryLength.div(fallbackLength), 0, 0),
              vec3(outputHistoryLength.div(this.maxHistoryLength)),
            )
          } else if (view === 'antilagAlpha') {
            debugColor = antilag ? vec3(antilagAlpha) : vec3(0)
          } else if (view === 'acceptMask') {
            debugColor = vec3(float(1).sub(sumW), sumW, 0)
          } else if (view === 'planeDistance') {
            debugColor = vec3(inBoundsW.greaterThan(0).select(planeRatioSum.div(inBoundsW), float(1)))
          } else {
            debugColor = vec3(clamp(objectShift.div(texelFootprint), 0, 1))
          }
          outOcclusion.assign(vec4(debugColor, outputOcclusion))
        } else {
          outOcclusion.assign(vec4(outputOcclusion))
        }
      })

      return temporalStruct(outColor, outMoments, outPrevNormal, outOcclusion)
    })

    const result = temporal().toVar()
    return mrt({
      output: result.get('output'),
      moments: result.get('moments'),
      prevNormal: result.get('prevNormal'),
      occlusion: result.get('occlusion'),
    })
  }

  // ---- variance ----

  // `denoised` (indirect.rgb, occlusion), `variance` (indirect variance, occlusion variance), `slope`, the depth slope,
  // and `viewZ`, for the next frame. While the history is short the pixel is filtered over a (2r + 1)² kernel
  // edge-stopped by plane distance and normal, its variance the spatial spread of the neighbours' temporal moments,
  // boosted.
  #buildVariancePass() {
    const res = this.#resolution
    const varianceStruct = struct({ denoised: 'vec4', variance: 'vec4', slope: 'vec4', viewZ: 'vec4' })

    const variance = Fn(() => {
      const uvN = uv()
      const texel = ivec2(uvN.mul(res)).toVar()

      const colorHistoryLength = this.#curColorTex.load(texel).toVar()
      const moments = this.#curMomentsTex.load(texel).toVar()
      const historyLength = abs(colorHistoryLength.a).toVar()
      const fallbackLength = this.#fallbackLength(colorHistoryLength.a.lessThan(0)).toVar()
      const centerOcclusion = this.#occlusionOf(this.#curOcclusionTex.load(texel)).toVar()
      const centerZ = this.#viewZTex.load(texel).r.toVar()

      const finalColor = colorHistoryLength.rgb.toVar()
      const finalVariance = float(0).toVar()
      const finalOcclusion = centerOcclusion.toVar()
      const finalOcclusionVariance = float(0).toVar()
      const depthSlope = float(0).toVar()

      If(isSky(centerZ).not(), () => {
        const last = ivec2(res).sub(ivec2(1))
        depthSlope.assign(
          this.#oneSidedSlope(centerZ, (dx, dy) => {
            const p = texel.add(ivec2(dx, dy))
            const z = this.#viewZTex.load(clamp(p, ivec2(0), last)).r.toVar()
            return { z, ok: inBounds(p, res).and(isSky(z).not()) }
          }),
        )

        If(historyLength.lessThan(fallbackLength), () => {
          const centerNormal = this.#normalTex.load(texel).rgb.normalize().toVar()

          const cAcc = colorHistoryLength.rgb.toVar()
          const mAcc = moments.xy.toVar()
          const occlusionAcc = centerOcclusion.toVar()
          const occlusionMomentsAcc = moments.zw.toVar()
          const wAcc = float(1).toVar()

          // A plane-distance weight rather than a depth-slope one, which at a silhouette would let a tap pull the
          // foreground into the band it uncovered.
          const centerViewZ = abs(centerZ).toVar()
          const centerViewPos = this.#viewPosition(uvN, centerZ.negate(), this.#curUnprojection).toVar()
          const planeTolerance = centerViewZ
            .mul(this.historyFixPlaneTolerance)
            .add(this.#texelFootprint(centerViewZ))
            .toVar()

          const R = this.#varianceKernelRadius
          for (let yy = -R; yy <= R; yy++) {
            for (let xx = -R; xx <= R; xx++) {
              if (xx === 0 && yy === 0) continue
              const sp = texel.add(ivec2(xx, yy)).toVar()
              If(inBounds(sp, res), () => {
                const sampleZ = this.#viewZTex.load(sp).r.toVar()
                // sky taps carry no normal
                If(isSky(sampleZ).not(), () => {
                  const sampleColor = this.#curColorTex.load(sp).rgb.toVar()
                  const sampleMoments = this.#curMomentsTex.load(sp).toVar()
                  const sampleOcclusion = this.#occlusionOf(this.#curOcclusionTex.load(sp)).toVar()
                  const sampleNormal = this.#normalTex.load(sp).rgb.normalize().toVar()

                  const samplePos = this.#viewPosition(this.#texelUV(sp), sampleZ.negate(), this.#curUnprojection)
                  const planeDistance = abs(dot(samplePos.sub(centerViewPos), centerNormal)).div(planeTolerance)
                  const wN = pow(max(float(0), dot(sampleNormal, centerNormal)), this.historyFixNormalPower)
                  const w = exp(planeDistance.mul(planeDistance).negate()).mul(wN).toVar()

                  wAcc.addAssign(w)
                  mAcc.addAssign(sampleMoments.xy.mul(w))
                  cAcc.addAssign(sampleColor.mul(w))
                  occlusionMomentsAcc.addAssign(sampleMoments.zw.mul(w))
                  occlusionAcc.addAssign(sampleOcclusion.mul(w))
                })
              })
            }
          }

          cAcc.divAssign(wAcc)
          mAcc.divAssign(wAcc)
          occlusionMomentsAcc.divAssign(wAcc)
          occlusionAcc.divAssign(wAcc)

          const boost = float(1).add(float(3).mul(float(1).sub(historyLength.div(fallbackLength))))
          finalColor.assign(cAcc)
          finalVariance.assign(max(float(0), mAcc.y.sub(mAcc.x.mul(mAcc.x))).mul(boost))
          finalOcclusion.assign(occlusionAcc)
          finalOcclusionVariance.assign(
            max(float(0), occlusionMomentsAcc.y.sub(occlusionMomentsAcc.x.mul(occlusionMomentsAcc.x))).mul(boost),
          )
        }).Else(() => {
          finalVariance.assign(max(float(0), moments.y.sub(moments.x.mul(moments.x))))
          finalOcclusionVariance.assign(max(float(0), moments.w.sub(moments.z.mul(moments.z))))
        })
      })

      return varianceStruct(
        vec4(finalColor, finalOcclusion),
        vec4(finalVariance, finalOcclusionVariance, 0, 0),
        vec4(depthSlope),
        vec4(centerZ),
      )
    })

    const result = variance().toVar()
    return mrt({
      denoised: result.get('denoised'),
      variance: result.get('variance'),
      slope: result.get('slope'),
      viewZ: result.get('viewZ'),
    })
  }

  // ---- à-trous ----

  // One iteration on (indirect.rgb, occlusion) and their variances, with the variance pass's depth slope: the light
  // and the occlusion share the depth, normal and kernel weights, each with its own luminance stop.
  #buildAtrousPass() {
    const res = this.#resolution
    const colorTex = this.#atrousColorTex
    const varianceTex = this.#atrousVarianceTex
    const atrousStruct = struct({ denoised: 'vec4', variance: 'vec4' })
    const SQRT_LOG2E = Math.sqrt(Math.LOG2E)

    const atrous = Fn(() => {
      const uvN = uv()
      const texel = ivec2(uvN.mul(res)).toVar()
      const centerZ = this.#viewZTex.load(texel).r.toVar()
      const center0 = colorTex.load(texel).toVar()
      const center1 = varianceTex.load(texel).toVar()
      const centerZGradient = this.#slopeTex.load(texel).r.toVar()

      const out0 = center0.toVar()
      const out1 = vec4(center1.r, center1.g, 0, 0).toVar()

      If(isSky(centerZ).not(), () => {
        const centerLum = luminance(center0.rgb).toVar()
        const centerOcclusion = center0.a.toVar()
        const centerNormal = this.#normalTex.load(texel).rgb.normalize().toVar()

        // [1 2 1]² / 16 of the variances as the mean of four bilinear taps at the texel's corners.
        const sigmaVariance = vec2(0).toVar()
        for (const [cx, cy] of [
          [0, 0],
          [1, 0],
          [0, 1],
          [1, 1],
        ]) {
          sigmaVariance.addAssign(varianceTex.sample(vec2(texel).add(vec2(cx, cy)).div(res)).level(0).rg)
        }
        sigmaVariance.mulAssign(0.25)
        // exp(−x²) = exp2(−(x·sqrt(log2 e))²): the constant folds into the reciprocal.
        const invSigmaL = float(SQRT_LOG2E)
          .div(
            sqrt(max(float(0), sigmaVariance.x))
              .mul(this.phiColor)
              .add(1e-10),
          )
          .toVar()
        const invSigmaOcclusion = float(SQRT_LOG2E)
          .div(
            sqrt(max(float(0), sigmaVariance.y))
              .mul(this.phiColor)
              .add(1e-10),
          )
          .toVar()

        const step = this.#atrousStepSize
        const taps = buildAtrousTaps(this.#atrousKernelRadius)
        // the depth stop's reciprocal per tap distance
        const invZ = new Map()
        for (const [xo, yo] of taps) {
          const d2 = xo * xo + yo * yo
          if (invZ.has(d2)) continue
          const offsetLen = float(Math.sqrt(d2)).mul(float(step))
          invZ.set(
            d2,
            float(3 * Math.LOG2E)
              .div(this.depthTolerance.mul(centerZGradient).mul(offsetLen).add(1e-2))
              .toVar(),
          )
        }

        const sumColor = center0.rgb.toVar()
        const sumVar = center1.r.toVar()
        const sumOcclusion = centerOcclusion.toVar()
        const sumOcclusionVar = center1.g.toVar()
        const sumW = float(1).toVar()
        const sumWOcclusion = float(1).toVar()

        for (const [xo, yo, kw] of taps) {
          const sp = texel.add(ivec2(xo, yo).mul(step)).toVar()
          If(inBounds(sp, res), () => {
            const sampleZ = this.#viewZTex.load(sp).r.toVar()
            If(isSky(sampleZ).not(), () => {
              const sample0 = colorTex.load(sp).toVar()
              const sample1 = varianceTex.load(sp).toVar()
              const sampleNormal = this.#normalTex.load(sp).rgb.normalize()
              const dL = luminance(sample0.rgb).sub(centerLum).mul(invSigmaL)
              const dOcclusion = sample0.a.sub(centerOcclusion).mul(invSigmaOcclusion)
              const logShared = log2(max(float(1e-6), dot(sampleNormal, centerNormal)))
                .mul(this.phiNormal)
                .sub(abs(sampleZ.sub(centerZ)).mul(invZ.get(xo * xo + yo * yo)))
                .add(Math.log2(kw))
                .toVar()
              const wColor = exp2(logShared.sub(dL.mul(dL))).toVar()
              const wOcclusion = exp2(logShared.sub(dOcclusion.mul(dOcclusion))).toVar()

              sumColor.addAssign(sample0.rgb.mul(wColor))
              sumVar.addAssign(wColor.mul(wColor).mul(sample1.r))
              sumOcclusion.addAssign(sample0.a.mul(wOcclusion))
              sumOcclusionVar.addAssign(wOcclusion.mul(wOcclusion).mul(sample1.g))
              sumW.addAssign(wColor)
              sumWOcclusion.addAssign(wOcclusion)
            })
          })
        }

        out0.assign(vec4(sumColor.div(sumW), sumOcclusion.div(sumWOcclusion)))
        out1.assign(vec4(sumVar.div(sumW.mul(sumW)), sumOcclusionVar.div(sumWOcclusion.mul(sumWOcclusion)), 0, 0))
      })

      return atrousStruct(out0, out1)
    })

    const result = atrous().toVar()
    return mrt({ denoised: result.get('denoised'), variance: result.get('variance') })
  }

  // ---- upsample ----

  /**
   * Joint-bilateral upsample of internal-resolution textures at the calling shader's fragment. The prepass dilates
   * foreground silhouettes by up to one internal texel, so a plain bilinear upscale leaks the foreground's light and
   * occlusion onto the background; this re-weights the 2×2 bilinear footprint by depth and normal similarity against
   * the grid the march used. Where no tap matches it degrades to bilinear. The weights are shared by every source; one
   * source, `getTextureNode()`, is the common case. At `resolutionScale` 1 the sources are returned unchanged, so a
   * consumer rebuilds its composite when crossing it.
   *
   * @param {Node[]} srcTexNodes - Internal-resolution texture nodes, read with texel loads.
   * @returns {Node[]} vec4 nodes, in `srcTexNodes` order.
   */
  bilateralUpsample(srcTexNodes) {
    if (this.#resolutionScale === 1) return srcTexNodes

    // Pure expressions: this runs in the consumer's graph, outside any Fn.
    const lowRes = this.#resolution
    const uvN = uv()

    if (this.#upsampleViewZFn === undefined) {
      // A sky centre maps to the sentinel, so it matches sky taps.
      this.#upsampleViewZFn = Fn(([d], builder) =>
        isSkyDepth(d, builder.renderer.reversedDepthBuffer === true).select(float(SKY_VIEW_Z), this.#viewZFromDepth(d)),
      )
    }
    const centerViewZ = this.#upsampleViewZFn(this.#depthNode.sample(uvN).r)
    // Not normalised: sky texels (cleared to 0) give zero weight rather than normalize(0) NaNs, and sky-centred
    // pixels skip the normal weight.
    const normalNode = this.#normalNode
    const centerNormal = normalNode.isSampleNode === true ? normalNode.sample(uvN).rgb : texture(normalNode, uvN, 0).rgb
    const centerNormalValid = dot(centerNormal, centerNormal).greaterThan(0.25)

    const pos = uvN.mul(lowRes).sub(0.5)
    const base = floor(pos)
    const f = fract(pos)

    const taps = []
    for (let dy = 0; dy <= 1; dy++) {
      for (let dx = 0; dx <= 1; dx++) {
        const tapTexel = ivec2(clamp(base.add(vec2(dx, dy)), vec2(0), lowRes.sub(1)))
        const bx = dx === 0 ? f.x.oneMinus() : f.x
        const by = dy === 0 ? f.y.oneMinus() : f.y

        // relative to the pixel's own depth, so the tolerance is scene-scale independent
        const tapViewZ = this.#viewZTex.load(tapTexel).r
        const zDist = abs(tapViewZ.sub(centerViewZ)).div(abs(centerViewZ).mul(this.upsampleDepthTolerance).add(1e-4))
        const tapNormal = this.#normalTex.load(tapTexel).rgb
        // the floor keeps an exponent of 0 at weight 1 rather than pow(0, 0)
        const normalW = pow(max(dot(centerNormal, tapNormal), 1e-6), this.upsamplePhiNormal)
        const edgeW = exp(zDist.mul(zDist).negate()).mul(centerNormalValid.select(normalW, float(1)))
        // the floor keeps the sum well-conditioned when every tap is rejected (plain bilinear)
        taps.push({ tapTexel, w: bx.mul(by).mul(max(edgeW, float(1e-3))) })
      }
    }

    const sumW = taps.map((t) => t.w).reduce((acc, w) => acc.add(w))
    return srcTexNodes.map((src) =>
      taps
        .map((t) => src.load(t.tapTexel).mul(t.w))
        .reduce((acc, term) => acc.add(term))
        .div(sumW),
    )
  }

  dispose() {
    super.dispose()
    this.#prepassRT.dispose()
    this.#coarseDepthRT.dispose()
    for (const rt of this.#marchRTs) rt.dispose()
    this.#gradientSampleRT.dispose()
    for (const rt of this.#gradientRTs) rt.dispose()
    this.#antilagRT.dispose()
    this.#motionRT.dispose()
    this.#nearbyMotionRT.dispose()
    for (const rt of this.#temporalRTs) rt.dispose()
    this.#varianceRT.dispose()
    for (const rt of this.#atrousRTs) rt.dispose()
    for (const material of Object.values(this.#materials)) material.dispose()
    if (this.#blueNoiseTexture !== null) {
      releaseBlueNoise()
      this.#blueNoiseTexture = null
    }
    this.#quadMesh.material = null
    this.#renderer = null
    this.#dirtyMaterials.length = 0
  }
}

export { SSGINode }

/**
 * Creates an SSGINode: screen-space global illumination and ambient occlusion, denoised.
 *
 * @param {Node} beautyNode - The lit scene; converted to a texture node.
 * @param {TextureNode} depthNode - The scene's depth texture.
 * @param {TextureNode|SampleNode} normalNode - View-space normals: a texture node, or a sample() that returns the
 *   normal at a uv.
 * @param {TextureNode} velocityNode - Motion vectors, as three's `velocity` writes them.
 * @param {Camera} camera - The scene camera.
 * @param {object} [options] - See the constructor.
 * @returns {SSGINode}
 */
export const ssgi = (beautyNode, depthNode, normalNode, velocityNode, camera, options) =>
  new SSGINode(convertToTexture(beautyNode), depthNode, normalNode, velocityNode, camera, options)
