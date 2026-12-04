/**
 * ReflectionBlur - an SSRNode composite's rough reflections, blurred and smeared across the receiver, as a scatter
 *
 * A rough planar reflector blurs each reflected point by its own distance behind the mirror: depth of field of the
 * mirror image, focused on the reflector. The blur spreads each source by its own width rather than gathering each
 * pixel at one, so a reflection's light spreads past its outline as far as its own blur does, and misses need no width
 * at all:
 * - A half-resolution pass resolves each 2×2 quad's departure from the environment, `Δ = c·(L_ssr − L_env)` (what the
 *   composite adds, over F), at the quad's first hit, over the share of its pixels that hit, on every pixel rougher
 *   than a mirror (weight m, from 0 at roughness 0 to 1 at 0.15), and stores `(w·Δ, w)`, w = m·max(F).
 *   Its second attachment carries the level λ each source asks for (the cone `2·tanθ·s / (|P0| + s)` around the
 *   virtual image, its short axis, in px), weighted by the source's contrast. `blurShare` of the cone's variance goes
 *   here and the rest stays at the hit, up to pyramid level 1 (about 2 px): the colour pyramid is blind to depth, and
 *   wider it would take in what stands in front of the hit.
 * - A chain of halvings carries on what each level doesn't keep: a source's weights over the levels are quadratic
 *   B-splines in λ, so it spreads over the 3 levels around λ and its width has no kink at whole levels.
 * - Synthesis passes sum, coarse to fine, what each level keeps, each coarse level read as a cubic B-spline (4 bilinear
 *   fetches): the result is smooth in value, slope and curvature, with no creases at any level's texels. They smear
 *   each level along the projected normal (the footprint's aspect `(1/N·V)^smear`, as the GGX lobe's at grazing
 *   angles): a floor stretches its reflections vertically.
 * - The composite adds the pixel's own sharp resolve for the share level 0 keeps, and one B-spline read of the sum.
 *   Where hits and misses alternate (rays grazing under an object), level 0's local mean replaces the pixel's own Δ.
 * Every weight is smooth and nothing is jittered, so the blur holds still as the view moves. The chain adds 1 + 5 + 2
 * small passes (blurLevels 6) and renders only in frames whose graph reads its composite; pixels that keep no sharp
 * share skip the inline resolve.
 *
 *   const blur = new ReflectionBlur(context)               // SSRNode's, one per composite
 *   const parts = blur.parts({ p, spec, d, e, reflective }) // in the composite, at G-buffer pixel p
 *   If(parts.active, () => out.rgb.assign(blur.delta(parts, () => Lenv)))   // Δ, blurred
 *   blur.render(frame)                                     // in its update node, after the SSRNode's own
 */
import {
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  NodeMaterial,
  QuadMesh,
  RedFormat,
  RenderTarget,
  RendererUtils,
  Vector2,
} from 'three/webgpu'
import {
  abs,
  Break,
  clamp,
  dot,
  float,
  floor,
  Fn,
  If,
  ivec2,
  length,
  log2,
  Loop,
  max,
  min,
  mix,
  nodeObject,
  normalize,
  outputStruct,
  pow,
  property,
  screenCoordinate,
  select,
  sqrt,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl'
import { RawTextureNode } from './ColorPyramidNode.js'
import { compileQuad } from '../../../utils/compileQuad.js'
import { coneTangent, octDecode, pixelAngle, texelCentre, uvFromView, viewFromUV } from './newtonRayTrace.js'

export const BLUR_LEVELS_MIN = 2
export const BLUR_LEVELS_MAX = 8
export const SMEAR_TAPS_MAX = 8
// Roughness at or below which a pixel is a mirror and keeps its sharp resolve: three's floor, 0.045, where a material's
// roughness 0 lands (11/255 in ssrSpecular's 8 bits; 0.046 and up store 12/255 and above).
const MIRROR_ROUGHNESS = 0.046
// Roughness from which a pixel's reflection blurs in full; above a mirror's, the blur fades in from the sharp resolve.
// The blur scatters each pixel's light over the pixels around it: at a hard switch between blurred and sharp pixels (a
// puddle's rim), the blurred ones would give away light the sharp ones never return.
const BLUR_FULL_ROUGHNESS = 0.15
// σ per px of the cone's diameter D: the GGX reflected lobe's FWHM is 2.57α, the cone's 2.38α (coneTangent ≈ 1.19α),
// so a Gaussian of that FWHM has σ = 1.08·D / 2.355
const LOBE_SIGMA = 0.46
// The widest blur at the hit, as a colour pyramid level: about the 2 px that level 0's one resolve a quad needs as a
// prefilter. The pyramid is blind to depth, so wider, it takes in whatever stands in front of the hit on screen (a bar
// crossing before a pole tints the pole's reflection near the crossing); the receiver's blur takes the rest.
const HIT_LEVEL_MAX = 1
// The records that tell where hits and misses alternate: four 2×2 blocks around the quad, about 4 px out. [block's
// corner relative to the quad's first pixel]: the 16 records sorted by angle around the quad's centre, as
// [block, component].
const RING_BLOCKS = [
  [-3, -3],
  [5, -3],
  [5, 5],
  [-3, 5],
]
// a block's components, in textureGather's order: the texels (i0, j1), (i1, j1), (i1, j0), (i0, j0) around its corner
const RING = RING_BLOCKS.flatMap(([cx, cy], block) =>
  [
    [-1, 0],
    [0, 0],
    [0, -1],
    [-1, -1],
  ].map(([dx, dy], component) => ({ block, component, angle: Math.atan2(cy + dy - 0.5, cx + dx - 0.5) })),
)
  .sort((a, b) => a.angle - b.angle)
  .map(({ block, component }) => [block, component])
// smear taps at most this many σ of their level apart, so they merge without ripple
const SMEAR_SPACING_MAX = 1.5

// Where chain level ℓ lives: [target, mip]. A (half resolution) holds the even levels at mip ℓ, B (a quarter) the odd
// ones at mip ℓ − 1, so level ℓ is 2^(ℓ+1) px a texel and no level reads the target it renders into.
const chainSlot = (level) => (level % 2 === 0 ? [0, level] : [1, level - 1])

// The share of a pixel's reflection blurred across the receiver, m (ssrSpecular: √F and roughness): 0 for a mirror
const blurWeight = (spec) => ramp(float(MIRROR_ROUGHNESS), float(BLUR_FULL_ROUGHNESS), spec.a)

// A 1D Gaussian of σ source texels centred on a texel corner, to `radius` texels, as bilinear taps of two texels each:
// [offset in texels, weight]
function cornerTaps(sigma, radius) {
  const g = (x) => Math.exp((-x * x) / (2 * sigma * sigma))
  const side = []
  for (let j = 0; j < radius; j += 2) {
    const wa = g(j + 0.5)
    const wb = j + 1 < radius ? g(j + 1.5) : 0
    side.push([(wa * (j + 0.5) + wb * (j + 1.5)) / (wa + wb), wa + wb])
  }
  const total = 2 * side.reduce((sum, [, w]) => sum + w, 0)
  return [...side.map(([x, w]) => [-x, w / total]).reverse(), ...side.map(([x, w]) => [x, w / total])]
}

// Each chain level halves the last through the 4×4 bilinear taps of a Gaussian of σ √3 over 8×8 of its texels.
// Cascaded, a level's own σ settles where c² = (c² + v) / 4, v the kernel's variance: about 0.93 of its texels, so it
// holds almost nothing past its Nyquist limit and its texels don't swim as the view moves. (A 4× step would need about
// 100 taps for the same: latency-bound on the small levels.)
const HOP_SIGMA = Math.sqrt(3)
const HOP_RADIUS = 4
const HOP_TAPS = cornerTaps(HOP_SIGMA, HOP_RADIUS)
const HOP_VARIANCE = (() => {
  let moment = 0
  let total = 0
  for (let j = 0; j < HOP_RADIUS; j++) {
    const x = j + 0.5
    const w = Math.exp((-x * x) / (2 * HOP_SIGMA * HOP_SIGMA))
    moment += w * x * x
    total += w
  }
  return moment / total
})()
// read as a cubic B-spline (+1/3 texel²), and again through the finer synthesis reads, level ℓ ≥ 1 holds a source at
// σ ≈ SCATTER_SIGMA·2^(ℓ+1) px. A source spreads over the 3 levels around its λ by quadratic B-spline weights, which
// widen it: Σ_l B2(λ − l)·4^l ≈ 1.27·4^λ. The level whose mixture has σ LOBE_SIGMA·D is log2(SCATTER_SCALE·D).
const SCATTER_SIGMA = Math.sqrt(HOP_VARIANCE / 3 + 1 / 3 + 1 / 48)
const SCATTER_SCALE = LOBE_SIGMA / (2 * SCATTER_SIGMA * Math.sqrt(1.265))

const _quadMesh = new QuadMesh()

const max3 = (v) => max(v.x, max(v.y, v.z))

// smoothstep from a to b; a hard step at a when a ≥ b, where WGSL's smoothstep is indeterminate
const ramp = (a, b, x) => {
  const t = clamp(x.sub(a).div(max(b.sub(a), 1e-6)), 0, 1)
  return t.mul(t).mul(t.mul(-2).add(3))
}

// The quadratic B-spline's cumulative over integer shifts, Σ_(l ≥ 0) B2(x − l − 1.5): 0 below x = 0, 1 above 2, C1
const bsplineStep = (x) => {
  const t = clamp(x, 0, 2)
  const r = float(2).sub(t)
  return select(t.lessThan(1), t.mul(t).mul(0.5), float(1).sub(r.mul(r).mul(0.5)))
}

// The share of what arrives at level k that goes on to level k + 1, for a source at level λ (k a number). A source's
// level weights are B2(λ − l), levels 0 and K taking the tails: it spreads over the 3 levels around λ, C1 in λ, so its
// width has no kink at integer levels. Σ_(l > k) / Σ_(l ≥ k) of the weights.
const passOn = (lam, k) => {
  const after = bsplineStep(lam.sub(k - 0.5))
  if (k === 0) return after
  return after.div(max(bsplineStep(lam.sub(k - 1.5)), 1e-6))
}

// `fetch` (a bilinear read) at uvT as a cubic B-spline of a texture of `size` texels, in 4 fetches (Sigg & Hadwiger,
// "Fast Third-Order Texture Filtering", GPU Gems 2 ch. 20): continuous in value, slope and curvature, so a magnified
// level shows no creases at its texels
const bsplineRead = (fetch, uvT, size) => {
  const coord = uvT.mul(size).sub(0.5)
  const i = floor(coord)
  const f = coord.sub(i)
  const f2 = f.mul(f)
  const f3 = f2.mul(f)
  const w0 = f.oneMinus().mul(f.oneMinus()).mul(f.oneMinus()).div(6)
  const w1 = f3.mul(3).sub(f2.mul(6)).add(4).div(6)
  const w2 = f3.mul(-3).add(f2.mul(3)).add(f.mul(3)).add(1).div(6)
  const w3 = f3.div(6)
  const g0 = w0.add(w1).toVar()
  const g1 = w2.add(w3).toVar()
  const uv0 = i.sub(0.5).add(w1.div(g0)).div(size).toVar()
  const uv1 = i.add(1.5).add(w3.div(g1)).div(size).toVar()
  return fetch(uv0)
    .mul(g0.x.mul(g0.y))
    .add(fetch(vec2(uv1.x, uv0.y)).mul(g1.x.mul(g0.y)))
    .add(fetch(vec2(uv0.x, uv1.y)).mul(g0.x.mul(g1.y)))
    .add(fetch(uv1).mul(g1.x.mul(g1.y)))
}

export class ReflectionBlur {
  #ctx
  #label
  #levels = 0
  #fit = 0 // the levels rendered: the chain's levels, or fewer where the targets have no such mip
  #fitMax = 0 // the levels the targets hold
  #synthFit = 0
  #width = 0
  #height = 0
  #lastFrameId = -1
  #maxLevelU
  #targets
  #raw
  #content0
  #moment0
  #noise0
  #sizeU
  #texelU
  #sizeOf = () => [1, 1]
  #materials = []
  #synth = []
  #synthTargets = new Map()
  #u1
  #u1SizeU = uniform(new Vector2(1, 1))
  #rendererState = {}
  #compiled = new WeakSet() // the passes' nodes compiled or drawn, so a compile skips them

  /**
   * @param {object} context - What the blur builds on, from its SSRNode: `node` itself, its `label`, the chain's
   *   `levels`, the composite's `env(p, spec, d, e)` (L_env at G-buffer pixel p), the uniforms `u`, the trace's
   *   `camera`, `gBuffer`, `resolution`, `traceResolution`, `perspective` and `record`, its `reflective(spec, depth)`,
   *   `resolve(p, options)` and `size()`, and `textureNode(texture)`: a texture whose readers render the blur first.
   */
  constructor(context) {
    this.#ctx = context
    this.#label = context.label
    this.#maxLevelU = uniform(context.levels - 1)
    // attachment 0: (w·Δ, w); attachment 1: (c·λ, c, w·v). w·Δ and the moment (c·λ, c) arrive at each level and are
    // split there (see passOn); w and w·v are plain local means. A's attachment 2 (R16F): level 0's noise.
    this.#targets = [3, 2].map((count) => {
      const target = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType, generateMipmaps: false, count })
      if (count === 3) target.textures[2].format = RedFormat
      for (const t of target.textures) {
        t.minFilter = LinearMipmapLinearFilter
        t.magFilter = LinearFilter
        t.mipmaps.length = 0
        t.mipmaps.push({})
      }
      return target
    })
    this.#raw = this.#targets.map((t) => t.textures.map((texture) => nodeObject(new RawTextureNode(texture))))
    const [content0, moment0, noise0] = this.#targets[0].textures
    this.#content0 = nodeObject(context.textureNode(content0))
    this.#moment0 = nodeObject(context.textureNode(moment0))
    this.#noise0 = nodeObject(context.textureNode(noise0))
    // level ℓ's size, and its source texel (level ℓ − 1's)
    this.#sizeU = Array.from({ length: BLUR_LEVELS_MAX }, () => uniform(new Vector2(1, 1)))
    this.#texelU = Array.from({ length: BLUR_LEVELS_MAX }, () => uniform(new Vector2(1, 1)))
    // the composite reads U_1
    this.#u1 = nodeObject(context.textureNode(this.#synthTarget(1).texture))
    this.#materials.push(new NodeMaterial())
    this.rebuild()
    this.setLevels(context.levels)
  }

  /** Names the materials and targets after the SSRNode's label. */
  setLabel(label) {
    this.#label = label
    this.#name()
  }

  /** The chain at `levels` levels: the halvings it lacks, and a re-fit on the next frame. */
  setLevels(levels) {
    this.#levels = levels
    for (let level = this.#materials.length; level < levels; level++) this.#materials.push(this.#levelPass(level))
    this.#fit = 0
    this.#name()
  }

  /**
   * Level 0: each 2×2 quad's reflection, as its first hit resolves it (with its share of the cone blurred at the hit)
   * over the share of the quad's pixels that hit, weighted by w = m·max(F): the chain is blind to which surface a texel
   * belongs to, and a dielectric's Δ (a red ball's lower half, reflecting the lit floor) would otherwise reach a metal
   * floor's blur at the metal's F, 20× too bright. The moment carries the blur level each source asks for, weighted by
   * its contrast c. Rebuilt when the SSRNode's inputs, resolutionScale or pyramid change, as it resolves inline. A new
   * colour node changes the material's cache key: needsUpdate alone keeps the compiled shader.
   */
  rebuild() {
    const ctx = this.#ctx
    const { node, u, env } = ctx
    const material = this.#materials[0]
    const out0 = property('vec4')
    const out1 = property('vec4')
    const out2 = property('vec4')
    material.colorNode = Fn(() => {
      const content = vec4(0).toVar()
      const moment = vec4(0).toVar()
      const mixed = float(0).toVar()
      if (!node.inert) {
        const camera = ctx.camera
        const res = ctx.resolution
        const tr = ctx.traceResolution
        const full = node.resolutionScale === 1
        const q = floor(screenCoordinate.xy).toVar()
        // the pixel resolved: the quad's first hit, else its first traced pixel; at scale 0.5 its first pixel, where
        // the resolve upsamples the records around it
        let rep = q.mul(2)
        let hits = null
        let traced = null
        if (full) {
          // the 2×2 records around corner (x, y) of the quad's first pixel, in textureGather's order, as clamped
          // loads: a gather needs a filtering sampler, which WebGPU won't pair with a float32 texture without
          // float32-filterable
          const record = ctx.record
          const last = ivec2(tr).sub(ivec2(1)).toVar()
          const load = (x, y) => record.load(clamp(ivec2(q.mul(2).add(vec2(x, y))), ivec2(0), last)).toVar()
          const around = (x, y) => [load(x - 1, y), load(x, y), load(x, y - 1), load(x - 1, y - 1)]
          // the quad's 4 records (s, d0): (0, 1), (1, 1), (1, 0), (0, 0)
          const quad = around(1, 1)
          const offsets = [vec2(0, 1), vec2(1, 1), vec2(1, 0), vec2(0, 0)]
          const isHit = quad.map((r) => r.x.greaterThan(0))
          const isTraced = quad.map((r) => r.y.greaterThan(0))
          hits = isHit.reduce((sum, h) => sum.add(select(h, float(1), float(0))), float(0)).toVar()
          traced = isTraced.reduce((sum, h) => sum.add(select(h, float(1), float(0))), float(0)).toVar()
          // the first hit (in the order (0, 0), (1, 0), (0, 1), (1, 1)), else the first traced pixel
          const order = [3, 2, 0, 1]
          const firstTraced = order.reduceRight((acc, k) => select(isTraced[k], offsets[k], acc), offsets[3])
          rep = q.mul(2).add(order.reduceRight((acc, k) => select(isHit[k], offsets[k], acc), firstTraced))
          // where rays graze past what screen space holds (under an object), they hit and miss in clumps, which the
          // sharp resolve would show as speckle: around the quad, hits and misses change 4 or more times there, where
          // an outline crossing does twice. Only quads that mix hits and misses look. The composite fills it in (see
          // #blurAt). At scale 0.5 the records move with the jitter in 2 px steps, and a fill from them flickers.
          If(hits.greaterThan(0).and(hits.lessThan(traced)), () => {
            const blocks = RING_BLOCKS.map(([x, y]) => around(x, y))
            const ring = RING.map(([block, component]) =>
              select(blocks[block][component].x.greaterThan(0), float(1), float(0)),
            )
            const changes = ring.reduce((sum, h, k) => sum.add(abs(h.sub(ring[(k + 1) % ring.length]))), float(0))
            mixed.assign(ramp(float(3.5), float(6.5), changes))
          })
        }
        const p = min(rep, res.sub(1)).toVar()
        const spec = node.specularNode.load(ivec2(p)).toVar()
        const d = node.linearDepthNode.load(ivec2(p)).r.toVar()
        If(ctx.reflective(spec, d), () => {
          const m = blurWeight(spec).toVar()
          If(m.greaterThan(0), () => {
            const e = node.normalsNode.load(ivec2(p)).toVar()
            const w = m.mul(max3(spec.rgb.mul(spec.rgb))).toVar()
            // the shares of the quad that are traced (w's local mean) and that hit (the reflection's coverage)
            const wMean = full ? w.mul(traced).mul(0.25) : w
            const uv0 = texelCentre(ctx.gBuffer, p).toVar()
            const P0 = viewFromUV(camera, uv0, d).toVar()
            // the flat normal: a normal map would scatter the smear's axis and aspect from pixel to pixel
            const Ng = octDecode(e.xy).toVar()
            const V = ctx.perspective ? normalize(P0) : vec3(0, 0, -1)
            const NoV = clamp(dot(Ng, V.negate()), 1e-3, 1)
            // the footprint's aspect, (1/N·V)^smear along the projected normal, up to what smearTaps taps reach
            const n = float(u.smearTaps)
            const reachable = sqrt(
              n
                .mul(n)
                .sub(1)
                .mul((SMEAR_SPACING_MAX * SMEAR_SPACING_MAX) / 12)
                .add(1),
            )
            const aspect = clamp(pow(float(1).div(NoV), u.smear), 1, min(u.smearMaxAspect, reachable)).toVar()
            const dirPx = uvFromView(camera, P0.add(Ng.mul(d.mul(0.01))))
              .sub(uv0)
              .mul(res)
              .toVar()
            const len = length(dirPx)
            const dir = select(len.greaterThan(1e-6), dirPx.div(len), vec2(0, 1))
            moment.zw.assign(dir.mul(aspect.sub(1)).mul(wMean))
            content.a.assign(wMean)
            // blurred: it reads the steadied colour at every level
            const hitLevel = this.#hitLevel(float(1))
            const resolved = ctx.resolve(p, { spec, depth: d, normals: e, hitLevel, blurred: true })
            const ssr = resolved.out.toVar()
            If(ssr.a.greaterThan(0), () => {
              const departure = ssr.rgb
                .sub(env(p, spec, d, e))
                .mul(ssr.a)
                .toVar()
              const cover = full ? hits.mul(0.25) : float(1)
              const wc = w.mul(cover).toVar()
              content.rgb.assign(departure.mul(wc))
              // the level it blurs to: the cone around the virtual image at |P0| + s, its short axis, less the share
              // blurred at the hit
              const D = coneTangent(spec.a)
                .mul(2)
                .mul(this.#reachOf(resolved.s, length(P0)))
                .div(pixelAngle(camera, res))
                .mul(u.blurScale)
                .mul(sqrt(float(1).sub(resolved.kept)))
              const lam = clamp(log2(max(D.div(aspect).mul(SCATTER_SCALE), 2 ** -20)), -0.5, this.#maxLevelU)
              // its contrast, bounded: a bright source's level wins over a dull one's where they mix
              const x = max3(abs(departure))
              const c = wc.mul(x.div(x.add(1)))
              moment.xy.assign(vec2(c.mul(lam), c))
            })
          })
        })
      }
      out0.assign(content)
      out1.assign(moment)
      out2.assign(vec4(mixed, 0, 0, 0))
      return vec4(0)
    })()
    material.outputNode = outputStruct(out0, out1, out2)
    material.needsUpdate = true
  }

  // ── In the composite ────────────────────────────────────────────────

  /**
   * What Δ = c·(L_ssr − L_env) at G-buffer pixel p is made of: the share `sharp` of the pixel's own reflection `ssr`
   * (level 0's local mean `gathered` where hits and misses alternate, by `noise`), plus the blurred one with weight t.
   * `active`: whether any of it is there.
   */
  parts({ p, spec, d, e, reflective }) {
    const t = float(0).toVar()
    const sharp = float(1).toVar()
    const blurred = vec3(0).toVar()
    const noise = float(0).toVar()
    const gathered = vec3(0).toVar()
    If(reflective, () => {
      this.#blurAt({ p, spec, blurred, t, sharp, noise, gathered })
    })
    const ssr = vec4(0).toVar()
    If(sharp.greaterThan(0), () => {
      // where the blur takes over, only its share of the cone is blurred at the hit, as in the chain
      ssr.assign(this.#ctx.resolve(p, { spec, depth: d, normals: e, hitLevel: this.#hitLevel(t) }).out)
    })
    const active = ssr.a.greaterThan(0).or(t.greaterThan(0)).or(noise.greaterThan(0))
    return { ssr, t, sharp, blurred, noise, gathered, active }
  }

  /** Δ from parts(), inside its `active` branch; `Lenv()` is L_env at the pixel, read only where it hits. */
  delta({ ssr, t, sharp, blurred, noise, gathered }, Lenv) {
    const delta = vec3(0).toVar()
    If(ssr.a.greaterThan(0), () => {
      delta.assign(ssr.rgb.sub(Lenv()).mul(ssr.a))
    })
    return mix(delta, gathered, noise).mul(sharp).add(blurred.mul(t))
  }

  // ── Frame ───────────────────────────────────────────────────────────

  /** Renders the chain once per frame, after the SSRNode's own update; its composite's readers call it. */
  render(frame) {
    if (this.#lastFrameId === frame.frameId || this.#ctx.size()[0] === 0) return
    this.#lastFrameId = frame.frameId
    const { renderer } = frame
    this.#fitSize()
    if (this.#fit < 2) return
    // a pass drawn has its pipeline: compile() skips it
    this.#rendererState = RendererUtils.resetRendererState(renderer, this.#rendererState)
    for (let level = 0; level < this.#fit; level++) {
      const [target, mip] = chainSlot(level)
      const material = this.#materials[level]
      _quadMesh.material = material
      _quadMesh.name = material.name
      renderer.setRenderTarget(this.#targets[target], 0, mip)
      _quadMesh.render(renderer)
      this.#compiled.add(material.colorNode)
    }
    for (const { material, target } of this.#synth) {
      _quadMesh.material = material
      _quadMesh.name = material.name
      renderer.setRenderTarget(target)
      _quadMesh.render(renderer)
      this.#compiled.add(material.fragmentNode)
    }
    RendererUtils.restoreRendererState(renderer, this.#rendererState)
  }

  /** Compiles the passes not drawn or compiled yet, at the SSRNode's current size: one promise each. */
  compile(renderer) {
    this.#fitSize()
    if (this.#fit < 2) return []
    const passes = [
      ...this.#materials.slice(0, this.#fit).map((material, level) => {
        const [target, mip] = chainSlot(level)
        return { material, node: material.colorNode, target: this.#targets[target], mip }
      }),
      ...this.#synth.map(({ material, target }) => ({ material, node: material.fragmentNode, target, mip: 0 })),
    ]
    return passes
      .filter(({ node }) => !this.#compiled.has(node))
      .map(({ material, node, target, mip }) =>
        compileQuad(renderer, _quadMesh, material, target, mip).then(() => this.#compiled.add(node)),
      )
  }

  dispose() {
    for (const target of this.#targets) target.dispose()
    for (const material of this.#materials) material.dispose()
    for (const { material } of this.#synth) material.dispose()
    for (const target of this.#synthTargets.values()) target.dispose()
  }

  // ── Chain ───────────────────────────────────────────────────────────

  // Names the materials and targets after the label.
  #name() {
    const label = `${this.#label}.Blur`
    this.#targets.forEach((target, i) => {
      const name = `${label}.${i === 0 ? 'A' : 'B'}`
      target.textures[0].name = name
      target.textures[1].name = `${name}.Moment`
      if (target.textures[2]) target.textures[2].name = `${name}.Noise`
    })
    this.#materials.forEach((material, level) => {
      material.name = level === 0 ? `${label}.Radiance` : `${label}.Level${level}`
    })
    for (const { j, material } of this.#synth) material.name = `${label}.Synthesis${j}`
    for (const [j, target] of this.#synthTargets) target.texture.name = `${label}.U${j}`
  }

  // The synthesis target of level j, at that level's size
  #synthTarget(j) {
    if (!this.#synthTargets.has(j)) {
      const target = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType, generateMipmaps: false })
      target.texture.minFilter = LinearFilter
      target.texture.magFilter = LinearFilter
      this.#synthTargets.set(j, target)
    }
    return this.#synthTargets.get(j)
  }

  // The pyramid level blurred at the hit, by how far (0–1) the receiver's blur takes over: the cone narrowed to
  // `1 − blurShare` of its variance, up to HIT_LEVEL_MAX.
  #hitLevel(blurred) {
    const u = this.#ctx.u
    return (cone) => {
      const narrowed = cone.add(log2(max(float(1).sub(u.blurShare), 2 ** -20)).mul(0.5))
      return mix(cone, min(narrowed, float(HIT_LEVEL_MAX)), blurred)
    }
  }

  // Level ℓ: what goes on from level ℓ − 1, halved through HOP_TAPS
  #levelPass(level) {
    const material = new NodeMaterial()
    const texel = this.#texelU[level]
    const [from, fromMip] = chainSlot(level - 1)
    const [source, momentSource] = this.#raw[from]
    const mip = float(fromMip)
    const outC = property('vec4')
    const outM = property('vec4')
    material.colorNode = Fn(() => {
      const p = uv().toVar()
      // each tap goes on by the share its own moment gives and carries that moment along, so the moment reaches as far
      // as the content and what goes on from a texel is what #stayAt doesn't keep there
      const sumC = vec4(0).toVar()
      const sumM = vec4(0).toVar()
      for (const [dx, wx] of HOP_TAPS) {
        for (const [dy, wy] of HOP_TAPS) {
          const at = p.add(texel.mul(vec2(dx, dy))).toVar()
          const c = source.sample(at).level(mip)
          const mo = momentSource.sample(at).level(mip).toVar()
          const go = passOn(mo.x.div(max(mo.y, 1e-6)), level - 1).toVar()
          sumC.addAssign(vec4(c.rgb.mul(go), c.a).mul(wx * wy))
          sumM.addAssign(vec4(mo.xy.mul(go), mo.zw).mul(wx * wy))
        }
      }
      outC.assign(sumC)
      outM.assign(sumM)
      return vec4(0)
    })()
    material.outputNode = chainSlot(level)[0] === 0 ? outputStruct(outC, outM, vec4(0)) : outputStruct(outC, outM)
    return material
  }

  // The synthesis passes for a chain whose top level is K: U_j = level j + level j + 1 + U_(j+2) read as a cubic
  // B-spline, from the top down to U_1, so every level ≥ 1 reaches the screen through a B-spline. [{ j, next }]: next is
  // U's level (the top's own content when next = K), null for K = 1.
  #synthesisPlan(K) {
    const plan = []
    if (K === 1) plan.push({ j: 1, next: null })
    for (let c = K; c > 1;) {
      const j = Math.max(c - 2, 1)
      plan.push({ j, next: c })
      c = j
    }
    return plan
  }

  // The content that stays at level k, around uvT (a bilinear read): what arrives there times its share
  #stayAt(k, uvT, K) {
    const [target, mip] = chainSlot(k)
    const [source, momentSource] = this.#raw[target]
    const c = source.sample(uvT).level(float(mip))
    if (k === K) return c
    const mo = momentSource.sample(uvT).level(float(mip))
    return vec4(c.rgb.mul(passOn(mo.x.div(max(mo.y, 1e-6)), k).oneMinus()), c.a)
  }

  // Builds the synthesis passes for top level K (see #synthesisPlan). Each smears the levels it reads first along the
  // footprint's long axis: smearTaps taps, spaced to add (a² − 1)·σ² to that level's σ² (the aspect a from the plain
  // local mean of w·v at the pass's level).
  #buildSynthesis(K) {
    for (const s of this.#synth) s.material.dispose()
    this.#synth = []
    const u = this.#ctx.u
    const res = this.#ctx.resolution
    const plan = this.#synthesisPlan(K)
    const uNodes = new Map()
    for (const { j, next } of plan) {
      const material = new NodeMaterial()
      const items = [{ level: j, read: 'stay' }]
      if (next !== null && j + 1 < next) items.push({ level: j + 1, read: 'stay' })
      if (next === K) items.push({ level: K, read: 'stayBSpline' })
      else if (next !== null) items.push({ level: next, read: 'u' })
      material.fragmentNode = Fn(() => {
        const p = uv().toVar()
        const [target, mip] = chainSlot(j)
        const [source, momentSource] = this.#raw[target]
        const wMean = source.sample(p).level(float(mip)).a.toVar()
        const v = momentSource.sample(p).level(float(mip)).zw.div(max(wMean, 1e-6)).toVar()
        const stretch = length(v).toVar() // a − 1
        const dir = select(stretch.greaterThan(1e-4), v.div(max(stretch, 1e-4)), vec2(0, 1)).toVar()
        const a = stretch.add(1)
        const n = float(u.smearTaps)
        // the spacing per σ that adds (a² − 1)·σ² with n box taps
        const spacing = sqrt(
          a
            .mul(a)
            .sub(1)
            .mul(12)
            .div(max(n.mul(n).sub(1), 1)),
        ).toVar()
        const sum = vec3(0).toVar()
        const wTop = float(0).toVar()
        for (const item of items) {
          const read = (at) => {
            if (item.read === 'stay') return this.#stayAt(item.level, at, K)
            if (item.read === 'stayBSpline') {
              return bsplineRead((t) => this.#stayAt(K, t, K), at, this.#sizeU[K])
            }
            return bsplineRead((t) => uNodes.get(item.level).sample(t).level(0), at, this.#sizeU[item.level])
          }
          if (item.read === 'u') {
            const value = read(p)
            sum.addAssign(value.rgb)
            wTop.assign(max(wTop, value.a))
            continue
          }
          if (item.level !== j) wTop.assign(max(wTop, read(p).a))
          const step = dir
            .mul(spacing.mul(SCATTER_SIGMA * 2 ** (item.level + 1)))
            .div(res)
            .toVar()
          Loop(SMEAR_TAPS_MAX, ({ i }) => {
            const k = float(i)
            If(k.greaterThanEqual(n), () => {
              Break()
            })
            sum.addAssign(read(p.add(step.mul(k.sub(n.sub(1).mul(0.5))))).rgb.div(n))
          })
        }
        // alpha: the largest of the plain local means of w at this level and the coarser ones
        return vec4(sum, max(wMean, wTop))
      })()
      const target = this.#synthTarget(j)
      uNodes.set(j, nodeObject(new RawTextureNode(target.texture)))
      this.#synth.push({ j, material, target })
    }
    this.#synthFit = K
    this.#name()
  }

  // Sizes the chain to the G-buffer (A at half resolution, B a quarter, with the mips of BLUR_LEVELS_MAX levels, so a
  // change of levels needs no new targets) and fits the levels to the mips they have.
  #fitSize() {
    const [width, height] = this.#ctx.size()
    const resized = this.#width !== width || this.#height !== height
    if (resized) {
      this.#width = width
      this.#height = height
      const wA = Math.max(1, Math.ceil(width / 2))
      const hA = Math.max(1, Math.ceil(height / 2))
      const bases = [
        [wA, hA],
        [Math.max(1, Math.floor(wA / 2)), Math.max(1, Math.floor(hA / 2))],
      ]
      const mips = bases.map(([w, h]) => Math.floor(Math.log2(Math.max(w, h))) + 1)
      // the levels whose mip exists, from 0
      let fitMax = 0
      while (fitMax < BLUR_LEVELS_MAX && chainSlot(fitMax)[1] < mips[chainSlot(fitMax)[0]]) fitMax++
      this.#fitMax = fitMax
      const counts = [1, 1]
      for (let level = 0; level < fitMax; level++) {
        const [target, mip] = chainSlot(level)
        counts[target] = Math.max(counts[target], mip + 1)
      }
      this.#targets.forEach((target, i) => {
        for (const t of target.textures) {
          t.mipmaps.length = 0
          for (let k = 0; k < counts[i]; k++) t.mipmaps.push({})
        }
        target.setSize(...bases[i])
      })
      this.#sizeOf = (level) => {
        const [target, mip] = chainSlot(level)
        const [w, h] = bases[target]
        return [Math.max(1, Math.floor(w / 2 ** mip)), Math.max(1, Math.floor(h / 2 ** mip))]
      }
      for (let level = 0; level < BLUR_LEVELS_MAX; level++) this.#sizeU[level].value.set(...this.#sizeOf(level))
      // level ℓ reads level ℓ − 1
      for (let level = 1; level < BLUR_LEVELS_MAX; level++) {
        const [w, h] = this.#sizeOf(level - 1)
        this.#texelU[level].value.set(1 / w, 1 / h)
      }
    }
    const fit = Math.min(this.#levels, this.#fitMax)
    if (!resized && fit === this.#fit) return
    this.#fit = fit
    this.#maxLevelU.value = fit - 1
    if (fit >= 2) {
      if (this.#synthFit !== fit - 1) this.#buildSynthesis(fit - 1)
      for (const { j, target } of this.#synth) target.setSize(...this.#sizeOf(j))
      this.#u1SizeU.value.set(...this.#sizeOf(1))
    }
  }

  // A hit's reach: s / (|P0| + s), the share of the cone at infinity its footprint has; s itself (m) when orthographic
  #reachOf(s, dist0) {
    return this.#ctx.perspective ? s.div(dist0.add(s)) : s
  }

  // The receiver-space blur at G-buffer pixel p: the blurred Δ, its weight t, the share of the pixel's own Δ that stays
  // sharp (1 where t is 0), and where hits and misses alternate (noise), the local mean that replaces that Δ
  #blurAt({ p, spec, blurred, t, sharp, noise, gathered }) {
    const m = blurWeight(spec).toVar()
    // the pixel's own weight in the chain
    const w = m.mul(max3(spec.rgb.mul(spec.rgb))).toVar()
    If(m.greaterThan(0).and(this.#maxLevelU.greaterThan(0.5)), () => {
      const uv0 = texelCentre(this.#ctx.gBuffer, p).toVar()
      // level 0's share stays at the pixel, unblurred: it is read once there, at full resolution, as the sharp resolve
      const mo = this.#moment0.sample(uv0).level(0)
      const stays = select(mo.y.greaterThan(1e-6), passOn(mo.x.div(max(mo.y, 1e-6)), 0).oneMinus(), float(1))
      const U = bsplineRead((at) => this.#u1.sample(at).level(0), uv0, this.#u1SizeU).toVar()
      // where a stronger reflector dominates the footprint (a dielectric ball on a metal floor), how much this pixel's
      // own Δ can count in it: below 1 it keeps its sharp resolve instead. U.a is the largest local mean of w over the
      // levels, so no other surface's light reaches a pixel more than its own weight's worth.
      const meanW = U.a
      const coverage = clamp(meanW.div(max(w, 1e-6)).mul(4), 0, 1)
      const dominance = ramp(float(0.25), float(0.75), w.div(max(meanW, 1e-6)))
      t.assign(m.mul(coverage).mul(dominance))
      blurred.assign(U.rgb.div(max(max(w, meanW), 1e-6)))
      sharp.assign(mix(float(1), stays, t))
      // where hits and misses alternate, the sharp share is level 0's mean over about 8×8 px instead of the pixel's own
      // Δ: holes and speckle take the hits around them. A mean, unlike a wider blur of those sources, adds no light
      // where it meets the sharp ones around.
      noise.assign(this.#noise0.sample(uv0).level(0).r.mul(t))
      If(noise.greaterThan(0).and(stays.greaterThan(0)), () => {
        const G = bsplineRead((at) => this.#content0.sample(at).level(0), uv0, this.#sizeU[0])
        gathered.assign(G.rgb.div(max(G.a, 1e-6)))
      })
    })
  }
}
