/**
 * StableColor - the colour SSR reflects, steadied over frames
 *
 * Under a jittered camera (TRAA, TAAU), a thin bright line covers a different number of pixel centres from frame to
 * frame, so the light it puts on screen pulses. A blurred reflection spreads that into a smooth band whose brightness
 * pulses with it, and a smooth band is what anti-aliasing's colour clamp lets through. Each pixel here blends last
 * frame's result, reprojected, with this frame's colour at `BLEND`, so a thin line's coverage averages out.
 *
 * - The history lives on a pixel grid that holds still under the jitter, where a still camera reads it back at its own
 *   texel centres: resampled every frame to follow the jitter, it would soften a little more each time. Each texel
 *   averages the samples the jitter put around it, so it stands at the jitter's mean offset, weighted as the history
 *   weighs its frames. What readers get is that history resampled once from there onto this frame's jittered pixels, so
 *   it lines up with the colour whatever frame the history began on.
 * - A texel that hasn't moved for `MOTION_FRAMES` frames keeps its history whole: it averages only what its own pixel
 *   showed, so a history outside this frame's range is a thin line that fell between pixel centres, not something
 *   gone. Clipped, the line's average would drop in those frames and climb back after, a dip that recurs with the
 *   jitter: a blink. A light switching is caught by the test below.
 * - A texel that moved, or that something moved over, clips a history outside the current 3×3 neighbourhood's colour
 *   range to it (something moved away), unless its brightness stays within the range the neighbourhood showed over the
 *   last frames: a line thinner than a pixel can fall between the pixel centres for a few frames, and clipping it then
 *   would dim it. That remembered range shrinks faster than a history fades, so a history of something now gone falls
 *   outside it within a few frames.
 * - A neighbourhood whose mean brightness changes several-fold from one frame to the next (a light switching) drops
 *   its history, so the switch shows at once.
 *
 * Under a still, unjittered camera the result is the colour itself.
 *
 *   const stable = new StableColor(colorNode, { resolution, reproject: (p, uv) => uvPrev })
 *   reader: stable.node                                      // the steadied colour, on the colour's pixels
 *   in updateBefore, after the colour renders:   stable.render(renderer, historyValid, offset, previousOffset)
 *                                                // or stable.bypass()
 *
 * Attachments: the history, with the neighbourhood's mean luminance in alpha for the next frame's switch test; the
 * readers' colour; the remembered luminance range (highest, lowest) and how lately the texel moved (1 when it moves,
 * down to 0 over `MOTION_FRAMES` frames).
 */
import { FloatType, HalfFloatType, LinearFilter, NodeMaterial, QuadMesh, RenderTarget, Vector2 } from 'three/webgpu'
import {
  Fn,
  abs,
  clamp,
  float,
  floor,
  ivec2,
  luminance,
  max,
  min,
  mix,
  outputStruct,
  property,
  screenCoordinate,
  select,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl'
import { RawTextureNode } from './ColorPyramidNode.js'
import { compileQuad } from '../../../utils/compileQuad.js'

// This frame's share of each pixel: about ten frames of history.
const BLEND = 0.1
// The share of the remembered range's reach past this frame's that carries to the next frame. Below 1 − BLEND, so
// the range shrinks faster than a history fades.
const RANGE_MEMORY = 0.75
// Ratio of a neighbourhood's mean luminance to last frame's from which its history fades out, and where it's gone.
const SWITCH_RATIO = [2, 3]
// Luminance added to both sides of that ratio, so noise in the dark doesn't count as a switch. Low: where nothing
// moves, this test alone drops a history, and the faint glow around a light that switches should follow it.
const SWITCH_FLOOR = 0.002
// px: how far the projection's offset may move from the history's mean and still count as jitter
const JITTER_MAX = 2
// px per frame below which a texel counts as still
const STILL_SHIFT = 0.05
// Frames a texel keeps clipping after it last moved: a history's length, so one stale when the motion ended is gone
const MOTION_FRAMES = Math.round(1 / BLEND)

const _quadMesh = new QuadMesh()

// The history at `uv` through a Catmull-Rom filter, in 5 bilinear taps (the corners dropped, the rest renormalised):
// sharper than bilinear between texels, and exact at a texel's centre.
function catmullRom(history, uv, size) {
  const pos = uv.mul(size)
  const t1 = floor(pos.sub(0.5)).add(0.5)
  const f = pos.sub(t1)
  const w0 = f.mul(f.mul(f.mul(-0.5).add(1)).sub(0.5))
  const w1 = f.mul(f).mul(f.mul(1.5).sub(2.5)).add(1)
  const w2 = f.mul(f.mul(f.mul(-1.5).add(2)).add(0.5))
  const w3 = f.mul(f).mul(f.mul(0.5).sub(0.5))
  const w12 = w1.add(w2)
  const t0 = t1.sub(1).div(size)
  const t12 = t1.add(w2.div(w12)).div(size)
  const t3 = t1.add(2).div(size)
  const at = (x, y) => history.sample(vec2(x, y)).level(0).rgb
  const weights = [w0.x.mul(w12.y), w12.x.mul(w0.y), w12.x.mul(w12.y), w3.x.mul(w12.y), w12.x.mul(w3.y)]
  const taps = [at(t0.x, t12.y), at(t12.x, t0.y), at(t12.x, t12.y), at(t3.x, t12.y), at(t12.x, t3.y)]
  const sum = taps.reduce((acc, tap, k) => acc.add(tap.mul(weights[k])), vec3(0))
  const total = weights.reduce((acc, w) => acc.add(w), float(0))
  return sum.div(total).max(0)
}

const inside = (uv) =>
  uv.x.greaterThanEqual(0).and(uv.x.lessThanEqual(1)).and(uv.y.greaterThanEqual(0)).and(uv.y.lessThanEqual(1))

export class StableColor {
  #colorNode
  #resolution
  #reproject
  #targets
  #history
  #range
  #material = new NodeMaterial()
  #validU = uniform(0)
  // the jitter, as uv offsets from the history's mean
  #offsetU = uniform(new Vector2())
  #previousOffsetU = uniform(new Vector2())
  // the projection's mean offset over the frames in the history, weighted as it weighs them
  #mean = new Vector2()
  #write = 0
  #compiled = null // the material's colorNode compiled or drawn

  /**
   * @param {TextureNode} colorNode - The colour to steady.
   * @param {object} options
   * @param {UniformNode} options.resolution - The colour's size in pixels.
   * @param {Function} options.reproject - `(p, uv) => uv` last frame showed what pixel `p` shows at `uv` at, both on
   *   jittered grids.
   * @param {string} [options.label='SSR'] - Prefix of the targets' and material's names.
   */
  constructor(colorNode, { resolution, reproject, label = 'SSR' }) {
    this.#colorNode = colorNode
    this.#resolution = resolution
    this.#reproject = reproject
    const type = colorNode.value?.type === FloatType ? FloatType : HalfFloatType
    this.#targets = [0, 1].map(() => {
      const target = new RenderTarget(1, 1, { depthBuffer: false, type, generateMipmaps: false, count: 3 })
      target.textures[2].type = HalfFloatType
      for (const texture of target.textures) {
        texture.minFilter = LinearFilter
        texture.magFilter = LinearFilter
      }
      return target
    })
    this.#history = new RawTextureNode(this.#targets[1].textures[0])
    this.#range = new RawTextureNode(this.#targets[1].textures[2])
    /** The steadied colour, or the colour itself while bypassed. */
    this.node = new RawTextureNode(this.#targets[0].textures[1])
    this.setLabel(label)
  }

  setLabel(label) {
    for (const target of this.#targets) {
      target.textures[0].name = `${label}.StableColor.History`
      target.textures[1].name = `${label}.StableColor`
      target.textures[2].name = `${label}.StableColor.Range`
    }
    this.#material.name = `${label}.StableColor`
  }

  /** Sizes the targets; a change drops the history. */
  setSize(width, height) {
    for (const target of this.#targets) target.setSize(width, height)
  }

  /** Builds the pass, again whenever `reproject` reads other inputs. `contextNode`: the material's, if any. */
  build(contextNode = null) {
    const colour = this.#colorNode
    const size = this.#resolution
    const history = this.#history
    const range = this.#range
    const current = this.#offsetU
    const previous = this.#previousOffsetU
    const outHistory = property('vec4')
    const outColour = property('vec4')
    const outRange = property('vec4')
    if (contextNode !== null) this.#material.contextNode = contextNode
    this.#material.colorNode = Fn(() => {
      const p = floor(screenCoordinate.xy).toVar()
      const last = ivec2(size).sub(1).toVar()
      const at = (dx, dy) => colour.load(clamp(ivec2(p).add(ivec2(dx, dy)), ivec2(0), last)).rgb
      const c = at(0, 0).toVar()
      const lo = c.toVar()
      const hi = c.toVar()
      const sum = c.toVar()
      const yc = luminance(c)
      const yLo = yc.toVar()
      const yHi = yc.toVar()
      for (const [dx, dy] of [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]) {
        const v = at(dx, dy).toVar()
        lo.assign(min(lo, v))
        hi.assign(max(hi, v))
        sum.addAssign(v)
        const y = luminance(v)
        yLo.assign(min(yLo, y))
        yHi.assign(max(yHi, y))
      }
      // a thin line's coverage moves light within the neighbourhood; a light switching changes its mean
      const mean = luminance(sum.div(9)).toVar()
      // where last frame's history holds texel p's centre (its own centre under a still camera), and what pixel p
      // shows this frame
      const uv = p.add(0.5).div(size).toVar()
      const atTexel = this.#reproject(p, uv.add(current)).sub(previous).toVar()
      const atPixel = this.#reproject(p, uv).sub(previous).toVar()
      const valid = this.#validU.mul(select(inside(atTexel), float(1), float(0))).toVar()
      const meanPrev = history.sample(atTexel).level(0).a
      const ratio = max(mean, meanPrev).add(SWITCH_FLOOR).div(min(mean, meanPrev).add(SWITCH_FLOOR))
      const ramp = clamp(ratio.sub(SWITCH_RATIO[0]).div(SWITCH_RATIO[1] - SWITCH_RATIO[0]), 0, 1)
      const steady = float(1).sub(ramp.mul(ramp).mul(ramp.mul(-2).add(3))).mul(valid).toVar()
      // the luminance range texel p showed over the last frames, fading to this frame's
      const remembered = range.sample(atTexel).level(0).toVar()
      const memory = steady.mul(RANGE_MEMORY)
      const rangeHi = yHi.add(max(remembered.x.sub(yHi), 0).mul(memory)).toVar()
      const rangeLo = yLo.sub(max(yLo.sub(remembered.y), 0).mul(memory)).toVar()
      // only a texel that moved lately can hold a stale history
      const shift = abs(atTexel.sub(uv).mul(size)).toVar()
      const moved = max(shift.x, shift.y).greaterThan(STILL_SHIFT)
      const motion = select(moved, float(1), max(remembered.z.sub(1 / MOTION_FRAMES), 0).mul(valid)).toVar()
      const clips = motion.greaterThan(0)
      const blend = (q) => {
        const h = catmullRom(history, q, size).toVar()
        const y = luminance(h)
        const outside = y.greaterThan(rangeHi).or(y.lessThan(rangeLo))
        const kept = select(clips.and(outside), clamp(h, lo, hi), h)
        const keep = steady.mul(select(inside(q), float(1), float(0)))
        return vec4(mix(c, kept, keep.mul(1 - BLEND)), mean)
      }
      // this frame's sample stands for texel p, from wherever the jitter put it: the history averages over the jitter
      outHistory.assign(blend(atTexel))
      outColour.assign(blend(atPixel))
      outRange.assign(vec4(rangeHi, rangeLo, motion, 0))
      return vec4(0)
    })()
    this.#material.outputNode = outputStruct(outHistory, outColour, outRange)
    this.#material.needsUpdate = true
  }

  /**
   * Steadies this frame's colour; `historyValid` false starts over from it. `offset` and `previousOffset`: the uv by
   * which this frame's projection and last frame's move what they show, jitter included. The caller saves the
   * renderer's state.
   */
  render(renderer, historyValid, offset, previousOffset) {
    // offsets count from the history's mean, so a constant offset of the frustum (a lens shift) isn't taken for jitter,
    // and readers find each texel where its samples average
    const size = this.#resolution.value
    const mean = this.#mean
    const moved = Math.max(Math.abs(offset.x - mean.x) * size.x, Math.abs(offset.y - mean.y) * size.y)
    if (!historyValid || moved > JITTER_MAX) {
      mean.copy(offset)
      historyValid = false
    }
    this.#offsetU.value.subVectors(offset, mean)
    this.#previousOffsetU.value.subVectors(previousOffset, mean)
    const write = this.#targets[this.#write]
    const read = this.#targets[this.#write ^ 1]
    this.#history.value = read.textures[0]
    this.#range.value = read.textures[2]
    this.#validU.value = historyValid ? 1 : 0
    _quadMesh.material = this.#material
    _quadMesh.name = this.#material.name
    renderer.setRenderTarget(write)
    _quadMesh.render(renderer)
    this.#compiled = this.#material.colorNode
    this.node.value = write.textures[1]
    this.#write ^= 1
    mean.lerp(offset, BLEND)
  }

  /** Readers take the colour itself this frame. */
  bypass() {
    if (this.#colorNode.value) this.node.value = this.#colorNode.value
  }

  /** Compiles the pass unless it was compiled or drawn; null when there's nothing to compile. */
  compile(renderer) {
    const node = this.#material.colorNode
    if (node === null || node === this.#compiled) return null
    const target = this.#targets[this.#write]
    return compileQuad(renderer, _quadMesh, this.#material, target).then(() => (this.#compiled = node))
  }

  dispose() {
    for (const target of this.#targets) target.dispose()
    this.#material.dispose()
  }
}
