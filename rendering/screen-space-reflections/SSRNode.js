// The scene with screen-space reflections on its glossy surfaces: traced by Newton's method on the G-buffer, over an
// environment picture that fills in what the screen doesn't show.
//
//   const scenePass = pass(scene, camera, { samples: 0 })
//   scenePass.setMRT(mrt({ output, velocity, ...ssrGBuffer() })) // keep velocity RG16F
//   const reflections = ssr(scenePass, {
//     environment: hallPicture, // a PMREM or an equirectangular texture
//     environmentBox: hall, // a Box3: the room it was taken in, for a flat floor to mirror it in place
//     environmentPosition: new THREE.Vector3(0, 2, 0), // where in it
//     maxRoughness: 0.6, // rougher surfaces keep their own reflections
//     thickness: 0.5,
//   })
//   const taauNode = taau(reflections.getTextureNode(), depth, velocity, camera)
//   reflections.traced = false // the environment alone, no tracing
//   await reflections.compileAsync(renderer) // optional
//
// colour + T · m · F · L_env + T · max(F · Δ, (leastEnvironment − 1) · m · F · L_env), with Δ = c · (L_ssr − L_env) the
// trace's (utils/ReflectionTraceNode.js), m fading out from `roughnessFade` to `maxRoughness` and T the `transmittance`.
// The surfaces smoother than `maxRoughness` take all their reflections of the surroundings from here: light them without
// an environment (`material.envNode = vec3(0)`), or it shows twice.
import {
  HalfFloatType,
  Node,
  NodeMaterial,
  NodeUpdateType,
  QuadMesh,
  RenderTarget,
  RendererUtils,
  Vector2,
} from 'three/webgpu'
import { Fn, If, nodeObject, passTexture, smoothstep, uniform, vec4 } from 'three/tsl'
import { compileQuad } from '../../utils/compileQuad.js'
import { TRACE_OPTIONS, reflectionTrace } from './utils/ReflectionTraceNode.js'

export { ssrGBuffer } from './utils/ReflectionTraceNode.js'

const BLEND_OPTIONS = ['maxRoughness', 'roughnessFade', 'leastEnvironment', 'transmittance', 'traced']
const ENVIRONMENT_OPTIONS = [
  'environment',
  'environmentBox',
  'environmentPosition',
  'environmentIntensity',
  'environmentRotation',
]
const OPTIONS = [...ENVIRONMENT_OPTIONS, ...BLEND_OPTIONS, ...TRACE_OPTIONS]

const _quadMesh = /* @__PURE__ */ new QuadMesh()
const _size = /* @__PURE__ */ new Vector2()
let _rendererState

export class SSRNode extends Node {
  static get type() {
    return 'SSRNode'
  }

  // the trace's options
  static {
    for (const name of TRACE_OPTIONS) {
      Object.defineProperty(this.prototype, name, {
        configurable: true,
        get() {
          return this.#trace[name]
        },
        set(value) {
          this.#trace[name] = value
        },
      })
    }
  }

  isSSRNode = true
  /** Whether the reflections are traced; off, the glossy surfaces mirror the environment alone and nothing is traced. */
  traced

  #scenePass
  #trace
  #still // the environment's reflection
  #moved // how far the trace moves it
  #target = new RenderTarget(1, 1, { type: HalfFloatType, depthBuffer: false })
  #textureNode
  #materials = { traced: null, untraced: null }
  #baked = [] // the trace's settings the materials were built for
  #maxRoughness = uniform(1)
  #roughnessFade = uniform(1)
  #leastEnvironment = uniform(0)
  #transmittance = uniform(1)
  #wasTraced = true
  #compiling = null

  /**
   * @param {PassNode} scenePass - The scene pass, its MRT with ssrGBuffer()'s outputs.
   * @param {object} [options] - The environment, the settings below, and the trace's.
   */
  constructor(scenePass, options = {}) {
    super('vec4')
    const {
      environment = null,
      environmentBox = null,
      environmentPosition = null,
      environmentIntensity = 1,
      environmentRotation = null,
      maxRoughness = 1,
      roughnessFade = maxRoughness,
      leastEnvironment = 0,
      transmittance = 1,
      traced = true,
      ...rest
    } = options
    const traceOptions = {}
    for (const [key, value] of Object.entries(rest)) {
      if (TRACE_OPTIONS.includes(key)) traceOptions[key] = value
      else console.warn(`SSRNode: unknown option "${key}". Options: ${OPTIONS.join(', ')}.`)
    }
    this.updateBeforeType = NodeUpdateType.FRAME
    this.#scenePass = scenePass
    this.#textureNode = passTexture(this, this.#target.texture)
    this.maxRoughness = maxRoughness
    this.roughnessFade = roughnessFade
    this.leastEnvironment = leastEnvironment
    this.transmittance = transmittance
    this.traced = traced

    this.#trace = reflectionTrace(scenePass.getTextureNode('output'), scenePass, traceOptions)
    this.#target.texture.name = `${this.label}.Output`
    const surroundings = { environmentBox, environmentPosition, environmentIntensity, environmentRotation }
    this.#still = this.#trace.getEnvironmentSpecularNode(environment, surroundings)
    this.#moved = this.#trace.getReflectionDeltaNode(environment, surroundings)
  }

  /** The roughness past which a surface isn't touched. */
  get maxRoughness() {
    return this.#maxRoughness
  }

  set maxRoughness(value) {
    this.#maxRoughness.value = value
  }

  /** The roughness from which the reflections start to fade, out at `maxRoughness`. */
  get roughnessFade() {
    return this.#roughnessFade
  }

  set roughnessFade(value) {
    this.#roughnessFade.value = value
  }

  /** The least share of the environment's reflection a trace leaves where it finds something darker. */
  get leastEnvironment() {
    return this.#leastEnvironment
  }

  set leastEnvironment(value) {
    this.#leastEnvironment.value = value
  }

  /** The share of the reflected light that gets here, through haze for one. */
  get transmittance() {
    return this.#transmittance
  }

  set transmittance(value) {
    this.#transmittance.value = value
  }

  /** The scene with its reflections, as a texture node at the scene pass's resolution. */
  getTextureNode() {
    return this.#textureNode
  }

  /** The target it is drawn into. */
  get renderTarget() {
    return this.#target
  }

  /** The resolution as a share of the drawing buffer's: the scene pass's. */
  getResolutionScale() {
    return this.#scenePass.getResolutionScale()
  }

  /** Forgets last frame's hits, which the trace starts from, after a camera cut for one. */
  resetHistory() {
    this.#trace.resetHistory()
  }

  /** Compiles the passes ahead of their first frame. Await it before rendering. Optional. */
  compileAsync(renderer) {
    this.#compiling ??= this.#compile(renderer).finally(() => {
      this.#compiling = null
    })
    return this.#compiling
  }

  async #compile(renderer) {
    if (this.traced) await this.#trace.compileAsync(renderer)
    this.#setSize(renderer)
    await compileQuad(renderer, _quadMesh, this.#material(), this.#target)
  }

  updateBefore({ renderer }) {
    if (this.#compiling !== null) return
    this.#setSize(renderer)
    if (this.traced && !this.#wasTraced) this.resetHistory()
    this.#wasTraced = this.traced
    _rendererState = RendererUtils.resetRendererState(renderer, _rendererState)
    renderer.setRenderTarget(this.#target)
    _quadMesh.material = this.#material()
    _quadMesh.name = 'Screen-space reflections'
    _quadMesh.render(renderer)
    RendererUtils.restoreRendererState(renderer, _rendererState)
  }

  setup() {
    return this.#textureNode
  }

  dispose() {
    super.dispose()
    this.#target.dispose()
    this.#trace.dispose()
    this.#disposeMaterials()
  }

  // As the scene pass sizes itself
  #setSize(renderer) {
    const { width, height } = renderer.getDrawingBufferSize(_size)
    const scale = this.#scenePass.getResolutionScale()
    this.#target.setSize(Math.max(1, Math.floor(width * scale)), Math.max(1, Math.floor(height * scale)))
  }

  #material() {
    const trace = this.#trace
    const { resolutionScale, pyramidLevels, normalsNode, linearDepthNode, specularNode } = trace
    const baked = [resolutionScale, pyramidLevels, normalsNode, linearDepthNode, specularNode, Boolean(trace.backFaces)]
    if (baked.some((value, i) => value !== this.#baked[i])) {
      this.#disposeMaterials()
      this.#baked = baked
    }
    const key = this.traced ? 'traced' : 'untraced'
    if (this.#materials[key] === null) {
      const material = new NodeMaterial()
      material.name = `${this.label}.${key}`
      material.fragmentNode = this.#fragment(this.traced)
      this.#materials[key] = material
    }
    return this.#materials[key]
  }

  #fragment(traced) {
    const color = this.#scenePass.getTextureNode('output')
    const specular = this.#trace.specularNode // √F, and the roughness in alpha
    // the G-buffer is missing, as the trace has warned
    if (this.#trace.inert) return vec4(color.rgb, 1)
    const glossy = smoothstep(this.#maxRoughness, this.#roughnessFade.min(this.#maxRoughness.sub(1e-4)), specular.a)
    const still = this.#still.rgb.mul(glossy)
    const moved = this.#moved.rgb.mul(specular.rgb.pow2()).max(still.mul(this.#leastEnvironment.sub(1)))
    const reflection = traced ? still.add(moved) : still
    return Fn(() => {
      const lit = color.rgb.toVar()
      If(specular.a.lessThan(this.#maxRoughness), () => {
        lit.addAssign(reflection.mul(this.#transmittance))
      })
      return vec4(lit, 1)
    })()
  }

  #disposeMaterials() {
    for (const key of Object.keys(this.#materials)) {
      this.#materials[key]?.dispose()
      this.#materials[key] = null
    }
  }
}

/**
 * The scene with screen-space reflections on its glossy surfaces, over an environment picture.
 *
 * @param {PassNode} scenePass - The scene pass, its MRT with ssrGBuffer()'s outputs.
 * @param {object} [options] - The settings, e.g. `{ environment, maxRoughness: 0.6, thickness: 0.5 }`.
 * @returns {SSRNode}
 */
export const ssr = (scenePass, options) => nodeObject(new SSRNode(scenePass, options))
