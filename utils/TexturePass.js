/**
 * TexturePass - small fullscreen passes, run one after the other in a single compute pass
 *
 * Beginning and ending a render pass takes the CPU and the GPU as long as drawing thousands of pixels, however small its
 * target: a blur's levels or a mip pyramid cost more in passes than in pixels. As dispatches of one compute pass, only
 * their pixels are left. Where there is no compute (a WebGL backend), the same shader draws each as a quad.
 *
 *   const halved = new TexturePass({
 *     name: 'Halved',
 *     target, // a RenderTarget without depth whose textures have a storage format, such as rgba16float
 *     mip: 0, // the level it writes
 *     shade: ({ uv, pixel }) => source.sample(uv).level(0), // a vec4, or an array of one per texture of the target
 *   })
 *   await compilePasses(renderer, [halved, blurred]) // optional, before their first run
 *   runPasses(renderer, [halved, blurred]) // in order: each reads what the ones before it wrote
 *   halved.dispose() // its shader; the target stays the caller's
 *
 * `shade` runs in a compute shader: it samples at explicit levels, takes its place from `uv` and `pixel` (the pixel's whole
 * coordinates) and can't read the level it writes. One that needs uv(), screen coordinates or derivatives asks for a
 * `quad`. Texture nodes of other passes go through withoutPass(), as compiling a kernel ahead would render the passes it
 * reads: the node that runs these passes sees to it that they come first.
 */
import { NodeMaterial, QuadMesh, RendererUtils, TextureNode, Vector2 } from 'three/webgpu'
import { Fn, floor, globalId, nodeObject, outputStruct, property, screenCoordinate, storageTexture, textureStore, uniform, uv, uvec2, vec2, vec3, vec4 } from 'three/tsl'
import { compileQuad, queueCompile } from './compileQuad.js'

const GROUP = 8 // pixels across a workgroup

// three also sets up a sampled texture at its default place, which for a cube map needs a camera: a kernel has none
const NO_CAMERA = { getUV: (node) => (node.isCubeTextureNode === true ? vec3(0) : vec2(0)) }

const _quadMesh = /* @__PURE__ */ new QuadMesh()
let _rendererState

const isKernel = (renderer, pass) => pass.quad === false && renderer.backend.isWebGPUBackend === true

/** Reads whatever texture another texture node holds, without the pass that renders it. */
class DetachedTextureNode extends TextureNode {
  static get type() {
    return 'DetachedTextureNode'
  }

  _source = null

  get value() {
    return this._source ? this._source.value : super.value
  }

  set value(value) {
    super.value = value
  }

  get updateMatrix() {
    return false
  }
}

/** The texture of `node`, a texture node, without the pass that renders it. */
export function withoutPass(node) {
  if (node?.isTextureNode !== true) return node
  const detached = new DetachedTextureNode(node.value)
  detached._source = node
  return nodeObject(detached)
}

/** Lets passes write the textures of `target`, which no pass may have read or drawn into yet. Returns the target. */
export function writable(target) {
  for (const texture of target.textures) {
    texture.isStorageTexture = true
    texture.mipmapsAutoUpdate = false
  }
  return target
}

export class TexturePass {
  /** Names the shader. */
  name
  /** Whether it's always drawn as a quad, never dispatched. */
  quad

  #target
  #mip
  #shade
  #context
  #size = uniform(new Vector2())
  #kernel = null
  #stores = null // the textures the kernel writes
  #material = null
  #ready = null // the kernel or material compiled or drawn

  /**
   * @param {object} options
   * @param {string} options.name - Names the shader.
   * @param {RenderTarget} options.target - What it writes, without depth; its textures' formats are storage formats.
   * @param {number} [options.mip=0] - The level it writes.
   * @param {Function} options.shade - `({ uv, pixel }) => vec4`, or an array of one per texture of the target.
   * @param {object} [options.context] - The nodes' context.
   * @param {boolean} [options.quad=false] - Always draws it as a quad, in a render pass of its own: for a `shade` that reads
   *   uv(), screen coordinates or derivatives.
   */
  constructor({ name, target, mip = 0, shade, context = null, quad = false }) {
    this.name = name
    this.quad = quad
    this.#target = target
    this.#mip = mip
    this.#shade = shade
    this.#context = context
    writable(target)
  }

  /** What it writes. Another target needs textures of the same formats, and writable() before anything reads them. */
  get target() {
    return this.#target
  }
  set target(target) {
    this.#target = target
    this.#stores?.forEach((store, i) => (store.value = target.textures[i]))
  }

  get mip() {
    return this.#mip
  }

  /** The size of the level it writes. */
  get width() {
    return Math.max(1, this.#target.width >> this.#mip)
  }
  get height() {
    return Math.max(1, this.#target.height >> this.#mip)
  }

  /** Drops its shader, or takes a new one: built on the next run. */
  rebuild(shade = this.#shade, context = this.#context) {
    this.dispose()
    this.#shade = shade
    this.#context = context
  }

  dispose() {
    this.#kernel?.dispose()
    this.#material?.dispose()
    this.#kernel = this.#material = this.#stores = this.#ready = null
  }

  /** Whether its shader is compiled, ahead or by a run. */
  get ready() {
    return this.#ready !== null
  }

  _setReady(built) {
    if (built === (this.#kernel ?? this.#material)) this.#ready = built
  }

  // The kernel, set to cover the level
  _dispatch() {
    const { width, height } = this
    this.#kernel ??= this.#buildKernel()
    this.#size.value.set(width, height)
    this.#kernel.dispatchSize = [Math.ceil(width / GROUP), Math.ceil(height / GROUP), 1]
    return this.#kernel
  }

  _quad() {
    return (this.#material ??= this.#buildMaterial())
  }

  #buildKernel() {
    this.#stores = this.#target.textures.map((texture) => storageTexture(texture).setMipLevel(this.#mip).toWriteOnly())
    const body = Fn(() => {
      const pixel = vec2(globalId.xy).toVar()
      const values = [this.#shade({ uv: pixel.add(0.5).div(this.#size).toVar(), pixel })].flat()
      values.forEach((value, i) => textureStore(this.#stores[i], uvec2(pixel), vec4(value)))
    })()
    return body.context({ ...NO_CAMERA, ...this.#context }).computeKernel([GROUP, GROUP]).setName(this.name)
  }

  #buildMaterial() {
    const material = new NodeMaterial()
    material.name = this.name
    const { length } = this.#target.textures
    const outputs = Array.from({ length }, () => property('vec4'))
    const body = Fn(() => {
      const values = [this.#shade({ uv: uv().toVar(), pixel: floor(screenCoordinate.xy).toVar() })].flat()
      if (length === 1) return vec4(values[0])
      outputs.forEach((output, i) => output.assign(values[i] ?? vec4(0)))
      return vec4(0)
    })()
    const result = this.#context ? body.context(this.#context) : body
    if (length === 1) {
      material.fragmentNode = result
    } else {
      material.colorNode = result
      material.outputNode = outputStruct(...outputs)
    }
    return material
  }
}

/** Runs `passes` in order, neighbouring kernels in one compute pass. */
export function runPasses(renderer, passes) {
  for (let i = 0; i < passes.length; ) {
    const kernel = isKernel(renderer, passes[i])
    let end = i + 1
    while (end < passes.length && isKernel(renderer, passes[end]) === kernel) end++
    const run = passes.slice(i, end)
    if (kernel) dispatchPasses(renderer, run)
    else drawPasses(renderer, run)
    i = end
  }
}

function dispatchPasses(renderer, passes) {
  const kernels = passes.map((pass) => pass._dispatch())
  renderer.compute(kernels)
  passes.forEach((pass, i) => pass._setReady(kernels[i]))
}

function drawPasses(renderer, passes) {
  _rendererState = RendererUtils.resetRendererState(renderer, _rendererState)
  for (const pass of passes) {
    const material = pass._quad()
    _quadMesh.material = material
    _quadMesh.name = pass.name
    renderer.setRenderTarget(pass.target, 0, pass.mip)
    _quadMesh.render(renderer)
    pass._setReady(material)
  }
  RendererUtils.restoreRendererState(renderer, _rendererState)
}

/** Compiles those of `passes` not compiled or run yet. Render and compile nothing else until it settles. */
export async function compilePasses(renderer, passes) {
  const due = passes.filter((pass) => !pass.ready)
  const dispatched = due.filter((pass) => isKernel(renderer, pass))
  const drawn = due.filter((pass) => !isKernel(renderer, pass))
  const compiles = drawn.map(async (pass) => {
    const material = pass._quad()
    await compileQuad(renderer, _quadMesh, material, pass.target, pass.mip)
    pass._setReady(material)
  })
  if (dispatched.length > 0) {
    const kernels = dispatched.map((pass) => pass._dispatch())
    const compile = queueCompile(renderer, () => renderer.compileComputeAsync(kernels))
    compiles.push(compile.then(() => dispatched.forEach((pass, i) => pass._setReady(kernels[i]))))
  }
  await Promise.all(compiles)
}
