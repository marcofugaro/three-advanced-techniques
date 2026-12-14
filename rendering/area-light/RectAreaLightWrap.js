/**
 * RectAreaLightWrap — light from one rect light that wraps further round forms, on the materials you pick, so their far
 * side isn't black. Other materials, and other lights, keep their own shading. It layers over three's RectAreaLight
 * shading, and over FastRectAreaLight's own.
 *
 *   import { RectAreaLightWrap } from 'three-advanced-techniques'
 *
 *   const wrap = new RectAreaLightWrap(light, { amount: 0.7 })
 *   wrap.apply(character.material)
 *   wrap.amount = 0.4 // live; turning the wrap on or off rebuilds the materials' shaders
 *
 * With an identity matrix three's diffuse clip, max((l² + z) / (l + 1), 0), is the wrap kernel
 * l · max(cos χ + a, 0) / (1 + a) with a pinned to l = |f| (Green 2004, Hill 2011): 0 is Lambert, 1 half-Lambert. The
 * wrap frees a = mix(l, 1, amount). It reads the vector form factor the diffuse projects, whose length doesn't depend
 * on the normal, and adds only the difference, so the light's own term is untouched and the lit side keeps its
 * brightness.
 *
 * The wrap compiles in only while `amount` is above 0, so off renders exactly what the light renders without it.
 * `apply()` sets `setupLightingModel` as an own property of the material, which wraps the model the material builds, its
 * flags kept, and an own string `rectAreaLightWrap` naming the wraps compiled in: three keys its shader cache on a
 * material's own properties, so a prototype override would share shaders with stock materials and a toggled wrap would
 * not rebuild. The model's `directRectArea` adds the wrap to three's shading; a FastRectAreaLight's node shades its
 * light itself, with its own lobes, and takes the wrap from the model's `rectAreaLightWrap.layer()`.
 */
import { PhysicalLightingModel } from 'three/webgpu'
import {
  If,
  diffuseContribution,
  float,
  max,
  mix,
  normalView,
  positionView,
  renderGroup,
  uniform,
} from 'three/tsl'
import { rectAreaCorners, rectAreaFacing, rectAreaVectorFormFactor } from './utils/rectAreaLTC.js'

const OPTIONS = ['amount', 'strength']

// per material: the wraps applied to it, in order, and the setupLightingModel it had as its own property
const _hosts = new WeakMap()
const _ids = new WeakMap()
let _lastId = 0

function idOf(object) {
  if (!_ids.has(object)) _ids.set(object, ++_lastId)
  return _ids.get(object)
}

// set in RectAreaLightWrap's static block, which can read its private members
let layerModel

// Installed as the material's own setupLightingModel by apply().
function setupLightingModel(builder) {
  const host = _hosts.get(this)
  const model = (host?.own ?? Object.getPrototypeOf(this).setupLightingModel).call(this, builder)
  return host ? layerModel(model, host.wraps) : model
}

export class RectAreaLightWrap {
  #light
  #materials = new Set()

  #amount = uniform(0).setGroup(renderGroup)
  #strength = uniform(1).setGroup(renderGroup)

  /**
   * @param {RectAreaLight} light - A RectAreaLight or FastRectAreaLight.
   * @param {Object} [options] - Each is also a property of the same name.
   */
  constructor(light, { amount = 0, strength = 1, ...rest } = {}) {
    for (const key of Object.keys(rest)) {
      console.warn(`RectAreaLightWrap: unknown option "${key}". Options: ${OPTIONS.join(', ')}.`)
    }
    this.#light = light
    this.#amount.value = amount
    this.#strength.value = strength
  }

  /** @type {RectAreaLight} */
  get light() {
    return this.#light
  }

  get amount() {
    return this.#amount
  }

  // compiles in while above 0: crossing 0 rebuilds
  set amount(value) {
    const was = this.#amount.value > 0
    this.#amount.value = value
    if (was !== value > 0) {
      for (const material of this.#materials) RectAreaLightWrap.#refresh(material)
    }
  }

  get strength() {
    return this.#strength
  }

  set strength(value) {
    this.#strength.value = value
  }

  /**
   * Wraps `light` on this material, from its next frame. A material takes any number of RectAreaLightWraps, one per
   * light.
   *
   * @param {NodeMaterial} material - A MeshStandardNodeMaterial, MeshPhysicalNodeMaterial or another physically based
   *   node material.
   * @return {this}
   */
  apply(material) {
    if (typeof material?.setupLightingModel !== 'function') {
      console.warn('RectAreaLightWrap.apply(): the material is not a node material.')
      return this
    }
    let host = _hosts.get(material)
    if (host?.lightings.includes(this)) return this
    if (!host) {
      const own = Object.hasOwn(material, 'setupLightingModel') ? material.setupLightingModel : null
      host = { wraps: [], own }
      _hosts.set(material, host)
      material.setupLightingModel = setupLightingModel
    }
    host.wraps.push(this)
    this.#materials.add(material)
    RectAreaLightWrap.#refresh(material)
    return this
  }

  /**
   * Gives the material back the light's shading it had before apply().
   *
   * @param {NodeMaterial} material
   * @return {this}
   */
  remove(material) {
    const host = _hosts.get(material)
    const index = host ? host.wraps.indexOf(this) : -1
    if (index === -1) return this
    host.wraps.splice(index, 1)
    this.#materials.delete(material)
    if (host.wraps.length > 0) {
      RectAreaLightWrap.#refresh(material)
      return this
    }
    _hosts.delete(material)
    if (material.setupLightingModel === setupLightingModel) {
      if (host.own) material.setupLightingModel = host.own
      else delete material.setupLightingModel
    }
    delete material.rectAreaLightWrap
    material.needsUpdate = true
    return this
  }

  /** Removes the wrap from every material it was applied to. */
  dispose() {
    for (const material of [...this.#materials]) this.remove(material)
  }

  // A material's own string naming the wraps compiled into its shaders: part of three's shader cache key.
  static #refresh(material) {
    material.rectAreaLightWrap = _hosts
      .get(material)
      .wraps.map((wrap) => (wrap.#amount.value > 0 ? `wrap${idOf(wrap)}` : idOf(wrap)))
      .join(' ')
    material.needsUpdate = true
  }

  // What the wrap adds for one light in one shader. Call it where the shading runs straight, not inside a branch: three
  // would emit the light colour's code again there.
  #layer(lightColor) {
    const color = lightColor.toVar()
    // What the wrap adds to the diffuse form factor, from the light's vector form factor: its length l and its z along
    // a normal, z(n).
    const lift = ({ l, z }) => {
      const zN = z(normalView).toVar()
      const a = mix(l, float(1), this.#amount).toVar()
      // three's analytic clip with a in place of l, whatever the light's clip: never below it, since |z| ≤ l
      const wrapped = max(l.mul(a).add(zN).div(a.add(1)), 0)
      const stock = max(l.mul(l).add(zN).div(l.add(1)), 0)
      return wrapped.sub(stock).max(0)
    }
    const radiance = (value) => color.mul(diffuseContribution).mul(value).mul(this.#strength)
    return { color, lift, radiance }
  }

  static {
    // Adds the wraps that are on to a material's lighting model, for their lights only.
    layerModel = (model, wraps) => {
      const on = wraps.filter((wrap) => wrap.#amount.value > 0)
      if (on.length === 0 || !(model instanceof PhysicalLightingModel)) return model
      const find = (light) => on.find((wrap) => wrap.#light === light) ?? null
      const shading = model.directRectArea

      // FastRectAreaLightNode reads this: it shades its light with its own lobes where `shading` is three's, adding
      // `layer()`'s wrap
      model.rectAreaLightWrap = {
        shading,
        layer: (light, lightColor) => find(light)?.#layer(lightColor) ?? null,
      }

      model.directRectArea = function (data, builder) {
        const wrap = find(data.lightNode?.light)
        if (wrap === null) return shading.call(this, data, builder)
        const { lightColor, lightPosition, halfWidth, halfHeight, reflectedLight } = data
        const P = positionView.toVar()
        const layer = wrap.#layer(lightColor)
        shading.call(this, { ...data, lightColor: layer.color }, builder)

        const D = lightPosition.sub(P).toVar()
        const lift = float(0).toVar()
        If(rectAreaFacing(D, halfWidth, halfHeight), () => {
          const f = rectAreaVectorFormFactor(rectAreaCorners(lightPosition, P, halfWidth, halfHeight))
          const l = f.length().toVar()
          const z = (n) => n.dot(f)
          lift.assign(layer.lift({ l, z }))
        })
        reflectedLight.directDiffuse.addAssign(layer.radiance(lift))
      }
      return model
    }
  }
}
