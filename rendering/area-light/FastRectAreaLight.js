/**
 * FastRectAreaLight — a drop-in RectAreaLight for WebGPURenderer at about half the cost, and more accurate. It shades
 * with three's linearly transformed cosines and lookup tables (utils/rectAreaLTC.js), plus two corrections three's
 * RectAreaLight lacks: the energy conservation three gives its other lights, and the horizon clip of the table three
 * ships and doesn't read. Without them it renders what RectAreaLight renders, to float rounding. Two or more lights,
 * or one on a clearcoat material, cost about half as much, a single light on a standard material 16–20% less: the
 * lights share the per-pixel work and every integral is inlined. Two cheaper modes approximate the lobes instead.
 *
 *   import { FastRectAreaLight } from 'three-advanced-techniques'
 *
 *   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4)) // color, intensity, width, height
 *   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4, { diffuse: 'disk', specular: 'representativePoint' }))
 *   // RectAreaLight's pixels
 *   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4, { energyConservation: false, horizonClip: 'analytic' }))
 *
 * The modes and the corrections are compiled into the shaders that use the light: to change one, replace the light.
 * Materials whose lighting model shades rect lights itself, or that aren't physically based, get three's light data,
 * as with a RectAreaLight. A RectAreaLightWrap applied to a material keeps this shading and adds its wrap to it.
 */
import { PhysicalLightingModel, RectAreaLight, RectAreaLightNode, Vector2, Vector3 } from 'three/webgpu'
import {
  D_GGX,
  F_Schlick,
  If,
  V_GGX_SmithCorrelated,
  cameraViewMatrix,
  clearcoatNormalView,
  clearcoatRoughness,
  diffuseContribution,
  float,
  lightViewPosition,
  normalView,
  positionView,
  positionViewDirection,
  renderGroup,
  roughness,
  smoothstep,
  specularColor,
  specularColorBlended,
  specularF90,
  uniform,
  vec3,
  vec4,
} from 'three/tsl'
import {
  HORIZON_CLIPS,
  horizonClip,
  ltcBasis,
  ltcFormFactor,
  ltcLobe,
  rectAreaCorners,
  rectAreaFacing,
  rectAreaLTCLib,
  rectAreaVectorFormFactor,
} from './utils/rectAreaLTC.js'

const EXACT = 'linearlyTransformedCosines'
const DIFFUSE_MODES = [EXACT, 'disk', 'auto']
const SPECULAR_MODES = [EXACT, 'representativePoint']
const OPTIONS = ['diffuse', 'specular', 'energyConservation', 'horizonClip']
const clearcoatF0 = /*@__PURE__*/ vec3(0.04)
const clearcoatF90 = /*@__PURE__*/ float(1)
// lights whose modes are compiled into a shader
const _compiled = /*@__PURE__*/ new WeakSet()

function checkMode(name, value, modes) {
  if (modes.includes(value)) return value
  console.warn(`FastRectAreaLight: unknown ${name} "${value}". Modes: ${modes.join(', ')}.`)
  return modes[0]
}

/**
 * A RectAreaLight shaded by FastRectAreaLightNode.
 *
 * - `diffuse: 'linearlyTransformedCosines'` (default) is three's diffuse. `'disk'` treats the rect as a disk of the
 *   same foreshortened area facing the point: about 8% off at 1.5 light sizes and 2% at 3 for a square light, worse
 *   for long ones, and 15–20% within one, mostly dark. `'auto'` takes three's within one light size and the disk
 *   beyond 1.5, blended.
 * - `specular: 'linearlyTransformedCosines'` (default) is three's, for the base and clearcoat lobes.
 *   `'representativePoint'` is GGX at the point of the rect the reflection ray points at, weighted by how much of the
 *   lobe the rect covers. It saves the most on rough lobes (roughness above ~0.67, where only its rough branch runs):
 *   about 30% there, 7% on a roughness-0.45 clearcoat material.
 * - `energyConservation: true` (default) gives the light what three's PhysicalLightingModel gives its other lights.
 *   The base specular is scaled by the multi-scattering compensation: a single-scattering lobe loses the light that
 *   bounces between microfacets, so a white metal at roughness 1 reflects as little as 31%. The diffuse is scaled by
 *   the share of the light the specular leaves it, the factor three's environment light uses. `false` renders what
 *   RectAreaLight renders.
 * - `horizonClip: 'tabulated'` (default) clips each lobe's integral at the horizon with Heitz's table, which three
 *   ships in its lookup table and doesn't read: one more fetch per integral. `'analytic'` is three's, Hill's formula.
 *   Against the exact clip, in two studio setups, Hill's reads the diffuse 3–8% high on the floor and 7–19% on a
 *   sphere, 22–52% along its terminator; the table, within 1.2%.
 */
export class FastRectAreaLight extends RectAreaLight {
  isFastRectAreaLight = true

  #diffuse = EXACT
  #specular = EXACT
  #energyConservation = true
  #horizonClip = 'tabulated'

  /**
   * @param {ColorRepresentation} [color]
   * @param {number} [intensity]
   * @param {number} [width]
   * @param {number} [height]
   * @param {Object} [options]
   * @param {'linearlyTransformedCosines'|'disk'|'auto'} [options.diffuse='linearlyTransformedCosines']
   * @param {'linearlyTransformedCosines'|'representativePoint'} [options.specular='linearlyTransformedCosines']
   * @param {boolean} [options.energyConservation=true]
   * @param {'tabulated'|'analytic'} [options.horizonClip='tabulated']
   */
  constructor(
    color,
    intensity,
    width,
    height,
    { diffuse = EXACT, specular = EXACT, energyConservation = true, horizonClip = 'tabulated', ...rest } = {},
  ) {
    super(color, intensity, width, height)
    this.type = 'FastRectAreaLight'
    for (const key of Object.keys(rest)) {
      console.warn(`FastRectAreaLight: unknown option "${key}". Options: ${OPTIONS.join(', ')}.`)
    }
    this.#diffuse = checkMode('diffuse', diffuse, DIFFUSE_MODES)
    this.#specular = checkMode('specular', specular, SPECULAR_MODES)
    this.#energyConservation = Boolean(energyConservation)
    this.#horizonClip = checkMode('horizonClip', horizonClip, HORIZON_CLIPS)
  }

  /** @type {'linearlyTransformedCosines'|'disk'|'auto'} */
  get diffuse() {
    return this.#diffuse
  }

  /** @type {'linearlyTransformedCosines'|'representativePoint'} */
  get specular() {
    return this.#specular
  }

  /** @type {boolean} */
  get energyConservation() {
    return this.#energyConservation
  }

  /** @type {'tabulated'|'analytic'} */
  get horizonClip() {
    return this.#horizonClip
  }

  copy(source, recursive) {
    super.copy(source, recursive)
    const diffuse = source.diffuse ?? EXACT
    const specular = source.specular ?? EXACT
    const energyConservation = source.energyConservation ?? true
    const horizonClip = source.horizonClip ?? 'tabulated'
    if (
      _compiled.has(this) &&
      (diffuse !== this.#diffuse ||
        specular !== this.#specular ||
        energyConservation !== this.#energyConservation ||
        horizonClip !== this.#horizonClip)
    ) {
      console.warn(
        'FastRectAreaLight.copy(): shaders already use this light and keep its modes; copy into a new light.',
      )
    } else {
      this.#diffuse = diffuse
      this.#specular = specular
      this.#energyConservation = energyConservation
      this.#horizonClip = horizonClip
    }
    return this
  }

  toJSON(meta) {
    const data = super.toJSON(meta)
    data.object.diffuse = this.#diffuse
    data.object.specular = this.#specular
    data.object.energyConservation = this.#energyConservation
    data.object.horizonClip = this.#horizonClip
    return data
  }
}

// Per lighting pass of a shader, shared by its FastRectAreaLights: the first light that needs a value declares it,
// before that light's branch, and the lights after it read it.
function sharedState(builder, lightingModel) {
  const data = builder.getDataFromNode(builder.lightsNode)
  if (data.fastRectAreaLight?.lightingModel !== lightingModel) {
    data.fastRectAreaLight = {
      lightingModel,
      P: null,
      clearcoatNormal: null,
      energy: null,
      exact: null,
      representativePoint: null,
    }
  }
  return data.fastRectAreaLight
}

// The energy conservation three's PhysicalLightingModel gives its other lights, at the pixel. The base specular's
// multi-scattering compensation (Turquin 2019, from three's lookup table of the lobe's albedo) is what it scales
// point, spot and directional lights by. The diffuse keeps what the specular lobe doesn't reflect, single and multiple
// scattering, as three's environment light does: it holds in a white furnace and doesn't depend on the light.
function energyTerms(lightingModel) {
  const single = vec3(0).toVar()
  const multi = vec3(0).toVar()
  lightingModel.computeMultiscattering(single, multi, specularF90, specularColor, lightingModel.iridescenceF0Dielectric)
  return {
    specular: lightingModel.multiScatteringCompensation,
    diffuse: single.add(multi).oneMinus().toVar(),
  }
}

// three's lobes at the pixel. The clearcoat has its own normal: the geometry normal unless the material sets one.
function exactLobes(builder, clearcoatNormal) {
  const V = positionViewDirection
  const specular = ltcLobe(builder, {
    basis: ltcBasis(normalView, V),
    roughness,
    f0: specularColorBlended,
    f90: specularF90,
  })
  const clearcoat = clearcoatNormal
    ? ltcLobe(builder, {
        basis: ltcBasis(clearcoatNormal, V),
        roughness: clearcoatRoughness,
        f0: clearcoatF0,
        f90: clearcoatF90,
      })
    : null
  return { specular, clearcoat }
}

// The representative point's terms that don't depend on the light, per lobe.
function representativeLobes(clearcoatNormal) {
  const V = positionViewDirection
  const lobe = (N, lobeRoughness, f0, f90) => {
    const alpha = lobeRoughness.mul(lobeRoughness).toVar()
    const dotNV = N.dot(V).clamp().toVar()
    // from the representative point to a point light at the center
    const toRough = smoothstep(0.15, 0.45, alpha).toVar()
    // read only by the representative point, which rough lobes skip
    const R = vec3(0).toVar()
    const sqrtNV = float(0).toVar()
    If(toRough.lessThan(1), () => {
      R.assign(V.negate().reflect(N))
      sqrtNV.assign(dotNV.max(1e-4).sqrt())
    })
    return { N, f0, f90, alpha, dotNV, toRough, R, sqrtNV }
  }
  return {
    specular: lobe(normalView, roughness, specularColorBlended, specularF90),
    clearcoat: clearcoatNormal ? lobe(clearcoatNormal, clearcoatRoughness, clearcoatF0, clearcoatF90) : null,
  }
}

// A diffuse estimate's vector form factor f, as its length l and its z along a unit normal, z(n) = n · f: the horizon
// clip of (l, z(N)) is the diffuse. The rect's own:
function rectFormFactor(corners) {
  const f = rectAreaVectorFormFactor(corners)
  return { l: f.length().toVar(), z: (n) => n.dot(f) }
}

// The rect as a disk of its foreshortened area facing the point: |f| = sin²σ, along Lc. The disk is the cap the clips
// assume, so the table clips it exactly.
function diskFormFactor(g) {
  const s2 = g.r2.div(g.d2.add(g.r2)).toVar()
  return { l: s2, z: (n) => s2.mul(n.dot(g.Lc)) }
}

/** Shades FastRectAreaLight. Registered when this module loads. */
export class FastRectAreaLightNode extends RectAreaLightNode {
  static get type() {
    return 'FastRectAreaLightNode'
  }

  isFastRectAreaLightNode = true

  // the rect in view space for the build in progress: three keeps its half extents in world space
  #view = null

  constructor(light = null) {
    super(light)
    // the approximate modes' constants: the unit normal of the rect's back face, 1/|halfWidth|², 1/|halfHeight|² and
    // the area, and 1/|halfWidth|, 1/|halfHeight|
    this.backNormal = uniform(new Vector3()).setGroup(renderGroup)
    this.inverseExtents = uniform(new Vector3()).setGroup(renderGroup)
    this.inverseHalfSizes = uniform(new Vector2()).setGroup(renderGroup)
  }

  update(frame) {
    super.update(frame)
    const halfWidth = this.halfWidth.value
    const halfHeight = this.halfHeight.value
    const width = Math.max(halfWidth.length(), 1e-6)
    const height = Math.max(halfHeight.length(), 1e-6)
    this.backNormal.value.crossVectors(halfWidth, halfHeight).normalize()
    this.inverseExtents.value.set(1 / (width * width), 1 / (height * height), 4 * width * height)
    this.inverseHalfSizes.value.set(1 / width, 1 / height)
  }

  setupDirectRectArea(builder) {
    // three's lookup tables, which the shading here reads directly and three's rect-light data passes on
    RectAreaLightNode.setLTC(rectAreaLTCLib())
    const { lightingModel, reflectedLight } = builder.context
    // a RectAreaLightWrap on the material: the shading it layers over, and its wrap for each light
    const layered = lightingModel.rectAreaLightWrap ?? null
    if ((layered?.shading ?? lightingModel.directRectArea) !== PhysicalLightingModel.prototype.directRectArea) {
      return super.setupDirectRectArea(builder)
    }

    const { light, colorNode } = this
    const toView = (vector) => cameraViewMatrix.mul(vec4(vector, 0)).xyz.toVar()
    this.#view = {
      halfWidth: toView(this.halfWidth),
      halfHeight: toView(this.halfHeight),
      backNormal: toView(this.backNormal),
    }
    const { halfWidth, halfHeight } = this.#view
    // any RectAreaLight gets three's lobes
    const diffuseMode = light.diffuse ?? EXACT
    const exactSpecular = (light.specular ?? EXACT) === EXACT
    const energyConservation = light.energyConservation ?? true
    const clip = horizonClip(builder, light.horizonClip ?? 'tabulated')
    const clearcoat = lightingModel.clearcoat === true
    _compiled.add(light)

    const state = sharedState(builder, lightingModel)
    state.P ??= positionView.toVar()
    // three's clearcoat normal is a variable assigned where the shader first reads it, so read it outside any branch
    if (clearcoat) state.clearcoatNormal ??= clearcoatNormalView.toVar()
    const energy = energyConservation ? (state.energy ??= energyTerms(lightingModel)) : null
    const lobes = exactSpecular
      ? (state.exact ??= exactLobes(builder, state.clearcoatNormal))
      : (state.representativePoint ??= representativeLobes(state.clearcoatNormal))
    const N = normalView
    const center = lightViewPosition(light)

    // filled inside the branch, applied after it
    const diffuse = float(0).toVar()
    const specular = (exactSpecular ? float(0) : vec3(0)).toVar()
    const coat = clearcoat ? (exactSpecular ? float(0) : vec3(0)).toVar() : null

    // toward the rect's center
    const D = center.sub(state.P).toVar()
    const g = diffuseMode !== EXACT || !exactSpecular ? this.#geometry(D) : null

    // the light a wrap adds to the diffuse, and the colour it shares with the lobes, read outside the branch
    const wrap = layered ? layered.layer(light, colorNode) : null
    const color = wrap ? wrap.color : colorNode
    const lift = wrap ? float(0).toVar() : null
    // the diffuse of one estimate, weighted, and what the wrap adds to it
    const addDiffuse = ({ l, z }, weight = null) => {
      const weigh = (value) => (weight ? value.mul(weight) : value)
      diffuse.addAssign(weigh(clip(l, z(N))))
      if (wrap) lift.addAssign(weigh(wrap.lift({ l, z })))
    }

    // the approximations need the point strictly in front of the rect's plane
    If(g ? g.facing.greaterThan(0) : rectAreaFacing(D, halfWidth, halfHeight), () => {
      const corners =
        diffuseMode === EXACT || exactSpecular ? rectAreaCorners(center, state.P, halfWidth, halfHeight) : null

      if (diffuseMode === EXACT) {
        addDiffuse(rectFormFactor(corners))
      } else if (diffuseMode === 'disk') {
        addDiffuse(diskFormFactor(g))
      } else {
        // three's form factor within one light size, the disk beyond 1.5, blended over d² / area in [1, 2.25]
        const far = smoothstep(1, 2.25, g.d2.div(g.area)).toVar()
        If(far.greaterThan(0), () => {
          addDiffuse(diskFormFactor(g), far)
        })
        If(far.lessThan(1), () => {
          const near = corners ?? rectAreaCorners(center, state.P, halfWidth, halfHeight)
          addDiffuse(rectFormFactor(near), far.oneMinus())
        })
      }

      specular.assign(
        exactSpecular ? ltcFormFactor(corners, lobes.specular, clip) : this.#representativeSpecular(lobes.specular, g),
      )
      if (coat) {
        coat.assign(
          exactSpecular
            ? ltcFormFactor(corners, lobes.clearcoat, clip)
            : this.#representativeSpecular(lobes.clearcoat, g),
        )
      }
    })

    const specularRadiance = exactSpecular ? color.mul(lobes.specular.fresnel).mul(specular) : color.mul(specular)
    let diffuseRadiance = color.mul(diffuseContribution).mul(diffuse)
    if (wrap) diffuseRadiance = diffuseRadiance.add(wrap.radiance(lift))
    reflectedLight.directSpecular.addAssign(energy ? specularRadiance.mul(energy.specular) : specularRadiance)
    reflectedLight.directDiffuse.addAssign(energy ? diffuseRadiance.mul(energy.diffuse) : diffuseRadiance)
    // three gives the clearcoat no compensation from any light; its finish() takes the coat's share off the layers below
    if (clearcoat) {
      const coatRadiance = exactSpecular ? color.mul(lobes.clearcoat.fresnel).mul(coat) : color.mul(coat)
      lightingModel.clearcoatSpecularDirect.addAssign(coatRadiance)
    }
  }

  // Shared by the approximate lobes of one light. D runs from the point to the rect's center.
  #geometry(D) {
    const d2 = D.dot(D).max(1e-8).toVar()
    const invD = d2.inverseSqrt().toVar()
    const Lc = D.mul(invD).toVar()
    // the point's distance in front of the rect's plane
    const facing = this.#view.backNormal.dot(D).toVar()
    const area = this.inverseExtents.z
    // the rect as a disk of its foreshortened area, facing the point
    const r2 = area
      .mul(facing.mul(invD).max(0))
      .mul(1 / Math.PI)
      .toVar()
    const s = d2.add(r2).sqrt()
    // its solid angle, 2π(1 − cos σ), written without the cancellation
    const omega = r2
      .mul(2 * Math.PI)
      .div(s.mul(s.add(d2.mul(invD))))
      .toVar()
    return { D, d2, invD, Lc, facing, area, r2, omega }
  }

  // GGX at the point where the reflection ray meets the rect's plane, clamped into the rect, weighted by the share of
  // the lobe's footprint on that plane that falls inside the rect. The footprint is linearized at the hit (2α along
  // the plane, 2α·N·V across, stretched by 1/√(n·R)), and its coverage is the product of the two exact marginals of
  // GGX's slope distribution (Student-t, ν = 2: CDF ½(1 + x/√(1 + x²))). Rough lobes, where the linearization fails,
  // blend into a point light at the center carrying the rect's solid angle.
  #representativeSpecular({ N, f0, f90, alpha, dotNV, toRough, R, sqrtNV }, g) {
    const { inverseExtents, inverseHalfSizes } = this
    const { halfWidth, halfHeight, backNormal } = this.#view
    const V = positionViewDirection
    const result = vec3(0).toVar()

    If(toRough.lessThan(1), () => {
      const toward = backNormal.dot(R).max(1e-4).toVar()
      const t = g.facing.div(toward).toVar()
      // the hit relative to the center, in half extents
      const hit = R.mul(t).sub(g.D).toVar()
      const u = hit.dot(halfWidth).mul(inverseExtents.x).toVar()
      const v = hit.dot(halfHeight).mul(inverseExtents.y).toVar()
      const l = g.D.add(halfWidth.mul(u.clamp(-1, 1)))
        .add(halfHeight.mul(v.clamp(-1, 1)))
        .normalize()
        .toVar()
      const H = l.add(V).normalize()
      const dotNL = N.dot(l).clamp().toVar()
      const dotNH = N.dot(H).clamp()
      const dotVH = V.dot(H).clamp().toVar()
      const F = F_Schlick({ f0, f90, dotVH })
      const Vis = V_GGX_SmithCorrelated({ alpha, dotNL, dotNV })
      // 1 / the footprint's radius, in half extents per axis
      const inverseRadius = toward.sqrt().div(alpha.mul(2).mul(t).mul(sqrtNV)).toVar()
      const iu = inverseRadius.div(inverseHalfSizes.x)
      const iv = inverseRadius.div(inverseHalfSizes.y)
      const cdf = (x) => x.mul(x.mul(x).add(1).inverseSqrt())
      const coverage = cdf(u.oneMinus().mul(iu))
        .add(cdf(u.add(1).mul(iu)))
        .mul(cdf(v.oneMinus().mul(iv)).add(cdf(v.add(1).mul(iv))))
        .toVar()
      // F · Vis · N·L · 4 V·H · (¼ coverage) / N·H
      result.assign(F.mul(Vis.mul(dotNL).mul(dotVH).mul(coverage).div(dotNH.max(1e-3)).mul(toRough.oneMinus())))
    })
    If(toRough.greaterThan(0), () => {
      const l = g.Lc
      const H = l.add(V).normalize()
      const dotNL = N.dot(l).clamp().toVar()
      const dotNH = N.dot(H).clamp()
      const dotVH = V.dot(H).clamp()
      const F = F_Schlick({ f0, f90, dotVH })
      const Vis = V_GGX_SmithCorrelated({ alpha, dotNL, dotNV })
      result.addAssign(F.mul(Vis.mul(D_GGX({ alpha, dotNH })).mul(dotNL).mul(g.omega).mul(toRough)))
    })
    return result
  }
}

// A light finds its node along its class chain, where this one would inherit RectAreaLight's, and keeps the first
// node it gets: registered before any of these lights renders.
FastRectAreaLight.registerNode(FastRectAreaLightNode)
