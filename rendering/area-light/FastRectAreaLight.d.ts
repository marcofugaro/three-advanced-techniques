// A drop-in THREE.RectAreaLight for WebGPURenderer at about half the cost, and more accurate: it keeps light from
// vanishing on rough surfaces, as three's other lights do, and reads the diffuse light near the horizon right, where
// three's runs bright. Two or more lights, or one on a clearcoat material, cost about half as much, a single light on
// a standard material 16–20% less:
//
//   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4)) // color, intensity, width, height
//   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4, { diffuse: 'disk', specular: 'representativePoint' }))
//   // RectAreaLight's pixels
//   scene.add(new FastRectAreaLight(0xffffff, 6, 4, 4, { energyConservation: false, horizonClip: 'analytic' }))
//
// The options are compiled into the shaders that use the light: to change one, replace the light. Materials whose
// lighting model shades rect lights itself, or that aren't physically based, light as with a RectAreaLight. A
// RectAreaLightWrap applied to a material keeps this light's shading and adds its wrap on top.

import { ColorRepresentation, RectAreaLight, RectAreaLightNode, UniformNode, Vector2, Vector3 } from 'three/webgpu'

/** How the light's diffuse is worked out. */
export type FastRectAreaLightDiffuse = 'linearlyTransformedCosines' | 'disk' | 'auto'

/** How the light's reflections are worked out. */
export type FastRectAreaLightSpecular = 'linearlyTransformedCosines' | 'representativePoint'

export interface FastRectAreaLightOptions {
  /**
   * `'linearlyTransformedCosines'` is three's diffuse, exact. `'disk'` is cheaper: the light as a disk of the same
   * apparent area facing the point, about 8% off at 1.5 light sizes away and 2% at 3 for a square light, worse for long
   * ones, and 15–20% within one, mostly too dark. `'auto'` takes three's within one light size and the disk beyond 1.5,
   * blended. Default `'linearlyTransformedCosines'`.
   */
  diffuse?: FastRectAreaLightDiffuse
  /**
   * `'linearlyTransformedCosines'` is three's reflections, on the base and the clearcoat. `'representativePoint'` is
   * cheaper: the reflection of the one point of the light the view reflects toward, weighted by how much of the blurred
   * reflection the light covers. It saves most on rough surfaces (roughness above about 0.67): about 30% there, 7% on a
   * roughness-0.45 clearcoat material. Default `'linearlyTransformedCosines'`.
   */
  specular?: FastRectAreaLightSpecular
  /**
   * Gives the light what three gives its other lights: rough reflections keep the light that bounces between the
   * surface's tiny facets (a white metal at roughness 1 otherwise reflects as little as 31%), and the diffuse keeps only
   * what the reflection leaves it. `false` renders what RectAreaLight renders. Default true.
   */
  energyConservation?: boolean
  /**
   * How light from below a point's horizon is cut off. `'tabulated'` reads Heitz's table, which three ships and doesn't
   * read: within 1.2% of exact, for one more texture read. `'analytic'` is three's formula, which reads the diffuse 3–8%
   * high on a floor and 7–19% on a sphere, 22–52% along its shadow line. Default `'tabulated'`.
   */
  horizonClip?: 'tabulated' | 'analytic'
}

export declare class FastRectAreaLight extends RectAreaLight {
  constructor(
    color?: ColorRepresentation,
    intensity?: number,
    width?: number,
    height?: number,
    options?: FastRectAreaLightOptions,
  )
  readonly isFastRectAreaLight: true
  /** How the light's diffuse is worked out, fixed when it is made. */
  readonly diffuse: FastRectAreaLightDiffuse
  /** How the light's reflections are worked out, fixed when it is made. */
  readonly specular: FastRectAreaLightSpecular
  /** Whether the light conserves energy as three's other lights do, fixed when it is made. */
  readonly energyConservation: boolean
  /** How light from below a point's horizon is cut off, fixed when it is made. */
  readonly horizonClip: 'tabulated' | 'analytic'
}

/** Shades FastRectAreaLight. Registered when the module loads. */
export declare class FastRectAreaLightNode extends RectAreaLightNode {
  constructor(light?: FastRectAreaLight | null)
  readonly isFastRectAreaLightNode: true
  /** The unit normal of the light's back face, in world space. */
  backNormal: UniformNode<'vec3', Vector3>
  /** 1/|halfWidth|², 1/|halfHeight|² and the light's area. */
  inverseExtents: UniformNode<'vec3', Vector3>
  /** 1/|halfWidth| and 1/|halfHeight|. */
  inverseHalfSizes: UniformNode<'vec2', Vector2>
}
