// Light from one rect light that wraps further round forms, on the materials you pick, so their far side isn't black.
// It works over three's RectAreaLight and over FastRectAreaLight, keeping each one's own shading:
//
//   const wrap = new RectAreaLightWrap(light, { amount: 0.7 })
//   wrap.apply(character.material) // once per material
//   wrap.amount = 0.4 // live; turning the wrap on or off rebuilds the materials' shaders
//
// The wrap is compiled into the shaders only while `amount` is above 0, so at 0 it costs nothing and the light renders
// exactly as it does without it: set it through the properties, not their uniforms' `value`, so turning it on or off
// rebuilds the shaders. Other materials, and other lights on these materials, keep their own shading.

import { NodeMaterial, RectAreaLight, UniformNode } from 'three/webgpu'

export interface RectAreaLightWrapOptions {
  /**
   * How far the light wraps round forms, softening the line where they turn away from it: 0 lights them as three does,
   * 1 reaches all the way round, fading to nothing at the far side (half-Lambert shading). The side facing the light
   * keeps nearly its brightness. Above 1 it keeps reaching, and forms start to look flat. Default 0.
   */
  amount?: number
  /** Scales only the light the wrap adds. Default 1. */
  strength?: number
}

export declare class RectAreaLightWrap {
  constructor(light: RectAreaLight, options?: RectAreaLightWrapOptions)

  /** The light it wraps, a RectAreaLight or FastRectAreaLight. */
  readonly light: RectAreaLight

  /** How far the light wraps round forms: 0 as three lights them, 1 all the way round (half-Lambert). Default 0. */
  get amount(): UniformNode<'float'>
  set amount(value: number)
  /** Scales only the light the wrap adds. Default 1. */
  get strength(): UniformNode<'float'>
  set strength(value: number)

  /**
   * Wraps the light on this material, from its next frame. It keeps whatever the material lights with otherwise
   * (clearcoat, sheen, a lighting model of its own), and a material can take one RectAreaLightWrap per light.
   */
  apply(material: NodeMaterial): this
  /** Gives the material back its shading from before apply(). */
  remove(material: NodeMaterial): this
  /** remove() from every material it was applied to. */
  dispose(): void
}
