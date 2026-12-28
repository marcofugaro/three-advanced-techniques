// The scene with screen-space reflections on its glossy surfaces, such as a wet or polished floor: found by Newton's
// method on the depth buffer, over a picture of the surroundings that fills in what the screen doesn't show. It blends
// both in and hands you a texture ready for anti-aliasing:
//
//   const scenePass = pass(scene, camera, { samples: 0 })
//   scenePass.setMRT(mrt({ output, velocity, ...ssrGBuffer() })) // keep velocity RG16F
//   const reflections = ssr(scenePass, {
//     environment: hallPicture, // a PMREM or an equirectangular texture
//     environmentBox: hall, // a Box3: the room it was taken in
//     environmentPosition: new THREE.Vector3(0, 2, 0), // where in it
//     maxRoughness: 0.6, // rougher surfaces keep their own reflections
//     thickness: 0.5,
//   })
//   const taauNode = taau(reflections.getTextureNode(), depth, velocity, camera)
//   await reflections.compileAsync(renderer) // optional

import { Box3, Euler, Node, Object3D, PassNode, Renderer, RenderTarget, Texture, TextureNode, UniformNode, Vector3 } from 'three/webgpu'

/** The MRT outputs the node reads, to spread into the scene pass's `mrt()`. */
export type SSRGBuffer = {
  /** Octahedral flat and shading normals, view space (RGBA16F). */
  ssrNormals: Node<'vec4'>
  /** Linear view depth, 0 on the background (R16F). */
  ssrDepth: Node<'float'>
  /** `sqrt(F_env · T_fog)` and roughness (RGBA8); 0 on non-PBR materials. */
  ssrSpecular: Node<'vec4'>
}

export interface SSRNodeOptions {
  /**
   * The surroundings, as a PMREM or an equirectangular texture: what a glossy surface mirrors where the trace finds
   * nothing. The surfaces smoother than `maxRoughness` take all their reflections of them from here, so light those
   * without an environment (`material.envNode = vec3(0)`), or it shows twice. The five `environment` options are read
   * when the node is created. Default none.
   */
  environment?: Texture | null
  /**
   * The room the `environment` was taken in, in world space: a floor then mirrors the walls where they stand, instead of
   * infinitely far away. Needs `environmentPosition`. Default none.
   */
  environmentBox?: Box3 | null
  /** Where in the `environmentBox` the `environment` was taken from. */
  environmentPosition?: Vector3 | null
  /** Scales the `environment`: a number, a node, or a function read every frame. Default 1. */
  environmentIntensity?: number | Node | (() => number)
  /** The `environment`'s rotation, read every frame. Default none. */
  environmentRotation?: Euler | null
  /** The roughness past which surfaces aren't touched and keep their own reflections. Default 1. */
  maxRoughness?: number
  /** The roughness from which the reflections start to fade, gone at `maxRoughness`. Default `maxRoughness`. */
  roughnessFade?: number
  /**
   * How much of the `environment`'s reflection always stays, from 0 to 1, where the trace finds something darker. Raise it
   * on rough floors whose reflections of dark things come out too black. Default 0.
   */
  leastEnvironment?: number
  /** The share of the reflected light that gets to the camera, for haze that dims it. Default 1. */
  transmittance?: number
  /** Whether to trace; off, glossy surfaces mirror the `environment` alone, which costs next to nothing. Default true. */
  traced?: boolean

  /** Prefix of every material, target and quad name. Default 'SSR'. */
  label?: string
  /** Screen velocity (NDC delta, RG16F); null: the camera alone. Default: the pass's 'velocity' if its MRT has one. */
  velocityNode?: TextureNode | null
  /** Octahedral flat and shading normals. Default: the pass's 'ssrNormals'. */
  normalsNode?: TextureNode
  /** Linear view depth. Default: the pass's 'ssrDepth'. */
  linearDepthNode?: TextureNode
  /** `sqrt(F_env · T_fog)` and roughness. Default: the pass's 'ssrSpecular'. */
  specularNode?: TextureNode
  /** The trace's resolution as a share of the scene pass's, 1 or 0.5; the reflections stay at full. Default 1. */
  resolutionScale?: 1 | 0.5
  /** Probe loads per round trip: 1, 2 or 4. Default 4. */
  batch?: 1 | 2 | 4
  /** Colour pyramid levels for glossy lookups, 0–8 (0: mirror only). Default 5. */
  pyramidLevels?: number
  /**
   * Renders the scene's farthest back faces into a second depth buffer each frame, so a reflection that passes under or
   * behind an object hits it instead of what stands behind it; false: it passes behind, as behind a thin object. true:
   * every mesh; a function: the meshes it returns true for. Default false.
   */
  backFaces?: boolean | ((object: Object3D) => boolean)
  /** Levels of the blur's chain, 2–8: half resolution, then 2× smaller each; 6 reach a σ of about 64 px. Default 6. */
  blurLevels?: number

  /** View-space ray length, m; Infinity: to the screen's edge. Default Infinity. */
  maxDistance?: number
  /**
   * How far behind a surface a probe still crosses it, m, before the ray's own slope; with backFaces, also how far
   * behind an object's farthest back face still counts as inside it. Default 0.1.
   */
  thickness?: number
  /** px: the 1-px hit test's threshold, and the depth guard's slope allowance. Default 1. */
  hitTolerance?: number
  /** px: closer hits are self-hits. Default 2. */
  minDistance?: number
  /** px the ray origin moves along the flat normal. Default 1. */
  originOffset?: number
  /** Relative depth mismatch that rejects a reprojected seed. Default 0.03. */
  disocclusionThreshold?: number
  /** Cold probes at most, 2–8. Default 8. */
  probes?: number
  /** Guard probes before a seed, 0–3. Default 2. */
  guardProbes?: number
  /** Refine iterations per search at most, 0–6; a pixel runs up to 3 searches. Default 4. */
  iterations?: number
  /** Relative depth tolerance for "in front", and the depth guard's floor. Default 1e-3. */
  crossingEpsilon?: number
  /** `|dot(Ng, R)|` below which a Newton step falls back to regula falsi, 0–1. Default 0.05. */
  minDenominator?: number
  /** px step that counts as converged. Default 0.5. */
  convergePx?: number
  /** Minimum `dot(R, Ng)` at the origin, where normal maps bend R under the surface, 0–1. Default 0.02. */
  horizon?: number
  /** px: the largest step on an unbracketed path. Default 16. */
  trustRegion?: number
  /** Screen fraction over which hits fade out at the edges, 0–0.5. Default 0.05. */
  edgeFade?: number
  /** View-space `R.z` where rays toward the camera start fading, −1–1. Default 0.6. */
  cameraFadeStart?: number
  /** View-space `R.z` where rays toward the camera have faded out, −1–1. Default 0.9. */
  cameraFadeEnd?: number
  /** Roughness where traced reflections start fading to the environment's. Default 0.2. */
  roughnessFadeStart?: number
  /** Roughness from which nothing is traced and only the environment shows. Default 0.4. */
  roughnessCutoff?: number
  /** Pixels whose `max(F)` is below this aren't traced. Default 0.004. */
  fresnelThreshold?: number
  /** Offset of the cone LOD, in pyramid levels. Default 0. */
  lodBias?: number
  /** At resolutionScale 0.5: plane distance, relative to depth, that reuses a neighbour's hit. Default 0.02. */
  upsampleTolerance?: number
  /** At resolutionScale 0.5: facet steps that polish each pixel's reused hit, 0–3. Default 3. */
  upsamplePolishSteps?: number
  /** The blur of every reflection but a mirror's: multiplies the footprint the roughness sets. Default 1. */
  blurScale?: number
  /** Share of the cone's variance blurred across the receiver, 0–1; the rest at the hit, up to about 2 px. Default 0.75. */
  blurShare?: number
  /** The footprint's aspect is `(1/N·V)^smear`, along the projected normal: 0 round, 1 the GGX lobe's, 0–4. Default 1. */
  smear?: number
  /** Cap on the footprint's aspect, 1–32. Default 8. */
  smearMaxAspect?: number
  /** Taps along the footprint's long axis per level, 1–8: they reach an aspect of 2.75 at 6. Default 6. */
  smearTaps?: number

  /** Seeds from last frame's hits; off: every pixel traces cold. Default true. */
  temporalSeeding?: boolean
  /** Seeds from the 4 neighbours of the reprojected hit when its own fails. Default true. */
  neighbourSeeding?: boolean
  /** While the view moves, seeds a pixel those miss from last frame's hits along its virtual image's path. Default true. */
  virtualSeeding?: boolean
  /** Jitters the probes per pixel and frame; off: deterministic. Default true. */
  jitter?: boolean
  /** Glossy lookups into the colour pyramid by roughness cone; off: mirror. Default true. */
  glossy?: boolean
  /**
   * Blurred reflections read the colour steadied over the last few frames instead of this frame's alone.
   * Anti-aliasing (TRAA, TAAU) shifts the camera by a fraction of a pixel every frame, so a thin, bright line such as a
   * neon tube covers a few more or fewer pixels each time, and its blurred reflection pulses with it. Where nothing
   * moves, the average is kept as it is, so a still view holds still: a light switching on or off still shows at once,
   * but a smaller change in brightness eases in over about ten frames. Where something moves, the average is checked
   * against what the pixel shows now, so nothing trails. A mirror's sharpest detail keeps this frame's colour, which
   * anti-aliasing smooths as it does the rest of the scene, so it stays crisp. Off: this frame's colour everywhere, one
   * full-screen pass fewer. Default true.
   */
  stableColor?: boolean
}

/**
 * The scene with its reflections. Every reflection but a mirror's is blurred by the surface's roughness and by how far
 * behind the mirror the reflected thing stands, and stretched down a floor seen at an angle. Materials at roughness 0
 * keep a sharp one; the blur fades in up to roughness 0.15, so a rough surface meets a mirror without a seam.
 */
export declare class SSRNode extends Node<'vec4'> {
  /** @param scenePass The scene pass, with `samples: 0` and `ssrGBuffer()`'s outputs in its MRT. */
  constructor(scenePass: PassNode, options?: SSRNodeOptions)

  readonly isSSRNode: true

  /** Whether the reflections are traced. Off, glossy surfaces mirror the `environment` alone. Default true. */
  traced: boolean
  /** The roughness past which surfaces aren't touched. Default 1. */
  get maxRoughness(): UniformNode<'float'>
  set maxRoughness(value: number)
  /** The roughness from which the reflections start to fade, gone at `maxRoughness`. */
  get roughnessFade(): UniformNode<'float'>
  set roughnessFade(value: number)
  /** How much of the `environment`'s reflection always stays, from 0 to 1. Default 0. */
  get leastEnvironment(): UniformNode<'float'>
  set leastEnvironment(value: number)
  /** The share of the reflected light that gets to the camera. Default 1. */
  get transmittance(): UniformNode<'float'>
  set transmittance(value: number)

  // `label` is a string property too, left untyped: three's types declare TSL's label() method under that name.

  /** Screen velocity; null: the camera alone. Setting undefined restores the pass's 'velocity'. Rebuilds the trace. */
  get velocityNode(): TextureNode | null
  set velocityNode(value: TextureNode | null | undefined)
  /** null when the pass has none. Setting undefined restores the pass's 'ssrNormals'. Rebuilds the shaders. */
  get normalsNode(): TextureNode | null
  set normalsNode(value: TextureNode | undefined)
  /** null when the pass has none. Setting undefined restores the pass's 'ssrDepth'. Rebuilds the shaders. */
  get linearDepthNode(): TextureNode | null
  set linearDepthNode(value: TextureNode | undefined)
  /** null when the pass has none. Setting undefined restores the pass's 'ssrSpecular'. Rebuilds the shaders. */
  get specularNode(): TextureNode | null
  set specularNode(value: TextureNode | undefined)

  /** The trace's resolution as a share of the scene pass's, 1 or 0.5. Rebuilds the shaders. Default 1. */
  resolutionScale: 1 | 0.5
  /** Probe loads per round trip: 1, 2 or 4. Rebuilds the trace. Default 4. */
  batch: 1 | 2 | 4
  /** Colour pyramid levels for glossy lookups, 0–8 (0: mirror only). Rebuilds the shaders. Default 5. */
  pyramidLevels: number
  /**
   * Renders the scene's farthest back faces into a second depth buffer each frame, so a reflection that passes under or
   * behind an object hits it instead of what stands behind it; false: it passes behind, as behind a thin object, at no
   * extra cost. true: every mesh, but those whose material writes no depth or sets `allowOverride: false`; a function:
   * the meshes among them it returns true for. Keep hollow objects out: the space between objects one behind the other
   * turns solid too. On or off rebuilds the shaders; a new filter applies from the next frame. `compileAsync()` leaves its pass to the first frame. Default false.
   */
  backFaces: boolean | ((object: Object3D) => boolean)
  /** Levels of the blur's chain, 2–8. Re-fits the blur on the next frame. Default 6. */
  blurLevels: number

  // Each setting reads as its uniform and takes a number, clamped to its range.

  /** View-space ray length, m; Infinity: to the screen's edge. Default Infinity. */
  get maxDistance(): UniformNode<'float'>
  set maxDistance(value: number)
  /**
   * How far behind a surface a probe still crosses it, m, before the ray's own slope; with backFaces, also how far
   * behind an object's farthest back face still counts as inside it. Default 0.1.
   */
  get thickness(): UniformNode<'float'>
  set thickness(value: number)
  /** px: the 1-px hit test's threshold, and the depth guard's slope allowance. Default 1. */
  get hitTolerance(): UniformNode<'float'>
  set hitTolerance(value: number)
  /** px: closer hits are self-hits. Default 2. */
  get minDistance(): UniformNode<'float'>
  set minDistance(value: number)
  /** px the ray origin moves along the flat normal. Default 1. */
  get originOffset(): UniformNode<'float'>
  set originOffset(value: number)
  /** Relative depth mismatch that rejects a reprojected seed. Default 0.03. */
  get disocclusionThreshold(): UniformNode<'float'>
  set disocclusionThreshold(value: number)
  /** Cold probes at most, 2–8. Default 8. */
  get probes(): UniformNode<'int'>
  set probes(value: number)
  /** Guard probes before a seed, 0–3. Default 2. */
  get guardProbes(): UniformNode<'int'>
  set guardProbes(value: number)
  /** Refine iterations per search at most, 0–6; a pixel runs up to 3 searches. Default 4. */
  get iterations(): UniformNode<'int'>
  set iterations(value: number)
  /** Relative depth tolerance for "in front", and the depth guard's floor. Default 1e-3. */
  get crossingEpsilon(): UniformNode<'float'>
  set crossingEpsilon(value: number)
  /** `|dot(Ng, R)|` below which a Newton step falls back to regula falsi, 0–1. Default 0.05. */
  get minDenominator(): UniformNode<'float'>
  set minDenominator(value: number)
  /** px step that counts as converged. Default 0.5. */
  get convergePx(): UniformNode<'float'>
  set convergePx(value: number)
  /** Minimum `dot(R, Ng)` at the origin, where normal maps bend R under the surface, 0–1. Default 0.02. */
  get horizon(): UniformNode<'float'>
  set horizon(value: number)
  /** px: the largest step on an unbracketed path. Default 16. */
  get trustRegion(): UniformNode<'float'>
  set trustRegion(value: number)
  /** Screen fraction over which hits fade out at the edges, 0–0.5. Default 0.05. */
  get edgeFade(): UniformNode<'float'>
  set edgeFade(value: number)
  /** View-space `R.z` where rays toward the camera start fading, −1–1. Default 0.6. */
  get cameraFadeStart(): UniformNode<'float'>
  set cameraFadeStart(value: number)
  /** View-space `R.z` where rays toward the camera have faded out, −1–1. Default 0.9. */
  get cameraFadeEnd(): UniformNode<'float'>
  set cameraFadeEnd(value: number)
  /** Roughness where traced reflections start fading to the environment's. Default 0.2. */
  get roughnessFadeStart(): UniformNode<'float'>
  set roughnessFadeStart(value: number)
  /** Roughness from which nothing is traced and only the environment shows. Default 0.4. */
  get roughnessCutoff(): UniformNode<'float'>
  set roughnessCutoff(value: number)
  /** Pixels whose `max(F)` is below this aren't traced. Default 0.004. */
  get fresnelThreshold(): UniformNode<'float'>
  set fresnelThreshold(value: number)
  /** Offset of the cone LOD, in pyramid levels. Default 0. */
  get lodBias(): UniformNode<'float'>
  set lodBias(value: number)
  /** At resolutionScale 0.5: plane distance, relative to depth, that reuses a neighbour's hit. Default 0.02. */
  get upsampleTolerance(): UniformNode<'float'>
  set upsampleTolerance(value: number)
  /** At resolutionScale 0.5: facet steps that polish each pixel's reused hit, 0–3. Default 3. */
  get upsamplePolishSteps(): UniformNode<'int'>
  set upsamplePolishSteps(value: number)
  /** The blur of every reflection but a mirror's: multiplies the footprint the roughness sets. Default 1. */
  get blurScale(): UniformNode<'float'>
  set blurScale(value: number)
  /** Share of the cone's variance blurred across the receiver, 0–1; the rest at the hit, up to about 2 px. Default 0.75. */
  get blurShare(): UniformNode<'float'>
  set blurShare(value: number)
  /** The footprint's aspect is `(1/N·V)^smear`, along the projected normal: 0 round, 1 the GGX lobe's, 0–4. Default 1. */
  get smear(): UniformNode<'float'>
  set smear(value: number)
  /** Cap on the footprint's aspect, 1–32. Default 8. */
  get smearMaxAspect(): UniformNode<'float'>
  set smearMaxAspect(value: number)
  /** Taps along the footprint's long axis per level, 1–8: they reach an aspect of 2.75 at 6. Default 6. */
  get smearTaps(): UniformNode<'int'>
  set smearTaps(value: number)

  /** Seeds from last frame's hits; off: every pixel traces cold. Default true. */
  temporalSeeding: boolean
  /** Seeds from the 4 neighbours of the reprojected hit when its own fails. Default true. */
  neighbourSeeding: boolean
  /** While the view moves, seeds a pixel those miss from last frame's hits along its virtual image's path. Default true. */
  virtualSeeding: boolean
  /** Jitters the probes per pixel and frame; off: deterministic. Default true. */
  jitter: boolean
  /** Glossy lookups into the colour pyramid by roughness cone; off: mirror. Default true. */
  glossy: boolean
  /**
   * Blurred reflections read the colour steadied over the last few frames instead of this frame's alone.
   * Anti-aliasing (TRAA, TAAU) shifts the camera by a fraction of a pixel every frame, so a thin, bright line such as a
   * neon tube covers a few more or fewer pixels each time, and its blurred reflection pulses with it. Where nothing
   * moves, the average is kept as it is, so a still view holds still: a light switching on or off still shows at once,
   * but a smaller change in brightness eases in over about ten frames. Where something moves, the average is checked
   * against what the pixel shows now, so nothing trails. A mirror's sharpest detail keeps this frame's colour, which
   * anti-aliasing smooths as it does the rest of the scene, so it stays crisp. Off: this frame's colour everywhere, one
   * full-screen pass fewer. Default true.
   */
  stableColor: boolean

  /** The scene with its reflections, as a texture node at the scene pass's resolution, which it follows. */
  getTextureNode(): TextureNode
  /** The target it's drawn into. */
  readonly renderTarget: RenderTarget
  /** Its resolution as a share of the drawing buffer's: the scene pass's. */
  getResolutionScale(): number
  /** Forgets last frame's reflections, which each pixel starts from. Call it after a camera cut. */
  resetHistory(): void
  /** Compiles the passes ahead of their first frame. Await it before rendering. Optional. */
  compileAsync(renderer: Renderer): Promise<void>
}

/** The outputs the reflections read, to spread into the scene pass's `mrt()`. */
export declare function ssrGBuffer(): SSRGBuffer

/** The scene with screen-space reflections on its glossy surfaces, over a picture of the surroundings. */
export declare const ssr: (scenePass: PassNode, options?: SSRNodeOptions) => SSRNode
