// Screen-space global illumination and ambient occlusion, denoised: the light that bounces off nearby surfaces onto
// others, and the darkening of creases and contact, from one pass over the depth buffer.
//
//   scenePass.setMRT(mrt({ output, diffuseColor, normal: normalView, velocity }))
//   const beauty = scenePass.getTextureNode('output')
//   const depth = scenePass.getTextureNode('depth')
//   const normal = scenePass.getTextureNode('normal')
//   const ssgiPass = ssgi(beauty, depth, normal, scenePass.getTextureNode('velocity'), camera)
//   const [result] = ssgiPass.bilateralUpsample([ssgiPass.getTextureNode()]) // (indirect light, occlusion)
//   const albedo = scenePass.getTextureNode('diffuseColor').rgb
//   renderPipeline.outputNode = vec4(beauty.rgb.mul(result.a).add(albedo.mul(result.rgb)), beauty.a)

import { Node, OrthographicCamera, PerspectiveCamera, SampleNode, TextureNode, UniformNode } from 'three/webgpu'

/**
 * The views `getDebugTextureNode()` shows:
 * - 'historyLength': how many frames each pixel has averaged, red while still few enough for the wider blur.
 * - 'antilagAlpha': how much of the history antilag drops, black without antilag.
 * - 'acceptMask': how much of last frame's result each pixel keeps, green kept, red dropped.
 * - 'planeDistance': how far last frame's surface lies from the pixel's, white where it's too far to keep.
 * - 'objectShift': how far the motion vectors move a point beyond the camera's own motion; black on still objects.
 */
export type SSGIDebugView = 'off' | 'historyLength' | 'antilagAlpha' | 'acceptMask' | 'planeDistance' | 'objectShift'

export interface SSGINodeOptions {
  /**
   * The resolution it works at, relative to the depth texture's: 0.5 is half the width and half the height, 1/32 to 1.
   * A change drops the history; crossing 1 needs the output graph rebuilt, as `bilateralUpsample()` then returns its
   * input. Default 0.5.
   */
  resolutionScale?: number
  /**
   * Smooths the result over neighbouring pixels and past frames. Off shows the raw, noisy frame and frees the
   * smoothing's textures; back on, the history starts over. Default true.
   */
  denoise?: boolean
  /** Passes of the edge-aware blur, 0 to 16, each reaching twice as far as the last. Default 5. */
  atrousIterations?: number
  /** Each blur pass's footprint: 1 for 3×3 pixels, 2 for 5×5. Rebuilds the blur. Default 1. */
  atrousKernelRadius?: number
  /** Radius, in pixels, of the wider blur that covers pixels with little history. Rebuilds its pass. Default 3. */
  varianceKernelRadius?: number
  /**
   * Drops the history where the lighting changes, so moving lights don't trail. It also fires while the camera moves
   * over still lighting. Builds or drops its passes. Default false.
   */
  antilag?: boolean
  /** With antilag, the size of the pixel blocks it checks, one pixel each per frame. Rebuilds its passes. Default 3. */
  gradientDownsample?: number
  /** With antilag, how many blocks around a change also drop their history. Rebuilds its pass. Default 2. */
  gradientFilterRadius?: number
  /** With antilag, blur passes that steady the change detection, 0 to 16. Default 4. */
  gradientAtrousIterations?: number
  /**
   * What `getDebugTextureNode()` shows. Switching between 'off' and a view drops the history and changes that
   * texture's format: rebuild what reads it. Default 'off'.
   */
  debugView?: SSGIDebugView
  /** Shifts the sampling pattern every frame, so the frames average into a smooth result. Default true. */
  animateNoise?: boolean
  /**
   * Drops the history after a frame the node didn't render. Turn it off if the app renders on only some animation
   * frames, and call `resetHistory()` when the node comes back. Default true.
   */
  resetOnFrameGap?: boolean
  /** Directions searched per pixel: more is smoother and slower. Default 1. */
  sliceCount?: number
  /** Steps along each direction, both ways: more finds smaller detail and costs more. Default 12. */
  stepCount?: number
  /**
   * How far it searches, as a share of the screen's width rather than in world units, so it looks the same near and
   * far: at 12 steps, radius × 2.6 % of the width. `occlusionRadius` and `indirectRadius` override it. Default 12.
   */
  radius?: number
  /** The ambient occlusion's reach, in `radius`'s units; 0 follows `radius`. Default 0. */
  occlusionRadius?: number
  /** The indirect light's reach, in `radius`'s units; 0 follows `radius`. Default 0. */
  indirectRadius?: number
  /** Step spacing along each direction, as a power: above 1 packs the steps near the pixel. Default 2. */
  sampleDistributionPower?: number
  /** How deep each surface is taken to be behind its front, in world units: thinner lets more through. Default 1. */
  thickness?: number
  /** Scales the thickness by 100 × the distance over the camera's far plane. Default false. */
  linearThickness?: boolean
  /** How much light the back faces of surfaces send. Default 0. */
  backfaceLighting?: number
  /** How dark the ambient occlusion gets, as a power: 0 turns it off, higher is darker. Default 1. */
  occlusionIntensity?: number
  /** Multiplies the indirect light. Default 10. */
  indirectIntensity?: number
  /**
   * Where the indirect light reaches past the occlusion, the distance in pixels of the node's resolution past which
   * its steps read a depth averaged over 4×4 pixels, which is faster. Default 40.
   */
  coarseDepthDistance?: number
  /** The least weight the newest frame gets: lower is smoother and slower to follow changes. Default 0.05. */
  minColorAlpha?: number
  /** The same for the brightness statistics that steer the blur. Default 0.2. */
  minMomentsAlpha?: number
  /**
   * Pixels with fewer frames of history than this get the wider blur, or than three times this where motion shortened
   * it. Default 4.
   */
  historyLengthThreshold?: number
  /** The most frames of history a pixel counts. Default 32. */
  maxHistoryLength?: number
  /**
   * How quickly old light is forgotten where things move, so they and the surfaces beside them don't show it late.
   * Something that crosses a tenth of the picture's shorter side in a second, or comes as much closer, averages its
   * light over 0.2 seconds, and over a quarter of that at twice the speed, down to 2 frames. The wider blur hides the
   * noise. Lower is smoother, higher more up to date, 0 turns it off. Default 1.
   */
  motionResponse?: number
  /** How strictly the wider blur keeps to surfaces that face the same way: higher is stricter. Default 128. */
  historyFixNormalPower?: number
  /** How far off the pixel's surface the wider blur still averages, × the distance from the camera. Default 0.02. */
  historyFixPlaneTolerance?: number
  /** How far off the pixel's surface last frame's result may lie and be kept, × the distance. Default 0.02. */
  disocclusionPlaneTolerance?: number
  /** Extra tolerance for moving objects, per unit of motion, at most doubling it. Default 1. */
  disocclusionMotionSlack?: number
  /** How closely last frame's surface must face the same way to be kept, as a cosine. Default 0.5. */
  reprojectionNormalThreshold?: number
  /** How freely the blur averages across brightness differences, against the noise: higher blurs more. Default 10. */
  phiColor?: number
  /** How strictly the blur keeps to surfaces that face the same way: higher is stricter. Default 128. */
  phiNormal?: number
  /** How far across depth steps the blur reaches: higher blurs across more. Default 1. */
  depthTolerance?: number
  /** With antilag, how strongly a lighting change drops the history. Default 1. */
  antilagAmplitude?: number
  /** With antilag, changes under this many times the noise level are ignored; 0 counts them all. Default 1. */
  antilagNoiseFloor?: number
  /** In `bilateralUpsample()`, how far a pixel's depth may differ from the node's, × the distance. Default 0.05. */
  upsampleDepthTolerance?: number
  /** In `bilateralUpsample()`, how strictly a pixel takes only the node's pixels that face its way. Default 8. */
  upsamplePhiNormal?: number
}

export declare class SSGINode extends Node<'vec4'> {
  /** Values accepted by `debugView`. */
  static readonly debugViews: readonly SSGIDebugView[]

  /**
   * @param beautyNode The lit scene: the light that bounces.
   * @param depthNode The scene's depth texture; it sets the size the resolution scale applies to.
   * @param normalNode View-space normals: a texture, or a `sample()` that returns the normal at a uv.
   * @param velocityNode The scene's motion vectors, as three's `velocity` writes them.
   */
  constructor(
    beautyNode: TextureNode,
    depthNode: TextureNode,
    normalNode: TextureNode | SampleNode<'vec3'>,
    velocityNode: TextureNode,
    camera: PerspectiveCamera | OrthographicCamera,
    options?: SSGINodeOptions,
  )

  readonly isSSGINode: true
  /** The camera the node was built for. */
  readonly camera: PerspectiveCamera | OrthographicCamera

  /**
   * The resolution it works at, relative to the depth texture's: 0.5 is half the width and half the height, 1/32 to 1.
   * A change drops the history; crossing 1 needs the output graph rebuilt, as `bilateralUpsample()` then returns its
   * input. Default 0.5.
   */
  resolutionScale: number
  /**
   * Smooths the result over neighbouring pixels and past frames. Off shows the raw, noisy frame and frees the
   * smoothing's textures; back on, the history starts over. Default true.
   */
  denoise: boolean
  /** Passes of the edge-aware blur, 0 to 16, each reaching twice as far as the last. Default 5. */
  atrousIterations: number
  /** Each blur pass's footprint: 1 for 3×3 pixels, 2 for 5×5. Rebuilds the blur. Default 1. */
  atrousKernelRadius: number
  /** Radius, in pixels, of the wider blur that covers pixels with little history. Rebuilds its pass. Default 3. */
  varianceKernelRadius: number
  /**
   * Drops the history where the lighting changes, so moving lights don't trail. It also fires while the camera moves
   * over still lighting. Builds or drops its passes. Default false.
   */
  antilag: boolean
  /** With antilag, the size of the pixel blocks it checks, one pixel each per frame. Rebuilds its passes. Default 3. */
  gradientDownsample: number
  /** With antilag, how many blocks around a change also drop their history. Rebuilds its pass. Default 2. */
  gradientFilterRadius: number
  /** With antilag, blur passes that steady the change detection, 0 to 16. Default 4. */
  gradientAtrousIterations: number
  /**
   * What `getDebugTextureNode()` shows. Switching between 'off' and a view drops the history and changes that
   * texture's format: rebuild what reads it. Default 'off'.
   */
  debugView: SSGIDebugView
  /** Shifts the sampling pattern every frame, so the frames average into a smooth result. Default true. */
  animateNoise: boolean
  /**
   * Drops the history after a frame the node didn't render. Turn it off if the app renders on only some animation
   * frames, and call `resetHistory()` when the node comes back. Default true.
   */
  resetOnFrameGap: boolean

  /** Directions searched per pixel: more is smoother and slower. Default 1. */
  get sliceCount(): UniformNode<'uint'>
  set sliceCount(value: number)
  /** Steps along each direction, both ways: more finds smaller detail and costs more. Default 12. */
  get stepCount(): UniformNode<'uint'>
  set stepCount(value: number)
  /**
   * How far it searches, as a share of the screen's width rather than in world units, so it looks the same near and
   * far: at 12 steps, radius × 2.6 % of the width. `occlusionRadius` and `indirectRadius` override it. Default 12.
   */
  get radius(): UniformNode<'float'>
  set radius(value: number)
  /** The ambient occlusion's reach, in `radius`'s units; 0 follows `radius`. Default 0. */
  get occlusionRadius(): UniformNode<'float'>
  set occlusionRadius(value: number)
  /** The indirect light's reach, in `radius`'s units; 0 follows `radius`. Default 0. */
  get indirectRadius(): UniformNode<'float'>
  set indirectRadius(value: number)
  /** Step spacing along each direction, as a power: above 1 packs the steps near the pixel. Default 2. */
  get sampleDistributionPower(): UniformNode<'float'>
  set sampleDistributionPower(value: number)
  /** How deep each surface is taken to be behind its front, in world units: thinner lets more through. Default 1. */
  get thickness(): UniformNode<'float'>
  set thickness(value: number)
  /** Scales the thickness by 100 × the distance over the camera's far plane. Default false. */
  get linearThickness(): UniformNode<'bool'>
  set linearThickness(value: boolean)
  /** How much light the back faces of surfaces send. Default 0. */
  get backfaceLighting(): UniformNode<'float'>
  set backfaceLighting(value: number)
  /** How dark the ambient occlusion gets, as a power: 0 turns it off, higher is darker. Default 1. */
  get occlusionIntensity(): UniformNode<'float'>
  set occlusionIntensity(value: number)
  /** Multiplies the indirect light. Default 10. */
  get indirectIntensity(): UniformNode<'float'>
  set indirectIntensity(value: number)
  /**
   * Where the indirect light reaches past the occlusion, the distance in pixels of the node's resolution past which
   * its steps read a depth averaged over 4×4 pixels, which is faster. Default 40.
   */
  get coarseDepthDistance(): UniformNode<'float'>
  set coarseDepthDistance(value: number)
  /** The least weight the newest frame gets: lower is smoother and slower to follow changes. Default 0.05. */
  get minColorAlpha(): UniformNode<'float'>
  set minColorAlpha(value: number)
  /** The same for the brightness statistics that steer the blur. Default 0.2. */
  get minMomentsAlpha(): UniformNode<'float'>
  set minMomentsAlpha(value: number)
  /**
   * Pixels with fewer frames of history than this get the wider blur, or than three times this where motion shortened
   * it. Default 4.
   */
  get historyLengthThreshold(): UniformNode<'float'>
  set historyLengthThreshold(value: number)
  /** The most frames of history a pixel counts. Default 32. */
  get maxHistoryLength(): UniformNode<'float'>
  set maxHistoryLength(value: number)
  /**
   * How quickly old light is forgotten where things move, so they and the surfaces beside them don't show it late.
   * Something that crosses a tenth of the picture's shorter side in a second, or comes as much closer, averages its
   * light over 0.2 seconds, and over a quarter of that at twice the speed, down to 2 frames. The wider blur hides the
   * noise. Lower is smoother, higher more up to date, 0 turns it off. Default 1.
   */
  get motionResponse(): UniformNode<'float'>
  set motionResponse(value: number)
  /** How strictly the wider blur keeps to surfaces that face the same way: higher is stricter. Default 128. */
  get historyFixNormalPower(): UniformNode<'float'>
  set historyFixNormalPower(value: number)
  /** How far off the pixel's surface the wider blur still averages, × the distance from the camera. Default 0.02. */
  get historyFixPlaneTolerance(): UniformNode<'float'>
  set historyFixPlaneTolerance(value: number)
  /** How far off the pixel's surface last frame's result may lie and be kept, × the distance. Default 0.02. */
  get disocclusionPlaneTolerance(): UniformNode<'float'>
  set disocclusionPlaneTolerance(value: number)
  /** Extra tolerance for moving objects, per unit of motion, at most doubling it. Default 1. */
  get disocclusionMotionSlack(): UniformNode<'float'>
  set disocclusionMotionSlack(value: number)
  /** How closely last frame's surface must face the same way to be kept, as a cosine. Default 0.5. */
  get reprojectionNormalThreshold(): UniformNode<'float'>
  set reprojectionNormalThreshold(value: number)
  /** How freely the blur averages across brightness differences, against the noise: higher blurs more. Default 10. */
  get phiColor(): UniformNode<'float'>
  set phiColor(value: number)
  /** How strictly the blur keeps to surfaces that face the same way: higher is stricter. Default 128. */
  get phiNormal(): UniformNode<'float'>
  set phiNormal(value: number)
  /** How far across depth steps the blur reaches: higher blurs across more. Default 1. */
  get depthTolerance(): UniformNode<'float'>
  set depthTolerance(value: number)
  /** With antilag, how strongly a lighting change drops the history. Default 1. */
  get antilagAmplitude(): UniformNode<'float'>
  set antilagAmplitude(value: number)
  /** With antilag, changes under this many times the noise level are ignored; 0 counts them all. Default 1. */
  get antilagNoiseFloor(): UniformNode<'float'>
  set antilagNoiseFloor(value: number)
  /** In `bilateralUpsample()`, how far a pixel's depth may differ from the node's, × the distance. Default 0.05. */
  get upsampleDepthTolerance(): UniformNode<'float'>
  set upsampleDepthTolerance(value: number)
  /** In `bilateralUpsample()`, how strictly a pixel takes only the node's pixels that face its way. Default 8. */
  get upsamplePhiNormal(): UniformNode<'float'>
  set upsamplePhiNormal(value: number)

  /**
   * The result at the node's resolution: rgb the indirect light reaching each pixel, to multiply by the surface's
   * colour, and a the ambient occlusion, 1 open to 0 hidden, to multiply the scene by. Upsample it with
   * `bilateralUpsample()`. Its texture changes from frame to frame: keep the node, not its `.value`.
   */
  getTextureNode(): TextureNode
  /** The single noisy frame before any smoothing, laid out as `getTextureNode()`. */
  getRawTextureNode(): TextureNode
  /**
   * The `debugView`, at the node's resolution: read it with `.load()` and show it as it is, without tone mapping.
   * Written only while `denoise` is on.
   */
  getDebugTextureNode(): TextureNode
  /**
   * Upscales textures at the node's resolution, such as `getTextureNode()`, to the shader's own pixel, weighing the
   * nearest four by how well their depth and facing match it, so light and shade don't bleed across edges. At
   * `resolutionScale` 1 it returns them as they are.
   */
  bilateralUpsample(nodes: TextureNode[]): Node<'vec4'>[]
  /** Drops the history, e.g. after a camera cut; also reset TAAU's then. */
  resetHistory(): void
}

export declare const ssgi: (
  beautyNode: Node<'vec4'>,
  depthNode: TextureNode,
  normalNode: TextureNode | SampleNode<'vec3'>,
  velocityNode: TextureNode,
  camera: PerspectiveCamera | OrthographicCamera,
  options?: SSGINodeOptions,
) => SSGINode
