// Picks a quality tier for the device at load, from what the GPU reports and, optionally, a short benchmark:
//
//   const detector = new GPUTierDetector(['Low', 'Medium', 'High'], { caps: { mobile: 'Low', desktop: 'Medium' } })
//   const { tier } = await detector.detect() // or detect(renderer), after `await renderer.init()`
//
//   // optionally, time one unit of the app's own GPU work
//   const timed = await detector.benchmark(renderer, () => app.simulate(renderer, 1 / 60))

import { Renderer } from 'three/webgpu'

/** The kinds of device detect() tells apart: software rendering, a weak GPU, a phone or tablet's, and a desktop's. */
export type GPUDeviceClass = 'fallback' | 'weak' | 'mobile' | 'desktop'

export interface GPUTierDetectorOptions {
  /** The highest tier of each class of device, by name or level. Default the lowest for `fallback` and `weak`, the one below the highest for `mobile`, and the highest for `desktop`. */
  caps?: Partial<Record<GPUDeviceClass, string | number>>
  /** For each tier above the lowest, the most milliseconds one run of the benchmark may take. Default fits the built-in one. */
  thresholds?: number[]
  /** Untimed runs before the benchmark's samples, at least. Default 1. */
  warmups?: number
  /** Milliseconds the untimed runs go on for, as a GPU speeds up under load. Default 60. */
  warmupTime?: number
  /** Timed runs: the result is their median. Default 3. */
  samples?: number
  /** A run longer than this, in milliseconds, ends the benchmark at the lowest tier. Default 60. */
  abortTime?: number
  /** Milliseconds for the whole benchmark. Default 500. */
  budget?: number
  /** Whether little memory and few CPU cores each move the device one class down. Default true. */
  penalties?: boolean
}

/** What the browser says of the device, as readSignals() returns it. */
export interface GPUTierSignals {
  webgpu?: boolean | null
  vendor?: string
  architecture?: string
  isFallbackAdapter?: boolean
  compatibilityMode?: boolean | null
  maxComputeInvocationsPerWorkgroup?: number
  mobile?: boolean
  platform?: string
  webkit?: boolean
  deviceMemory?: number
  hardwareConcurrency?: number
  [signal: string]: unknown
}

export interface GPUTierDetection {
  tier: string
  /** The tier's place in `tiers`, from 0. */
  level: number
  deviceClass: GPUDeviceClass
  /** Whether it's a phone or a tablet, whatever its class. */
  mobile: boolean
  /** Why it got this class, in words. */
  reasons: string[]
  signals: GPUTierSignals
}

export interface GPUTierBenchmark {
  tier: string
  /** The tier's place in `tiers`, from 0. */
  level: number
  /** The median run, in milliseconds; null when nothing was timed. */
  ms: number | null
  samples: number[]
  /** Milliseconds an empty submit takes, already left out of the samples. */
  roundTrip: number | null
  warmups: number
  aborted: boolean
  /** Why it got this tier, in words. */
  reasons: string[]
  /** Milliseconds the whole benchmark took. */
  time: number
}

export class GPUTierDetector {
  /** @param tiers The tiers' names, lowest first. */
  constructor(tiers: string[], options?: GPUTierDetectorOptions)

  readonly isGPUTierDetector: true
  tiers: string[]
  caps: Record<GPUDeviceClass, string | number>
  thresholds: number[]
  warmups: number
  warmupTime: number
  samples: number
  abortTime: number
  budget: number
  penalties: boolean

  /** Picks a tier from what the GPU reports, in a few milliseconds. Without a source it asks for an adapter of its own. */
  detect(source?: Renderer | GPUDevice | GPUAdapter | null): Promise<GPUTierDetection>
  /** The same, from signals you already have. */
  classify(signals?: GPUTierSignals): GPUTierDetection
  /**
   * Picks a tier by timing GPU work. Compile the workload's pipelines first, and stop anything else that renders.
   * @param source What `workload` submits to; optional for the built-in work.
   * @param workload Submits one unit of GPU work. Default a built-in set of compute shaders.
   */
  benchmark(
    source?: Renderer | GPUDevice | GPUAdapter | null,
    workload?: (() => unknown) | null,
  ): Promise<GPUTierBenchmark>

  static readSignals(source?: Renderer | GPUDevice | GPUAdapter | null): Promise<GPUTierSignals>
  /** The thresholds of the built-in work, for `count` tiers. */
  static builtInThresholds(count: number): number[]
}
