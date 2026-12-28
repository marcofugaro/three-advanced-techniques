// Feeds stats-gl's GPU and compute graphs from three's GPUTimer: every render and compute pass gets its own timer, and
// each frame's sums go to `renderer.info.render.timestamp` and `renderer.info.compute.timestamp`, which stats.update()
// reads. A frame without passes reads 0. It needs WebGPU's `timestamp-query`, and otherwise does nothing.
//
//   const gpuTimer = new StatsGPUTimer(renderer)
//
//   renderer.setAnimationLoop(() => {
//     // ...renderer.compute(), pipeline.render()...
//     stats.update()
//     gpuTimer.update()
//   })
//
//   gpuTimer.enabled = false // times nothing, while the stats are hidden

import { GPUTimer } from 'three/webgpu'

const createGroup = (frame) => ({ frame, render: 0, compute: 0, reads: [] })

export class StatsGPUTimer {
  /** While false, no pass is timed. */
  enabled = true

  #renderer
  #group = createGroup(-1)
  #published = Promise.resolve()

  constructor(renderer) {
    this.#renderer = renderer
    // stats.update() runs before the first readback, and one undefined sample turns stats-gl's average into NaN
    renderer.info.render.timestamp ??= 0
    renderer.info.compute.timestamp ??= 0
    this.#timePasses()
  }

  /** Closes the frame: call once a frame, after its passes. */
  update() {
    const group = this.#group
    this.#group = createGroup(-1)
    const { info, backend } = this.#renderer
    this.#published = Promise.all([this.#published, ...group.reads]).then(() => {
      info.render.timestamp = group.render
      info.compute.timestamp = group.compute
    })
    // the pending timestamps, then the ones queued behind a readback in flight
    backend.resolveTimestamps()
    backend.timestampQueryPool?.pendingResolve?.then(() => backend.resolveTimestamps())
  }

  // The backend asks for each pass's timestamp queries as it encodes it: a timer opened there holds that pass alone.
  #timePasses() {
    const { backend, info } = this.#renderer
    const initTimestampQuery = backend.initTimestampQuery
    if (!initTimestampQuery) return
    backend.initTimestampQuery = (context, descriptor) => {
      if (!this.enabled || !backend.hasTimestamp) return initTimestampQuery.call(backend, context, descriptor)
      const timer = new GPUTimer(this.#renderer)
      timer.begin()
      initTimestampQuery.call(backend, context, descriptor)
      // the passes of a frame that never reached update() are dropped
      if (this.#group.frame !== info.frame) this.#group = createGroup(info.frame)
      const group = this.#group
      const kind = context.isRenderContext ? 'render' : 'compute'
      // a rebase of the GPU's clock can make a pass negative
      group.reads.push(timer.end().then((time) => (group[kind] += Math.max(0, time?.delta ?? 0))))
    }
  }
}
