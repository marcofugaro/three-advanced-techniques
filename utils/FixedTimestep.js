/**
 * FixedTimestep - turns frame times into a whole number of fixed steps, so a simulation moves the same at any frame
 * rate. The time left over carries to the next frame; `alpha` is how far it reaches into the next step, for drawing
 * between the last two steps.
 *
 *   import { FixedTimestep } from 'three-advanced-techniques/utils/FixedTimestep.js'
 *
 *   const timestep = new FixedTimestep({ dt: 1 / 60, maxSteps: 2 })
 *   renderer.setAnimationLoop((time) => {
 *     const steps = timestep.update(time) // or timestep.advance(seconds)
 *     for (let i = 0; i < steps; i++) simulation.step(timestep.dt)
 *     mesh.position.lerpVectors(previous, current, timestep.alpha)
 *     renderer.render(scene, camera)
 *   })
 */
export class FixedTimestep {
  accumulator = 0
  lastTimestamp = -1
  alpha = 0

  /**
   * @param {object} [options]
   * @param {number} [options.dt=1/60] - Seconds a step simulates.
   * @param {number} [options.maxSteps=2] - Steps a frame runs at most: a longer frame slows the simulation down
   *   instead of catching up. Keep it near a frame's steps plus one: a frame that catches up runs late too, and a
   *   heavy simulation then never gets back to the display's rate.
   */
  constructor({ dt = 1 / 60, maxSteps = 2 } = {}) {
    this.dt = dt
    this.maxSteps = maxSteps
  }

  /** The steps to run for a frame at `timestamp`, in milliseconds (the animation loop's time). */
  update(timestamp) {
    if (this.lastTimestamp < 0) this.lastTimestamp = timestamp
    const delta = (timestamp - this.lastTimestamp) / 1000
    this.lastTimestamp = timestamp
    return this.advance(delta)
  }

  /** The steps to run for `delta` more seconds. */
  advance(delta) {
    this.accumulator += Math.min(Math.max(delta, 0), this.maxSteps * this.dt)
    let steps = 0
    while (this.accumulator >= this.dt && steps < this.maxSteps) {
      this.accumulator -= this.dt
      steps++
    }
    // time the steps couldn't catch up on is dropped
    this.accumulator %= this.dt
    this.alpha = this.accumulator / this.dt
    return steps
  }

  /** Starts over: no time carried, and the next update() counts from its own timestamp. */
  reset() {
    this.accumulator = 0
    this.lastTimestamp = -1
    this.alpha = 0
    return this
  }
}
