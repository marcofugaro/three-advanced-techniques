import { GPUTierDetector } from './GPUTierDetector.js'

/**
 * demoTier - the settings a demo starts with, by device: 'Low' on phones, tablets and weak GPUs, where compute costs
 * far more next to drawing than on a desktop, 'High' elsewhere. ?tier=low or ?tier=high picks one by hand.
 *
 *   await renderer.init()
 *   Object.assign(params, TIERS[await demoTier(renderer)]) // const TIERS = { Low: { count: 12500 }, High: {} }
 *
 * @param {WebGPURenderer} renderer - Initialized.
 * @returns {Promise<'Low' | 'High'>}
 */
export async function demoTier(renderer) {
  const detector = new GPUTierDetector(['Low', 'High'], { caps: { mobile: 'Low', desktop: 'High' } })
  const asked = new URLSearchParams(location.search).get('tier')?.toLowerCase()
  return detector.tiers.find((tier) => tier.toLowerCase() === asked) ?? (await detector.detect(renderer)).tier
}
