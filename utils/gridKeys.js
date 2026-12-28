/**
 * gridKeys - the key each cell of a grid takes in a counting sort on the GPU (count, PrefixScan, scatter), for a grid
 * with more cells than there are keys
 *
 *   import { gridKeys } from '../../utils/gridKeys.js'
 *
 *   const keyOf = gridKeys(65536, { x: 128, z: 128 }) // the keys, a power of two, and the grid's cells along x and z
 *   const key = keyOf(ivec3(floor(position.div(cellSize)))) // a uint node, below 65536
 *
 * The cells of a row along x take consecutive keys, the rows of a layer follow each other along z, and the layers along
 * y: spheres near each other in space lie near each other in memory once sorted. Past the last key they start over from
 * the first, so far cells can share a key: compare a candidate's own cell with the one looked up. A plain width × depth
 * can drop every layer on the same keys. Here the strides go into the number of keys a whole number of times and a
 * golden share, which spreads what starts over evenly between what is there.
 */
import { uint } from 'three/tsl'

const GOLDEN = (Math.sqrt(5) - 1) / 2

export function gridKeys(keys, { x, z }) {
  const strideOver = (length) => Math.round(keys / (Math.max(0, Math.floor(keys / length - GOLDEN)) + GOLDEN))
  const row = strideOver(x)
  const layer = strideOver(row * z)
  return (cell) =>
    uint(cell.y).mul(uint(layer)).add(uint(cell.z).mul(uint(row))).add(uint(cell.x)).bitAnd(uint(keys - 1))
}
