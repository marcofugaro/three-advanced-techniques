/**
 * PrefixScan - an exclusive prefix sum of u32 storage on the GPU, as compute nodes for three.js WebGPURenderer:
 * output[c] = input[0] + … + input[c − 1] (mod 2³²) for every c below the active length. The middle step of a
 * counting sort (count → scan → scatter), of stream compaction and of binning.
 *
 *   import { PrefixScan } from 'three-advanced-techniques/utils/PrefixScan.js'
 *
 *   const counts = instancedArray(bins, 'uint') // a count per bin, from an earlier pass (atomicAdd on counts.toAtomic())
 *   const starts = instancedArray(bins, 'uint') // each bin's first slot
 *   const scan = new PrefixScan(counts, starts, { zeroInput: true }) // the counts are 0 again for the next count
 *   renderer.compute([countPass, ...scan.passes, scatterPass])       // one batch: the passes are plain ComputeNodes
 *
 *   // An active length the GPU decides (a uint node read in the kernels, clamped to the capacity), and the largest
 *   // input recorded with one atomicMax per workgroup:
 *   const scan = new PrefixScan(counts, starts, {
 *     length: uint(meta.element(0)).add(1), // the bins in use + a zero sentinel, whose start is then the total
 *     maxNode: stats.element(uint(0)),      // an element of an atomic u32 storage buffer
 *     name: 'grid_scan',                    // passes grid_scanUp, grid_scanDown; storage grid_scanBlockSums
 *   })
 *
 *   scan.dispose() // its passes and block sums; input, output, length and maxNode stay the caller's
 *
 *   // The count pass adds its counts to the block sums itself (one dispatch less per scan): its kernel calls
 *   // addToBlockSums() at its top level (it has barriers); the halves alternate between consecutive scans.
 *   const scan = new PrefixScan(counts, starts, { zeroInput: true, producerSums: true, sumsParity: parityNode })
 *   const countPass = Fn(() => {
 *     const bin = uint(0).toVar()
 *     If(instanceIndex.lessThan(n), () => {
 *       bin.assign(binOf(instanceIndex))
 *       atomicAdd(countsAtomic.element(bin), uint(1))
 *     })
 *     scan.addToBlockSums(bin, instanceIndex.lessThan(n), parityNode) // the same parity as the scan's
 *   })().compute(n)
 *
 * A tile per workgroup of 256 threads, 8 elements a thread: blocks of 2048. The up-sweep sums each block (coalesced
 * reads, a Hillis–Steele reduction in workgroup memory). The down-sweep stages its block coalesced in workgroup
 * memory, sums each thread's 8 consecutive elements, scans the 256 chunk sums Hillis–Steele, adds the block's offset
 * (the earlier blocks' sum, reduced redundantly per workgroup) and writes coalesced. Past 1024 blocks the block sums
 * get a level of their own. Dispatches: 2 up to 2,097,152 elements (1 up to 2048), 3–4 beyond, one less when the
 * producer of the input sums its blocks (producerSums); the levels follow the capacity, the work the active length.
 * Every access is guarded: barrier kernels get no automatic bounds check. No subgroups or other features. Workgroup
 * memory: 10 KiB, 12 KiB with maxNode.
 *
 * Settings are plain properties read when the passes are built, at the first read of `passes`. A change builds new
 * passes and block sums at the next read and disposes the old ones: build any list holding them again from `passes`,
 * and any producer kernel built with addToBlockSums() again too (it binds the old block sums).
 */
import { EventDispatcher, Node } from 'three/webgpu'
import {
  Fn,
  If,
  Loop,
  atomicAdd,
  atomicLoad,
  atomicMax,
  instancedArray,
  invocationLocalIndex,
  max,
  min,
  nodeObject,
  select,
  storage,
  uint,
  uniform,
  workgroupArray,
  workgroupBarrier,
  workgroupId,
} from 'three/tsl'

const WORKGROUP = 256 // threads per workgroup
const ITEMS = 8 // elements per thread
const BLOCK = WORKGROUP * ITEMS // elements per workgroup: 2048
const BLOCK_SHIFT = Math.log2(BLOCK)
const NO_BLOCK = 0xffffffff // an inactive producer thread's block
const SINGLE_LEVEL_BLOCKS = 1024 // past this many blocks, the block sums get a level of their own
const MAX_BLOCKS = 65535 // WebGPU's default maxComputeWorkgroupsPerDimension
const MAX_CAPACITY = MAX_BLOCKS * BLOCK
const OPTION_KEYS = ['capacity', 'length', 'zeroInput', 'maxNode', 'name', 'producerSums', 'sumsParity']
const PRODUCER_OPTION_KEYS = ['workgroupSize']

// A workgroup barrier for the producer's kernel that leaves its variables where three put them: three's
// workgroupBarrier() also moves every variable of the kernel from module scope into the function, which can change
// how the kernel's own arithmetic compiles (on Metal, rounding differently by an ulp). Like three's, it turns off
// compute(count)'s early return, which no barrier may follow.
class ProducerBarrierNode extends Node {
  static get type() {
    return 'PrefixScanProducerBarrierNode'
  }

  setup(builder) {
    builder.allowEarlyReturns = false
  }

  generate(builder) {
    builder.addLineFlowCode('workgroupBarrier()', this)
  }
}
const producerBarrier = () => nodeObject(new ProducerBarrierNode()).toStack()

/**
 * An exclusive prefix sum of a u32 storage buffer into another (or in place), as compute nodes.
 */
export class PrefixScan extends EventDispatcher {
  isPrefixScan = true
  type = 'PrefixScan'

  /** The u32 storage node scanned (its plain view, not `toAtomic()`). */
  input
  /** The u32 storage node the exclusive sums are written to; may be `input` (in place, without zeroInput). */
  output
  /** Elements the passes are sized for; at most the smaller buffer's count. */
  capacity
  /** The active length: null (the capacity), a number, or a uint node read in the kernels (clamped to the capacity). */
  length = null
  /** Write 0 to every input element the scan read (a counting sort's counters, ready for the next count). */
  zeroInput = false
  /** null, or an element of an atomic u32 storage buffer that gets atomicMax(largest input below the length). */
  maxNode = null
  /** The passes' names (`${name}Up`, `${name}Down`, …) and the block sums' storage name (`${name}BlockSums`). */
  name = 'prefixScan'
  /**
   * The pass that writes the input also adds each element's value to its block's sum, with addToBlockSums(), so
   * the scan skips its first up-sweep. The block sums are then two halves that consecutive scans alternate: the
   * producer fills the half sumsParity names, and each scan's down-sweep clears the other for the next producer.
   */
  producerSums = false
  /** With producerSums: a uint node (0 or 1), the half of the block sums the producer filled for this scan. */
  sumsParity = null

  #built = null // { key, passes, blockSums, renderers }
  #warned = []

  /**
   * @param {StorageBufferNode} input - u32 storage, e.g. instancedArray(count, 'uint').
   * @param {StorageBufferNode} output - u32 storage of at least the capacity; may be `input`.
   * @param {object} [options]
   * @param {number} [options.capacity] - Elements to size for (default: the smaller buffer's count).
   * @param {Node|number|null} [options.length=null] - The active length (default: the capacity).
   * @param {boolean} [options.zeroInput=false] - Zero the input elements read.
   * @param {Node|null} [options.maxNode=null] - An atomic u32 element that gets the largest input.
   * @param {string} [options.name='prefixScan'] - Prefix of the pass and storage names.
   * @param {boolean} [options.producerSums=false] - The input's producer sums its blocks (addToBlockSums()).
   * @param {Node|null} [options.sumsParity=null] - With producerSums: the half of the block sums filled, 0 or 1.
   */
  constructor(input, output, options = {}) {
    super()
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
      throw new TypeError(
        'PrefixScan: the third argument is an options object, { capacity, length, zeroInput, maxNode, name }.',
      )
    }
    for (const key of Object.keys(options)) {
      if (!OPTION_KEYS.includes(key)) console.warn(`PrefixScan: unknown option "${key}" ignored.`)
    }
    this.input = input
    this.output = output
    this.capacity = options.capacity ?? Math.min(countOf(input), countOf(output))
    this.length = options.length ?? this.length
    this.zeroInput = options.zeroInput ?? this.zeroInput
    this.maxNode = options.maxNode ?? this.maxNode
    this.name = options.name ?? this.name
    this.producerSums = options.producerSums ?? this.producerSums
    this.sumsParity = options.sumsParity ?? this.sumsParity
    const problem = describeProblem(this)
    if (problem !== null) throw new TypeError(`PrefixScan: ${problem}`)
  }

  /** The compute nodes, in dispatch order, for the caller's batch: `renderer.compute([..., ...scan.passes, ...])`. */
  get passes() {
    return this.#current().passes
  }

  /**
   * The storage node of the block sums: one u32 per block (two halves of them with producerSums), then the second
   * level's.
   */
  get blockSums() {
    return this.#current().blockSums
  }

  /** An atomic view of the block sums, which addToBlockSums() adds to; null without producerSums. */
  get blockSumsAtomic() {
    return this.#current().blockSumsAtomic
  }

  /** Elements per block: a producer's element c belongs to block c / blockSize. */
  get blockSize() {
    return BLOCK
  }

  /**
   * TSL for the producer's kernel, with producerSums: adds 1 for `element` (a uint node, below the capacity) to its
   * block's sum in the half `parity` (a uint node, 0 or 1: the parity of the scan that reads it) when `active` (a bool
   * node). A workgroup's elements in its first thread's block are counted together and added once (by subtraction:
   * the workgroup size less the others, which count themselves in workgroup memory); an element in another block adds
   * to it directly. So a producer whose workgroups mostly share a block (a counting sort's count pass over elements
   * kept in bin order) adds about once a workgroup; unordered, it costs about an atomic per element. Call it at the
   * kernel's top level, every workgroup full (`compute(count)` dispatches `workgroupSize` threads a workgroup): it has
   * workgroup barriers, which turn off three's bounds check for compute(count), so the kernel guards its own accesses.
   * They leave the kernel's variables where they were (three's barrier would move them into the function), so the
   * producer's own arithmetic compiles as it would without them. The block count is a uniform, so the kernel compiles
   * alike at every capacity. A settings change rebuilds the block sums: build the producer's kernel again then.
   *
   * @param {Node} element - The element this thread counted (uint).
   * @param {Node} active - Whether this thread counted one (bool).
   * @param {Node} parity - The half of the block sums to add to (uint, 0 or 1).
   * @param {object} [options]
   * @param {number} [options.workgroupSize=64] - The producer's workgroup size (three's default for compute(count)).
   */
  addToBlockSums(element, active, parity, options = {}) {
    for (const key of Object.keys(options ?? {})) {
      if (!PRODUCER_OPTION_KEYS.includes(key)) {
        this.#warnOnce(`producerOption:${key}`, `PrefixScan: addToBlockSums() option "${key}" unknown; ignored.`)
      }
    }
    const workgroupSize = options?.workgroupSize ?? 64
    if (!Number.isInteger(workgroupSize) || workgroupSize < 1) {
      throw new TypeError(
        `PrefixScan: addToBlockSums() workgroupSize must be a positive integer (got ${workgroupSize}).`,
      )
    }
    const built = this.#current()
    if (built.blockSumsAtomic === null) throw new TypeError('PrefixScan: addToBlockSums() needs producerSums.')
    // Named, so every producer kernel built from one scan's settings compiles the same WGSL.
    const first = workgroupArray('uint', 1).setName(`${this.name}FirstBlock`)
    const others = workgroupArray('uint', 1).toAtomic().setName(`${this.name}OtherBlocks`)
    const t = invocationLocalIndex
    const half = parity.mul(built.blocksNode).toVar()
    // An inactive thread's block is none (never a block's index).
    const block = select(active, element.shiftRight(uint(BLOCK_SHIFT)), uint(NO_BLOCK)).toVar()
    If(t.equal(uint(0)), () => {
      first.element(uint(0)).assign(block)
    })
    producerBarrier()
    const base = first.element(uint(0)).toVar()
    If(block.notEqual(base), () => {
      atomicAdd(others.element(uint(0)), uint(1))
      If(active, () => {
        atomicAdd(built.blockSumsAtomic.element(half.add(block)), uint(1))
      })
    })
    producerBarrier()
    If(t.equal(uint(0)).and(base.notEqual(uint(NO_BLOCK))), () => {
      const members = uint(workgroupSize)
        .sub(atomicLoad(others.element(uint(0))))
        .toVar()
      If(members.greaterThan(uint(0)), () => {
        atomicAdd(built.blockSumsAtomic.element(half.add(base)), members)
      })
    })
  }

  /** 1, or 2 past 1024 blocks (2,097,152 elements). */
  get levels() {
    return Math.ceil(this.capacity / BLOCK) > SINGLE_LEVEL_BLOCKS ? 2 : 1
  }

  copy(source) {
    this.input = source.input
    this.output = source.output
    this.capacity = source.capacity
    this.length = source.length
    this.zeroInput = source.zeroInput
    this.maxNode = source.maxNode
    this.name = source.name
    this.producerSums = source.producerSums
    this.sumsParity = source.sumsParity
    return this
  }

  clone() {
    return new this.constructor(this.input, this.output, { capacity: this.capacity }).copy(this)
  }

  /** Frees the passes and the block sums. The scan builds again if its passes are read after. */
  dispose() {
    this.#release()
    this.dispatchEvent({ type: 'dispose' })
  }

  // The passes for the current settings: built at the first read, again after a change.
  #current() {
    const key = [
      this.input,
      this.output,
      this.capacity,
      this.length,
      this.zeroInput,
      this.maxNode,
      this.name,
      this.producerSums,
      this.sumsParity,
    ]
    if (this.#built !== null && key.every((value, k) => value === this.#built.key[k])) return this.#built
    const problem = describeProblem(this)
    if (problem !== null) throw new TypeError(`PrefixScan: ${problem}`)
    this.#release()
    const renderers = []
    const { passes, blockSums, blockSumsAtomic, blocksNode } = buildPasses(this)
    // Each renderer that compiles a pass, to free the block sums through it.
    for (const pass of passes) {
      pass.onInit(({ renderer }) => {
        if (!renderers.includes(renderer)) renderers.push(renderer)
        if (renderer.backend?.isWebGPUBackend !== true) {
          this.#warnOnce('backend', 'PrefixScan: needs the WebGPU backend (workgroup memory and barriers).')
        }
      })
    }
    this.#built = { key, passes: Object.freeze(passes), blockSums, blockSumsAtomic, blocksNode, renderers }
    return this.#built
  }

  #release() {
    if (this.#built === null) return
    const { passes, blockSums, renderers } = this.#built
    this.#built = null
    for (const pass of passes) pass.dispose()
    for (const renderer of renderers) freeAttribute(renderer, blockSums.value)
  }

  #warnOnce(key, message) {
    if (this.#warned.includes(key)) return
    this.#warned.push(key)
    console.warn(message)
  }
}

// ---- Kernels ----

function buildPasses(scan) {
  const { input, output, capacity, zeroInput, maxNode, name, producerSums, sumsParity } = scan
  const blocks0 = Math.ceil(capacity / BLOCK)
  const levels = scan.levels
  const blocks1 = levels === 2 ? Math.ceil(blocks0 / BLOCK) : 0
  // With producerSums the level-0 sums are two halves of blocks0: the producer fills half `sumsParity`, the
  // down-sweep clears the other (sums[other + g], its own block's) for the next scan's producer.
  const halves = producerSums ? 2 : 1
  const sums = instancedArray(halves * blocks0 + blocks1, 'uint').setName(`${name}BlockSums`)
  const sumsAtomic = producerSums
    ? storage(sums.value, 'uint', halves * blocks0 + blocks1)
        .toAtomic()
        .setName(`${name}BlockSumsAtomic`)
    : null
  // The level-0 block count, the second half's offset, for the producer's kernel (a literal in the scan's own passes).
  const blocksNode = producerSums ? uniform(blocks0, 'uint').setName(`${name}Blocks`) : null
  // Where the half the producer filled starts, as an index node (the first sum, 0, without producerSums).
  const at = (c) => (producerSums ? uint(sumsParity).mul(uint(blocks0)).add(c) : c)
  const other = () => uint(1).sub(uint(sumsParity)).mul(uint(blocks0))
  const level1At = halves * blocks0
  const lengthNode = scan.length
  const length0 = () =>
    lengthNode === null
      ? uint(capacity)
      : lengthNode.isNode === true
        ? min(uint(lengthNode), uint(capacity))
        : uint(lengthNode)
  const level0 = {
    read: (c) => input.element(c),
    write: (c, value) => output.element(c).assign(value),
    zero: zeroInput ? (c) => input.element(c).assign(uint(0)) : null,
    length: length0,
    blocks: blocks0,
  }
  // The producer's half of the level-0 sums is cleared by the next scan's down-sweep, not this one's.
  const clear = producerSums ? () => sums.element(other().add(workgroupId.x)).assign(uint(0)) : null
  const passes = []
  if (levels === 1) {
    if (blocks0 > 1 && !producerSums)
      passes.push(upSweep({ ...level0, writeSum: (g, total) => sums.element(g).assign(total) }, `${name}Up`))
    const first = producerSums ? () => uint(sumsParity).mul(uint(blocks0)) : 0
    passes.push(downSweep({ ...level0, offset: earlierBlocks(sums, first, blocks0), maxNode, clear }, `${name}Down`))
  } else {
    // Level 1 scans the level-0 block sums in place, its own block sums after them.
    const level1 = {
      read: (c) => sums.element(at(c)),
      write: (c, value) => sums.element(at(c)).assign(value),
      zero: null,
      length: () => uint(blocks0),
      blocks: blocks1,
    }
    if (!producerSums)
      passes.push(upSweep({ ...level0, writeSum: (g, total) => sums.element(g).assign(total) }, `${name}Up`))
    if (blocks1 > 1) {
      passes.push(
        upSweep({ ...level1, writeSum: (g, total) => sums.element(g.add(uint(level1At))).assign(total) }, `${name}Up1`),
      )
    }
    passes.push(
      downSweep(
        { ...level1, offset: earlierBlocks(sums, level1At, blocks1), maxNode: null, clear: null },
        `${name}Down1`,
      ),
    )
    passes.push(
      downSweep({ ...level0, offset: () => sums.element(at(workgroupId.x)).toVar(), maxNode, clear }, `${name}Down`),
    )
  }
  return { passes, blockSums: sums, blockSumsAtomic: sumsAtomic, blocksNode }
}

// Hillis–Steele inclusive scan of one u32 per thread and lane ('add' or 'max'), double-buffered in workgroup memory
// (lane l in buffer[l·2·256, (l + 1)·2·256)). Barriers at the top level only; the last one frees the buffer for reuse.
function workgroupScan(buffer, values, ops) {
  const t = invocationLocalIndex
  values.forEach((value, l) => {
    buffer.element(t.add(uint(l * 2 * WORKGROUP))).assign(value)
  })
  workgroupBarrier()
  let src = 0
  for (let offset = 1; offset < WORKGROUP; offset *= 2) {
    const dst = WORKGROUP - src
    const back = max(t, uint(offset)).sub(uint(offset)).toVar() // t − offset, clamped at 0
    const inRange = t.greaterThanEqual(uint(offset)).toVar()
    values.forEach((_, l) => {
      const base = l * 2 * WORKGROUP
      const here = buffer.element(t.add(uint(base + src))).toVar()
      const before = buffer.element(back.add(uint(base + src))).toVar()
      // max is idempotent: a clamped index reads an element already inside the running max
      const combined = ops[l] === 'max' ? max(here, before) : here.add(select(inRange, before, uint(0)))
      buffer.element(t.add(uint(base + dst))).assign(combined)
    })
    workgroupBarrier()
    src = dst
  }
  const inclusive = values.map((_, l) => buffer.element(t.add(uint(l * 2 * WORKGROUP + src))).toVar())
  const totals = values.map((_, l) => buffer.element(uint(l * 2 * WORKGROUP + WORKGROUP - 1 + src)).toVar())
  workgroupBarrier()
  return { inclusive, totals }
}

// The sum of the block sums before this workgroup's block, sums[first + b] for b < g, each workgroup on its own.
// `first` is a number, or a function returning the first sum's index node.
function earlierBlocks(sums, first, blocks) {
  if (blocks === 1) return () => uint(0)
  return (buffer) => {
    const start = typeof first === 'function' ? first().toVar() : null
    const index = (b) => (start !== null ? start.add(b) : first === 0 ? b : b.add(uint(first)))
    const part = uint(0).toVar()
    Loop(
      {
        start: invocationLocalIndex,
        end: workgroupId.x,
        type: 'uint',
        condition: '<',
        update: uint(WORKGROUP),
        name: 'b',
      },
      ({ b }) => {
        part.addAssign(sums.element(index(b)))
      },
    )
    return workgroupScan(buffer, [part], ['add']).totals[0]
  }
}

// Each block's sum: rows of 256 coalesced reads, then a workgroup reduction.
function upSweep({ read, length, blocks, writeSum }, name) {
  return Fn(() => {
    const buffer = workgroupArray('uint', 2 * WORKGROUP)
    const t = invocationLocalIndex
    const n = length().toVar()
    const first = workgroupId.x.mul(uint(BLOCK)).add(t).toVar()
    const sum = uint(0).toVar()
    for (let row = 0; row < ITEMS; row++) {
      const c = first.add(uint(row * WORKGROUP)).toVar()
      If(c.lessThan(n), () => {
        sum.addAssign(read(c))
      })
    }
    const { totals } = workgroupScan(buffer, [sum], ['add'])
    If(t.equal(uint(0)), () => {
      writeSum(workgroupId.x, totals[0])
    })
  })()
    .compute([blocks, 1, 1], [WORKGROUP])
    .setName(name)
}

// Each element's exclusive sum: the block staged coalesced, each thread's 8 consecutive elements summed, the chunk
// sums scanned, the block's offset added, the block written coalesced.
function downSweep({ read, write, zero, length, blocks, offset, maxNode, clear }, name) {
  return Fn(() => {
    const lanes = maxNode === null ? 1 : 2
    const buffer = workgroupArray('uint', 2 * WORKGROUP * lanes)
    const tile = workgroupArray('uint', BLOCK)
    const t = invocationLocalIndex
    const n = length().toVar()
    const block = workgroupId.x.mul(uint(BLOCK)).toVar()
    const before = offset(buffer).toVar()
    for (let row = 0; row < ITEMS; row++) {
      const c = block
        .add(t)
        .add(uint(row * WORKGROUP))
        .toVar()
      const value = uint(0).toVar()
      If(c.lessThan(n), () => {
        value.assign(read(c))
      })
      tile.element(t.add(uint(row * WORKGROUP))).assign(value)
    }
    workgroupBarrier()
    const chunk = t.mul(uint(ITEMS)).toVar()
    const sum = uint(0).toVar()
    const most = uint(0).toVar()
    for (let k = 0; k < ITEMS; k++) {
      const value = tile.element(chunk.add(uint(k))).toVar()
      sum.addAssign(value)
      if (maxNode !== null) most.assign(max(most, value))
    }
    const scanned = workgroupScan(buffer, maxNode === null ? [sum] : [sum, most], ['add', 'max'])
    const run = before.add(scanned.inclusive[0]).sub(sum).toVar()
    for (let k = 0; k < ITEMS; k++) {
      const at = chunk.add(uint(k)).toVar()
      const value = tile.element(at).toVar()
      tile.element(at).assign(run)
      run.addAssign(value)
    }
    workgroupBarrier()
    for (let row = 0; row < ITEMS; row++) {
      const c = block
        .add(t)
        .add(uint(row * WORKGROUP))
        .toVar()
      If(c.lessThan(n), () => {
        write(c, tile.element(t.add(uint(row * WORKGROUP))))
        if (zero !== null) zero(c)
      })
    }
    if (maxNode !== null) {
      If(t.equal(uint(0)).and(block.lessThan(n)), () => {
        atomicMax(maxNode, scanned.totals[1])
      })
    }
    if (clear !== null) {
      If(t.equal(uint(0)), () => {
        clear()
      })
    }
  })()
    .compute([blocks, 1, 1], [WORKGROUP])
    .setName(name)
}

// ---- Helpers ----

function countOf(node) {
  return node?.bufferCount || node?.value?.count || 0
}

// Why these settings can't be scanned, or null.
function describeProblem({ input, output, capacity, length, zeroInput, maxNode, name, producerSums, sumsParity }) {
  for (const [label, node] of [
    ['input', input],
    ['output', output],
  ]) {
    if (node?.isStorageBufferNode !== true)
      return `${label} must be a u32 storage node, e.g. instancedArray(count, 'uint').`
    if (node.bufferType !== 'uint') return `${label} must hold 'uint' elements, not '${node.bufferType}'.`
    if (node.isAtomic) return `${label} must be a plain view: storage(attribute, 'uint', count), not toAtomic().`
  }
  const limit = Math.min(...[countOf(input), countOf(output)].filter((count) => count > 0), MAX_CAPACITY)
  if (!Number.isInteger(capacity) || capacity < 1) return `capacity must be a positive integer (got ${capacity}).`
  if (capacity > limit) return `capacity ${capacity} exceeds ${limit}: the buffers' counts, and 65535 blocks of 2048.`
  if (length !== null && length.isNode !== true && !(Number.isInteger(length) && length >= 0 && length <= capacity)) {
    return `length must be null, an integer in [0, capacity] or a uint node (got ${length}).`
  }
  if (typeof zeroInput !== 'boolean') return 'zeroInput must be a boolean.'
  if (zeroInput && (input === output || input.value === output.value)) return 'zeroInput would zero an in-place output.'
  if (zeroInput && input.access === 'readOnly') return 'zeroInput needs a read-write input.'
  if (maxNode !== null && maxNode?.isNode !== true)
    return 'maxNode must be null or an element of an atomic u32 storage buffer.'
  if (typeof name !== 'string' || name.length === 0) return 'name must be a non-empty string.'
  if (typeof producerSums !== 'boolean') return 'producerSums must be a boolean.'
  if (producerSums && sumsParity?.isNode !== true) return 'producerSums needs sumsParity: a uint node, 0 or 1.'
  return null
}

// Through three's attribute map when it holds the buffer, so a pass that binds it later creates it again.
export function freeAttribute(renderer, attribute) {
  const { backend } = renderer
  if (!backend.has(attribute) || backend.get(attribute).buffer === undefined) return
  if (renderer._attributes?.has(attribute)) {
    renderer._attributes.delete(attribute)
  } else {
    backend.destroyAttribute(attribute)
    renderer.info.destroyAttribute(attribute)
  }
}
