import * as THREE from 'three/webgpu'
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  color,
  exp,
  exp2,
  float,
  floor,
  fract,
  fwidth,
  log2,
  luminance,
  max,
  min,
  mix,
  modelWorldMatrix,
  mrt,
  mx_noise_float,
  normalLocal,
  normalView,
  output,
  pass,
  positionLocal,
  positionPrevious,
  positionViewDirection,
  positionWorld,
  renderOutput,
  rtt,
  screenUV,
  select,
  smoothstep,
  step,
  toneMappingExposure,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  velocity,
} from 'three/tsl'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import GUI from 'lil-gui'
import Stats from 'stats-gl'
import { bloom } from '../rendering/bloom/BloomNode.js'
import { taau } from '../rendering/taau/TAAUNode.js'
import { ssrGBuffer } from '../rendering/screen-space-reflections/SSRNode.js'
import { reflectionTrace } from '../rendering/screen-space-reflections/utils/ReflectionTraceNode.js'
import { StatsGPUTimer } from '../utils/StatsGPUTimer.js'

// ---- Neon Hallway: a corridor of orange neon arches over a glossy floor, its reflections blurred ----
//
// The floor is the only glossy surface. SSRNode's trace finds its reflections sharp, then the composite blurs each
// reflected point by how far it stands behind the mirror, stretched down the floor at grazing angles: every
// tube's reflection starts sharp at its foot and widens and smears toward the camera, until the streaks merge
// into two orange sheets either side of a cool centre.
//
// There are no lights and no environment. The walls, ceiling and end wall paint their own light as functions of
// their world position: the glow of the tubes nearest each point, cyan coves before each arch and round its
// corners, a navy fill near the camera. The neon is emissive. SSR is the floor's only reflection, so a ray that
// leaves the screen adds nothing. The composite then grades the reflection (a switch shows it ungraded) and
// whitens the tubes' cores, which SSR has already sampled orange; TAAU antialiases and upscales, a tight bloom adds
// the cores' glow, and the output draws the floor's grain, too fine for TAAU.
// Distances (`along`) run down the corridor from the camera's station at z = 0.

const EYE = 1.587
const CORNER = 0.48 // radius of the ceiling's rounded corners, which the arches follow
const FIRST_ARCH = 7.464 // distance of the nearest arch
const SPACING = 4
const ARCHES = 4 // free-standing; a fifth runs along the end wall's top
// Lit all round, each with a strip either side in the bay past it; the last arch is lit over its top only.
const LIT_ARCHES = ARCHES - 1
const LAST_STRIP = FIRST_ARCH + (LIT_ARCHES - 0.5) * SPACING
const END = FIRST_ARCH + ARCHES * SPACING // the end wall
const BACK = 6 // how far the corridor runs behind the camera
const TUBE = 0.021 // the neon's radius
const STRIP_GAP = 0.605 // between a strip's top and the ceiling
// The ceiling rises a little past the first arch, which nests the arches deeper.
const LOW_CEILING = 4.818
const HIGH_CEILING = 5.17
const CEILING_RISE = 3.5
const ceilingHeight = (d) =>
  HIGH_CEILING - (HIGH_CEILING - LOW_CEILING) * Math.exp(-Math.max(d - FIRST_ARCH, 0) / CEILING_RISE)
const ceilingHeightNode = (d) =>
  float(HIGH_CEILING).sub(exp(d.sub(FIRST_ARCH).max(0).div(-CEILING_RISE)).mul(HIGH_CEILING - LOW_CEILING))

const params = {
  debug: false, // P or ?debug: the GUI, stats-gl and a free orbit; outside it the camera follows the mouse or tilt
  reflections: true,
  grade: true,
  width: 3.5, // the corridor's, m
  artSpeed: 1, // the piece's colours' drift
  // The scene's pixels per CSS pixel, which TAAU upscales to the output's
  renderPixelRatio: 1,
}
const MAX_PIXEL_RATIO = 2 // the output's pixels per CSS pixel at most
params.debug = ['', '1', 'true'].includes(new URLSearchParams(location.search).get('debug'))
// The camera's turn about what it looks at, outside debug: rad at the window's edges, or per rad of the device's tilt
const PARALLAX = {
  azimuth: 0.1,
  polar: 0.05,
  tiltGain: 0.6,
  smoothing: 5, // 1/s
  tiltRecentring: 0.3, // 1/s: the rest orientation eases toward the device's, so it follows how it's held
}
// Half the corridor's width: the geometry is built from it, the painted light and the floor read its uniform.
let halfWidth = params.width / 2
const halfWidthNode = uniform(halfWidth)

const loading = document.querySelector('loading-screen')
// No canvas MSAA: TAAU antialiases the scene pass
const renderer = new THREE.WebGPURenderer({ antialias: false })
renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO))
renderer.setSize(window.innerWidth, window.innerHeight)
// Neutral keeps the orange midtones saturated
renderer.toneMapping = THREE.NeutralToneMapping
document.body.appendChild(renderer.domElement)
await renderer.init()

const canTimestamp = renderer.hasFeature('timestamp-query')
const stats = new Stats({ trackGPU: canTimestamp, trackCPT: canTimestamp })
document.body.appendChild(stats.dom)
stats.init(renderer)
const gpuTimer = new StatsGPUTimer(renderer)

const scene = new THREE.Scene()

// ---- The corridor's shell: walls, rounded corners and ceiling, rings down its length ----

// The cross-section at ceiling height h, from the left wall's foot round to the right one's: [x, y, nx, ny]
const ARC_SEGMENTS = 12
function section(h) {
  const points = [
    [-halfWidth, -0.02, 1, 0],
    [-halfWidth, (h - CORNER) / 2, 1, 0],
  ]
  for (let k = 0; k <= ARC_SEGMENTS; k++) {
    const a = Math.PI - (k / ARC_SEGMENTS) * (Math.PI / 2)
    points.push([-halfWidth + CORNER + CORNER * Math.cos(a), h - CORNER + CORNER * Math.sin(a), -Math.cos(a), -Math.sin(a)])
  }
  for (let k = 0; k <= ARC_SEGMENTS; k++) {
    const a = Math.PI / 2 - (k / ARC_SEGMENTS) * (Math.PI / 2)
    points.push([halfWidth - CORNER + CORNER * Math.cos(a), h - CORNER + CORNER * Math.sin(a), -Math.cos(a), -Math.sin(a)])
  }
  points.push([halfWidth, (h - CORNER) / 2, -1, 0], [halfWidth, -0.02, -1, 0])
  return points
}

function shellGeometry() {
  const positions = []
  const normals = []
  const indices = []
  const rings = []
  for (let d = -BACK; d < END; d += 0.25) rings.push(d)
  rings.push(END)
  for (const d of rings) {
    for (const [x, y, nx, ny] of section(ceilingHeight(d))) {
      positions.push(x, y, -d)
      normals.push(nx, ny, 0)
    }
  }
  const count = section(LOW_CEILING).length
  for (let j = 0; j < rings.length - 1; j++) {
    for (let k = 0; k < count - 1; k++) {
      const a = j * count + k
      const b = a + 1
      const c = a + count
      const d = c + 1
      indices.push(a, c, b, b, c, d)
    }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3))
  geometry.setIndex(indices)
  return geometry
}

// The cross-section as a flat shape, for the walls closing either end
const sectionShape = (h) => {
  const shape = new THREE.Shape()
  section(h).forEach(([x, y], k) => (k === 0 ? shape.moveTo(x, y) : shape.lineTo(x, y)))
  return shape
}
// The shell and the wall closing it behind the camera
function corridorGeometry() {
  const backWall = new THREE.ShapeGeometry(sectionShape(LOW_CEILING)).rotateY(Math.PI).translate(0, 0, BACK)
  backWall.deleteAttribute('uv')
  return mergeGeometries([shellGeometry(), backWall])
}

// ---- Painted light: each point of the shell lights itself from the arches either side of it, in linear sRGB ----

const ORANGE = new THREE.Color(1, 0.12, 0.01) // the tubes' light on the walls
const neonLevel = uniform(1)
const cyanLevel = uniform(1)

const { x, y, z } = positionWorld
const along = z.negate() // m down the corridor
const across = abs(x)
const height = ceilingHeightNode(along)
// The bay: arch `bay` behind (toward the camera), arch `bay + 1` ahead; arches count from 0
const bayCoordinate = along.sub(FIRST_ARCH).div(SPACING)
const bay = floor(bayCoordinate)
const behind = fract(bayCoordinate).mul(SPACING) // m past arch `bay`
const ahead = float(SPACING).sub(behind) // m short of arch `bay + 1`
const archBehind = along.sub(behind)
const archAhead = archBehind.add(SPACING)
const stripAt = archBehind.add(SPACING / 2)
const within = (k, first, last) => step(first - 0.5, k).mul(step(k, last + 0.5))
// The lit arches' legs and the strips past them; every arch's top, the end wall's (arch ARCHES) among them
const legsBehind = within(bay, 0, LIT_ARCHES - 1)
const legsAhead = within(bay.add(1), 0, LIT_ARCHES - 1)
const topBehind = within(bay, 0, ARCHES)
const topAhead = within(bay.add(1), 0, ARCHES)
const stripLit = within(bay, 0, LIT_ARCHES - 1)

// Where the rounded corners start, and how far above that a point stands (negative on the walls)
const springing = height.sub(CORNER)
const rise = y.sub(springing)
// The fillets and ceiling; the walls and the fillets' outer part; the fillets alone; the walls' top metre
const upper = smoothstep(-0.04, 0.04, rise)
const outer = smoothstep(halfWidthNode.sub(CORNER - 0.12), halfWidthNode.sub(CORNER - 0.32), across)
const fillet = outer.mul(upper)
const wallTop = smoothstep(-1.2, 0, rise)

// The tubes' orange. Past a tube (away from the camera) its glow falls off with the screen angle from the tube,
// seen from the camera's station, so it hugs the tube as a bloom does: `offAxis` is a point's distance from the
// corridor's axis, and offAxis · |1/d − 1/d_tube| its angle from the tube's ring at depth d_tube.
const offAxis = vec2(x, y.sub(EYE)).length()
const angleFrom = (d, radius) => radius.mul(float(1).div(d).sub(float(1).div(along.max(0.5))).abs())
const trailing = (d) => {
  const gap = angleFrom(d, halfWidthNode)
  return exp(gap.div(-0.0025)).mul(0.55).add(exp(gap.div(-0.006)).mul(0.2))
}
// In front of a tube: a bright shoulder falling off smoothly over `reach` m, then a long tail
const leading = (gap, reach) => exp(gap.div(reach).pow2().pow2().negate()).mul(0.89).add(exp(gap.div(-0.7)).mul(0.2))
// Round each lit top and corner, a narrow sheath from the tube's edge
const sheath = (d) => exp(angleFrom(d, offAxis).sub(float(TUBE).div(d)).max(0).div(-0.0012)).mul(0.8)

// Inside an arch's corners, a cyan band hugging the tube as seen from the camera's station, in place of the tubes'
// orange, fading out by the corners' foot. `fromCorner` is where a point falls on the plane of the arch behind it,
// from the centre of that arch's corner on its side; `insideTube` how far inside the arch's tube that is.
const toArch = archBehind.div(along.max(0.5))
const fromCorner = vec2(across.mul(toArch).sub(halfWidthNode.sub(CORNER)), y.sub(EYE).mul(toArch).add(CORNER + EYE).sub(ceilingHeightNode(archBehind)))
const insideTube = float(CORNER).sub(fromCorner.max(0).length()).sub(min(max(fromCorner.x, fromCorner.y), 0))
const cyanSide = exp(insideTube.sub(0.09).div(0.1).pow2().negate())
  .mul(smoothstep(-0.1, 0.25, fromCorner.x.sub(fromCorner.y)))
  .mul(smoothstep(-0.45, 0, fromCorner.y))
  .mul(topBehind)
// On the ceiling, the glow just past an arch's top falls off in metres
const ceilingTrail = exp(behind.div(-0.12)).mul(0.35).add(exp(behind.div(-0.35)).mul(0.1))
// fading up the wall's top metre, except close to the arch, whose legs light it up to the corners' foot
const cornerFade = mix(1, exp(ahead.div(-0.3)), smoothstep(-1, 0, rise)).mul(smoothstep(-0.1, 0.08, rise).oneMinus())
const archGlow = mix(trailing(archBehind).mul(legsBehind), ceilingTrail.mul(topBehind), upper)
  .mul(float(1).sub(cyanSide))
  // the next arch's legs light the wall in front of them up to the corners' foot, and faintly the fillets above
  .add(leading(ahead, 0.46).mul(legsAhead.mul(cornerFade).add(topAhead.mul(upper).mul(0.03))))
  .add(sheath(archBehind).mul(topBehind).add(sheath(archAhead).mul(topAhead)).mul(upper))
const stripTop = ceilingHeightNode(stripAt).sub(STRIP_GAP)
const stripGlow = select(along.lessThan(stripAt), leading(stripAt.sub(along), 0.3).mul(0.85), trailing(stripAt))
  .mul(stripLit)
  .mul(smoothstep(stripTop.sub(0.03), stripTop.add(0.25), y).oneMinus())
// A warm fill that builds toward the far bays and dies past the last strip
const fill = mix(0.04, 0.3, smoothstep(8.2, 16.6, along))
  .mul(float(1).sub(smoothstep(LAST_STRIP - 0.55, LAST_STRIP + 0.55, along).mul(0.6)))
  .mul(float(1).sub(smoothstep(FIRST_ARCH + LIT_ARCHES * SPACING, END, along).mul(0.7)))
  .mul(smoothstep(FIRST_ARCH - 0.2, FIRST_ARCH + 0.4, along))
  .mul(float(1).sub(wallTop.mul(0.6)))
  .mul(upper.oneMinus())
// The ceiling's middle, warm just past each arch, warmer down the corridor
const ceilingWarm = exp(behind.div(-0.6)).mul(0.07).mul(bay.clamp(0, ARCHES - 1).mul(0.35).add(1)).mul(topBehind).mul(upper.sub(fillet))
const warmth = archGlow.add(stripGlow).add(fill).add(ceilingWarm).mul(neonLevel)

// The cyan coves, azure turning aqua where brightest. Before an arch, over its ceiling and fillets: brightest at
// the tube, saturating smoothly and reaching further down the corridor over the ceiling's middle than down the
// fillets; the last arch's dimmer, the end wall's dimmest. It fades out down the fillets' lower part, and near the
// arch wraps further round its corners.
const cyan = (w) => vec3(0.02, 0.5, 1).mul(w).add(vec3(0.01, 0.5, 0.02).mul(smoothstep(0.6, 1.2, w)))
const nextArch = bay.add(1)
const coveLevel = select(nextArch.greaterThan(ARCHES - 0.5), float(0.8), select(nextArch.greaterThan(ARCHES - 1.5), float(1.2), float(1.5)))
const coveReach = nextArch.min(2).mul(0.08).add(0.33).mul(smoothstep(0, CORNER, rise).mul(0.5).add(0.5))
const coveAhead = exp(exp(ahead.div(coveReach).negate()).mul(-4.5).div(coveLevel))
  .oneMinus()
  .mul(coveLevel)
  .mul(topAhead)
  .mul(smoothstep(-0.1, 0.3, rise.add(exp(ahead.div(-0.4)).mul(0.3))))
// Past an arch, the azure band inside its corners and a curtain down their lower half, fading along the bay;
// dimmer past the last
const curtain = exp(behind.div(-2))
  .mul(smoothstep(0, 0.4, behind))
  .mul(smoothstep(-0.25, 0.1, rise))
  .mul(smoothstep(0.2, 0.42, rise).oneMinus())
  .mul(topBehind)
const coveBehind = max(cyanSide, curtain).mul(select(bay.greaterThan(ARCHES - 1.5), float(0.45), float(1)))
// Both leave the sheath showing round a lit top: within two tube radii of it, seen from the camera's station, the
// cyan dies away.
const fromTop = (d, lit) => select(lit.greaterThan(0.5), angleFrom(d, offAxis).mul(d).div(TUBE), float(1e3))
const toTop = min(fromTop(archBehind, topBehind), fromTop(archAhead, topAhead))
const coves = cyan(coveAhead.mul(cyanLevel))
  .add(vec3(0.02, 0.5, 1).mul(coveBehind.mul(cyanLevel)))
  .mul(mix(1, smoothstep(1, 2, toTop), upper))

// Navy fill: brightest high on the plain walls nearest the camera, dimmer over the fillets and ceiling and toward
// the first arch; dimmer and flatter inside the arches, where the tubes' glow outshines it
const inside = smoothstep(FIRST_ARCH - 0.6, FIRST_ARCH + 0.3, along)
const wallY = min(y, springing)
const overhead = smoothstep(-0.3, 0.3, rise).mul(0.75)
const outsideNavy = exp(wallY.mul(0.551).add(wallY.pow2().mul(0.062)).sub(4.57))
  .mul(mix(1, exp(along.sub(4.6).max(0).div(-1.1)), smoothstep(2.4, 3.8, wallY)))
  .mul(overhead.oneMinus())
const insideNavy = exp(wallY.div(2.3)).mul(0.005).mul(float(1).sub(smoothstep(9, 13, along).mul(0.7))).mul(upper.oneMinus())
const navy = vec3(0, 0.37, 1)
  .mul(mix(outsideNavy, insideNavy, inside))
  .mul(warmth.min(1).oneMinus())
  .add(vec3(0, 0.003, 0))
// Dusky violet under the arches, deepest over the ceiling and the walls' upper half, faintly over the ceiling before
// them, where the tubes' glow doesn't outshine it
const dusk = vec3(0.035, 0.022, 0.02)
  .mul(mix(overhead.mul(0.4), upper.add(smoothstep(-2.5, 0, rise).mul(0.5)).add(0.3).min(1), inside))
  .mul(coveBehind.oneMinus())
  .mul(warmth.min(1).oneMinus())

const shellLight = color(ORANGE).mul(warmth).add(coves).add(navy).add(dusk)

const shellMaterial = new THREE.MeshBasicNodeMaterial()
shellMaterial.colorNode = shellLight
const walls = new THREE.Mesh(corridorGeometry(), shellMaterial)
walls.name = 'shell'
scene.add(walls)

// ---- The piece on the end wall: a neon smiley, its head tilted, grinning ----
//
// "Have a Nice Day". A lemon-and-gold face leans to one side; its aqua eyes are shut in a grin, ^^, a pink mouth
// laughs wide open, and three lavender lines of joy fan off its upper right. Each tube's gas runs from one of its
// colours to the other, and the gradients drift. Laid out in metres about its centre, x right and y up as seen
// down the corridor (`piece` space), and drawn in the face's own frame, turned by TILT; narrow walls scale it
// down. Its light on the wall is painted from the same layout.
const PIECE_HEIGHT = 2.3 // of its centre, at full size
const PIECE_SPAN = 2.25 // its width, the lines of joy included
const FACE = { x: -0.14, y: 0, radius: 0.78, depth: 0.08 }
const TILT = -0.21 // the head's lean, rad
// In the face's frame. An arc is its centre, radius, the direction of its middle and its half-aperture, rad.
// The eyes, shut: two arcs bowed up
const EYES = [-0.29, 0.29].map((x) => ({ centre: [x, 0.19], radius: 0.13, mid: Math.PI / 2, half: 1.35, depth: 0.1 }))
// The open mouth, a D on its side: its top lip a straight line through `centre`, its jaw the half-disc below
const MOUTH = { centre: [0, -0.06], radius: 0.42, depth: 0.1 }
const JOY = [0.95, 1.07, 1.19].map((radius, k) => ({ centre: [0, 0], radius, mid: 0.62, half: 0.32 - 0.06 * k, depth: 0.07 }))
// Its colours, linear, in pairs: each tube's gas
const FACE_COLOURS = [new THREE.Color(1, 0.8, 0.06), new THREE.Color(1, 0.48, 0.05)] // lemon, gold
const EYE_COLOURS = [new THREE.Color(0.12, 1, 0.75), new THREE.Color(0.2, 0.6, 1)] // aqua, baby blue
const MOUTH_COLOURS = [new THREE.Color(1, 0.1, 0.45), new THREE.Color(1, 0.3, 0.18)] // hot pink, coral
const JOY_COLOURS = [new THREE.Color(0.6, 0.35, 1), new THREE.Color(0.3, 0.75, 1)] // lavender, sky

const pieceScale = uniform(1)
const pieceOrigin = uniform(new THREE.Vector2(0, PIECE_HEIGHT))
const piece = vec2(x, y).sub(pieceOrigin).div(pieceScale)
// p turned `angle` rad anticlockwise
const turn = (p, angle) => {
  const [c, s] = [Math.cos(angle), Math.sin(angle)]
  return vec2(p.x.mul(c).sub(p.y.mul(s)), p.x.mul(s).add(p.y.mul(c)))
}
// Distances from each tube's line, in the face's frame
const face = turn(piece.sub(vec2(FACE.x, FACE.y)), -TILT)
const arcDistance = (p, { centre: [cx, cy], radius, mid, half }) => {
  const q = turn(p.sub(vec2(cx, cy)), Math.PI / 2 - mid) // its middle straight up
  const side = abs(q.x)
  const [s, c] = [Math.sin(half), Math.cos(half)]
  return select(side.mul(c).greaterThan(q.y.mul(s)), vec2(side, q.y).sub(vec2(s * radius, c * radius)).length(), abs(q.length().sub(radius)))
}
const faceDistance = abs(face.length().sub(FACE.radius))
const eyeDistances = EYES.map((arc) => arcDistance(face, arc))
// from the top lip, a segment, and below it from the jaw too
const mouth = face.sub(vec2(...MOUTH.centre))
const lipDistance = vec2(abs(mouth.x).sub(MOUTH.radius).max(0), mouth.y).length()
const mouthDistance = select(mouth.y.greaterThan(0), lipDistance, min(lipDistance, abs(mouth.length().sub(MOUTH.radius))))
const joyDistances = JOY.map((arc) => arcDistance(face, arc))
// The colours as they drift: a gradient sweeps across the face and along the mouth; the eyes and the lines of joy
// change whole. Each tube breathes a little, out of step.
const artTime = uniform(0) // s, times the art's speed
const gradient = ([a, b], phase) => {
  const c = mix(color(a), color(b), phase.cos().mul(0.5).add(0.5))
  return c.div(max(c.x, max(c.y, c.z))) // as bright midway
}
const breath = (rate, phase) => artTime.mul(rate).add(phase).sin().mul(0.1).add(1)
// Worn neon: once in each window of FLICKER_EVERY s, at a random moment, the whole sign stutters, dropping out in
// about half of the 45 ms slots of a 0.45 s burst, then holds.
const FLICKER_EVERY = 2.5
const flickerTime = uniform(0) // s
const flickerAmount = uniform(1)
const random = (n) => n.mul(12.9898).sin().mul(43758.5453).fract()
const flicker = (() => {
  const window = flickerTime.div(FLICKER_EVERY)
  const index = floor(window)
  const into = fract(window).sub(random(index).mul(0.7)).mul(FLICKER_EVERY) // s since the burst began
  const bursting = step(0, into).mul(step(into, 0.45))
  const dropped = step(0.5, random(floor(flickerTime.div(0.045))))
  return float(1).sub(bursting.mul(dropped).mul(0.85).mul(flickerAmount))
})()
const faceColour = gradient(FACE_COLOURS, face.x.add(face.y).mul(1.7).sub(artTime.mul(0.5)))
  .mul(breath(0.6, 0))
  .mul(flicker)
const eyeColours = [
  gradient(EYE_COLOURS, artTime.mul(0.5)).mul(breath(0.9, 1)).mul(flicker),
  gradient(EYE_COLOURS, artTime.mul(0.5).add(2)).mul(breath(0.8, 3)).mul(flicker),
]
const mouthColour = gradient(MOUTH_COLOURS, face.x.mul(5).sub(artTime.mul(0.7)))
  .mul(breath(0.7, 2))
  .mul(flicker)
const joyColours = JOY.map((_, k) =>
  gradient(JOY_COLOURS, artTime.mul(0.6).add(k * 1.2))
    .mul(breath(1.2, k))
    .mul(flicker),
)
// A tube's light on a surface `rise` m from its plane: a bright shoulder, then a long tail
const tubeLight = (distance, rise) => {
  const r = distance.mul(pieceScale).pow2().add(rise.pow2()).sqrt()
  return float(1).div(r.div(0.05).pow2().add(1)).mul(0.5).add(exp(r.div(-0.25)).mul(0.25))
}
// The piece's light on a surface `depth` m off the wall
const pieceLight = (depth) =>
  faceColour
    .mul(tubeLight(faceDistance, depth.sub(FACE.depth)))
    .add(eyeColours.reduce((sum, c, k) => sum.add(c.mul(tubeLight(eyeDistances[k], depth.sub(EYES[k].depth)))), vec3(0)))
    .add(mouthColour.mul(tubeLight(mouthDistance, depth.sub(MOUTH.depth))))
    .add(joyColours.reduce((sum, c, k) => sum.add(c.mul(tubeLight(joyDistances[k], depth.sub(JOY[k].depth)))), vec3(0)).mul(0.7))

// ---- The end wall ----

const END_HEIGHT = ceilingHeight(END)
// Warm below, cool at the top under the last cove, and warm again just under its tube
const underTube = exp(float(END_HEIGHT - 0.04).sub(y).max(0).div(-0.05)).mul(1.6).min(1)
const wallLight = mix(color('#2f1611'), color('#3f1e15'), smoothstep(0.3, 2.5, y))
  .mul(smoothstep(2.6, 4.2, y).oneMinus())
  .add(color('#3a3644').mul(smoothstep(2.6, 4.2, y)))
  .add(cyan(smoothstep(END_HEIGHT - 0.9, END_HEIGHT - 0.1, y).mul(0.1).mul(cyanLevel)))
const endMaterial = new THREE.MeshBasicNodeMaterial()
// and the piece's light
endMaterial.colorNode = mix(wallLight, vec3(0.3, 0.045, 0.02).mul(neonLevel), underTube).add(pieceLight(float(0)).mul(0.8))
const endWallGeometry = () => new THREE.ShapeGeometry(sectionShape(END_HEIGHT)).translate(0, 0, -END)
const endWall = new THREE.Mesh(endWallGeometry(), endMaterial)
endWall.name = 'end wall'
scene.add(endWall)

// ---- The floor: a dark lacquer, glossy and finely grained, the surface SSR traces and blurs ----

// Its grain is drawn on the output (see below).
const floorRoughness = uniform(0.3)
const floorSpecular = uniform(2.2)
// A glow band along the foot of each wall
const wallGap = halfWidthNode.sub(across)
const band = smoothstep(0, 0.02, wallGap).mul(exp(wallGap.sub(0.07).div(0.075).pow2().negate()))
// No lights or environment reach its base colour: it shows only its emissive and SSR's reflection.
const floorMaterial = new THREE.MeshPhysicalNodeMaterial()
floorMaterial.roughnessNode = floorRoughness
// Above 1 it raises both F0 and the grazing reflectance: a lacquer glossier than a real one.
floorMaterial.specularIntensityNode = floorSpecular
floorMaterial.emissiveNode = vec3(0.6, 0.035, 0).mul(band).mul(neonLevel).add(vec3(0.002, 0.0015, 0.0015))
const floorGeometry = () =>
  new THREE.PlaneGeometry(2 * halfWidth, BACK + END).rotateX(-Math.PI / 2).translate(0, 0, (BACK - END) / 2)
const floorMesh = new THREE.Mesh(floorGeometry(), floorMaterial)
floorMesh.name = 'floor'
scene.add(floorMesh)

// ---- The neon: arches round the shell, strips on the walls between them, the end wall's top ----

// A 2D path laid into the corridor by `place(x, y, target)`.
class PlacedCurve extends THREE.Curve {
  constructor(path, place) {
    super()
    this.path = path
    this.place = place
  }
  getPoint(t, target = new THREE.Vector3()) {
    const p = this.path.getPoint(t)
    return this.place(p.x, p.y, target)
  }
}
// `glow(y)` sets each part's share of the neon's radiance; 0 leaves it dark.
const tube = (path, place, glow = () => 1) => {
  const geometry = new THREE.TubeGeometry(new PlacedCurve(path, place), Math.ceil(path.getLength() * 12), TUBE, 6, false)
  geometry.deleteAttribute('uv')
  const position = geometry.attributes.position
  const glows = new Float32Array(position.count)
  for (let k = 0; k < position.count; k++) glows[k] = glow(position.getY(k))
  geometry.setAttribute('glow', new THREE.BufferAttribute(glows, 1))
  return geometry
}
// The arch's centreline lies in the shell, so half of each tube sinks into it.
const archPath = (h) =>
  new THREE.Path()
    .moveTo(-halfWidth, -0.05)
    .lineTo(-halfWidth, h - CORNER)
    .absarc(-halfWidth + CORNER, h - CORNER, CORNER, Math.PI, Math.PI / 2, true)
    .lineTo(halfWidth - CORNER, h)
    .absarc(halfWidth - CORNER, h - CORNER, CORNER, Math.PI / 2, 0, true)
    .lineTo(halfWidth, -0.05)
function neonGeometry() {
  const neon = []
  for (let k = 0; k < ARCHES; k++) {
    const d = FIRST_ARCH + k * SPACING
    const h = ceilingHeight(d)
    // the last arch is lit over its top only, fading where its corners meet the legs
    const lit = k < LIT_ARCHES ? undefined : (py) => THREE.MathUtils.smoothstep(py, h - CORNER - 0.05, h - CORNER + 0.2)
    neon.push(tube(archPath(h), (u, v, target) => target.set(u, v, -d), lit))
    if (k >= LIT_ARCHES) continue
    const stripD = d + SPACING / 2
    const strip = new THREE.Path().moveTo(-0.05, 0).lineTo(ceilingHeight(stripD) - STRIP_GAP, 0)
    for (const side of [-1, 1]) neon.push(tube(strip, (u, v, target) => target.set(side * halfWidth, u, -stripD)))
  }
  // The end wall's: its top and the upper part of its corners, against the wall
  const inset = CORNER - TUBE
  const endArc = Math.asin((CORNER - 0.2) / CORNER)
  const endPath = new THREE.Path()
    .absarc(-halfWidth + CORNER, END_HEIGHT - CORNER, inset, Math.PI - endArc, Math.PI / 2, true)
    .lineTo(halfWidth - CORNER, END_HEIGHT - TUBE)
    .absarc(halfWidth - CORNER, END_HEIGHT - CORNER, inset, Math.PI / 2, endArc, true)
  neon.push(
    tube(
      endPath,
      (u, v, target) => target.set(u, v, -END + TUBE),
      (py) => THREE.MathUtils.smoothstep(py, END_HEIGHT - 0.2, END_HEIGHT - 0.1),
    ),
  )
  return mergeGeometries(neon)
}

// Deep red-orange gas, brighter than white, brightest where the eye looks through the tube's middle; dark tubes
// a dull pink. Its reflections keep this hue; the composite runs the cores themselves to white.
const GAS = new THREE.Color(1, 0.08, 0.008)
const NEON_LEVEL = 5
// Far tubes widen to about two scene pixels, dimmed to keep most of their light, so TAAU resolves them whole.
const pixelAngle = uniform(0) // radians per scene pixel, set in resize()
const toCamera = cameraPosition.distance(modelWorldMatrix.mul(positionLocal).xyz)
const radius = max(toCamera.mul(pixelAngle).mul(0.9), TUBE)
const neonMaterial = new THREE.MeshBasicNodeMaterial()
// three's velocity takes the previous position from the geometry: widen it too, so a still tube stays still
const widen = (offset) =>
  Fn((builder) => {
    if (builder.needsPreviousData()) positionPrevious.assign(positionPrevious.add(offset))
    return positionLocal.add(offset)
  })()
neonMaterial.positionNode = widen(normalLocal.mul(radius.sub(TUBE)))
const thinned = varying(float(TUBE).div(radius).sqrt())
const facing = normalView.dot(positionViewDirection).clamp()
const tubeGlow = attribute('glow', 'float')
// The corners and tops (`upper`) burn at TOP of the legs' radiance: the floor mirrors them faintly, so its middle
// stays cool; the composite still runs their cores to white.
const TOP = 0.55
neonMaterial.colorNode = color(GAS)
  .mul(mix(0.25, 1, facing.pow2()).mul(NEON_LEVEL).mul(thinned))
  .mul(neonLevel)
  .mul(tubeGlow)
  .mul(mix(1, TOP, upper))
  .add(vec3(0.25, 0.08, 0.05).mul(smoothstep(0, 0.3, tubeGlow).oneMinus()))
const neonMesh = new THREE.Mesh(neonGeometry(), neonMaterial)
neonMesh.name = 'neon'
scene.add(neonMesh)

// ---- The piece's parts, rebuilt round the corridor's width ----

const ART_TUBE = 0.016 // its tubes' radius
const ART_SIDES = 8
// Low enough that Neutral keeps the gases' colours; the cores still burn white
const ART_LEVEL = 2.2
// Its scale and centre on the wall: full size where the wall is wide enough, lower as it shrinks
let pieceAt = { scale: 1, x: 0, y: PIECE_HEIGHT }
function placePiece() {
  const scale = Math.min(1, (2 * halfWidth - 0.35) / PIECE_SPAN)
  pieceAt = { scale, x: 0, y: EYE + (PIECE_HEIGHT - EYE) * scale }
  pieceScale.value = scale
  pieceOrigin.value.set(pieceAt.x, pieceAt.y)
}
placePiece()
// A point of piece space, `depth` m off the wall
const onWall = (px, py, depth) => new THREE.Vector3(pieceAt.x + px * pieceAt.scale, pieceAt.y + py * pieceAt.scale, -END + depth)

// A tube along a polyline, closed into a loop or ending in round caps: the piece's tube `id` (0 the face, 1 the
// left eye, 2 the right, 3 the mouth, 4 on the lines of joy)
function artTube(points, id, closed) {
  const path = new THREE.CurvePath()
  const line = closed ? [...points, points[0]] : points
  for (let k = 0; k < line.length - 1; k++) path.add(new THREE.LineCurve3(line[k], line[k + 1]))
  const parts = [new THREE.TubeGeometry(path, Math.ceil(path.getLength() * 60), ART_TUBE, ART_SIDES, closed)]
  if (!closed) for (const end of [points[0], points.at(-1)]) parts.push(new THREE.SphereGeometry(ART_TUBE, ART_SIDES, 6).translate(end.x, end.y, end.z))
  for (const part of parts) {
    part.deleteAttribute('uv')
    part.setAttribute('tube', new THREE.BufferAttribute(new Float32Array(part.attributes.position.count).fill(id), 1))
  }
  return mergeGeometries(parts)
}
// A point of the face's frame, in piece space
const fromFace = ([u, v]) => {
  const [c, s] = [Math.cos(TILT), Math.sin(TILT)]
  return [FACE.x + u * c - v * s, FACE.y + u * s + v * c]
}
// Points along an arc of the face's frame from angle `a0` to `a1`, about 8 mm apart
const arcPoints = ([cx, cy], radius, a0, a1, count = Math.ceil(Math.abs(a1 - a0) * radius * 120) + 2) =>
  Array.from({ length: count + 1 }, (_, k) => {
    const a = a0 + ((a1 - a0) * k) / count
    return [cx + radius * Math.cos(a), cy + radius * Math.sin(a)]
  })
const symmetricArc = ({ centre, radius, mid, half }) => arcPoints(centre, radius, mid - half, mid + half)
// Closed loops repeat no point: a circle, and the mouth, along its top lip from the left corner to the right and
// back round its jaw
const circlePoints = ([cx, cy], radius) => arcPoints([cx, cy], radius, 0, 2 * Math.PI).slice(0, -1)
const mouthPoints = () => {
  const { centre: [cx, cy], radius } = MOUTH
  return [[cx - radius, cy], ...arcPoints([cx, cy], radius, 0, -Math.PI).slice(0, -1)]
}
// Each tube by id: its line in the face's frame, its depth off the wall and whether it closes
const tubeLines = () => [
  [circlePoints([0, 0], FACE.radius), FACE.depth, true],
  ...EYES.map((arc) => [symmetricArc(arc), arc.depth, false]),
  [mouthPoints(), MOUTH.depth, true],
  ...JOY.map((arc) => [symmetricArc(arc), arc.depth, false]),
]

function pieceNeonGeometry() {
  const lay = (points, depth) => points.map((p) => onWall(...fromFace(p), depth))
  return mergeGeometries(tubeLines().map(([points, depth, closed], id) => artTube(lay(points, depth), id, closed)))
}

// The tubes: the corridor's neon's widening and core, in each tube's own colour
const artRadius = max(toCamera.mul(pixelAngle).mul(0.9), ART_TUBE)
const artThinned = varying(float(ART_TUBE).div(artRadius).sqrt())
const tubeId = attribute('tube', 'float')
const tubeColours = [faceColour, ...eyeColours, mouthColour, ...joyColours]
const tubeColour = tubeColours.slice(0, -1).reduceRight((rest, c, k) => select(tubeId.lessThan(k + 0.5), c, rest), tubeColours.at(-1))
const pieceNeonMaterial = new THREE.MeshBasicNodeMaterial()
pieceNeonMaterial.positionNode = widen(normalLocal.mul(artRadius.sub(ART_TUBE)))
pieceNeonMaterial.colorNode = tubeColour
  .mul(mix(0.3, 1, facing.pow2()))
  // a thin white-hot core, the colour round it saturated
  .add(vec3(0.15).mul(facing.pow2().pow2()))
  .mul(ART_LEVEL)
  .mul(artThinned)

const pieceBuilds = [[pieceNeonMaterial, pieceNeonGeometry]]
const pieceMeshes = pieceBuilds.map(([material, build]) => {
  const mesh = new THREE.Mesh(build(), material)
  scene.add(mesh)
  return [mesh, build]
})

// ---- The camera: level down the corridor at eye height ----

// A lens shift: the view axis moves `shift` down the frame (in NDC), so the horizon sits below the middle while
// verticals stay parallel. TAAU's jitter, a view offset, applies on top.
class ShiftedCamera extends THREE.PerspectiveCamera {
  updateProjectionMatrix() {
    super.updateProjectionMatrix()
    // unset while the base class's constructor runs
    this.projectionMatrix.elements[9] += this.shift ?? 0
    this.projectionMatrixInverse.copy(this.projectionMatrix).invert()
  }
}
const camera = new ShiftedCamera(55, window.innerWidth / window.innerHeight, 0.05, 60)
camera.position.set(0, EYE, 0)
const controls = new OrbitControls(camera, renderer.domElement)
// Aimed a hair (0.1°) right of the corridor's axis, so the frame isn't mirror-perfect
controls.target.set(0.0018 * FIRST_ARCH, EYE, -FIRST_ARCH)
controls.enableDamping = true
controls.enablePan = false
controls.minDistance = 2
controls.maxDistance = BACK - 0.5 + FIRST_ARCH
// The orbit narrows as the camera backs away, so it stays inside the corridor at any distance, and looks down
// no more than 6°: further, the near floor would reflect the ceiling behind the camera, off the screen.
const MARGIN = 0.3
const spherical = new THREE.Spherical()
function keepInside() {
  const { target } = controls
  const distance = camera.position.distanceTo(target)
  const side = Math.asin(THREE.MathUtils.clamp((halfWidth - MARGIN) / distance, -1, 1))
  const tilt = (rise) => Math.acos(THREE.MathUtils.clamp(rise / distance, -1, 1))
  controls.minAzimuthAngle = -Math.min(0.4, side)
  controls.maxAzimuthAngle = Math.min(0.4, side)
  controls.minPolarAngle = Math.max(THREE.MathUtils.degToRad(84), tilt(LOW_CEILING - MARGIN - target.y))
  controls.maxPolarAngle = Math.min(THREE.MathUtils.degToRad(100), tilt(MARGIN - target.y))
  spherical.setFromVector3(camera.position.sub(target))
  spherical.theta = THREE.MathUtils.clamp(spherical.theta, controls.minAzimuthAngle, controls.maxAzimuthAngle)
  spherical.phi = THREE.MathUtils.clamp(spherical.phi, controls.minPolarAngle, controls.maxPolarAngle)
  camera.position.setFromSpherical(spherical).add(target)
  camera.lookAt(target)
}

// The frame, as tangents of the view's angles above and below the horizon: 55° high on a portrait screen of about
// 9:16 with the horizon a little below the middle; narrower screens keep its width. Wider ones crop toward the
// landscape frame, which keeps the first arch whole and the floor down to where its streaks have merged.
const PORTRAIT = { aspect: 0.56, above: 0.5294, below: 0.5132 }
const LANDSCAPE = { aspect: 16 / 9, above: 0.48, below: 0.41 }
function fit(aspect) {
  let { above, below } = PORTRAIT
  if (aspect < PORTRAIT.aspect) {
    above *= PORTRAIT.aspect / aspect
    below *= PORTRAIT.aspect / aspect
  } else {
    const t = THREE.MathUtils.smoothstep(aspect, 1, LANDSCAPE.aspect)
    above = THREE.MathUtils.lerp(above, LANDSCAPE.above, t)
    below = THREE.MathUtils.lerp(below, LANDSCAPE.below, t)
  }
  camera.aspect = aspect
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan((above + below) / 2))
  camera.shift = (above - below) / (above + below)
  camera.updateProjectionMatrix()
}
fit(window.innerWidth / window.innerHeight)
keepInside()
controls.update()

// ---- Outside debug, the camera follows the mouse a little, or the device's tilt ----
//
// It turns about what it looks at, toward the mouse, eased in, so the arches slide against the end wall. Until a
// mouse moves, the device's tilt leads instead: tilting its right edge away turns the camera to the right, its top
// toward the eye turns it down, from a rest orientation that eases toward how it's held. iOS asks for the sensor at
// the first touch. The turn eases out short of the orbit's limits, which keep the camera inside the corridor. Put on
// over the controls' pose each frame and taken off before their next update(), so the controls never see it.
const _screenNormal = new THREE.Vector3(0, 0, 1)
// `angle` past `base`, easing out short of `min` and `max`
const turnWithin = (base, angle, min, max) => {
  const room = Math.max(angle > 0 ? max - base : base - min, 0)
  return room > 1e-6 ? base + Math.sign(angle) * room * Math.tanh(Math.abs(angle) / room) : base
}
class HoverParallax {
  #camera
  #controls
  // The mouse, −1 … 1 across the window, or the tilt from rest, rad; y down; and its eased follower
  #pointer = new THREE.Vector2()
  #eased = new THREE.Vector2()
  #applied = false
  #base = new THREE.Vector3()
  #offset = new THREE.Vector3()
  #spherical = new THREE.Spherical()
  // Whether a mouse has moved, which leads from then on
  #mouse = false
  // The screen's orientation, from its frame to the earth's, and its rest, or null before a reading; the screen's turn
  // on the device, °
  #tilt = null
  #rest = null
  #angle = 0
  #euler = new THREE.Euler()
  #screenTurn = new THREE.Quaternion()
  #relative = new THREE.Quaternion()

  constructor(camera, controls) {
    this.#camera = camera
    this.#controls = controls
    addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'mouse' || event.buttons !== 0) return
      this.#mouse = true
      this.#pointer.set((event.clientX / innerWidth) * 2 - 1, (event.clientY / innerHeight) * 2 - 1)
    })
    // Back to the middle once the mouse leaves the window
    addEventListener('mouseout', (event) => {
      if (event.relatedTarget === null) this.#pointer.set(0, 0)
    })
    if (typeof DeviceOrientationEvent === 'undefined') return
    addEventListener('deviceorientation', (event) => this.#onOrientation(event))
    if (typeof DeviceOrientationEvent.requestPermission !== 'function') return
    // Where readings wait for a permission, iOS's, asked in a touch's end, which lets it prompt; again at the next one
    // if it couldn't
    let asking = false
    const ask = () => {
      if (this.#tilt !== null) removeEventListener('touchend', ask)
      if (this.#tilt !== null || asking) return
      asking = true
      DeviceOrientationEvent.requestPermission().then(
        () => removeEventListener('touchend', ask),
        () => (asking = false),
      )
    }
    addEventListener('touchend', ask)
  }

  #onOrientation({ alpha, beta, gamma }) {
    if (alpha === null || beta === null || gamma === null) return
    const { degToRad } = THREE.MathUtils
    const angle = screen.orientation?.angle ?? 0
    // The device's frame to the earth's, Rz(alpha) · Rx(beta) · Ry(gamma), then the screen's turn on the device
    this.#euler.set(degToRad(beta), degToRad(gamma), degToRad(alpha), 'ZXY')
    this.#screenTurn.setFromAxisAngle(_screenNormal, -degToRad(angle))
    this.#tilt ??= new THREE.Quaternion()
    this.#tilt.setFromEuler(this.#euler).multiply(this.#screenTurn)
    // A turned screen rests where it's held
    if (this.#rest === null || angle !== this.#angle) this.#rest = this.#tilt.clone()
    this.#angle = angle
  }

  // The tilt from rest as the pointer: the turn about the screen's y and x axes, in the rest's frame
  #followTilt(dt) {
    if (this.#mouse || this.#tilt === null) return
    this.#rest.slerp(this.#tilt, 1 - Math.exp(-dt * PARALLAX.tiltRecentring))
    const relative = this.#relative.copy(this.#rest).invert().multiply(this.#tilt)
    const sign = relative.w < 0 ? -1 : 1
    const { clamp } = THREE.MathUtils
    this.#pointer.set(2 * sign * Math.asin(clamp(relative.y, -1, 1)), 2 * sign * Math.asin(clamp(relative.x, -1, 1)))
  }

  /** Per frame, before the controls' update(): the camera back on their pose. */
  remove() {
    if (!this.#applied) return
    this.#camera.position.copy(this.#base)
    this.#camera.lookAt(this.#controls.target)
    this.#applied = false
  }

  /** Per frame, once the controls have placed the camera: the turn toward the pointer, if `enabled`. */
  apply(dt, enabled) {
    this.#followTilt(dt)
    this.#eased.lerp(this.#pointer, 1 - Math.exp(-dt * PARALLAX.smoothing))
    if (!enabled) return
    const tilting = !this.#mouse && this.#tilt !== null
    const camera = this.#camera
    const controls = this.#controls
    this.#base.copy(camera.position)
    const spherical = this.#spherical.setFromVector3(this.#offset.subVectors(camera.position, controls.target))
    const azimuth = this.#eased.x * (tilting ? PARALLAX.tiltGain : PARALLAX.azimuth)
    const polar = this.#eased.y * (tilting ? PARALLAX.tiltGain : PARALLAX.polar)
    spherical.theta = turnWithin(spherical.theta, azimuth, controls.minAzimuthAngle, controls.maxAzimuthAngle)
    spherical.phi = turnWithin(spherical.phi, polar, controls.minPolarAngle, controls.maxPolarAngle)
    camera.position.setFromSpherical(spherical).add(controls.target)
    camera.lookAt(controls.target)
    this.#applied = true
  }
}
const parallax = new HoverParallax(camera, controls)

// ---- Screen-space reflections, blurred across the floor, resolved by TAAU; bloom on TAAU's output ----

const scenePass = pass(scene, camera, { samples: 0 })
scenePass.setMRT(mrt({ output, velocity, ...ssrGBuffer() }))
const velocityTexture = scenePass.getTexture('velocity')
velocityTexture.type = THREE.HalfFloatType // RG16F
velocityTexture.format = THREE.RGFormat
const sceneColor = scenePass.getTextureNode()
const sceneDepth = scenePass.getTextureNode('depth')
const sceneVelocity = scenePass.getTextureNode('velocity')

// Only the floor is glossy enough to trace: the painted surfaces and the neon write no specular. Its reflections
// blur as wide as its roughness, fading in from three's floor (0.045) to 0.15, and hold up to the slider's end:
// with no environment to fall back on, a faded reflection leaves the floor dark. Down the floor they stretch by
// 1/N·V, up to the 3.58:1 that 8 taps reach.
const reflections = reflectionTrace(sceneColor, scenePass, {
  roughnessFadeStart: 0.6,
  roughnessCutoff: 0.8,
  smear: 1,
  smearTaps: 8,
  blurScale: 0.8,
})

// The tubes' cores run to white through yellow, as film's do; Neutral alone would bleach them salmon. Only the
// scene's own colour: the reflections keep the gas's red-orange.
const whiten = (c) => {
  const yellow = smoothstep(0.9, 2, c.x)
  const white = smoothstep(1.6, 3.2, c.x)
  // the gas's alone: the piece's colours keep their hue
  const gas = smoothstep(0.15, 0.3, max(c.y, c.z).div(c.x.max(1e-3))).oneMinus()
  return mix(c, vec3(c.x, mix(c.y, c.x.mul(0.9), yellow), mix(c.z, c.x.mul(0.15).add(0.3), white)), gas)
}

// With no environment the reflection adds F·Δ = F·c·L_ssr where it hits, blurred; a miss adds nothing.
const fresnel = scenePass.getTextureNode('ssrSpecular').rgb.pow2() // ssrSpecular holds √F
const added = reflections.getReflectionDeltaNode(null).rgb.mul(fresnel)
// A grade on the reflection, not physics: more saturated, keeping some of orange's green; orange and azure
// cancel where they overlap, each down to 40%; warm at grazing angles, where the cool channels keep a share of the
// red or a tenth of their own, and azure facing the eye; peaks yellowed and rolled off below 1, where Neutral
// would bleach them. The angle is read from F per unit of the floor's specular, so that slider changes the
// strength alone.
const reflectionSaturation = uniform(2)
const gradeAmount = uniform(1)
const vivid = mix(vec3(luminance(added)), added, reflectionSaturation).max(added.mul(vec3(0, 0.7, 0))).max(0)
const grazing = fresnel.x.div(floorSpecular.max(1e-3))
const cancelled = vec3(
  vivid.x.sub(min(vivid.z.mul(0.45), vivid.x.mul(0.6))),
  vivid.y.sub(min(min(vivid.x, vivid.z).mul(0.3), vivid.y.mul(0.6))),
  vivid.z.sub(min(vivid.x.mul(0.5), vivid.z.mul(0.6))),
)
const towardEye = cancelled.mul(vec3(0.6, 1.15, 1.8))
const atGrazing = vec3(
  cancelled.x.mul(1.1),
  min(cancelled.y, max(cancelled.x.mul(0.3), cancelled.y.mul(0.1))),
  min(cancelled.z.mul(0.35), max(cancelled.x.mul(0.2), cancelled.z.mul(0.1))),
)
const tinted = mix(towardEye, atGrazing, smoothstep(0.068, 0.205, grazing))
const hotter = vec3(tinted.x, mix(tinted.y, tinted.x.mul(0.18), smoothstep(0.8, 1.6, tinted.x)), tinted.z)
const rollOff = (c) => {
  const peak = max(c.x, max(c.y, c.z))
  const over = peak.sub(0.6).max(0)
  return c.mul(min(peak, 0.6).add(over.div(over.div(0.3).add(1))).div(peak.max(1e-4)))
}
const graded = rollOff(sceneColor.rgb.add(hotter)).sub(rollOff(sceneColor.rgb))
// Nothing reads their depth.
const targetOptions = { type: THREE.HalfFloatType, depthBuffer: false }
const reflected = rtt(vec4(whiten(sceneColor.rgb).add(mix(added, graded, gradeAmount)), 1), null, null, targetOptions)
const unreflected = rtt(vec4(whiten(sceneColor.rgb), 1), null, null, targetOptions)

// The scene pass and the composites at renderPixelRatio; TAAU upscales them to the output's pixel ratio.
const sceneScale = () => Math.min(1, params.renderPixelRatio / renderer.getPixelRatio())
function setSampling() {
  const scale = sceneScale()
  for (const node of [scenePass, reflected, unreflected]) node.setResolutionScale(scale)
  pixelAngle.value = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)) / (renderer.domElement.height * scale)
}
// The output's pixel ratio, and the scene's share of it (a move to another display changes the device's); the
// canvas, and the lens for its aspect.
function resize() {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO))
  renderer.setSize(window.innerWidth, window.innerHeight)
  fit(window.innerWidth / window.innerHeight)
  setSampling()
}
setSampling()
window.addEventListener('resize', resize)

// Bright cyan pales toward aqua, its green catching up with its blue.
const paleCyan = (c) => vec3(c.x, mix(c.y, max(c.y, c.z), smoothstep(0.6, 1.6, c.z).mul(0.6)), c.z)
// Neutral's toe pulls a dim colour's weakest channel toward black: adding back what it takes shows the painted
// colours as painted.
const untoe = (c) => {
  const low = min(c.x, min(c.y, c.z)).max(0).mul(toneMappingExposure)
  return c.add(select(low.lessThan(0.04), low.mul(0.16).sqrt().sub(low), float(0.04)).div(toneMappingExposure))
}
// The floor's grain, drawn on the output: TAAU would smooth detail this fine away. Each pixel finds where
// its ray meets the floor, with the camera's matrices before TAAU jitters them.
const clipToView = uniform(new THREE.Matrix4())
const viewToWorld = uniform(new THREE.Matrix4())
const rayEnd = clipToView.mul(vec4(screenUV.mul(vec2(2, -2)).add(vec2(-1, 1)), 1, 1))
const ray = viewToWorld.mul(vec4(rayEnd.xyz.div(rayEnd.w), 0)).xyz
const eye = viewToWorld.mul(vec4(0, 0, 0, 1)).xyz
const floorHit = eye.add(ray.mul(eye.y.div(ray.y.negate())))
const onFloor = ray.y.lessThan(0).and(abs(floorHit.x).lessThan(halfWidthNode)).and(floorHit.z.greaterThan(-END))
// Grain: specks 4 mm across and 10 mm along at their finest, doubling by octaves down the floor so they stay about
// two pixels wide, adjacent octaves blended as a mipmap's levels are. Smooth noise, never finer than the pixels:
// it slides with the floor as the camera moves instead of sparkling.
const specksPerPixel = max(fwidth(floorHit.x).div(0.004), fwidth(floorHit.z).div(0.01))
const octave = log2(specksPerPixel.mul(2)).max(0)
const grainAt = (level) => mx_noise_float(vec3(floorHit.xz.mul(vec2(250, 100)).div(exp2(level)), level.mul(7.31)))
const speck = mix(grainAt(floor(octave)), grainAt(floor(octave).add(1)), fract(octave)).mul(0.45)
// The last metres before the end wall fall into its shadow.
const endShadow = mix(0.15, 1, smoothstep(0, 6, floorHit.z.add(END)))
const floorDetail = select(onFloor, speck.add(1).mul(endShadow), float(1))
// A tight glow with a faint wide tail, in the gas's colour from whatever is brighter than white in red, so the
// whitened cores still glow orange. It reads TAAU's output at half the output's resolution, not the scene's: the
// tight kernel stays a few pixels wide.
const BLOOM_MIPS = [1, 0.2, 0.06, 0.03, 0.02].map((weight) => new THREE.Vector3(weight, weight, weight))
// The piece's tubes outshine the gas's whitened cores in green or blue: they glow in their own colour.
const gasGlow = ({ input, threshold, smoothWidth }) => {
  const c = input.rgb
  // the most green and blue the gas's whitening leaves at this red; any more is the piece's own colour
  const green = mix(c.x.mul(0.08), c.x.mul(0.9), smoothstep(0.9, 2, c.x))
  const blue = mix(c.x.mul(0.008), c.x.mul(0.15).add(0.3), smoothstep(1.6, 3.2, c.x))
  const over = max(c.y.sub(green), c.z.sub(blue)).div(c.x.max(0.1))
  const peak = max(c.x, max(c.y, c.z))
  const own = smoothstep(0.05, 0.15, over)
  const glow = mix(color(GAS).mul(c.x).mul(smoothstep(threshold, threshold.add(smoothWidth), c.x)), c.mul(smoothstep(threshold, threshold.add(smoothWidth), peak)), own)
  return vec4(glow, 1)
}
const pipeline = new THREE.RenderPipeline(renderer)
pipeline.outputColorTransform = false
let resolved = null
let bloomNode = null
// A new TAAU each time, as it reads one input for good. Building it rebuilds the composite, which takes the blur
// switch then. The bloom follows TAAU's output.
function setOutput() {
  // Back in the output graph after frames without it, or rebuilt, the reflections' history is stale.
  if (params.reflections) reflections.resetHistory()
  resolved?.dispose()
  resolved = taau(params.reflections ? reflected : unreflected, sceneDepth, sceneVelocity, camera)
  const resolvedColor = resolved.getTextureNode()
  bloomNode ??= bloom(resolvedColor, {
    strength: 0.2,
    radius: 0,
    threshold: 1,
    smoothWidth: 1,
    bloomTintColors: BLOOM_MIPS,
    highPassFn: gasGlow,
  })
  bloomNode.inputNode = resolvedColor
  pipeline.outputNode = renderOutput(vec4(untoe(paleCyan(resolvedColor.rgb.mul(floorDetail).add(bloomNode.rgb))), 1))
  pipeline.needsUpdate = true
}
setOutput()

// The geometry rebuilt round a new width; the painted light and the floor follow its uniform, so no shader rebuilds.
function setWidth(width) {
  halfWidth = width / 2
  halfWidthNode.value = halfWidth
  const builds = [
    [walls, corridorGeometry],
    [endWall, endWallGeometry],
    [floorMesh, floorGeometry],
    [neonMesh, neonGeometry],
  ]
  placePiece()
  for (const [mesh, build] of [...builds, ...pieceMeshes]) {
    mesh.geometry.dispose()
    mesh.geometry = build()
  }
  reflections.resetHistory()
}

const gui = new GUI({ title: 'Neon Hallway' })
if (window.innerWidth < 720) gui.close()
// Debug shows the GUI and stats-gl, and orbits and zooms freely; outside it the camera follows the mouse or the tilt.
// GPU timestamps only while the stats show.
function setDebug(enabled) {
  params.debug = enabled
  gui.show(enabled)
  stats.dom.style.display = enabled ? '' : 'none'
  controls.enabled = enabled
  gpuTimer.enabled = canTimestamp && enabled
}
const debugController = gui.add(params, 'debug').name('Debug (P)').onChange(setDebug)
// Captured ahead of lil-gui's controls, which keep key events from going past them. Text fields keep their keys.
addEventListener(
  'keydown',
  (e) => {
    if (e.target.matches?.('input[type=text], input[type=number], textarea')) return
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || e.code !== 'KeyP') return
    setDebug(!params.debug)
    debugController.updateDisplay()
  },
  { capture: true },
)
gui.add(params, 'reflections').onChange(setOutput)
gui.add(params, 'grade').name('grade reflection').onChange((on) => (gradeAmount.value = on ? 1 : 0))
// from just wider than the ceiling's corners to wider than the portrait frame
gui.add(params, 'width', 1.2, 10, 0.01).name('corridor width (m)').onChange(setWidth)
gui.add(params, 'artSpeed', 0, 4, 0.01).name('art speed')
gui.add(flickerAmount, 'value', 0, 1, 0.01).name('art flicker')
gui.add(floorRoughness, 'value', 0, 0.6, 0.01).name('floor roughness')
gui.add(floorSpecular, 'value', 0, 4, 0.01).name('floor specular')
gui.add(reflectionSaturation, 'value', 0, 3, 0.01).name('reflection saturation')
gui.add(neonLevel, 'value', 0, 3, 0.01).name('neon')
gui.add(cyanLevel, 'value', 0, 3, 0.01).name('cyan')
gui.add(bloomNode.strength, 'value', 0, 2, 0.01).name('bloom strength')
gui.add(renderer, 'toneMappingExposure', 0.2, 3, 0.01).name('exposure')
// The blur is this page's subject: its folder stays open. The floor's roughness sets it; these shape it.
const blur = gui.addFolder('Blur')
blur.add(reflections.blurScale, 'value', 0, 4, 0.01).name('scale')
blur.add(reflections.blurShare, 'value', 0, 1, 0.01).name('receiver share')
blur.add(reflections, 'blurLevels', 2, 8, 1).name('levels')
blur.add(reflections.smear, 'value', 0, 4, 0.01).name('smear')
blur.add(reflections.smearTaps, 'value', 1, 8, 1).name('smear taps')
blur.add(reflections.smearMaxAspect, 'value', 1, 32, 0.1).name('max aspect')
setDebug(params.debug)

await loading.stage('Compiling shaders…')
const timer = new THREE.Timer()
timer.connect(document)
renderer.setAnimationLoop((time) => {
  timer.update(time)
  const delta = timer.getDelta()
  artTime.value += delta * params.artSpeed
  flickerTime.value += delta
  parallax.remove()
  controls.update()
  keepInside()
  parallax.apply(Math.min(delta, 1 / 15), !params.debug)
  camera.updateMatrixWorld()
  clipToView.value.copy(camera.projectionMatrixInverse)
  viewToWorld.value.copy(camera.matrixWorld)
  pipeline.render()
  if (!params.debug) return
  stats.update()
  if (gpuTimer.enabled) gpuTimer.update()
})
loading.done()
