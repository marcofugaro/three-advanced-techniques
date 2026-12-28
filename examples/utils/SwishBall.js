// The pointer's reach into a sculpture, drawn over the page for debugging: a ball as wide as the swish reaches at the
// sculpture's depth, with the speed it pushes the spheres to. Green while it pushes, orange while the press turns the
// camera instead, white at rest.
//
//   const ball = new SwishBall()
//   ball.show(debug)
//   // every frame, after sculpture.update()
//   ball.update({ camera, pointer: ndc, inside, turning, sculpture, middle: controls.target })

import { Raycaster, Vector3 } from 'three/webgpu'

const raycaster = new Raycaster()
const nearest = new Vector3()

export class SwishBall {
  #element = document.createElement('div')
  #label = document.createElement('span')
  #shown = false

  constructor() {
    this.#element.style.cssText =
      'position:fixed;left:0;top:0;box-sizing:border-box;border:2px solid;border-radius:50%;pointer-events:none;' +
      'display:none;z-index:10'
    this.#label.style.cssText =
      'position:absolute;top:100%;left:50%;transform:translateX(-50%);margin-top:6px;padding:3px 5px;border-radius:3px;' +
      'background:#000a;font:11px/1 ui-monospace,monospace;white-space:nowrap'
    this.#element.append(this.#label)
    document.body.append(this.#element)
  }

  show(shown) {
    this.#shown = shown
    if (!shown) this.#element.style.display = 'none'
  }

  /**
   * @param {object} state
   * @param {PerspectiveCamera} state.camera
   * @param {Vector2} state.pointer - In normalized device coordinates.
   * @param {boolean} state.inside - Whether the pointer is over the page.
   * @param {boolean} state.turning - Whether a press is turning the camera.
   * @param {object} state.sculpture - With `swishRadius` and `swishSpeed(distance)`.
   * @param {Vector3} state.middle - The sculpture's middle: the ball is drawn at its depth.
   */
  update({ camera, pointer, inside, turning, sculpture, middle }) {
    if (!this.#shown) return
    const { style } = this.#element
    style.display = inside ? '' : 'none'
    if (!inside) return
    raycaster.setFromCamera(pointer, camera)
    const { ray } = raycaster
    const distance = ray.closestPointToPoint(middle, nearest).distanceTo(ray.origin)
    const depth = -nearest.applyMatrix4(camera.matrixWorldInverse).z
    const size = (sculpture.swishRadius * camera.projectionMatrix.elements[5] * window.innerHeight) / depth
    const speed = sculpture.swishSpeed(distance)
    const [x, y] = [((pointer.x + 1) / 2) * window.innerWidth, ((1 - pointer.y) / 2) * window.innerHeight]
    style.width = style.height = `${size}px`
    style.transform = `translate(${x - size / 2}px, ${y - size / 2}px)`
    style.color = turning ? '#ff9a3c' : speed > 0 ? '#4dff88' : '#ffffff'
    this.#label.textContent = turning ? 'orbit' : `${speed.toFixed(1)} m/s`
  }
}
