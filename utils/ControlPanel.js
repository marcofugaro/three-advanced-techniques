// The demos' control panel: a few of a demo's lil-gui controls, frosted like the website's example card. lil-gui keeps
// every setting and stays hidden: P swaps the panel for it and back.
//
//   const gui = new GUI({ title: 'Bloom' })
//   gui.add(bloomNode.strength, 'value', 0, 3, 0.01).name('strength')
//   gui.add(params, 'scene', ['Street', 'Studio'])
//
//   const panel = new ControlPanel(gui)                   // hides lil-gui; P shows it in the panel's place
//   panel.add(bloomNode.strength, 'value')                 // the lil-gui control of that object and property: its label,
//                                                          // range, step, options and callbacks
//   panel.add(params, 'speed', { label: 'Pendulum speed' })
//   panel.title('Scene')                                   // a heading over the controls after it
//   panel.add(params, 'scene')
//   panel.separator()                                      // a line between the controls before and after it
//
// A ranged number gets a slider, a boolean a checkbox, options a picker (segments when they're few and short, a menu
// otherwise), a color a swatch and a function a button. Each row follows its lil-gui control: its value, show() and
// hide(), enable() and disable(). Pages that set a value without lil-gui call panel.update().

const ACCENT = '#ffd23f'

const STYLE = `
.control-panel {
  --accent: ${ACCENT};
  --text: #f2f2f2;
  --muted: rgba(255, 255, 255, 0.72);
  --faint: rgba(255, 255, 255, 0.5);
  --line: rgba(255, 255, 255, 0.1);
  --well: rgba(255, 255, 255, 0.1);
  --well-hover: rgba(255, 255, 255, 0.2);
  position: fixed;
  top: 16px;
  right: 16px;
  z-index: 10001; /* over stats-gl, at 10000 */
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  width: min(272px, calc(100% - 32px));
  max-height: calc(100% - 32px);
  border-radius: 14px;
  background: rgba(10, 10, 10, 0.5);
  -webkit-backdrop-filter: blur(20px) saturate(1.3);
  backdrop-filter: blur(20px) saturate(1.3);
  color: var(--text);
  font: 13px/1.4 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
  user-select: none;
  -webkit-user-select: none;
  -webkit-tap-highlight-color: transparent;
}
.control-panel[hidden] {
  display: none;
}
.control-panel *,
.control-panel *::before,
.control-panel *::after {
  box-sizing: border-box;
}
.control-panel :focus-visible {
  outline: 2px solid #ffe27a;
  outline-offset: 2px;
}

.cp-head {
  display: flex;
  flex: none;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  width: 100%;
  padding: 14px 16px;
  border: 0;
  border-radius: 14px;
  background: none;
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
  touch-action: manipulation;
}
.cp-title {
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.02em;
}
.cp-chevron {
  flex: none;
  width: 16px;
  height: 16px;
  color: var(--faint);
  transition: rotate 0.2s, color 0.15s;
}
.control-panel:not(.is-open) .cp-chevron {
  rotate: -90deg;
}

.cp-body {
  display: grid;
  grid-auto-rows: max-content; /* a panel taller than the window scrolls, its rows kept whole */
  gap: 14px;
  padding: 0 16px 16px;
  overflow-y: auto;
  overscroll-behavior: contain;
  scrollbar-width: thin;
  scrollbar-color: rgba(255, 255, 255, 0.2) transparent;
}
.control-panel:not(.is-open) .cp-body {
  display: none;
}

.cp-section {
  margin: 4px 0 -4px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
  color: var(--faint);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.07em;
  line-height: 1.2;
  text-transform: uppercase;
}
.cp-section:first-child {
  margin-top: 0;
  padding-top: 0;
  border-top: 0;
}
.cp-separator {
  width: 100%;
  margin: 0;
  padding: 0;
  border: 0;
  border-top: 1px solid var(--line);
}

.cp-folder {
  display: grid;
  gap: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
}
.cp-folder-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0;
  border: 0;
  background: none;
  color: var(--faint);
  font: inherit;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-align: left;
  text-transform: uppercase;
  cursor: pointer;
  touch-action: manipulation;
}
.cp-folder-head[aria-expanded='false'] .cp-chevron {
  rotate: -90deg;
}
.cp-folder-body {
  display: grid;
  gap: 14px;
}
.cp-folder-body[hidden] {
  display: none;
}

.cp-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  column-gap: 12px;
  row-gap: 6px;
  min-height: 20px;
}
.cp-row[hidden] {
  display: none;
}
.cp-row.is-disabled {
  opacity: 0.4;
  pointer-events: none;
}
.cp-label {
  min-width: 0;
  overflow-wrap: anywhere;
  color: var(--muted);
}
.cp-wide {
  grid-column: 1 / -1;
}

/* Slider */
.cp-value {
  width: 7ch;
  margin: -2px -4px -2px 0;
  padding: 2px 4px;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--text);
  font: inherit;
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  text-align: right;
  cursor: text;
  user-select: text;
  -webkit-user-select: text;
}
.cp-value:hover,
.cp-value:focus {
  background: var(--well);
}
.cp-value:focus {
  outline: none;
}
.cp-range {
  --thumb: 14px;
  --p: 0;
  -webkit-appearance: none;
  appearance: none;
  display: block;
  width: 100%;
  height: 18px;
  margin: 0;
  background: none;
  cursor: ew-resize;
  touch-action: pan-y;
}
.cp-range::-webkit-slider-runnable-track {
  height: 4px;
  border-radius: 2px;
  background: linear-gradient(to right, var(--accent) calc(var(--thumb) / 2 + (100% - var(--thumb)) * var(--p)), rgba(255, 255, 255, 0.16) 0);
}
.cp-range::-moz-range-track {
  height: 4px;
  border-radius: 2px;
  background: linear-gradient(to right, var(--accent) calc(var(--thumb) / 2 + (100% - var(--thumb)) * var(--p)), rgba(255, 255, 255, 0.16) 0);
}
.cp-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: var(--thumb);
  height: var(--thumb);
  margin-top: calc(2px - var(--thumb) / 2);
  border: 0;
  border-radius: 50%;
  background: #fff;
  cursor: ew-resize;
  transition: scale 0.15s;
}
.cp-range::-moz-range-thumb {
  width: var(--thumb);
  height: var(--thumb);
  border: 0;
  border-radius: 50%;
  background: #fff;
  cursor: ew-resize;
  transition: scale 0.15s;
}
.cp-range:active::-webkit-slider-thumb {
  scale: 1.2;
}
.cp-range:active::-moz-range-thumb {
  scale: 1.2;
}
.cp-range:focus-visible {
  outline-offset: 4px;
}

/* Checkbox */
.cp-boolean {
  cursor: pointer;
}
.cp-check {
  -webkit-appearance: none;
  appearance: none;
  display: grid;
  place-content: center;
  width: 18px;
  height: 18px;
  margin: 0;
  border: 1.5px solid rgba(255, 255, 255, 0.4);
  border-radius: 5px;
  background: none;
  cursor: pointer;
  transition: background-color 0.15s, border-color 0.15s;
}
.cp-check::after {
  content: '';
  width: 10px;
  height: 10px;
  background: #0a0a0a;
  clip-path: polygon(14% 44%, 0 59%, 40% 97%, 100% 23%, 86% 9%, 39% 69%);
  scale: 0;
  transition: scale 0.15s;
}
.cp-check:checked {
  border-color: var(--accent);
  background: var(--accent);
}
.cp-check:checked::after {
  scale: 1;
}

/* Picker: segments */
.cp-segments {
  display: flex;
  gap: 2px;
  padding: 2px;
  border-radius: 8px;
  background: var(--well);
}
.cp-segment {
  flex: 1 1 0;
  min-width: 0;
  padding: 5px 6px;
  border: 0;
  border-radius: 6px;
  background: none;
  color: var(--muted);
  font: inherit;
  font-size: 12.5px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  cursor: pointer;
  touch-action: manipulation;
}
/* Picks switch at once: cross-fading both segments' colours blinks their labels out midway */
.cp-segment[aria-checked='true'] {
  background: var(--accent);
  color: #0a0a0a;
  font-weight: 600;
}

/* Picker: menu */
/* Short of room, a menu beside its label cuts its own text, never the label's */
.cp-option {
  grid-template-columns: auto minmax(0, auto);
  justify-content: space-between;
}
.cp-select {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  width: 100%;
  padding: 6px 8px 6px 10px;
  border: 0;
  border-radius: 8px;
  background: var(--well);
  color: var(--text);
  font: inherit;
  font-size: 12.5px;
  font-weight: 500;
  text-align: left;
  cursor: pointer;
  touch-action: manipulation;
  transition: background-color 0.15s;
}
.cp-select span {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.cp-select .cp-chevron {
  width: 14px;
  height: 14px;
}
.cp-menu {
  position: fixed;
  inset: auto;
  margin: 0;
  padding: 4px;
  max-height: min(320px, calc(100vh - 16px));
  overflow-y: auto;
  border: 0;
  border-radius: 10px;
  background: rgba(20, 20, 20, 0.86);
  -webkit-backdrop-filter: blur(20px) saturate(1.3);
  backdrop-filter: blur(20px) saturate(1.3);
  color: var(--text);
  font: 12.5px/1.4 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  scrollbar-width: thin;
  scrollbar-color: rgba(255, 255, 255, 0.2) transparent;
}
.cp-menu:not(:popover-open) {
  display: none;
}
/* The picked option's check hangs left of its text, which lines up with the button's when the menu opens */
.cp-option-item {
  position: relative;
  display: block;
  width: 100%;
  padding: 6px 14px 6px 28px;
  border: 0;
  border-radius: 6px;
  background: none;
  color: var(--muted);
  font: inherit;
  font-weight: 500;
  text-align: left;
  white-space: nowrap;
  cursor: pointer;
}
.cp-option-item:focus {
  outline: none;
  background: var(--well);
  color: var(--text);
}
.cp-option-item[aria-selected='true'] {
  color: var(--text);
}
.cp-option-item[aria-selected='true']::before {
  content: '';
  position: absolute;
  top: 50%;
  left: 10px;
  width: 10px;
  height: 10px;
  margin-top: -5px;
  background: var(--accent);
  clip-path: polygon(14% 44%, 0 59%, 40% 97%, 100% 23%, 86% 9%, 39% 69%);
}

/* Color */
.cp-color {
  cursor: pointer;
}
.cp-swatch {
  position: relative;
  width: 36px;
  height: 20px;
  border-radius: 6px;
  background: var(--color, #000);
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.2);
}
.cp-swatch input {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  opacity: 0;
  cursor: pointer;
}

/* Buttons */
.cp-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.cp-button {
  flex: 1 1 auto;
  padding: 7px 12px;
  border: 0;
  border-radius: 8px;
  background: var(--well);
  color: var(--text);
  font: inherit;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  touch-action: manipulation;
  transition: background-color 0.15s;
}
.cp-button:active {
  background: var(--well-hover);
}
.cp-button[hidden] {
  display: none;
}
.cp-button:disabled {
  opacity: 0.4;
  pointer-events: none;
}

@media (hover: hover) {
  .cp-head:hover .cp-chevron {
    color: var(--text);
  }
  .cp-segment:not([aria-checked='true']):hover {
    background: var(--well);
    color: var(--text);
  }
  .cp-select:hover,
  .cp-select[aria-expanded='true'],
  .cp-button:hover {
    background: var(--well-hover);
  }
  .cp-select:hover .cp-chevron {
    color: var(--text);
  }
  .cp-check:not(:checked):hover,
  .cp-boolean:hover .cp-check:not(:checked) {
    border-color: rgba(255, 255, 255, 0.65);
  }
}

@media (pointer: coarse) {
  .cp-range {
    --thumb: 20px;
    height: 28px;
  }
  .cp-segment,
  .cp-select,
  .cp-button {
    padding-top: 8px;
    padding-bottom: 8px;
  }
  .cp-option-item {
    padding-top: 8px;
    padding-bottom: 8px;
  }
}

@media (max-width: 560px) {
  .control-panel {
    top: 12px;
    right: 12px;
    width: min(272px, calc(100% - 24px));
    max-height: calc(100% - 24px);
  }
}
`

const CHEVRON =
  '<svg class="cp-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>'

// Segments while the options fit one row, a menu past that
const SEGMENTS_MAX = 4
const SEGMENTS_MAX_CHARS = 26
// A menu sits beside its label while the label and the longest option fit one row, under it past that
const INLINE_MAX_CHARS = 30

let styled = false
let ids = 0

function addStyle() {
  if (styled) return
  styled = true
  const font = document.createElement('link')
  font.rel = 'stylesheet'
  font.href = 'https://fonts.googleapis.com/css2?family=Inter:wght@400..700&display=swap'
  const style = document.createElement('style')
  style.textContent = STYLE
  document.head.append(font, style)
}

function element(tag, className, props = {}) {
  const el = document.createElement(tag)
  if (className) el.className = className
  return Object.assign(el, props)
}

const typeOf = (controller) =>
  ['number', 'boolean', 'option', 'color', 'function', 'string'].find((type) =>
    controller.domElement.classList.contains(`lil-${type}`),
  )

const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1)

// Digits after the point that a step needs: 0.01 shows two, 1 none
function stepDigits(step) {
  if (!(step > 0) || Number.isInteger(step)) return 0
  return Math.min(4, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)))
}

export class ControlPanel {
  /**
   * @param {import('lil-gui').GUI} gui the demo's lil-gui, hidden from now on
   * @param {object} [options]
   * @param {string} [options.title] the panel's heading, the GUI's title by default
   * @param {string|null} [options.key='KeyP'] the key that swaps the panel and lil-gui, or null where the page does
   * @param {boolean} [options.open] whether the panel starts open: closed on narrow screens by default
   */
  constructor(gui, { title = gui.$title.textContent, key = 'KeyP', open = innerWidth >= 720 } = {}) {
    addStyle()
    this.gui = gui
    this.rows = []
    gui.hide()

    this.domElement = element('div', 'control-panel')
    this.domElement.setAttribute('role', 'region')
    this.domElement.setAttribute('aria-label', `${title} controls`)
    this.$head = element('button', 'cp-head', { type: 'button' })
    this.$head.innerHTML = `<span class="cp-title"></span>${CHEVRON}`
    this.$head.firstChild.textContent = title
    this.$body = element('div', 'cp-body')
    this.$body.id = `cp-body-${++ids}`
    this.$head.setAttribute('aria-controls', this.$body.id)
    this.$head.addEventListener('click', () => this.open(!this.isOpen))
    this.domElement.append(this.$head, this.$body)
    document.body.append(this.domElement)
    this.open(open)

    if (key) {
      // Captured ahead of the controls, which keep key events from going past them. Text fields keep their keys.
      addEventListener(
        'keydown',
        (event) => {
          if (event.code !== key || event.repeat || event.metaKey || event.ctrlKey || event.altKey) return
          if (event.target.matches?.('input[type=text], input[type=number], textarea, [contenteditable]')) return
          this.showGUI(gui._hidden)
        },
        { capture: true },
      )
    }
  }

  get isOpen() {
    return this.domElement.classList.contains('is-open')
  }

  /** Opens or closes the panel to its heading. */
  open(open = true) {
    this.domElement.classList.toggle('is-open', open)
    this.$head.setAttribute('aria-expanded', open)
    return this
  }

  /** Shows the panel, or hides it. */
  show(show = true) {
    this.domElement.hidden = !show
    return this
  }

  /** Shows lil-gui in the panel's place, or the panel back in lil-gui's. */
  showGUI(show = true) {
    this.gui.show(show)
    return this.show(!show)
  }

  /** A folder holding the controls added after it, up to the next heading or folder. */
  folder(text, { open = false } = {}) {
    const folder = element('div', 'cp-folder')
    const head = element('button', 'cp-folder-head', { type: 'button' })
    head.innerHTML = `<span></span>${CHEVRON}`
    head.firstChild.textContent = text
    const body = element('div', 'cp-folder-body')
    body.id = `cp-folder-${++ids}`
    head.setAttribute('aria-controls', body.id)
    const toggle = (show) => {
      body.hidden = !show
      head.setAttribute('aria-expanded', show)
    }
    head.addEventListener('click', () => toggle(body.hidden))
    toggle(open)
    folder.append(head, body)
    this.$body.append(folder)
    this.$folder = body
    return this
  }

  /** A heading over the controls added after it. */
  title(text) {
    this.$folder = null
    this.$body.append(element('div', 'cp-section', { textContent: text }))
    this.#layout()
    return this
  }

  /** A line between the controls before it and those added after it. */
  separator() {
    this.$folder = null
    this.$body.append(element('hr', 'cp-section cp-separator'))
    this.#layout()
    return this
  }

  /**
   * Adds the lil-gui control of `object[property]`, or a lil-gui controller itself.
   * @param {object} object
   * @param {string} [property]
   * @param {object|string} [options] the label alone, or:
   * @param {string} [options.label] the label, lil-gui's capitalized by default
   * @param {number} [options.min] a number's range and step, lil-gui's by default
   * @param {number} [options.max]
   * @param {number} [options.step]
   * @param {(value: number) => string} [options.format] how a number reads, to the step's digits by default
   * @param {'segments'|'menu'} [options.picker] how options show, by their count and length by default
   */
  add(object, property, options = {}) {
    if (typeof property === 'object') [property, options] = [undefined, property]
    if (typeof options === 'string') options = { label: options }
    const controller =
      property === undefined
        ? object
        : this.gui.controllersRecursive().find((c) => c.object === object && c.property === property)
    if (!controller) throw new Error(`ControlPanel: lil-gui has no control for "${property}"`)

    const type = typeOf(controller)
    const row =
      type === 'number'
        ? new NumberRow(controller, options)
        : type === 'boolean'
          ? new BooleanRow(controller, options)
          : type === 'option'
            ? new OptionRow(controller, options)
            : type === 'color'
              ? new ColorRow(controller, options)
              : type === 'function'
                ? new FunctionRow(controller, options)
                : null
    if (!row) throw new Error(`ControlPanel: lil-gui's ${type} controls have no row`)

    // Buttons in a row share it
    const target = this.$folder ?? this.$body
    const last = target.lastElementChild
    if (row instanceof FunctionRow && last?.classList.contains('cp-buttons')) last.append(row.el)
    else if (row instanceof FunctionRow) {
      const group = element('div', 'cp-row cp-buttons')
      group.append(row.el)
      target.append(group)
    } else target.append(row.el)
    this.rows.push(row)

    // The row follows lil-gui's display, name, visibility and enabled state
    const { updateDisplay, name, show, disable } = controller
    controller.updateDisplay = function () {
      updateDisplay.call(this)
      row.sync()
      return this
    }
    controller.name = (text) => {
      name.call(controller, text)
      row.rename()
      return controller
    }
    controller.show = (visible = true) => {
      show.call(controller, visible)
      this.#layout()
      return controller
    }
    controller.disable = (disabled = true) => {
      disable.call(controller, disabled)
      row.sync()
      return controller
    }
    row.sync()
    this.#layout()
    return this
  }

  /** Reads every row's value again, after the page set values without lil-gui. */
  update() {
    for (const row of this.rows) row.sync()
    return this
  }

  // Hides hidden controls' rows, and headings with no row showing under them.
  #layout() {
    for (const row of this.rows) row.el.hidden = row.controller._hidden
    for (const group of this.$body.querySelectorAll('.cp-buttons')) {
      group.hidden = [...group.children].every((button) => button.hidden)
    }
    let heading = null
    let shown = false
    for (const el of this.$body.children) {
      if (el.classList.contains('cp-section')) {
        if (heading) heading.hidden = !shown
        heading = el
        shown = false
      } else if (!el.hidden) shown = true
    }
    if (heading) heading.hidden = !shown
  }
}

class Row {
  constructor(controller, { label }) {
    this.controller = controller
    this.fixedLabel = label
    this.label = label ?? capitalize(controller._name)
    this.id = `cp-${++ids}`
  }

  // Follows lil-gui's name unless the panel gave the row its own
  rename() {
    if (this.fixedLabel !== undefined) return
    this.label = capitalize(this.controller._name)
    const label = this.el.querySelector('.cp-label')
    if (label) label.textContent = this.label
    else this.el.textContent = this.label
  }

  sync() {
    this.el.classList.toggle('is-disabled', this.controller._disabled)
  }

  set(value) {
    this.controller.setValue(value)
  }

  finish() {
    this.controller._callOnFinishChange()
  }
}

class NumberRow extends Row {
  constructor(controller, options) {
    super(controller, options)
    this.options = options
    this.format = options.format
    this.el = element('div', 'cp-row cp-number')
    this.$label = element('label', 'cp-label', { textContent: this.label, htmlFor: this.id })
    this.$value = element('input', 'cp-value', { type: 'text', inputMode: 'decimal', spellcheck: false })
    this.$value.setAttribute('aria-label', `${this.label}, typed`)
    this.el.append(this.$label, this.$value)

    if (this.#range().hasRange) {
      this.$range = element('input', 'cp-range cp-wide', { type: 'range', id: this.id })
      this.el.append(this.$range)
      this.$range.addEventListener('input', () => this.set(Number(this.$range.value)))
      this.$range.addEventListener('change', () => this.finish())
    } else {
      this.$value.id = this.id
    }

    // Typed values: Enter or leaving the field sets them, Escape puts the value back
    this.$value.addEventListener('focus', () => this.$value.select())
    this.$value.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') this.$value.blur()
      else if (event.key === 'Escape') {
        this.$value.value = this.#text()
        this.$value.blur()
      }
    })
    this.$value.addEventListener('change', () => {
      const value = parseFloat(this.$value.value)
      const { min, max } = this.#range()
      if (Number.isFinite(value)) {
        this.set(Math.min(Math.max(value, min ?? -Infinity), max ?? Infinity))
        this.finish()
      }
      this.sync()
    })
  }

  #range() {
    const c = this.controller
    const min = this.options.min ?? (c._hasMin ? c._min : undefined)
    const max = this.options.max ?? (c._hasMax ? c._max : undefined)
    const step = this.options.step ?? c._step
    return { min, max, step, hasRange: min !== undefined && max !== undefined }
  }

  #text() {
    const value = this.controller.getValue()
    return this.format ? this.format(value) : value.toFixed(this.controller._decimals ?? stepDigits(this.#range().step))
  }

  sync() {
    super.sync()
    const value = this.controller.getValue()
    const { min, max, step } = this.#range()
    if (document.activeElement !== this.$value) this.$value.value = this.#text()
    this.$value.disabled = this.controller._disabled
    if (this.$range) {
      Object.assign(this.$range, { min, max, step, disabled: this.controller._disabled })
      this.$range.value = value
      this.$range.style.setProperty('--p', Math.min(Math.max((value - min) / (max - min), 0), 1))
    }
  }
}

class BooleanRow extends Row {
  constructor(controller, options) {
    super(controller, options)
    this.el = element('label', 'cp-row cp-boolean')
    this.$check = element('input', 'cp-check', { type: 'checkbox' })
    this.el.append(element('span', 'cp-label', { textContent: this.label }), this.$check)
    this.$check.addEventListener('change', () => {
      this.set(this.$check.checked)
      this.finish()
    })
  }

  sync() {
    super.sync()
    this.$check.checked = this.controller.getValue()
    this.$check.disabled = this.controller._disabled
  }
}

class OptionRow extends Row {
  constructor(controller, options) {
    super(controller, options)
    this.picker = options.picker
    this.el = element('div', 'cp-row cp-option')
    this.$label = element('span', 'cp-label', { textContent: this.label, id: `${this.id}-label` })
    this.el.append(this.$label)
  }

  #build() {
    const names = this.controller._names.map((name) => capitalize(String(name)))
    this.names = this.controller._names
    this.$control?.remove()
    this.$menu?.remove()
    const fits = names.length <= SEGMENTS_MAX && names.join('').length <= SEGMENTS_MAX_CHARS
    this.segments = this.picker ? this.picker === 'segments' : fits

    if (this.segments) {
      this.$control = element('div', 'cp-segments cp-wide', { role: 'radiogroup' })
      this.$control.setAttribute('aria-labelledby', this.$label.id)
      this.$items = names.map((name, i) => {
        const item = element('button', 'cp-segment', { type: 'button', textContent: name, title: name })
        item.setAttribute('role', 'radio')
        item.addEventListener('click', () => this.#pick(i))
        return item
      })
      // Arrows move along the segments, as a radio group's do
      this.$control.addEventListener('keydown', (event) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key]
        if (!step) return
        event.preventDefault()
        const i = (this.#index() + step + names.length) % names.length
        this.#pick(i)
        this.$items[i].focus()
      })
      this.$control.append(...this.$items)
      this.el.append(this.$control)
      return
    }

    this.$control = element('button', 'cp-select', { type: 'button' })
    this.$control.innerHTML = `<span></span>${CHEVRON}`
    this.$control.setAttribute('aria-haspopup', 'listbox')
    this.$control.setAttribute('aria-labelledby', `${this.$label.id} ${this.id}-value`)
    this.$control.firstChild.id = `${this.id}-value`
    this.$menu = element('div', 'cp-menu', { role: 'listbox', popover: 'auto', id: `${this.id}-menu` })
    this.$menu.setAttribute('aria-labelledby', this.$label.id)
    this.$control.popoverTargetElement = this.$menu
    this.$items = names.map((name, i) => {
      const item = element('button', 'cp-option-item', { type: 'button', textContent: name, tabIndex: -1 })
      item.setAttribute('role', 'option')
      // The pointer moves the one highlight, the focus, as the arrow keys do
      item.addEventListener('pointermove', () => document.activeElement !== item && item.focus({ preventScroll: true }))
      item.addEventListener('click', () => {
        this.#pick(i)
        this.$menu.hidePopover()
        this.$control.focus()
      })
      return item
    })
    this.$menu.append(...this.$items)
    // Hidden until placed, so it never shows where it opened
    this.$menu.addEventListener('beforetoggle', (event) => {
      if (event.newState === 'open') this.$menu.style.visibility = 'hidden'
    })
    this.$menu.addEventListener('toggle', (event) => {
      const open = event.newState === 'open'
      this.$control.setAttribute('aria-expanded', open)
      if (!open) return
      const item = this.$items[Math.max(this.#index(), 0)]
      this.#place(item)
      this.$menu.style.visibility = ''
      item.focus({ preventScroll: true })
    })
    // The arrows open it too, as a native select's do
    this.$control.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
      event.preventDefault()
      this.$menu.showPopover()
    })
    this.$menu.addEventListener('keydown', (event) => {
      const at = this.$items.indexOf(document.activeElement)
      const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: this.$items.length - 1 }[event.key]
      if (to === undefined) return
      event.preventDefault()
      this.$items[Math.min(Math.max(to, 0), this.$items.length - 1)].focus()
    })
    this.el.append(this.$control, this.$menu)
    const longest = Math.max(...names.map((name) => name.length))
    this.$control.classList.toggle('cp-wide', this.label.length + longest > INLINE_MAX_CHARS)
  }

  // As a native menu opens: the picked option over the button, its text where the button's was. Where the window's
  // edge is in the way the menu shifts, and scrolls the option back to the button when it can.
  #place(item) {
    const menu = this.$menu
    const margin = 8
    menu.style.minWidth = ''
    const button = this.$control.getBoundingClientRect()
    const value = this.$control.firstChild.getBoundingClientRect()
    const box = menu.getBoundingClientRect()
    const inset = item.getBoundingClientRect().left - box.left + parseFloat(getComputedStyle(item).paddingLeft)

    const left = value.left - inset
    const width = Math.max(box.width, button.right - left) // covers the button to its right edge
    menu.style.minWidth = `${width}px`
    menu.style.left = `${Math.min(Math.max(left, margin), innerWidth - width - margin)}px`

    const aligned = button.top + button.height / 2 - (item.offsetTop + item.offsetHeight / 2)
    const top = Math.min(Math.max(aligned, margin), Math.max(margin, innerHeight - margin - box.height))
    menu.style.top = `${top}px`
    menu.scrollTop = top - aligned
  }

  #index() {
    return this.controller._values.indexOf(this.controller.getValue())
  }

  #pick(i) {
    this.set(this.controller._values[i])
    this.finish()
  }

  sync() {
    if (this.names !== this.controller._names) this.#build()
    super.sync()
    const index = this.#index()
    this.$items.forEach((item, i) => item.setAttribute(this.segments ? 'aria-checked' : 'aria-selected', i === index))
    if (this.segments) this.$items.forEach((item, i) => (item.tabIndex = i === Math.max(index, 0) ? 0 : -1))
    else this.$control.firstChild.textContent = capitalize(String(index === -1 ? this.controller.getValue() : this.controller._names[index]))
    for (const item of this.segments ? this.$items : [this.$control]) item.disabled = this.controller._disabled
  }
}

class ColorRow extends Row {
  constructor(controller, options) {
    super(controller, options)
    this.el = element('label', 'cp-row cp-color')
    this.$swatch = element('span', 'cp-swatch')
    this.$input = element('input', '', { type: 'color' })
    this.$swatch.append(this.$input)
    this.el.append(element('span', 'cp-label', { textContent: this.label }), this.$swatch)
    this.$input.addEventListener('input', () => this.controller._setValueFromHexString(this.$input.value))
    this.$input.addEventListener('change', () => this.finish())
  }

  sync() {
    super.sync()
    const hex = this.controller.save()
    this.$input.value = hex
    this.$input.disabled = this.controller._disabled
    this.$swatch.style.setProperty('--color', hex)
  }
}

// One button; the panel groups buttons added one after another in a row
class FunctionRow extends Row {
  constructor(controller, options) {
    super(controller, options)
    this.el = element('button', 'cp-button', { type: 'button', textContent: this.label })
    this.el.addEventListener('click', () => controller.$button.click())
  }

  sync() {
    this.el.disabled = this.controller._disabled
  }
}
