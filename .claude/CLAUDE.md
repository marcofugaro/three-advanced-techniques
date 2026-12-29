# three-advanced-techniques

Advanced three.js WebGPU techniques, written in TSL and shipped as plain ES modules with no build step.

## Layout

- `three-advanced-techniques.js`: the package entry, re-exporting each technique's main module with `export * from`.
  It's what users import from (see Conventions). Of the `utils/` helpers it
  re-exports only those users need, each with a `.d.ts` (`rectAreaLTC`, `GPUTierDetector`). The other helpers are
  internal. Only `GPUTierDetector` has a docs page.
  `three-advanced-techniques.d.ts` re-exports the main modules' types the same way.
- `rendering/<technique>/`: one folder per rendering technique (ambient-occlusion, area-light, bloom,
  environment-lighting, motion-blur, precomputed-lighting, screen-space-reflections, taau), with a README on why it's
  fast. The main module is named after the technique, e.g. `BloomNode.js`; a folder can hold several
  (`precomputed-lighting/PrecomputedRadiosity.js`, `SelfShadowVisibilityMasks.js`). A worker sits beside the module
  that runs it, named after it (`precomputed-lighting/PrecomputedRadiosity.worker.js`,
  `precomputed-lighting/utils/SurfaceDiffusion.worker.js`).
  - `rendering/<technique>/utils/`: the technique's helpers, imported by its main module
    (`motion-blur/utils/CameraVelocity.js`).
- `simulations/<technique>/`: one folder per GPU simulation (noodles, reaction-diffusion), with a README explaining its
  techniques.
  - `simulations/<technique>/utils/`: the simulation's helpers, imported by its main module.
- `scripts/`: the repo's Node scripts (`generate-screenshots.js`, `generate-docs.js`), run through `npm run`, not
  shipped.
- `utils/`: the examples' `loading.js` (the `<loading-screen>` every page that downloads assets shows), not shipped,
  and `GPUTierDetector.js`, shipped. `compileQuad.js`, shipped, is the rendering techniques' shared
  helper: a helper more than one technique imports lives here, not in each technique's `utils/`. `ControlPanel.js`, not
  shipped, is the demos' control panel.
- Every demo with a GUI shows a `ControlPanel` (`utils/ControlPanel.js`, styled like the website's example card) of at
  most 10 of its lil-gui controls, which the user picks per demo: ask before adding or removing one. lil-gui stays
  hidden behind P. The Lab pages add theirs to `lab.panel`. Neon Hallway and Discobulus have
  no panel: their P debug mode shows lil-gui.
- Every demo page writes its import map inline, mapping only the packages its modules import.
- `examples/`: demos, each one HTML file and one JS file (`worm-monster.html` and `worm-monster.js`).
  - `examples/utils/`: the examples' helpers, not shipped in the package (`BodyField.js`, `FieldAttractor.js`).
  - `examples/models/`: glTF assets. Rigged, animated models go in `skinning/`.
  - `examples/screenshots/`: the examples' screenshots for the README. A technique's demo keeps its screenshot beside
    it, named after the demo's page (`rendering/bloom/index.webp`, `simulations/noodles/worms.webp`). `npm run screenshots`
    captures them all.
- `website/`: the examples gallery and docs site, plain ES modules with real slash paths (`examples/bloom/`,
  `docs/BloomNode/`, members as fragments: `docs/BloomNode/#BloomNodeOptions.strength`), never hash routes, every URL
  relative except links to repo files, which start at the server's root (`/rendering/bloom/`): the server's root is
  the repo's, on the dev server and on the deployed site. Not shipped. `website/examples.js` lists the demos by hand: add a new demo there too. `npm run docs`
  (`scripts/generate-docs.js`) generates `website/data/docs.json` from the main modules' `.d.ts` files and the READMEs,
  and one page per route (`website/{examples,docs}/<id>/index.html`, copies of `website/index.html`). Those files are
  gitignored and the deploy generates its own: run it once after cloning, rerun it after changing a `.d.ts`, a README,
  the demos, `website/index.html` or `website/quickstart.md` (the docs home's quickstart) to see the change locally,
  and never edit the generated files by hand. It fills in each route's Open Graph tags, whose URLs are absolute.
  Only the website has them, never the demo pages.

## Conventions

- IMPORTANT: Please make the comments you write concise and timeless.
- IMPORTANT: Write the text users read (the website's cards, the READMEs, the docs' comments in `.d.ts` files, GUI
  labels) in plain words a three.js user without a graphics background can follow: what it looks like or what it buys
  first, how it works after. Leave graphics jargon out where the sentence works without it (cube faces, mip levels,
  PMREM, texels, σ, bands), or explain it where it first appears. Technique and module names stay as they are.
- Support only the WebGPU backend: no WebGL fallbacks.
- IMPORTANT: Never tell users to import a subpath (`three-advanced-techniques/...`), anywhere: READMEs, docs, website,
  `.d.ts` files, usage snippets, release notes or chat. Every import a user writes is from `'three-advanced-techniques'`,
  even where `exports` in `package.json` allows a path. If users need something the entry doesn't export, export it there
  first; otherwise it's internal: don't mention it to them. The one exception is the quickstart's "Import one module"
  (`website/quickstart.md`), for browsers without a bundler: there the entry would load every module, so keep it.
- Each module opens with a short usage snippet. An internal helper's imports it relatively (`'./PrefixScan.js'`).
- IMPORTANT: Always keep the main `README.md` up to date, in the same change: a technique or simulation that is added,
  renamed or removed gets its tile there (screenshot, name, link to its README), and its Usage section must still hold.
- IMPORTANT: Each main module (one the package entry re-exports) has a `.d.ts` beside it that declares only its
  public, user-facing API: its exports, constructor options, and the members users read, set or call. Leave out
  internals: `#private` and `_` members, Node lifecycle overrides (`setup`, `updateBefore`, a `setSize` the node calls
  itself) and members the three.js base class already types. When you create or change a main module, update its
  `.d.ts` in the same change, and re-export a new one from `three-advanced-techniques.d.ts`. `utils/` helpers get no
  `.d.ts`, unless the entry exports them.
- IMPORTANT: A rendering node's constructor and factory take the inputs it can't run without (its nodes and camera)
  as arguments, and every other option in one trailing object: `xeGTAO(depth, camera, { normalNode, radius: 0.5 })`.
  Each option is also a property of the same name that can be changed afterwards (`occlusion.radius = 0.3`): a
  uniform-backed setting's getter returns its uniform and its setter takes a number; an option baked into the node's
  shaders or targets rebuilds them on the next frame, and its doc says when the output graph must rebuild too.
- Examples tone-map with AgX (`THREE.AgXToneMapping`) or three's Neutral (`THREE.NeutralToneMapping`), always: no picker in the GUI. It depends on the scene.
- IMPORTANT: The rendering demos (`rendering/<technique>/index.html`) show `utils/loading.js`'s `<loading-screen>` while
  they load: each download through `loading.track()`, which reads "Loading models…", and an awaited
  `loading.stage('Compiling shaders…')` (or another stage) before work that blocks the page. They anti-alias with TAAU
  (`rendering/taau/TAAUNode.js`), never TRAA, FXAA or MSAA.
- IMPORTANT: Every demo upscales with TAAU as worm-monster's desktop tier does: the scene renders at `renderPixelRatio`
  (1 px per CSS pixel, no GUI control), and TAAU upscales it to the output's
  pixel ratio, fixed at `MAX_PIXEL_RATIO` (2), not a param. Every pass that renders the scene, and every composite that reads it before TAAU, follows the
  scene's scale (`setResolutionScale(sceneScale())`); XeGTAO runs at half of it. See
  `rendering/screen-space-reflections/index.html` (`setSampling`).
- `npm run dev` serves the repo root with `serve` on port 5174.
- GitHub Pages hosts the site at `https://three-advanced-techniques.com/`, deployed by `.github/workflows/pages.yml` on
  every push to `main`: the website at the root, and every other file of the repo at its own path beside it, so each
  demo runs at its path there (`rendering/bloom/`, `examples/worm-monster.html`). A website file replaces a repo file
  at the same path.
