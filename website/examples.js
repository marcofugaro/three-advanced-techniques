// The examples the site shows, by category, in gallery order:
//
//   import { EXAMPLE_CATEGORIES } from './examples.js'
//   EXAMPLE_CATEGORIES[1].examples[2] // { id: 'bloom', title: 'Bloom', page: 'rendering/bloom/index.html', … }
//
// `page` and `screenshot` are relative to the repo root; `technique` is the docs' technique id, null for a showcase.

export const EXAMPLE_CATEGORIES = [
  {
    id: 'showcase',
    title: 'Showcase',
    description: 'Complete scenes that put several techniques together.',
    examples: [
      {
        id: 'worm-monster',
        title: 'Worm Monster',
        page: 'examples/worm-monster.html',
        screenshot: 'examples/screenshots/worm-monster.webp',
        technique: null,
        description:
          'A man made of about a hundred simulated worms crawls across a restroom floor, heaves up into a body and walks at you while you swing a baseball bat.',
      },
      {
        id: 'discobulus-reaction-diffusion',
        title: 'Discobolus',
        page: 'examples/discobulus-reaction-diffusion.html',
        screenshot: 'examples/screenshots/discobulus-reaction-diffusion.webp',
        technique: null,
        description:
          "Myron's discus thrower in white marble on a turntable under two rect lights, with gold growing over it by reaction diffusion.",
      },
      {
        id: 'neon-hallway',
        title: 'Neon Hallway',
        page: 'examples/neon-hallway.html',
        screenshot: 'examples/screenshots/neon-hallway.webp',
        technique: null,
        description:
          'A corridor of orange neon arches over a glossy floor, its reflections blurred like brushed metal, with a neon smiley grinning on the far wall.',
      },
      {
        id: 'living-sculpture',
        title: 'Living Sculpture',
        page: 'examples/living-sculpture.html',
        screenshot: 'examples/screenshots/living-sculpture.webp',
        technique: null,
        description:
          'A cloud of satin balls floating and slowly changing shape at the end of a long, dark room, in a low sun through tall windows.',
      },
    ],
  },
  {
    id: 'rendering',
    title: 'Rendering',
    description: 'Post-processing, lighting and good-looking nodes for WebGPURenderer.',
    examples: [
      {
        id: 'ambient-occlusion',
        title: 'Ambient Occlusion',
        page: 'rendering/ambient-occlusion/index.html',
        screenshot: 'rendering/ambient-occlusion/index.webp',
        technique: 'ambient-occlusion',
        description:
          "XeGTAO's ground-truth ambient occlusion made cheap: half resolution, 2 directions a pixel, and the denoise and frame blending in one pass.",
      },
      {
        id: 'area-light',
        title: 'Area Light',
        page: 'rendering/area-light/index.html',
        screenshot: 'rendering/area-light/index.webp',
        technique: 'area-light',
        description:
          'Accurate ray-traced soft shadows for RectAreaLight, a faster drop-in replacement for RectAreaLight, and wrap lighting that reaches further round the object to give it a softer shading look.',
      },
      {
        id: 'bloom',
        title: 'Bloom',
        page: 'rendering/bloom/index.html',
        screenshot: 'rendering/bloom/index.webp',
        technique: 'bloom',
        description: "The Unreal Bloom's mip-chain glow in 8 passes instead of 12.",
      },
      {
        id: 'environment-lighting',
        title: 'Environment Lighting',
        page: 'rendering/environment-lighting/index.html',
        screenshot: 'rendering/environment-lighting/index.webp',
        technique: 'environment-lighting',
        description:
          'Image-based lighting that keeps up with a changing environment, its reflections re-rendered a little each frame so they update without stutter.',
      },
      {
        id: 'motion-blur',
        title: 'Motion Blur',
        page: 'rendering/motion-blur/index.html',
        screenshot: 'rendering/motion-blur/index.webp',
        technique: 'motion-blur',
        description:
          "Object and camera motion blur with smooth streaks that reach past a moving object's outline, with no stepped copies and no smearing between near and far objects.",
      },
      {
        id: 'precomputed-lighting',
        title: 'Precomputed Lighting',
        page: 'rendering/precomputed-lighting/index.html',
        screenshot: 'rendering/precomputed-lighting/index.webp',
        technique: 'precomputed-lighting',
        description:
          'Self-shadows, bounce light and contact shadows baked once and shaded live as the lights or subject move in any direction.',
      },
      {
        id: 'screen-space-reflections',
        title: 'Screen-Space Reflections',
        page: 'rendering/screen-space-reflections/index.html',
        screenshot: 'rendering/screen-space-reflections/index.webp',
        technique: 'screen-space-reflections',
        description:
          "Cheap reflections of what's on screen, found by Newton's method on the depth buffer instead of a ray march.",
      },
      {
        id: 'taau',
        title: 'TAAU',
        page: 'rendering/taau/index.html',
        screenshot: 'rendering/taau/index.webp',
        technique: 'taau',
        description:
          'Temporal anti-aliasing upscaling that allows to render at a lower resolution with comparable results to native MSAA.',
      },
    ],
  },
  {
    id: 'simulations',
    title: 'Simulations',
    description: 'Compute shader simulations in TSL that run entirely on the GPU.',
    examples: [
      {
        id: 'noodles',
        title: 'Noodles',
        page: 'simulations/noodles/index.html',
        screenshot: 'simulations/noodles/index.webp',
        technique: 'noodles',
        description:
          'Strands simulated as chains of particles with position-based dynamics. The whole length of a strand is solved at once, and a grid limits collision checks to nearby segments.',
      },
      {
        id: 'worms',
        title: 'Worms',
        page: 'simulations/noodles/worms.html',
        screenshot: 'simulations/noodles/worms.webp',
        technique: 'noodles',
        description:
          'Noodles with muscles, which crawl by bending and squeezing their bodies in waves. The muscles are solved in the same pass as the noodle physics, and steering runs only once per frame.',
      },
      {
        id: 'grains',
        title: 'Grains',
        page: 'simulations/grains/index.html',
        screenshot: 'simulations/grains/index.webp',
        technique: 'grains',
        description:
          'Sand simulated as spheres with position-based dynamics, pulled together when wet. Grains are sorted by position every step, so each one only checks the few around it.',
      },
      {
        id: 'reaction-diffusion',
        title: 'Reaction Diffusion',
        page: 'simulations/reaction-diffusion/index.html',
        screenshot: 'simulations/reaction-diffusion/index.webp',
        technique: 'reaction-diffusion',
        description:
          'Gray-Scott reaction-diffusion, two chemicals that spread and react over the surface of any mesh. Only the areas where the pattern is still changing are updated.',
      },
    ],
  },
]
