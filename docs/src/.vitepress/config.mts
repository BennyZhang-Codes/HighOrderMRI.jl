import { defineConfig } from 'vitepress'
import { existsSync, readFileSync } from 'node:fs'
import { mermaidPlugin } from './plugins/vitepress-mermaid/index.ts'
import { svgMath } from './plugins/svgMath.ts'

const icon = 'data:image/svg+xml,' + encodeURIComponent(
  readFileSync(new URL('./theme/HighOrderMRI.svg', import.meta.url), 'utf8'),
)
const siteUrl = 'https://bennyzhang-codes.github.io/HighOrderMRI.jl'
const docsVersion = process.env.DOCS_VERSION || 'dev'
const docsBase = process.env.DOCS_BASE || '/HighOrderMRI.jl/dev/'
const editRef = 'main'
const unifiedOperators = existsSync(new URL('../reference/highorderexplicitop.md', import.meta.url))
const jointPages = existsSync(new URL('../theory/joint-adaptive-low-rank.md', import.meta.url))
const coordinates = existsSync(new URL('../theory/coordinate-systems.md', import.meta.url))
const accelerated = existsSync(new URL('../guide/accelerated-nufft.md', import.meta.url))
const modelItems = [
  { text: 'Symbols & notation', link: '/theory/symbols' },
  { text: 'Encoding model', link: '/theory/encoding-model' },
  ...(coordinates ? [{ text: 'Coordinates & phase', link: '/theory/coordinate-systems' }] : []),
]
const preparationItems = [
  { text: 'Fields & synchronization', link: '/guide/field-preprocessing' },
  { text: 'Coil compression & whitening', link: '/guide/coil-compression' },
  { text: 'Sampling density', link: '/reference/sampling-density' },
]
const executionItems = [
  { text: 'Multi-GPU execution', link: '/guide/multi-gpu' },
  ...(accelerated ? [{ text: 'Accelerated NUFFT', link: '/guide/accelerated-nufft' }] : []),
  { text: 'Memory & performance', link: '/guide/performance' },
]
const lowRankItems = [
  { text: unifiedOperators ? 'LowRank model & Incremental Shared' : 'Shared low-rank', link: '/theory/low-rank' },
  ...(jointPages ? [{ text: unifiedOperators ? 'Direct Shared theory' : 'Joint adaptive low-rank', link: '/theory/joint-adaptive-low-rank' }] : []),
  ...(existsSync(new URL('../theory/weighted-cur.md', import.meta.url)) ? [{ text: 'Weighted CUR theory', link: '/theory/weighted-cur' }] : []),
]
// Frozen releases retain the API pages belonging to their own code snapshot.
const encodingItems = [
  ...(unifiedOperators ? [
    { text: 'HighOrderExplicitOp', link: '/reference/highorderexplicitop' },
    { text: 'Explicit Array options', link: '/reference/explicit-array' },
    { text: 'Explicit CUDA options', link: '/reference/explicit-cuda' },
  ] : [
    { text: 'HighOrderOp', link: '/reference/highorderop' },
    { text: 'HighOrderKernelOp', link: '/reference/highorderkernelop' },
  ]),
  { text: 'HighOrderLowRankOp', link: '/reference/highorderlowrankop' },
]
const explicitItems = [
  { text: 'Overview', link: '/guide/explicit' },
  { text: 'Array', link: '/guide/explicit-array' },
  { text: 'Direct kernel', link: '/guide/explicit-kernel' },
  { text: 'GEMM and phase-reuse', link: '/guide/explicit-gemm' },
]
const lowRankGuideItems = [
  { text: 'Method selection', link: '/guide/low-rank' },
  { text: 'Per-readout method', link: '/guide/per-readout' },
  { text: 'Incremental Shared', link: '/guide/incremental-shared' },
  { text: 'Direct Shared', link: '/guide/direct-shared' },
  { text: 'Direct Shared · Per-readout', link: '/guide/direct-shared-per-readout' },
  { text: 'Direct Shared · Global', link: '/guide/direct-shared-global' },
  ...(existsSync(new URL('../guide/weighted-cur.md', import.meta.url)) ? [{ text: 'Weighted CUR policy', link: '/guide/weighted-cur' }] : []),
]
// Keep hover text in sync with the numbered bibliography, including on archived pages.
const bibliography = new URL('../references.md', import.meta.url)
const citations = new Map<string, string>()
if (existsSync(bibliography)) {
  const entries = readFileSync(bibliography, 'utf8').matchAll(/<li id="(ref-\d+)">(.*?)<a /g)
  for (const [, id, text] of entries) citations.set(id, text.replace(/<[^>]+>/g, '').trim().replace(/;$/, '.'))
}
const apiMeta = JSON.parse(readFileSync(new URL('../../.generated/api/build-meta.json', import.meta.url), 'utf8'))
const candidatePreview = apiMeta.preview === true
const codeLabel = apiMeta.codeRef.slice(0, 7)
const versionItems = JSON.parse(process.env.DOCS_VERSION_ITEMS || JSON.stringify([{ text: 'dev', link: `${siteUrl}/dev/` }])).map(item => ({ ...item, target: '_self' }))
const versionLabel = docsVersion === 'stable' ? `stable · ${process.env.DOCS_RELEASE_VERSION}` : docsVersion
const frozenDocs = process.env.DOCS_DOCS_SHA || ''

export default defineConfig({
  title: 'HighOrderMRI.jl',
  description: 'GPU-accelerated Cartesian and non-Cartesian MRI reconstruction with dynamic high-order field encoding.',
  base: docsBase,
  cleanUrls: true,
  outDir: '../.pages/dev',
  vite: {
    plugins: [svgMath],
    define: { __DOCS_CANDIDATE__: JSON.stringify(candidatePreview), __DOCS_CODE_LABEL__: JSON.stringify(apiMeta.actualHead?.slice(0, 7) || codeLabel) },
  },
  lastUpdated: !candidatePreview,
  head: [
    // Apply the saved palettes before first paint. VitePress controls the dark class.
    ['script', {}, `try {
      for (const mode of ['light', 'dark']) {
        const saved = localStorage.getItem('highordermri-palette-' + mode)
        if (saved) document.documentElement.setAttribute('data-palette-' + mode, saved)
      }
    } catch {}`],
    ['meta', { name: 'theme-color', content: '#fcfaf5', media: '(prefers-color-scheme: light)' }],
    ['meta', { name: 'theme-color', content: '#0f1011', media: '(prefers-color-scheme: dark)' }],
    ['link', { rel: 'icon', href: icon }],
  ],
  markdown: {
    math: true,
    config(md) {
      md.use(mermaidPlugin)
      // Keep the original TeX. MathJax renders glyphs as SVG paths.
      for (const rule of ['math_inline', 'math_block']) {
        const render = md.renderer.rules[rule]!
        md.renderer.rules[rule] = (tokens, i, options, env, self) => {
          const source = md.utils.escapeHtml(tokens[i].content.trim())
          const tab = rule === 'math_inline' ? ' tabindex="0"' : ''
          return render(tokens, i, options, env, self).replace(/^<mjx-container /,
            () => `<mjx-container data-latex="${source}" role="button" aria-haspopup="menu" title="Right-click for formula options"${tab} `)
        }
      }
      const originalLink = md.renderer.rules.link_open
      md.renderer.rules.link_open = (tokens, index, options, env, self) => {
        const token = tokens[index]
        const href = token.attrGet('href') || ''
        const ref = href.match(/\/references(?:\.md)?#(ref-\d+)$/)
        const title = ref && citations.get(ref[1])
        if (title) token.attrSet('title', title)
        const match = href.match(/^(https:\/\/github\.com\/BennyZhang-Codes\/HighOrderMRI\.jl\/(?:blob|tree)\/)(main|dev_jinyuan|docs|[0-9a-f]{40})(\/(?:src|MRIGeometry|scripts)\/.*)$/)
        if (match) {
          let suffix = match[3]
          if (candidatePreview || match[2] !== apiMeta.codeRef) suffix = suffix.replace(/#L\d+(?:-L\d+)?$/, '')
          token.attrSet('href', match[1] + apiMeta.codeRef + suffix)
        }
        return originalLink ? originalLink(tokens, index, options, env, self) : self.renderToken(tokens, index, options)
      }
    },
  },
  themeConfig: {
    siteTitle: 'HighOrderMRI.jl',
    logo: { src: icon, alt: '' },
    nav: [
      {
        text: 'Guide',
        items: [
          { text: 'Getting started', link: '/getting-started' },
          { text: 'Reconstruction overview', link: '/concepts-overview' },
          { text: 'Reconstruction workflow', link: '/guide/reconstruction' },
          ...preparationItems,
          { text: 'Troubleshooting', link: '/guide/troubleshooting' },
        ],
      },
      {
        text: 'Theory',
        items: [
          ...modelItems,
          ...lowRankItems,
        ],
      },
      {
        text: 'Methods',
        items: [
          { text: 'Encoding operators', link: '/guide/operators' },
          ...(unifiedOperators ? [
            { text: 'Explicit implementations', link: '/guide/explicit' },
            { text: 'LowRank methods', link: '/guide/low-rank' },
          ] : []),
          ...executionItems,
        ],
      },
      {
        text: 'Validation',
        items: [
          { text: 'Scientific validation', link: '/guide/validation' },
          { text: 'Reconstruction conventions', link: '/guide/reconstruction-protocol' },
        ],
      },
      {
        text: 'Reference',
        items: [
          { text: 'API overview', link: '/api' },
          { text: 'Encoding operators', link: encodingItems[0].link },
          { text: 'Reconstruction', link: '/reference/recon-hoop' },
          { text: 'Coil compression', link: '/reference/coil-compression-transform' },
          { text: 'Field & synchronization', link: '/reference/girf-model' },
          { text: 'Metrics & utilities', link: '/reference/image-metrics' },
          { text: 'Literature references', link: '/references' },
          { text: 'GitHub repository', link: 'https://github.com/BennyZhang-Codes/HighOrderMRI.jl' },
        ],
      },
      {
        text: versionLabel,
        items: versionItems,
      },
    ],
    sidebar: [
      {
        text: 'Getting started',
        items: [
          { text: 'First reconstruction', link: '/getting-started' },
          { text: 'Reconstruction overview', link: '/concepts-overview' },
        ],
      },
      { text: 'MRI signal model', items: modelItems },
      { text: 'Data preparation', items: preparationItems },
      {
        text: 'Reconstruction',
        items: [
          { text: 'Encoding operators', link: '/guide/operators' },
          ...(unifiedOperators ? [
            { text: 'Explicit', collapsed: true, items: explicitItems },
            { text: 'LowRank', collapsed: true, items: lowRankGuideItems },
          ] : []),
          { text: 'Reconstruction workflow', link: '/guide/reconstruction' },
        ],
      },
      { text: 'LowRank theory', items: lowRankItems },
      { text: 'Execution', items: executionItems },
      {
        text: 'Validation',
        items: [
          { text: 'Scientific validation', link: '/guide/validation' },
          { text: 'Reconstruction conventions', link: '/guide/reconstruction-protocol' },
        ],
      },
      {
        text: 'Reference',
        items: [
          { text: 'API overview', link: '/api' },
          { text: 'Grid & field basis', link: '/reference/grid-basis' },
          { text: 'Geometry & spatial I/O', link: '/reference/geometry' },
          {
            text: 'Encoding operators',
            collapsed: true,
            items: encodingItems,
          },
          {
            text: 'Reconstruction',
            collapsed: true,
            items: [
              { text: 'recon_HOOp', link: '/reference/recon-hoop' },
              { text: 'CoilCombineSOS', link: '/reference/coil-combine-sos' },
            ],
          },
          {
            text: 'Coil compression',
            collapsed: true,
            items: [
              { text: 'CoilCompressionTransform', link: '/reference/coil-compression-transform' },
              { text: 'estimate_noise_covariance', link: '/reference/estimate-noise-covariance' },
              { text: 'noise_prewhitening_scale_factor', link: '/reference/noise-prewhitening-scale' },
              { text: 'fit_coil_compression', link: '/reference/fit-coil-compression' },
              { text: 'apply_coil_compression', link: '/reference/apply-coil-compression' },
              { text: 'compress_coils', link: '/reference/compress-coils' },
            ],
          },
          {
            text: 'Field & synchronization',
            collapsed: true,
            items: [
              { text: 'GIRFModel', link: '/reference/girf-model' },
              { text: 'apply_girf', link: '/reference/apply-girf' },
              { text: 'InterpTrajTime', link: '/reference/interp-traj-time' },
              { text: 'FindDelay', link: '/reference/find-delay' },
              { text: 'FindDelay_multishot', link: '/reference/find-delay-multishot' },
            ],
          },
          {
            text: 'Metrics & utilities',
            collapsed: true,
            items: [
              { text: 'Reconstruction metrics', link: '/reference/image-metrics' },
              { text: 'Array & signal utilities', link: '/reference/utilities' },
              { text: 'Plotting helpers', link: '/reference/plotting' },
              { text: 'Resource lifecycle', link: '/reference/resources' },
            ],
          },
          { text: 'Literature references', link: '/references' },
        ],
      },
      {
        text: 'Support',
        items: [
          { text: 'Troubleshooting', link: '/guide/troubleshooting' },
        ],
      },
    ],
    socialLinks: [
      { icon: 'github', link: 'https://github.com/BennyZhang-Codes/HighOrderMRI.jl' },
    ],
    search: {
      provider: 'local',
    },
    outline: {
      level: [2, 3],
      label: 'On this page',
    },
    editLink: ['dev', 'main'].includes(docsVersion) ? {
      pattern: `https://github.com/BennyZhang-Codes/HighOrderMRI.jl/edit/${editRef}/docs/src/:path`,
      text: 'Edit this page on GitHub',
    } : undefined,
    footer: {
      message: `HighOrderMRI.jl documentation · ${versionLabel} · code ${codeLabel}${frozenDocs ? ` · docs ${frozenDocs.slice(0, 7)}` : ""}${candidatePreview ? " + local candidate changes" : ""}`,
      copyright: 'HighOrderMRI.jl contributors',
    },
  },
})
