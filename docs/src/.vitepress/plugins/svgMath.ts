import type { Plugin } from 'vite'
import { mathjax } from 'mathjax-full/js/mathjax.js'
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js'
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js'
import { TeX } from 'mathjax-full/js/input/tex.js'
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js'
import { SVG } from 'mathjax-full/js/output/svg.js'

// Compile named equations in the figure source to SVG paths, without shipping
// MathJax to the browser. Coordinates are in thousandths of an em at baseline y=0.
export const svgMath: Plugin = {
  name: 'highordermri:svg-math',
  transform(source, id) {
    if (!id.endsWith('.svgmath')) return

    const adaptor = liteAdaptor()
    const handler = RegisterHTMLHandler(adaptor)
    try {
      const doc = mathjax.document('', {
        InputJax: new TeX({ packages: AllPackages }),
        OutputJax: new SVG({ fontCache: 'none' }),
      })
      const labels = Object.create(null)
      for (const block of source.trim().split(/\n\s*\n/)) {
        const [key, ...lines] = block.split(/\s+/)
        if (!lines.length || key in labels) this.error(`Invalid equation name: ${key}`)
        const tex = lines.join(' ')
        const [svg] = adaptor.tags(doc.convert(tex, { display: false }), 'svg')
        const paths = adaptor.innerHTML(svg)
        if (paths.includes('data-mjx-error') || paths.includes('merror')) this.error(`Cannot typeset ${key} in ${id}`)
        const width = Number(adaptor.getAttribute(svg, 'viewBox').split(' ')[2])
        // Omit MathJax's colour classes when copying an equation to LaTeX.
        labels[key] = { width, paths, latex: tex.replace(/\\class\{(?:time|space)\}/g, '') }
      }
      return `export default ${JSON.stringify(labels)}`
    } finally {
      mathjax.handlers.unregister(handler)
    }
  },
}
