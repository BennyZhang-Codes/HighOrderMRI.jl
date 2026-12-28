import { h } from 'vue'

type Position = number | string
type Label = { name: string; x: Position; y: Position; size?: Position; start?: boolean }

// MathJax emits paths in thousandths of an em. Align them to SVG text baselines.
// The only markup used here comes from local .svgmath files at build time.
export function makeFormula(equations: Record<string, { width: number; paths: string; latex: string }>) {
  return function Formula({ name, x, y, size = 21, start = false }: Label) {
    const { paths, width, latex } = equations[name]
    const scale = Number(size) / 1000
    const left = Number(x) - (start ? 0 : width * scale / 2)
    return h('g', {
      transform: `translate(${left} ${y}) scale(${scale})`,
      innerHTML: paths,
      'data-equation': name,
      'data-latex': latex,
    })
  }
}
