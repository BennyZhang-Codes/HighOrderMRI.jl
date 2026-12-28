import { onUnmounted } from 'vue'

export function useMathCopy() {
  let notice: HTMLElement | undefined
  let timer: number

  async function copy(formula: HTMLElement | SVGElement) {
    const source = formula.dataset.latex!
    const parent = formula.closest('dialog') ?? document.body
    try {
      await navigator.clipboard.writeText(source)
    } catch {
      // A local preview may run without clipboard permission.
      const field = document.createElement('textarea')
      field.value = source
      field.className = 'math-copy-source'
      field.setAttribute('aria-label', 'LaTeX source')
      field.readOnly = true
      parent.append(field)
      field.select()
      field.addEventListener('blur', () => field.remove(), { once: true })
      try {
        if (!document.execCommand?.('copy')) return
      } catch {
        // Leave the source selected for manual copying.
        return
      }
      field.remove()
      formula.focus({ preventScroll: true })
    }

    notice ??= document.createElement('span')
    notice.className = 'math-copy-notice'
    notice.setAttribute('role', 'status')
    notice.textContent = 'LaTeX copied'
    parent.append(notice)
    clearTimeout(timer)
    timer = window.setTimeout(() => notice?.remove(), 1400)
  }

  onUnmounted(() => {
    clearTimeout(timer)
    notice?.remove()
  })
  return copy
}
