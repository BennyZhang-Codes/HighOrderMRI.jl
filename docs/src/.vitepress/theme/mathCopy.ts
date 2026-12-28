import { onMounted, onUnmounted } from 'vue'

// VitePress replaces the page on navigation. Delegate to the current formula.
export function useMathCopy() {
  let notice: HTMLElement | undefined
  let timer: number

  async function copy(event: MouseEvent | KeyboardEvent) {
    const target = event.target
    if (!(target instanceof Element) || event.defaultPrevented) return
    const formula = target.closest<HTMLElement | SVGElement>('[data-latex][role="button"]')
    if (!formula?.dataset.latex || target.closest('a, button')) return
    if (event instanceof KeyboardEvent) {
      if (event.repeat || !['Enter', ' '].includes(event.key)) return
      event.preventDefault()
    } else if (window.getSelection()?.isCollapsed === false) return

    const source = formula.dataset.latex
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

  onMounted(() => {
    document.addEventListener('click', copy)
    document.addEventListener('keydown', copy)
  })
  onUnmounted(() => {
    document.removeEventListener('click', copy)
    document.removeEventListener('keydown', copy)
    clearTimeout(timer)
    notice?.remove()
  })
}
