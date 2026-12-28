<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { useRoute } from 'vitepress'
import { useMathCopy } from './mathCopy'

const route = useRoute()
const copy = useMathCopy()
const formula = shallowRef<HTMLElement | SVGElement>()
const menu = ref<HTMLElement>()
const source = ref(false)
let x = 0, y = 0

function close(restoreFocus = false) {
  const target = formula.value
  formula.value = undefined
  if (restoreFocus) target?.focus({ preventScroll: true })
}

function position() {
  const panel = menu.value
  if (!panel) return
  panel.style.left = Math.max(8, Math.min(x, innerWidth - panel.offsetWidth - 8)) + 'px'
  panel.style.top = Math.max(8, Math.min(y, innerHeight - panel.offsetHeight - 8)) + 'px'
  panel.querySelector<HTMLButtonElement>('[aria-checked="true"]')?.focus({ preventScroll: true })
}

// Delegate to the active page. A regular mouse click leaves text selection alone.
function open(event: MouseEvent | KeyboardEvent) {
  if (event.defaultPrevented || !(event.target instanceof Element)) return
  const target = event.target.closest<HTMLElement | SVGElement>('[data-latex][role="button"]')
  if (!target?.dataset.latex || event.target.closest('a, button')) return
  if (event instanceof KeyboardEvent) {
    if (event.repeat || !(['Enter', ' ', 'ContextMenu'].includes(event.key) ||
        (event.shiftKey && event.key === 'F10'))) return
  } else if (event.type === 'click') {
    if (event.detail && !['touch', 'pen'].includes((event as PointerEvent).pointerType)) return
    if (window.getSelection()?.isCollapsed === false) return
  }
  event.preventDefault()
  if (event instanceof MouseEvent && event.type === 'contextmenu' && (event.clientX || event.clientY)) {
    x = event.clientX
    y = event.clientY
  } else {
    const rect = target.getBoundingClientRect()
    x = rect.left
    y = rect.bottom + 4
  }
  formula.value = target
  source.value = !!target.querySelector('.math-source')
  nextTick(position)
}

function display(asSource: boolean) {
  const target = formula.value!
  if (target instanceof SVGElement) {
    // A figure has fixed coordinates. Keep long TeX outside its SVG canvas.
    if (!asSource) return close(true)
    source.value = true
    nextTick(position)
    return
  }
  const previous = target.querySelector('.math-source')
  if (asSource && !previous) {
    const text = document.createElement('span')
    text.className = 'math-source'
    text.textContent = target.dataset.latex!
    target.append(text)
  } else if (!asSource) {
    previous?.remove()
  }
  close(true)
}

function copySource() {
  const target = formula.value!
  close(true)
  copy(target)
}

function move(event: KeyboardEvent) {
  const buttons = Array.from(menu.value!.querySelectorAll('button'))
  const index = buttons.indexOf(event.target as HTMLButtonElement)
  const step = event.key === 'ArrowDown' ? 1 : -1
  buttons[(index + step + buttons.length) % buttons.length].focus()
}

function dismiss(event: Event) {
  if (formula.value && !event.composedPath().includes(menu.value!)) close()
}

watch(() => route.path, () => close())
onMounted(() => {
  document.addEventListener('contextmenu', open)
  document.addEventListener('keydown', open)
  document.addEventListener('click', open)
  document.addEventListener('pointerdown', dismiss)
  document.addEventListener('focusin', dismiss)
  document.addEventListener('scroll', dismiss, true)
  window.addEventListener('resize', dismiss)
})
onUnmounted(() => {
  document.removeEventListener('contextmenu', open)
  document.removeEventListener('keydown', open)
  document.removeEventListener('click', open)
  document.removeEventListener('pointerdown', dismiss)
  document.removeEventListener('focusin', dismiss)
  document.removeEventListener('scroll', dismiss, true)
  window.removeEventListener('resize', dismiss)
})
</script>

<template>
  <Teleport v-if="formula" :to="formula.closest('dialog') ?? 'body'">
    <div ref="menu" class="math-menu" role="menu" aria-label="Formula options"
         @keydown.esc.stop.prevent="close(true)" @keydown.tab="close(true)"
         @keydown.up.prevent="move" @keydown.down.prevent="move">
      <div v-if="source && formula.hasAttribute('data-equation')" class="tex">{{ formula.dataset.latex }}</div>
      <button type="button" role="menuitemradio" tabindex="-1" :aria-checked="!source" @click="display(false)">Rendered math</button>
      <button type="button" role="menuitemradio" tabindex="-1" :aria-checked="source" @click="display(true)">LaTeX source</button>
      <button type="button" role="menuitem" tabindex="-1" @click="copySource">Copy LaTeX</button>
    </div>
  </Teleport>
</template>

<style scoped>
.math-menu {
  position: fixed;
  z-index: 100;
  min-width: min(184px, 100vw - 16px);
  max-width: min(420px, 100vw - 16px);
  max-height: calc(100dvh - 16px);
  overflow: auto;
  padding: 5px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  color: var(--vp-c-text-1);
  background: var(--vp-c-bg-elv);
  box-shadow: var(--vp-shadow-2);
  font: 14px/1.5 var(--vp-font-family-base);
}
button {
  display: block;
  width: 100%;
  padding: 7px 12px;
  text-align: left;
  border-radius: 4px;
}
button::before { content: ''; display: inline-block; width: 21px; }
button[aria-checked=true] { color: var(--vp-c-brand-1); }
button[aria-checked=true]::before { content: '✓'; }
button:hover, button:focus-visible { background: var(--vp-c-brand-soft); }
button:last-child { border-top: 1px solid var(--vp-c-divider); margin-top: 3px; }
.tex {
  padding: 8px 12px;
  font: 13px/1.6 var(--vp-font-family-mono);
  overflow-wrap: anywhere;
  white-space: pre-wrap;
  user-select: text;
  background: var(--vp-code-bg);
  color: var(--vp-code-color);
}
</style>
