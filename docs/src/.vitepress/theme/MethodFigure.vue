<script setup lang="ts">
import { nextTick, ref } from 'vue'

defineProps<{ name: string; title: string; description: string; viewBox: string }>()
const preview = ref<HTMLDialogElement>()
const enlarged = ref(false)

async function enlarge() {
  enlarged.value = true
  await nextTick()
  // In the thumbnail, the whole diagram is the zoom button.
  preview.value?.querySelectorAll('g[data-latex]').forEach(equation => {
    equation.setAttribute('tabindex', '0')
    equation.setAttribute('role', 'button')
    equation.setAttribute('aria-haspopup', 'menu')
    equation.setAttribute('aria-label', 'Formula options for ' + equation.getAttribute('data-latex'))
  })
  preview.value?.showModal()
}
</script>

<template>
  <figure class="method-figure" :aria-label="title" :style="{
    '--arrow': 'url(#' + name + '-flow)',
    '--residual-arrow': 'url(#' + name + '-residual)',
    '--spatial-arrow': 'url(#' + name + '-spatial)',
  }">
    <button type="button" class="overview" :aria-label="`Enlarge the ${title} diagram`"
            aria-haspopup="dialog" @click="enlarge">
      <svg :viewBox="viewBox" role="img" :aria-label="description">
        <defs>
          <marker v-for="kind in ['flow', 'residual', 'spatial']" :id="name + '-' + kind" :key="kind"
                  markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="8" refX="11" refY="4" orient="auto">
            <path d="M0 0L11 4L0 8L2.5 4Z" :class="kind" />
          </marker>
        </defs>
        <g :id="name + '-workflow'">
          <slot />
        </g>
      </svg>
    </button>
    <dialog ref="preview" :aria-label="title" @click.self="preview?.close()" @close="enlarged = false">
      <button type="button" class="close" @click="preview?.close()">Close</button>
      <div class="canvas" tabindex="0">
        <!-- Render the shapes directly so scoped styles apply inside the dialog. -->
        <svg v-if="enlarged" :viewBox="viewBox" role="group" :aria-label="description">
          <g><slot /></g>
        </svg>
      </div>
    </dialog>
  </figure>
</template>

<style scoped>
.method-figure { margin: 20px 0 12px; }
.overview { display: block; width: 100%; cursor: zoom-in; }
dialog {
  width: min(1380px, 96vw);
  margin: auto;
  padding: 12px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
dialog::backdrop { background: rgb(0 0 0 / .55); }
.close { display: block; margin-left: auto; padding: 2px 10px; }
.canvas { overflow: auto; max-height: 82vh; }
.canvas svg { min-width: min(960px, 190%); }
@media (min-width: 1024px) {
  .canvas svg { max-height: max(620px, 82vh); }
}
svg {
  display: block;
  width: 100%;
  color: var(--mri-figure-ink);
  fill: currentColor;
  text-anchor: middle;
  font: 20px Arial, sans-serif;
}
svg :deep(.heading) { font-size: 24px; font-weight: 700; text-anchor: start; }
svg :deep(.label) { font-weight: 700; }
svg :deep(.variable) { font: italic 1.1em Georgia, serif; }
svg :deep(.note) { color: var(--vp-c-text-2); }
svg :deep(:is(.flow, .arrow, .box)) { color: var(--mri-figure-line); }
svg :deep(.residual) { color: var(--vp-c-text-1); }
svg :deep(:is(.spatial, .space)) { color: var(--mri-space); }
svg :deep(.time) { color: var(--mri-field); }
svg :deep(:is(.box, .arrow, .grid)) { fill: none; stroke: currentColor; stroke-width: 1.5; }
svg :deep(.arrow) { marker-end: var(--arrow); stroke-width: 1.7; }
svg :deep(.arrow.residual) { marker-end: var(--residual-arrow); }
svg :deep(.arrow.spatial) { marker-end: var(--spatial-arrow); }
svg :deep(:is(.wash, .matrix)) { fill: var(--vp-c-bg-soft); }
svg :deep(.matrix) { stroke: var(--mri-figure-line); stroke-width: 1.3; }
svg :deep(.spatial-matrix) {
  fill: color-mix(in srgb, var(--mri-space) 9%, var(--vp-c-bg));
  stroke: var(--mri-space);
  stroke-width: 1.3;
}
svg :deep(.grid) { stroke: var(--mri-figure-line); stroke-width: .8; opacity: .45; }
</style>
