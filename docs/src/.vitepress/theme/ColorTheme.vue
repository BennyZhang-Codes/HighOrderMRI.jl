<script setup lang="ts">
import { useData } from 'vitepress'
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'

const palettes = [
  ['blue', 'Journal blue'],
  ['paper', 'Paper & burgundy'],
  ['pine', 'Pine green'],
  ['graphite', 'Graphite & vermilion'],
  ['teal', 'Classic teal'],
]
const { isDark } = useData()
const mode = computed(() => isDark.value ? 'dark' : 'light')
const choice = ref({ light: 'paper', dark: 'graphite' })
const picker = ref<HTMLElement>()
const trigger = ref<HTMLButtonElement>()
const open = ref(false)

function choose(id: string) {
  choice.value[mode.value] = id
  document.documentElement.setAttribute('data-palette-' + mode.value, id)
  try {
    localStorage.setItem('highordermri-palette-' + mode.value, id)
  } catch {
    // The selection still works on this page with storage disabled.
  }
}

async function toggle() {
  open.value = !open.value
  if (open.value) {
    await nextTick()
    picker.value?.querySelector<HTMLInputElement>('input:checked')?.focus()
  }
}

function dismiss() {
  open.value = false
  trigger.value?.focus()
}

function outside(event: Event) {
  if (open.value && !picker.value?.contains(event.target as Node)) open.value = false
}

onMounted(() => {
  for (const key of ['light', 'dark'] as const) {
    const saved = document.documentElement.getAttribute('data-palette-' + key)
    if (saved && palettes.some(([id]) => id === saved)) choice.value[key] = saved
  }
  document.addEventListener('pointerdown', outside)
  document.addEventListener('focusin', outside)
})
onUnmounted(() => {
  document.removeEventListener('pointerdown', outside)
  document.removeEventListener('focusin', outside)
})
</script>

<template>
  <div ref="picker" class="picker" @keydown.esc.stop="dismiss">
    <button ref="trigger" class="trigger" type="button" title="Color theme" aria-label="Color theme"
            :aria-expanded="open" aria-controls="color-themes" @click="toggle">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M12 3a9 9 0 1 0 0 18c1.8 0 2.5-1.5 1.6-2.9-1.2-2 .1-3.6 2.3-3.6h1.9c2.2 0 3.2-1.7 3.2-3.6C21 6.5 16.9 3 12 3Z"
              fill="none" stroke="currentColor" stroke-width="1.7"/>
        <circle cx="7.3" cy="12.1" r="1.35"/><circle cx="10" cy="8" r="1.35"/><circle cx="15.1" cy="8.5" r="1.35"/>
      </svg>
    </button>
    <fieldset v-show="open" id="color-themes">
      <legend>Color theme · {{ mode }} mode</legend>
      <label v-for="[id, name] in palettes" :key="id" :class="{ selected: choice[mode] === id }">
        <input type="radio" name="color-theme" :value="id" :checked="choice[mode] === id" @change="choose(id)">
        <span class="palette-sample" :data-sample="id" aria-hidden="true"></span>
        {{ name }}
        <svg v-if="choice[mode] === id" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
          <path d="m3 8 3 3 7-7" fill="none" stroke="currentColor" stroke-width="1.8"/>
        </svg>
      </label>
    </fieldset>
  </div>
</template>

<style scoped>
.picker { position: relative; flex: none; margin-left: 12px; }
.trigger {
  display: grid;
  place-items: center;
  width: 36px;
  height: 40px;
  color: var(--vp-c-text-2);
}
.trigger:hover, .trigger[aria-expanded=true] { color: var(--vp-c-brand-1); }
fieldset {
  position: absolute;
  z-index: 2;
  top: calc(100% + 6px);
  right: 0;
  margin: 0;
  padding: 8px;
  width: 242px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-elv);
  box-shadow: var(--vp-shadow-2);
}
legend {
  float: left;
  width: 100%;
  padding: 4px 10px 8px;
  color: var(--vp-c-text-2);
  font-size: 12px;
}
label {
  position: relative;
  display: flex;
  clear: both;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border-radius: 5px;
  cursor: pointer;
  font-size: 14px;
}
label:hover { background: var(--vp-c-bg-soft); }
label.selected { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
label svg { margin-left: auto; }
input { position: absolute; width: 1px; height: 1px; opacity: 0; }
.trigger:focus-visible, label:has(input:focus-visible) { outline: 2px solid var(--vp-c-brand-1); }
.palette-sample {
  width: 30px;
  height: 18px;
  border-radius: 3px;
  background: linear-gradient(90deg, var(--vp-c-bg-alt) 33%, var(--vp-c-brand-1) 33% 67%, var(--mri-heading) 67%);
  box-shadow: inset 0 0 0 1px var(--vp-c-divider);
}
@media (max-width: 767px) {
  .picker { margin-left: 0; }
  fieldset { right: -32px; }
}
</style>
