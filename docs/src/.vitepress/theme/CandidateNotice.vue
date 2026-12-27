<script setup lang="ts">
declare const __DOCS_CANDIDATE__: boolean
declare const __DOCS_CODE_LABEL__: string
const candidate = __DOCS_CANDIDATE__
const codeLabel = __DOCS_CODE_LABEL__
</script>

<template>
  <aside v-if="candidate" class="candidate-notice" role="note">
    <strong>Local preview · unpublished</strong>
    <span>Working tree at <code>{{ codeLabel }}</code></span>
  </aside>
</template>

<style scoped>
.candidate-notice {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 14px;
  margin-bottom: 18px;
  font-size: 12px;
  line-height: 1.55;
  color: var(--vp-c-text-2);
}
strong { color: var(--vp-c-brand-1); font-weight: 600; }
strong::before {
  content: '';
  display: inline-block;
  width: 7px;
  height: 7px;
  margin-right: 7px;
  background: currentColor;
  border-radius: 50%;
}
code { font-size: 1em; }
</style>
