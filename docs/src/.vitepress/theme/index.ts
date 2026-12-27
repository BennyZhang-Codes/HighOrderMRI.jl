import { useData, type Theme } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import { defineAsyncComponent, h } from 'vue'
import CandidateNotice from './CandidateNotice.vue'
import ReconstructionFlow from './ReconstructionFlow.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  Layout: () => h(DefaultTheme.Layout, null, {
    'doc-before': () => h(CandidateNotice),
    ...(useData().frontmatter.value.reconstructionFlow
      ? { 'home-hero-image': () => h(ReconstructionFlow) }
      : {}),
  }),
  enhanceApp({ app }) {
    // Older versions include Mermaid diagrams.
    app.component('VitePressMermaid', defineAsyncComponent(
      () => import('../plugins/vitepress-mermaid/MermaidDiagram.vue'),
    ))
  },
} satisfies Theme
