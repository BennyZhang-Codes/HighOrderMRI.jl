<script setup lang="ts">
import { withBase } from 'vitepress'
</script>

<template>
  <figure class="mri-flow" aria-label="MRI reconstruction workflow">
    <figcaption>Reconstruction workflow</figcaption>
    <div class="pair">
      <a :href="withBase('/guide/field-preprocessing')">
        <svg viewBox="0 0 100 32" aria-hidden="true">
          <path class="axis" d="M2 16H98" />
          <path d="M2 16H10L17 4H30L37 27H53L62 7H76L84 16H98" />
          <path class="second" d="M2 19Q10 19 17 10T34 17T55 22T72 12T98 19" />
        </svg>
        <strong>Dynamic fields</strong>
        Measured or GIRF-predicted
      </a>
      <a :href="withBase('/theory/coordinate-systems')">
        <svg viewBox="0 0 100 32" aria-hidden="true">
          <g class="axis"><path d="M26 3H74V29H26ZM26 16H74M50 3V29" /></g>
          <path d="M30 23C28 9 42 3 51 9S62 18 71 9M29 15C40 1 44 9 51 15S64 23 71 15"/>
          <path class="second" d="M30 27Q39 13 48 20T70 22"/>
        </svg>
        <strong>Spatial maps</strong>
        Coil sensitivities, Δf₀ and mask
      </a>
    </div>
    <div class="merge" aria-hidden="true"></div>
    <a class="model" :href="withBase('/theory/encoding-model')">Encoding operator <i>A</i></a>
    <div class="split" aria-hidden="true"></div>
    <div class="pair methods">
      <a :href="withBase('/guide/explicit')"><strong>Explicit</strong>Direct phase evaluation</a>
      <a :href="withBase('/guide/low-rank')"><strong>LowRank</strong>NUFFT + residual modulation</a>
    </div>
    <div class="merge" aria-hidden="true"></div>
    <a class="solve" :href="withBase('/guide/reconstruction')">
      <span>Data <i>y</i><br>Weights <i>W</i></span>
      <span aria-hidden="true">→</span>
      <strong>Iterative solve</strong>
      <span aria-hidden="true">→</span>
      <span>Complex<br>image <i>m</i></span>
    </a>
  </figure>
</template>

<style scoped>
.mri-flow {
  --ink: var(--mri-figure-ink);
  --line: var(--mri-figure-line);
  margin: 0 auto;
  width: 100%;
  max-width: 550px;
  padding: 21px clamp(14px, 2vw, 30px) 25px;
  border: 1px solid transparent;
  color: var(--vp-c-text-2);
  font-size: 13px;
  line-height: 1.45;
  text-align: center;
}
figcaption {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 18px;
  font-size: 11px;
  font-weight: 650;
  letter-spacing: .13em;
  text-transform: uppercase;
}
figcaption::after { content: ''; flex: 1; height: 1px; background: var(--vp-c-divider); }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
a {
  display: block;
  padding: 10px 5px;
  border: 1px solid transparent;
  border-radius: 10px;
  color: inherit;
}
a:hover, a:focus-visible { background: var(--vp-c-bg-soft); border-color: var(--line); }
a:focus-visible { outline: 2px solid var(--mri-field); outline-offset: 3px; }
strong, .model { display: block; color: var(--ink); font-size: 16px; font-weight: 600; }
svg {
  display: block;
  margin: 0 auto 5px;
  height: 32px;
  stroke: var(--mri-field);
  stroke-width: 2;
  fill: none;
  stroke-linejoin: round;
}
.axis { stroke: var(--line); opacity: .6; stroke-width: 1; }
.second { stroke: var(--mri-space); stroke-width: 1.8; }
.merge, .split {
  height: 11px;
  margin: 0 calc(25% - 4px) 11px;
  border: 1px solid var(--line);
  border-top: none;
  position: relative;
}
.merge::after, .split::after {
  content: '';
  position: absolute;
  left: 50%;
  top: 100%;
  height: 11px;
  border-left: 1px solid var(--line);
}
.split { transform: rotate(180deg); margin-block: 11px 0; }
.model { width: fit-content; padding: 8px 22px; margin: auto; border-color: var(--line); }
.methods strong { color: var(--mri-field); }
.solve { display: flex; align-items: center; justify-content: space-evenly; gap: 5px; }
.solve span { flex: 0 1 22%; }
.solve span[aria-hidden] { color: var(--ink); font-size: 20px; flex: none; }
i { font: italic 1.12em Georgia, serif; }
@media (max-width: 520px) {
  .mri-flow { font-size: 12px; padding-block: 16px; }
  figcaption { font-size: 10px; margin-bottom: 14px; }
  .pair { gap: 10px; }
  .solve { padding-inline: 3px; }
  strong, .model { font-size: 14px; }
  .solve span { flex-basis: 28%; }
}
</style>
