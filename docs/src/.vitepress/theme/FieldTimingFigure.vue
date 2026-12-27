<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './field-timing.svgmath'

const Formula = makeFormula(equations)
// Schematic linear interpolation on one field record.
const record = [0, 22, 65, 83, 71, 44, 32, 45, 73]
const samples = [1.25, 2.75, 4.25, 5.75, 7.25]
function height(t: number) {
  const k = Math.floor(t)
  return record[k] + (t - k) * (record[k + 1] - record[k])
}
</script>

<template>
  <MethodFigure name="field-timing" title="Field preparation" viewBox="0 0 960 408"
                description="Integrate frequency coefficients or convert unwrapped phase to cycles. Align the time origins before interpolating the accumulated coefficient for each data sample.">
    <rect class="box" x="18" y="12" width="441" height="112" />
    <text class="label" x="238" y="47">Frequency coefficient</text>
    <Formula name="integrate" x="238" y="93" size="24" />
    <rect class="box" x="501" y="12" width="441" height="112" />
    <text class="label" x="722" y="47">Unwrapped phase in radians</text>
    <Formula name="phase" x="722" y="93" size="24" />
    <path class="box" d="M238 124V149H722V124" />
    <path class="arrow" d="M480 149V176" />
    <rect class="box" x="18" y="177" width="924" height="215" />
    <text class="label" x="249" y="211">Accumulated coefficient</text>
    <g transform="translate(60 329)">
      <path class="grid" d="M0 0H376" />
      <polyline fill="none" stroke="currentColor" stroke-width="1.8"
                :points="record.map((v, i) => [i*47, -v].join(',')).join(' ')" />
      <circle v-for="(v, i) in record" :key="i" :cx="i*47" :cy="-v" r="4" />
      <g v-for="t in samples" :key="t" class="time">
        <path :d="'M' + t*47 + ' 0v-' + height(t)" stroke="currentColor" stroke-dasharray="4 3" />
        <circle :cx="t*47" :cy="-height(t)" r="5" />
      </g>
    </g>
    <circle cx="78" cy="361" r="4" />
    <text x="152" y="368">Field record</text>
    <circle class="time" cx="239" cy="361" r="5" />
    <text class="time" x="340" y="368">Interpolated value</text>
    <text class="label" x="716" y="211">Align the time origins</text>
    <text class="note" x="716" y="249">Offset for readout <tspan class="variable">i</tspan></text>
    <Formula name="offset" x="716" y="282" size="23" />
    <text class="note" x="716" y="328">Value used for a data sample</text>
    <Formula name="query" x="716" y="366" size="24" />
  </MethodFigure>
</template>
