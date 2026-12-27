<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './per-readout.svgmath'

const Formula = makeFormula(equations)
const readouts = [['first', '1'], ['second', '2'], ['last', 'n']]
</script>

<template>
  <MethodFigure name="per-readout" title="Per-readout LowRank" viewBox="0 0 960 464"
                description="Each readout has its own temporal and spatial factors and Fourier trajectory. All readouts encode the same coil image.">
    <text class="heading" x="18" y="35">Independent rank-<tspan class="variable">L</tspan> approximations</text>
    <Formula name="local" x="668" y="35" size="24" />
    <g class="label">
      <text x="99" y="92">Readout</text>
      <text x="420" y="92">Local factors</text>
      <text x="696" y="92">NUFFT</text>
      <text x="877" y="92">Prediction</text>
    </g>

    <g v-for="([key, index], i) in readouts" :key="key" :transform="'translate(0 ' + (i === 2 ? 319 : 113 + i*86) + ')'">
      <rect class="matrix" x="23" width="152" height="62" />
      <path class="grid" d="M50 0V62M148 0V62M23 21H50M23 42H50M148 21H175M148 42H175" />
      <Formula :name="key" x="99" y="39" size="23" />
      <text class="note" x="232" y="23">rSVD</text>
      <path class="arrow" d="M186 34H278" />
      <rect class="box time" x="289" width="34" height="62" />
      <Formula :name="'u' + index" x="375" y="39" size="22" />
      <text x="434" y="37">×</text>
      <rect class="spatial-matrix" x="457" y="10" width="106" height="42" />
      <Formula :name="'v' + index" x="510" y="40" size="23" />
      <path class="arrow" d="M574 31H627" />
      <rect class="box" x="628" width="136" height="62" />
      <Formula :name="'f' + index" x="696" y="39" size="24" />
      <path class="arrow" d="M765 31H815" />
      <Formula :name="'y' + index" x="877" y="39" size="24" />
    </g>
    <text v-for="x in [99, 306, 510, 696, 877]" :key="x" :x="x" y="296" font-size="28">⋮</text>
    <rect class="wash" x="18" y="406" width="924" height="50" />
    <text x="169" y="438">Spatial entries in a full bank</text>
    <Formula name="storage" x="382" y="438" size="23" />
    <text x="684" y="438">NUFFTs per coil and direction</text>
    <Formula name="count" x="893" y="438" size="23" />
  </MethodFigure>
</template>
