<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './direct-shared.svgmath'

const Formula = makeFormula(equations)
</script>

<template>
  <MethodFigure name="direct-shared" title="Direct Shared" viewBox="0 0 960 626"
                description="Both strategies form a common spatial basis from weighted phase snapshots. Per-readout fits and checks each candidate basis on every readout. Global rotates the basis using all temporal coefficients and tests sampled entries of the residual matrix.">
    <g>
      <rect class="box" x="18" y="10" width="924" height="160" />
      <text class="label" x="149" y="43">Select phase rows</text>
      <rect class="matrix" x="64" y="58" width="170" height="70" />
      <path class="grid" d="M98 58V128M132 58V128M166 58V128M200 58V128M64 72H234M64 86H234M64 100H234M64 114H234" />
      <path class="time" d="M65 65H233M65 93H233M65 121H233" stroke="currentColor" stroke-width="6" />
      <Formula name="rows" x="149" y="155" />
      <path class="arrow" d="M250 93H305" />

      <text class="label" x="470" y="43">Weighted snapshots</text>
      <Formula name="snapshots" x="470" y="98" size="23" />
      <text class="note" x="470" y="141">Cluster sizes set the weights</text>
      <text x="662" y="78">POD</text>
      <path class="arrow" d="M635 93H690" />

      <text class="label" x="810" y="43">Spatial basis</text>
      <rect class="spatial-matrix" x="780" y="58" width="60" height="70" />
      <path class="grid" d="M795 58V128M810 58V128M825 58V128" />
      <Formula name="parent" x="810" y="155" />
      <path class="box" d="M480 170V198" />
      <path class="arrow" d="M480 198H238V225" />
      <path class="arrow" d="M480 198H722V225" />
    </g>

    <g>
      <rect class="box" x="18" y="226" width="440" height="125" />
      <text class="label" x="238" y="257">Per-readout</text>
      <text x="238" y="290">Refit coefficients at each trial rank</text>
      <Formula name="prefix" x="238" y="330" size="23" />
      <path class="arrow" d="M238 352V384" />
      <rect class="box" x="18" y="385" width="440" height="130" />
      <text class="label" x="238" y="417">Check every readout</text>
      <Formula name="perReadout" x="238" y="456" size="23" />
      <text class="note" x="238" y="492">Fit all time rows, then audit the factors</text>
      <path class="box" d="M238 515V540H480" />
    </g>

    <g>
      <rect class="box" x="502" y="226" width="440" height="125" />
      <text class="label" x="722" y="257">Global</text>
      <text x="722" y="290">Fit all time rows, then rotate both factors</text>
      <Formula name="rotation" x="722" y="330" size="23" />
      <path class="arrow" d="M722 352V384" />
      <rect class="box" x="502" y="385" width="440" height="130" />
      <text class="label" x="722" y="417">Check sampled row–voxel pairs</text>
      <Formula name="global" x="722" y="456" size="23" />
      <text class="note" x="722" y="492">Both sets must pass at the same rank</text>
      <path class="box" d="M722 515V540H480" />
    </g>

    <path class="arrow" d="M480 540V563" />
    <rect class="box spatial" x="189" y="564" width="582" height="52" />
    <text class="label" x="384" y="597">One spatial basis for all readouts</text>
    <Formula name="factors" x="661" y="597" size="23" />
  </MethodFigure>
</template>
