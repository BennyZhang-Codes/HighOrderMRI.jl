<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './multi-gpu.svgmath'

const Formula = makeFormula(equations)
</script>

<template>
  <MethodFigure name="multi-gpu" title="Multi-GPU execution" viewBox="0 0 960 530"
                description="Channel workers compute complete signals for their own coils. Rank workers sum partial signals for each coil before backprojection to retain cross-mode terms. Both layouts sum the resulting images.">
    <g font-size="21">
      <g v-for="(layout, i) in ['Channel', 'Rank']" :key="layout" :transform="`translate(${18 + 484*i} 0)`">
        <text class="heading" x="0" y="29">{{ layout }} distribution</text>
        <g transform="translate(0 49)">
          <rect class="matrix" width="108" height="72" />
          <rect v-if="i === 0" class="spatial-matrix" y="18" width="108" height="36" />
          <rect v-else class="spatial-matrix" x="36" width="36" height="72" />
          <path class="grid" d="M18 0V72M36 0V72M54 0V72M72 0V72M90 0V72M0 18H108M0 36H108M0 54H108" />
        </g>
        <text x="281" y="78">{{ i === 0 ? 'All modes' : 'A subset of modes' }}</text>
        <text x="281" y="106">{{ i === 0 ? 'for the assigned coils' : 'for each coil' }}</text>

        <rect class="box" y="144" width="440" height="79" />
        <text class="label" x="220" y="174">{{ i === 0 ? 'Complete coil signals' : 'Partial coil signals' }}</text>
        <Formula :name="i === 0 ? 'coilSignal' : 'partialSignal'" x="220" y="207" size="23" />

        <rect class="box" y="347" width="440" height="80" />
        <text class="label" x="220" y="376">Weight and backproject</text>
        <Formula :name="i === 0 ? 'coilImage' : 'rankImage'" x="220" y="408" size="22" />
      </g>

      <path class="arrow" d="M238 224V346" />
      <text class="note" x="220" y="277" text-anchor="end">No signal</text>
      <text class="note" x="220" y="304" text-anchor="end">exchange</text>
      <path class="arrow" d="M722 224V245" />
      <rect class="matrix" x="502" y="246" width="440" height="78" />
      <text class="label" x="722" y="275">Sum and broadcast per coil</text>
      <Formula name="sumSignals" x="722" y="306" size="23" />
      <path class="arrow" d="M722 325V346" />

      <path class="box" d="M238 427V449H722V427" />
      <path class="arrow" d="M480 449V470" />
      <rect class="box spatial" x="170" y="471" width="620" height="49" />
      <text class="label" x="330" y="503">Sum the partial images</text>
      <Formula name="normal" x="626" y="503" size="23" />
    </g>
  </MethodFigure>
</template>
