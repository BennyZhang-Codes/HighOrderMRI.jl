<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './nufft.svgmath'

const Formula = makeFormula(equations)
// Leave room at both ends of each arrow for the grid node and the sample.
const neighbours = [
  [24, 24, '30 28', '55 45'],
  [88, 24, '83 29', '68 44'],
  [24, 88, '29 83', '56 56'],
  [88, 88, '84 82', '67 57'],
]
</script>

<template>
  <MethodFigure name="nufft" title="Accelerated NUFFT" viewBox="0 0 960 428"
                description="The forward transform pads a corrected image, takes an FFT and gathers nearby grid values at each nonuniform sample. The adjoint scatters samples back to the same grid, applies the adjoint FFT, then crops and corrects the image.">
    <g v-for="(direction, i) in ['Forward', 'Adjoint']" :key="direction" :transform="'translate(0 ' + 218*i + ')'">
      <text class="heading" x="18" y="30">{{ direction }}</text>
      <text class="note" x="147" y="30" text-anchor="start">
        {{ i === 0 ? 'Image → nonuniform samples' : 'Image ← nonuniform samples' }}
      </text>

      <rect class="box" x="18" y="76" width="211" height="95" />
      <text class="label" x="123" y="112">{{ i === 0 ? 'Correct and pad' : 'Crop and correct' }}</text>
      <Formula :name="i === 0 ? 'pad' : 'crop'" x="123" y="149" size="24" />
      <path class="arrow" :d="i === 0 ? 'M230 123H272' : 'M272 123H230'" />

      <rect class="box" x="273" y="76" width="193" height="95" />
      <text class="label" x="370" y="112">{{ i === 0 ? 'Oversampled FFT' : 'Adjoint FFT' }}</text>
      <Formula :name="i === 0 ? 'fft' : 'adjoint'" x="370" y="149" size="24" />
      <path class="arrow" :d="i === 0 ? 'M467 123H509' : 'M509 123H467'" />

      <rect class="box" x="510" y="47" width="432" height="152" />
      <g transform="translate(530 67)">
        <rect class="matrix" width="112" height="112" />
        <path class="grid" d="M24 0V112M88 0V112M0 24H112M0 88H112" />
        <g v-for="([x, y, node, sample], j) in neighbours" :key="j">
          <circle class="space" :cx="x" :cy="y" r="5" />
          <path class="arrow" :d="i === 0 ? 'M' + node + 'L' + sample : 'M' + sample + 'L' + node" />
        </g>
        <circle class="time" cx="62" cy="50" r="7" />
      </g>
      <text class="label" x="792" y="85">{{ i === 0 ? 'Gather' : 'Scatter' }}</text>
      <text class="note" x="792" y="117">{{ i === 0 ? 'Interpolate at each sample' : 'Accumulate on the grid' }}</text>
      <Formula :name="i === 0 ? 'gather' : 'scatter'" x="792" y="163" size="22" />
    </g>
  </MethodFigure>
</template>
