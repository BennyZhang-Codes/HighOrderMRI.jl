<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './coil-compression.svgmath'

const Formula = makeFormula(equations)
</script>

<template>
  <MethodFigure name="coil-compression" title="Coil compression" viewBox="0 0 960 343"
                description="Fit a single transform to the calibration data, with optional noise whitening. Apply it on the coil axis of both the measured data and the sensitivity maps.">
    <rect class="box" x="15" y="15" width="278" height="103" />
    <text class="label" x="154" y="49">Optional whitening</text>
    <Formula name="noise" x="154" y="87" size="23" />
    <path class="arrow" d="M294 67H340" />
    <rect class="box" x="341" y="15" width="278" height="103" />
    <text class="label" x="480" y="49">Calibration SVD</text>
    <Formula name="svd" x="480" y="87" size="23" />
    <path class="arrow" d="M620 67H666" />
    <rect class="box" x="667" y="15" width="278" height="103" />
    <text class="label" x="806" y="49">One coil transform</text>
    <Formula name="map" x="806" y="87" size="23" />
    <path class="box" d="M806 118V151H233" />
    <g v-for="(label, i) in ['Acquired data', 'Sensitivity maps']" :key="label" :transform="'translate(' + (15 + i*494) + ' 0)'">
      <path class="arrow" d="M218 151V182" />
      <rect class="box" y="183" width="436" height="147" />
      <text class="label" x="218" y="215">{{ label }}</text>
      <g :class="i === 0 ? 'time' : 'space'" stroke="currentColor" fill="currentColor" fill-opacity=".1">
        <rect v-for="j in 6" :key="j" :x="76 + 13*j" y="230" width="10" height="44" />
        <rect v-for="j in 3" :key="j" :x="299 + 13*j" y="230" width="10" height="44" />
      </g>
      <path class="arrow" d="M183 252H291" />
      <Formula :name="i === 0 ? 'data' : 'maps'" x="218" y="310" size="23" />
    </g>
  </MethodFigure>
</template>
