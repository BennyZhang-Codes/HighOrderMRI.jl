<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'

// rank_shared_schedule and rank_batch_schedule for 14 modes, 32 coils and five GPUs.
const rankStarts = [0, 2, 5, 8, 11]
const primaryModes = [6, 6, 6, 5]
</script>

<template>
  <MethodFigure name="coil-rank" title="Rank and coil–rank scheduling" viewBox="0 0 960 648"
                description="Each row covers four coils and each column one of 14 modes. A rank split divides every coil across five GPUs. With four-coil batching, 16 coils use two GPUs and 16 stay on one. For coil 5, GPU 1 can weight and backproject the complete signal without a host sum.">
    <text class="heading" x="12" y="29">(a) Which GPU computes each mode?</text>
    <text class="note" x="948" y="29" text-anchor="end">32 coils × 14 modes</text>
    <g v-for="(layout, i) in ['Rank only', 'Coils and modes']" :key="layout"
       :transform="`translate(${84 + i*488} 0)`">
      <text class="label" x="182" y="72" font-size="23">{{ layout }}</text>
      <text class="note" x="-42" y="106">Coils</text>
      <text v-for="mode in 14" :key="mode" :x="26*mode - 13" y="106" font-size="18">{{ mode }}</text>
      <text v-for="j in 8" :key="'batch-' + j" x="-42" :y="106 + 34*j" :class="j === 2 ? 'time label' : 'note'">
        {{ 4*j - 3 }}–{{ 4*j }}
      </text>

      <g transform="translate(0 116)">
        <rect class="matrix" width="364" height="272" />
        <g v-if="i === 0">
          <path v-for="j in 7" :key="j" class="grid" :d="`M0 ${34*j}h7m350 0h7`" />
          <g v-for="(start, gpu) in rankStarts" :key="'gpu-' + gpu" :transform="`translate(${26*start} 0)`">
            <path v-if="gpu" class="box" d="M0 0V272" />
            <text :x="gpu ? 39 : 26" y="130" font-size="18">GPU</text>
            <text class="label" :x="gpu ? 39 : 26" y="158" font-size="24">{{ gpu }}</text>
          </g>
        </g>
        <g v-else>
          <g v-for="(split, j) in primaryModes" :key="j" :transform="`translate(0 ${68*j})`">
            <path class="box" :d="`M${26*split} 0v34`" />
            <text :x="13*split" y="24">GPU 0</text>
            <text :x="182 + 13*split" y="24">GPU {{ j + 1 }}</text>
            <rect class="local" y="34" width="364" height="34" />
            <text class="time label" x="182" y="58">GPU {{ j + 1 }} · local</text>
          </g>
        </g>
      </g>
      <text class="label" x="182" y="420">
        {{ i === 0 ? '32 coils split across 5 GPUs' : '16 split across 2 GPUs, 16 local' }}
      </text>
    </g>

    <text class="heading" x="12" y="472">(b) Follow the signal from coil 5</text>
    <g transform="translate(84 492)">
      <g v-for="gpu in 5" :key="gpu" :transform="`translate(${78*(gpu-1)} 0)`">
        <rect class="matrix" x="-8" width="68" height="34" />
        <text x="26" y="24" font-size="18">GPU {{ gpu - 1 }}</text>
        <path class="arrow" :d="`M19 35l${(3-gpu)*49} 46`" />
        <path class="arrow" :d="`M${33+(3-gpu)*49} 81L33 35`" />
      </g>
      <rect class="spatial-matrix" x="32" y="82" width="300" height="36" />
      <text class="label space" x="182" y="107">Host sums 5 partial signals</text>
      <text x="182" y="149">All 5 GPUs need the sum.</text>
    </g>
    <g transform="translate(572 492)">
      <rect class="local" width="364" height="118" />
      <text class="label time" x="182" y="28">GPU 1</text>
      <text x="182" y="58">Compute all 14 modes</text>
      <path class="arrow" d="M182 64v23" />
      <text x="182" y="107">Weight and backproject</text>
      <text class="time" x="182" y="149">No signal leaves GPU 1.</text>
    </g>
  </MethodFigure>
</template>

<style scoped>
.local {
  fill: color-mix(in srgb, var(--mri-field) 9%, var(--vp-c-bg));
  stroke: var(--mri-field);
  stroke-width: 1.3;
}
</style>
