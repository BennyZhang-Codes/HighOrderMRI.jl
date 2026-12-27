<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './weighted-cur.svgmath'

const Formula = makeFormula(equations)
const rows = [104, 131, 149, 176]
const columns = [79, 130, 161, 203]
</script>

<template>
  <MethodFigure name="weighted-cur" title="Weighted CUR" viewBox="0 0 960 688"
                description="Stratified rows and columns define a weighted cross. Fit the spatial coefficients to the rounded temporal factor at each rank. Check the stored factors once on independent mask and ROI samples.">
    <text class="heading" x="15" y="28">(a) Weighted fit</text>
    <text class="heading" x="497" y="28">(b) Rank selection and audit</text>

    <rect class="box" x="16" y="48" width="452" height="199" />
    <text class="label" x="242" y="77">Sample rows and columns by stratum</text>
    <rect class="matrix" x="55" y="94" width="169" height="92" />
    <path class="grid" d="M55 117H224M55 140H224M55 163H224M97 94V186M139 94V186M181 94V186" />
    <g stroke="currentColor" stroke-width="5" opacity=".72">
      <path v-for="y in rows" :key="y" class="time" :d="'M56 ' + y + 'h167'" />
      <path v-for="x in columns" :key="x" class="space" :d="'M' + x + ' 95v90'" />
    </g>
    <g v-for="(y, i) in rows" :key="i">
      <circle v-for="x in columns" :key="x" :cx="x" :cy="y" r="3.5" />
      <circle v-for="j in 4" :key="j" :cx="322 + 22*j" :cy="107 + 22*i" r="4.5" />
    </g>
    <path class="arrow" d="M239 140H315" />
    <Formula name="rows" x="34" y="147" size="23" />
    <Formula name="cols" x="138" y="214" size="23" />
    <Formula name="cross" x="375" y="215" size="23" />
    <path class="arrow" d="M242 248V275" />

    <rect class="box" x="16" y="276" width="452" height="127" />
    <text class="label" x="242" y="306">Weight the intersection</text>
    <Formula name="svd" x="242" y="348" size="23" />
    <text class="note" x="242" y="382">Stratum masses plus extra weight for the ROI</text>
    <path class="arrow" d="M242 404V431" />

    <rect class="box" x="16" y="432" width="452" height="238" />
    <text class="label" x="242" y="463">Refit at each trial rank</text>
    <Formula name="map" x="242" y="504" size="23" />
    <Formula name="round" x="242" y="547" size="23" />
    <path class="arrow" d="M242 558V584" />
    <Formula name="cal" x="139" y="617" size="22" />
    <Formula name="fit" x="352" y="617" size="22" />
    <text class="note" x="242" y="651">Use the rounded calibration rows</text>

    <rect class="box" x="497" y="48" width="358" height="105" />
    <text class="label" x="676" y="79">Test the trial fit</text>
    <Formula name="predict" x="676" y="111" size="23" />
    <text class="note" x="676" y="138">Development samples only</text>
    <path class="arrow" d="M676 154V183" />
    <path class="box" d="M676 184L851 252L676 320L501 252Z" />
    <Formula name="test" x="676" y="258" size="20" />
    <path class="arrow residual" d="M852 252H930V101H856" />
    <text x="888" y="239">No</text>
    <Formula name="next" x="878" y="290" size="20" />
    <path class="arrow" d="M676 321V360" />
    <text x="778" y="347">Yes, keep this rank</text>

    <rect class="box" x="497" y="361" width="447" height="163" />
    <text class="label" x="720" y="392">Build the full factors once</text>
    <Formula name="q" x="720" y="429" size="23" />
    <text class="note" x="720" y="464">Refit from the full temporal factor</text>
    <Formula name="s" x="720" y="500" size="23" />
    <path class="arrow" d="M720 525V553" />
    <rect class="box spatial" x="497" y="554" width="447" height="116" />
    <text class="label" x="720" y="585">Audit the stored factors</text>
    <Formula name="test" x="720" y="620" size="23" />
    <text class="note" x="720" y="652">Held-out rows and voxels. Stop on failure.</text>
  </MethodFigure>
</template>
