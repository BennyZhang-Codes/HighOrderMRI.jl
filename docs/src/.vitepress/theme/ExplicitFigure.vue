<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './explicit.svgmath'

const Formula = makeFormula(equations)
</script>

<template>
  <MethodFigure name="explicit" title="Explicit encoding" viewBox="0 0 960 569"
                description="The three implementations evaluate the full phase. A GEMM normal application uses each phase block twice, first for the forward product and then for the adjoint after weighting.">
    <text class="heading" x="16" y="29">(a) Three ways to evaluate the full phase</text>
    <Formula name="phase" x="749" y="29" size="22" />

    <text class="label" x="158" y="80">Array</text>
    <g v-for="i in 3" :key="i" :transform="'translate(77 ' + (100 + 32*(i-1)) + ')'">
      <rect :class="i === 2 ? 'matrix' : 'grid'" width="162" height="26" />
      <path class="grid" d="M27 0V26M54 0V26M81 0V26M108 0V26M135 0V26M0 13H162" />
    </g>
    <path class="time" d="M77 132H239V158H77Z" fill="currentColor" fill-opacity=".12" stroke="currentColor" />
    <text x="158" y="225">Form blocks as needed</text>
    <text class="note" x="158" y="253">CPU or GPU arrays</text>

    <text class="label" x="480" y="80">Direct kernel</text>
    <g v-for="j in 5" :key="j">
      <circle class="space" :cx="390 + 30*(j-1)" cy="115" r="5" />
      <path class="box" :d="'M' + (390 + 30*(j-1)) + ' 124L450 164'" />
    </g>
    <circle class="time" cx="450" cy="174" r="6" />
    <Formula name="entry" x="555" y="163" size="20" />
    <text x="480" y="225">Sum voxel contributions directly</text>
    <text class="note" x="480" y="253">No phase block in memory</text>

    <text class="label" x="802" y="80">GEMM and phase reuse</text>
    <rect class="matrix" x="721" y="100" width="162" height="90" />
    <path class="grid" d="M748 100V190M775 100V190M802 100V190M829 100V190M856 100V190M721 130H883M721 160H883" />
    <rect class="wash" x="778" y="127" width="48" height="36" />
    <Formula name="block" x="802" y="153" size="23" />
    <text x="802" y="225">Keep the block for both products</text>
    <text class="note" x="802" y="253">Optional cache across iterations</text>

    <text class="heading" x="16" y="309">(b) One weighted normal application with GEMM</text>
    <Formula name="coils" x="813" y="308" size="23" />
    <rect class="box" x="16" y="335" width="264" height="101" />
    <text class="label" x="148" y="367">Forward</text>
    <Formula name="forward" x="148" y="409" size="25" />
    <path class="arrow" d="M281 385H331" />
    <rect class="box" x="332" y="335" width="296" height="101" />
    <text class="label" x="480" y="367">Data weights</text>
    <Formula name="weight" x="480" y="409" size="24" />
    <path class="arrow" d="M629 385H679" />
    <rect class="box" x="680" y="335" width="264" height="101" />
    <text class="label" x="812" y="367">Adjoint</text>
    <Formula name="adjoint" x="812" y="409" size="24" />
    <path class="arrow" d="M812 437V472H148V437" />
    <text x="480" y="462">Next sample block</text>
    <rect class="wash" x="16" y="497" width="928" height="65" />
    <text class="label" x="231" y="537">Sum over coils after the last block</text>
    <Formula name="combine" x="683" y="536" size="24" />
  </MethodFigure>
</template>
