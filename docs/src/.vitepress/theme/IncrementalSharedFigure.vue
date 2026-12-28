<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './incremental-shared.svgmath'

const Formula = makeFormula(equations)
const notation = [
  ['index', 'readout / receive-coil indices'],
  ['coil', 'coil sensitivity matrix'],
  ['transform', 'stacked Fourier encoding'],
  ['tolerance', 'relative spatial-factor error tolerance'],
  ['readouts', 'number of readouts'],
  ['norm', 'Frobenius norm'],
  ['adjoint', 'Hermitian transpose'],
]
</script>

<template>
  <MethodFigure name="incremental-shared" title="Incremental Shared" viewBox="0 183 1323 921"
                description="Readouts share a spatial basis. Each readout contributes local modes until its projection meets the tolerance.">
    <!-- (a) All readouts share the same spatial basis. -->
    <g>
      <text class="heading" x="23" y="221">(a) Reconstruction overview</text>
      <g class="note">
        <Formula name="static" x="51" y="251" size="20" />
        <text x="77" y="251" text-anchor="start">+ higher-order phase modulation</text>
        <text x="62" y="304">Samples</text>
        <Formula name="nt" x="62" y="329" />
        <Formula name="indices" x="315" y="315" size="20" :start="true" />
        <text x="181" y="363">Voxels</text>
        <Formula name="nv" x="230" y="363" />
      </g>
      <g v-for="i in 4" :key="i" :transform="`translate(${157 - 9*i} ${253 + 5*i})`">
        <rect class="matrix" width="159" height="68" />
        <path class="grid" d="M26.5 0V68M53 0V68M79.5 0V68M106 0V68M132.5 0V68M0 17H159M0 34H159M0 51H159" />
      </g>
      <rect class="wash" x="179" y="293" width="42" height="29" />
      <Formula name="field" x="200" y="315" size="24" />
      <path class="arrow" d="M200 369V387" />

      <rect class="box" x="19" y="388" width="363" height="272" />
      <text class="label" x="200" y="421">Per-readout low-rank approximation</text>
      <Formula name="local" x="200" y="470" size="23" />
      <path class="arrow spatial" d="M248 478V493" />
      <text class="label" x="200" y="521">Adaptive spatial-basis sharing</text>
      <g v-for="i in 3" :key="i">
        <g :transform="`translate(${92 - 7*i} ${537 + 4*i})`">
          <rect class="spatial-matrix" width="33" height="54" />
          <path class="grid" d="M16.5 0V13M16.5 41V54" />
        </g>
        <g :transform="`translate(${304 - 7*i} ${537 + 4*i})`">
          <rect class="matrix" width="33" height="44" />
          <path class="grid" d="M16.5 0V8M16.5 36V44M0 15H3M30 15H33M0 29H3M30 29H33" />
        </g>
      </g>
      <rect class="spatial-matrix" x="182" y="549" width="44" height="54" />
      <path class="grid" d="M197 549V563M197 589V603M211 549V563M211 589V603" />
      <path class="arrow" d="M125 576H178" />
      <Formula name="spatial" x="88" y="581" size="19" />
      <Formula name="basis" x="204" y="582" />
      <text class="note" x="259" y="582">×</text>
      <Formula name="coeff" x="300" y="577" size="19" />
      <Formula name="spatial" x="88" y="627" size="20" />
      <text x="146" y="627">≈</text>
      <Formula name="basis" x="204" y="627" />
      <text x="259" y="627">×</text>
      <Formula name="coeff" x="300" y="627" size="20" />
      <Formula name="localSize" x="88" y="649" size="19" />
      <Formula name="basisSize" x="204" y="649" size="19" />
      <Formula name="coeffSize" x="300" y="649" size="19" />

      <path class="box" d="M387 388q5 0 5 9V515q0 9 5 9q-5 0-5 9V651q0 9-5 9" />
      <text x="448" y="517">Zoom-in</text>
      <text x="448" y="541">(b)</text>
      <path class="arrow" d="M200 661V680" />
      <rect class="box" x="19" y="681" width="363" height="145" />
      <text class="label" x="200" y="706">Readout-specific temporal factors</text>
      <Formula name="weights" x="200" y="741" size="22" />
      <text class="note" x="200" y="778">Apply zeroth-order phase</text>
      <text class="note" x="177" y="804">Concatenate readouts</text>
      <Formula name="concatenate" x="304" y="804" size="20" />

      <path class="arrow" d="M200 827V846" />
      <rect class="box" x="19" y="847" width="363" height="170" />
      <text class="label" x="200" y="870">Shared encoding operator</text>
      <Formula name="encoding" x="200" y="909" size="21" />
      <g class="note">
        <Formula name="modes" x="65" y="945" size="20" />
        <text x="92" y="945" text-anchor="start">: temporal and spatial factors</text>
        <text x="193" y="970">of shared mode</text>
        <Formula name="rankIndex" x="273" y="970" size="20" />
        <text x="151" y="1004">NUFFT calls per coil:</text>
        <Formula name="calls" x="297" y="1004" size="20" />
      </g>
      <path class="arrow" d="M200 1018V1037" />
      <rect class="box" x="93" y="1038" width="215" height="42" />
      <text class="label" x="200" y="1066">CG reconstruction</text>
    </g>

    <!-- (b) Reproject the current readout after each basis expansion.
         Only a successful projection advances the readout index. -->
    <g>
      <text class="heading" x="441" y="221">(b) Adaptive shared-basis compression</text>
      <rect class="box" x="620" y="255" width="279" height="38" />
      <text x="675" y="281">Initialize</text>
      <Formula name="init" x="809" y="281" size="20" />
      <path class="arrow" d="M760 294V330" />

      <rect class="box" x="540" y="331" width="440" height="42" />
      <text class="label" x="611" y="359">rank-<tspan class="variable">L</tspan> rSVD:</text>
      <Formula name="rsvd" x="828" y="359" />
      <path class="arrow" d="M760 374V398" />

      <rect class="box" x="583" y="399" width="354" height="94" />
      <text class="label" x="750" y="423">Project onto the shared basis</text>
      <Formula name="basis" x="904" y="423" />
      <Formula name="project" x="672" y="452" />
      <Formula name="residual" x="840" y="452" />
      <text x="672" y="480">Coefficients</text>
      <text x="840" y="480">Residual</text>
      <path class="arrow" d="M760 494V521" />

      <path class="box" d="M760 522L872 581L760 640L648 581Z" />
      <Formula name="criterion" x="760" y="586" size="19" />
      <path class="arrow residual" d="M873 581H955" />
      <text x="914" y="568">No</text>
      <rect class="box residual" x="956" y="507" width="346" height="148" />
      <text class="label" x="1129" y="529">Add residual modes</text>
      <Formula name="augmentQ" x="978" y="558" size="20" />
      <text x="1126" y="558">: leading left singular vectors of</text>
      <Formula name="augmentZ" x="1280" y="558" size="20" />
      <Formula name="orthogonal" x="1129" y="587" size="20" />
      <Formula name="append" x="1129" y="616" size="20" />
      <text x="1129" y="644">Zero-pad stored coefficients</text>
      <path class="arrow residual" d="M1129 506V446H938" />

      <path class="arrow" d="M760 641V683" />
      <g class="note">
        <text x="824" y="666">Yes: store</text>
        <Formula name="coeff" x="885" y="666" size="20" />
      </g>
      <path class="box" d="M760 684L854 714L760 744L666 714Z" />
      <Formula name="more" x="760" y="720" size="20" />
      <path class="arrow" d="M665 714H505V352H539" />
      <g class="note">
        <text x="586" y="702">Yes</text>
        <Formula name="next" x="586" y="744" size="20" />
        <text x="789" y="771">No</text>
      </g>
      <path class="arrow" d="M760 745V780" />

      <rect class="box spatial" x="453" y="781" width="614" height="46" />
      <text class="label" x="599" y="811">Orthonormal shared basis</text>
      <Formula name="output" x="826" y="811" size="22" />
      <text x="946" y="811">stored</text>
      <Formula name="stored" x="1020" y="811" />
      <text class="note" x="760" y="852">
        Local rank <tspan class="variable">L</tspan> is fixed; shared rank <tspan class="variable">R</tspan>
        adapts to <tspan class="variable">τ</tspan>.
      </text>
    </g>

    <g>
      <rect class="wash" x="497" y="896" width="744" height="180" />
      <text class="label" x="511" y="926" text-anchor="start">Notation</text>
      <g v-for="([key, description], i) in notation" :key="key"
         :transform="`translate(${i < 4 ? 511 : 881} ${960 + (i % 4) * 33})`">
        <Formula :name="key" x="0" y="0" size="20" :start="true" />
        <text :x="equations[key].width * 0.02 + 2" text-anchor="start">: {{ description }}</text>
      </g>
    </g>
  </MethodFigure>
</template>
