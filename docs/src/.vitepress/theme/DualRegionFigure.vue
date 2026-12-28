<script setup lang="ts">
import MethodFigure from './MethodFigure.vue'
import { makeFormula } from './formula'
import equations from './dual-region.svgmath'

const Formula = makeFormula(equations)
</script>

<template>
  <MethodFigure name="dual-region" title="Dual Region" viewBox="0 0 960 464"
                description="Use development samples to choose the rank and expand the fit within budget. Frozen factors must pass separate mask and high-offset ROI checks on each of two held-out panels.">
    <text class="heading" x="18" y="33">Build a temporal basis</text>
    <text class="heading" x="515" y="33">Check both regions on each panel</text>
    <rect class="box" x="18" y="57" width="412" height="110" />
    <text class="label" x="224" y="88">Choose rows and voxels</text>
    <text x="224" y="121">Pivoted QR on complex phase samples</text>
    <text class="note" x="205" y="148">Include voxels with large</text>
    <Formula name="roi" x="351" y="148" />
    <path class="arrow" d="M224 168V206" />
    <rect class="box" x="18" y="207" width="412" height="110" />
    <text class="label" x="224" y="239">Fit and rotate the basis</text>
    <text x="224" y="272">Add directions from the residual</text>
    <text class="note" x="224" y="300">Weight the mask and the ROI</text>
    <path class="arrow" d="M224 318V356" />
    <rect class="box" x="18" y="357" width="412" height="92" />
    <text class="label" x="224" y="388">Screen candidate ranks</text>
    <text class="note" x="224" y="424">Check the stored factors before the audit</text>
    <path class="arrow" d="M431 403H472V141H514" />

    <rect class="box" x="515" y="57" width="426" height="137" />
    <text class="label" x="728" y="88">Two development panels</text>
    <Formula name="error" x="728" y="129" size="23" />
    <Formula name="develop" x="728" y="171" size="24" />
    <path class="arrow" d="M728 195V243" />
    <text x="814" y="224">Fix the factors</text>
    <rect class="box" x="515" y="244" width="426" height="108" />
    <text class="label" x="728" y="275">Two held-out panels</text>
    <Formula name="audit" x="728" y="308" size="24" />
    <text class="note" x="728" y="337">Stop if either panel fails</text>
    <path class="arrow" d="M728 353V389" />
    <rect class="box spatial" x="515" y="390" width="426" height="59" />
    <text class="label" x="634" y="427">Accepted model</text>
    <Formula name="model" x="832" y="427" size="24" />
  </MethodFigure>
</template>
