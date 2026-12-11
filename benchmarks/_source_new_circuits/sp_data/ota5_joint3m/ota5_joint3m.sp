* Lightweight 5T OTA low-frequency linear-gain case.
* Failure direction is low gain, so descriptor objective is min.
.include "surrogate_nfet_freepdk45.spice"
.include "surrogate_pfet_freepdk45.spice"
.include "params.sp"

.options reltol=1e-3 abstol=1e-12 vntol=1e-6 gmin=1e-12

VVDD vdd 0 1.0
VINP inp 0 DC 0.55 AC 0.5
VINN inn 0 DC 0.55 AC -0.5
VBIAS vbias 0 0.62

* PMOS current-mirror active load.
Xmos_0 nload nload vdd vdd surrogate_pfet_freepdk45 l=6e-08 w=3.00e-07 scale_vth0={M0_vth0} scale_u0={M0_u0} scale_voff={M0_voff}
Xmos_1 out   nload vdd vdd surrogate_pfet_freepdk45 l=6e-08 w=3.00e-07 scale_vth0={M1_vth0} scale_u0={M1_u0} scale_voff={M1_voff}

* NMOS differential pair and tail current source.
Xmos_2 nload inp tail 0 surrogate_nfet_freepdk45 l=6e-08 w=2.00e-07 scale_vth0={M2_vth0} scale_u0={M2_u0} scale_voff={M2_voff}
Xmos_3 out   inn tail 0 surrogate_nfet_freepdk45 l=6e-08 w=2.00e-07 scale_vth0={M3_vth0} scale_u0={M3_u0} scale_voff={M3_voff}
Xmos_4 tail vbias 0 0 surrogate_nfet_freepdk45 l=6e-08 w=2.40e-07 scale_vth0={M4_vth0} scale_u0={M4_u0} scale_voff={M4_voff}

Cload out 0 8f
Rleak out 0 1e12

.control
    set numdgt=15
    op
    let idd_ua = -i(vvdd) * 1e6
    set idd_val = $&idd_ua
    ac dec 20 1e3 1e8
    meas ac ota_gain_vv FIND vm(out) AT=1e6
    let g_safe = (ota_gain_vv + 1e-6 + abs(ota_gain_vv - 1e-6)) / 2
    let m_gain = (-20 * log10(g_safe) + 19.643) / 29.193
    let m_pwr = ($idd_val - 24.509) / 10.912
    let m_joint = (m_gain + m_pwr + abs(m_gain - m_pwr)) / 2
    echo "Final Measure = $&m_joint"
    quit
.endc
.end
