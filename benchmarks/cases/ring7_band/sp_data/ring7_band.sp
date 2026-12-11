* Lightweight 7-stage ring oscillator period case.
* Failure direction is slow oscillation, so descriptor objective is max.
.include "surrogate_nfet_freepdk45.spice"
.include "surrogate_pfet_freepdk45.spice"
.include "params.sp"

.options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=trap

VVDD vdd 0 1.0

* Seven inverter ring, n0 -> n1 -> ... -> n6 -> n0.
Xmos_0 n1 n0 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M0_vth0} scale_u0={M0_u0} scale_voff={M0_voff}
Xmos_7 n1 n0 0   0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M7_vth0} scale_u0={M7_u0} scale_voff={M7_voff}

Xmos_1 n2 n1 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M1_vth0} scale_u0={M1_u0} scale_voff={M1_voff}
Xmos_8 n2 n1 0   0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M8_vth0} scale_u0={M8_u0} scale_voff={M8_voff}

Xmos_2 n3 n2 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M2_vth0} scale_u0={M2_u0} scale_voff={M2_voff}
Xmos_9 n3 n2 0   0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M9_vth0} scale_u0={M9_u0} scale_voff={M9_voff}

Xmos_3 n4 n3 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M3_vth0} scale_u0={M3_u0} scale_voff={M3_voff}
Xmos_10 n4 n3 0  0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M10_vth0} scale_u0={M10_u0} scale_voff={M10_voff}

Xmos_4 n5 n4 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M4_vth0} scale_u0={M4_u0} scale_voff={M4_voff}
Xmos_11 n5 n4 0  0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M11_vth0} scale_u0={M11_u0} scale_voff={M11_voff}

Xmos_5 n6 n5 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M5_vth0} scale_u0={M5_u0} scale_voff={M5_voff}
Xmos_12 n6 n5 0  0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M12_vth0} scale_u0={M12_u0} scale_voff={M12_voff}

Xmos_6 n0 n6 vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M6_vth0} scale_u0={M6_u0} scale_voff={M6_voff}
Xmos_13 n0 n6 0  0   surrogate_nfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M13_vth0} scale_u0={M13_u0} scale_voff={M13_voff}

C0 n0 0 3f
C1 n1 0 3f
C2 n2 0 3f
C3 n3 0 3f
C4 n4 0 3f
C5 n5 0 3f
C6 n6 0 3f

.ic v(n0)=1.0 v(n1)=0.0 v(n2)=1.0 v(n3)=0.0 v(n4)=1.0 v(n5)=0.0 v(n6)=1.0

.control
    set numdgt=15
    tran 1p 6n uic
    meas tran ring_period TRIG v(n0) VAL=0.5 RISE=5 TARG v(n0) VAL=0.5 RISE=6
    let band_err_ps = abs(ring_period - 4.90236000e-10) * 1e12
    echo "Final Measure = $&band_err_ps"
    quit
.endc
.end
