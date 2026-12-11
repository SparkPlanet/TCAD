* Lightweight StrongARM-style dynamic comparator offset / decision-margin case
* Expected decision for nominal input: outn > outp after evaluation.
.include "surrogate_nfet_freepdk45.spice"
.include "surrogate_pfet_freepdk45.spice"
.include "params.sp"

.options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=trap

VVDD vdd 0 1.0
VCLK clk 0 PULSE(0 1.0 0.20n 10p 10p 0.80n 1.60n)
VCLKI clkb 0 PULSE(1.0 0 0.20n 10p 10p 0.80n 1.60n)

* Small differential input around a moderate common-mode voltage.
VINP inp 0 0.555
VINN inn 0 0.545

* Precharge/equalization devices, active while clk is low.
Xmos_0 outp clk vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.80e-07 scale_vth0={M0_vth0} scale_u0={M0_u0} scale_voff={M0_voff} * precharge_p
Xmos_1 outn clk vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.80e-07 scale_vth0={M1_vth0} scale_u0={M1_u0} scale_voff={M1_voff} * precharge_n
Xmos_2 outp clk outn vdd surrogate_pfet_freepdk45 l=5e-08 w=9.00e-08 scale_vth0={M2_vth0} scale_u0={M2_u0} scale_voff={M2_voff} * equalizer

* Cross-coupled PMOS latch pair.
Xmos_3 outp outn vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M3_vth0} scale_u0={M3_u0} scale_voff={M3_voff} * latch_p_left
Xmos_4 outn outp vdd vdd surrogate_pfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M4_vth0} scale_u0={M4_u0} scale_voff={M4_voff} * latch_p_right

* NMOS input pair, tail device, and cross-coupled NMOS latch pair.
Xmos_5 outp inp tail 0 surrogate_nfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M5_vth0} scale_u0={M5_u0} scale_voff={M5_voff} * input_left
Xmos_6 outn inn tail 0 surrogate_nfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M6_vth0} scale_u0={M6_u0} scale_voff={M6_voff} * input_right
Xmos_7 tail clk 0 0 surrogate_nfet_freepdk45 l=5e-08 w=2.40e-07 scale_vth0={M7_vth0} scale_u0={M7_u0} scale_voff={M7_voff} * tail
Xmos_8 outp outn 0 0 surrogate_nfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M8_vth0} scale_u0={M8_u0} scale_voff={M8_voff} * latch_n_left
Xmos_9 outn outp 0 0 surrogate_nfet_freepdk45 l=5e-08 w=1.40e-07 scale_vth0={M9_vth0} scale_u0={M9_u0} scale_voff={M9_voff} * latch_n_right

Coutp outp 0 2f
Coutn outn 0 2f
Ctail tail 0 1f

.ic v(outp)=1.0 v(outn)=1.0 v(tail)=0

.control
    set numdgt=15
    tran 0.5p 1.20n uic
    meas tran voutp_final FIND v(outp) AT=1.00n
    meas tran voutn_final FIND v(outn) AT=1.00n
    let comp_margin = voutn_final - voutp_final
    echo "Final Measure = $&comp_margin"
    quit
.endc
.end
