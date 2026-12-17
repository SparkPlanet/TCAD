* 8-MOS FreePDK45 Widlar-Mirrored CMOS Voltage Reference (24D, two-sided tolerance band)
.include "surrogate_nfet_freepdk45.spice"
.include "surrogate_pfet_freepdk45.spice"
.include "params.sp"

.options reltol=1e-4 abstol=1e-12 vntol=1e-6 gmin=1e-12

VVDD vdd 0 1.0

* Branch 1: Resistor-biased NMOS reference current generator
Rbias vdd nref 10k
Xmos_4 nref nref 0 0 surrogate_nfet_freepdk45 l=9e-08 w=3.00e-07 scale_vth0={M4_vth0} scale_u0={M4_u0} scale_voff={M4_voff}

* Branch 2: Widlar source-degenerated NMOS current mirror + PMOS diode load
Xmos_0 p1 p1 vdd vdd surrogate_pfet_freepdk45 l=9e-08 w=4.00e-07 scale_vth0={M0_vth0} scale_u0={M0_u0} scale_voff={M0_voff}
Xmos_5 p1 nref nsrc 0 surrogate_nfet_freepdk45 l=9e-08 w=4.00e-07 scale_vth0={M5_vth0} scale_u0={M5_u0} scale_voff={M5_voff}
Rdeg nsrc 0 2.0k

* Branch 3: Mirrored bias branch generating NMOS gate reference
Xmos_1 n2 p1 vdd vdd surrogate_pfet_freepdk45 l=9e-08 w=4.00e-07 scale_vth0={M1_vth0} scale_u0={M1_u0} scale_voff={M1_voff}
Xmos_6 n2 n2 0 0 surrogate_nfet_freepdk45 l=9e-08 w=2.60e-07 scale_vth0={M6_vth0} scale_u0={M6_u0} scale_voff={M6_voff}

* Branch 4: Cascoded PMOS reference current feeding resistive + NMOS output reference
Xmos_2 pmid p1 vdd vdd surrogate_pfet_freepdk45 l=9e-08 w=1.40e-06 scale_vth0={M2_vth0} scale_u0={M2_u0} scale_voff={M2_voff}
Xmos_3 vref p1 pmid vdd surrogate_pfet_freepdk45 l=9e-08 w=1.40e-06 scale_vth0={M3_vth0} scale_u0={M3_u0} scale_voff={M3_voff}
Xmos_7 vref n2 nbot 0 surrogate_nfet_freepdk45 l=9e-08 w=2.20e-07 scale_vth0={M7_vth0} scale_u0={M7_u0} scale_voff={M7_voff}
Rload nbot 0 6.0k
Rout  vref 0 12k

.control
    set numdgt=15
    op
    let vref_err_mv = abs(v(vref) - 0.444182) * 1e3
    echo "Final Measure = $&vref_err_mv"
    quit
.endc
.end
