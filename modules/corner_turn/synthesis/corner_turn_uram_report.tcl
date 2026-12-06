# corner_turn_uram_report.tcl -- como quedo la URAM en un checkpoint de corner_turn.
#
# No sintetiza nada: abre un .dcp que ya existe (el de run_regression_synth o el de
# run_regression_impl) y lista, por cada URAM288: el orden en la cascada, los registros
# que uso Vivado (IREG_PRE, OREG, REG_CAS; UG573 v1.14 cap. 2, tabla de atributos), el modo
# del byte write enable, y el sitio y la region de reloj (en el de implementacion).
#
# Uso, desde modules/corner_turn:
#   vivado -mode batch -nojournal -nolog -notrace -source synthesis/corner_turn_uram_report.tcl \
#          -tclargs build/synthesis/a_rd8/synthesis/checkpoints/synth.dcp
#   (o -tclargs -part xck26-sfvc784-2LV-c para probar el script con un diseno vacio)

if {[llength $argv] < 1} {
    puts stderr "uso: ... -tclargs <checkpoint.dcp> | -part <part>"
    exit 1
}
if {[lindex $argv 0] eq "-part"} {
    link_design -part [lindex $argv 1]
} else {
    open_checkpoint [lindex $argv 0]
}

set props {CASCADE_ORDER_A CASCADE_ORDER_B IREG_PRE_A IREG_PRE_B OREG_A OREG_B REG_CAS_A REG_CAS_B BWE_MODE_A BWE_MODE_B}
set cells [lsort -dictionary [get_cells -quiet -hierarchical -filter {REF_NAME =~ URAM288*}]]
puts "== URAM288: [llength $cells] celdas"
puts [format "%-60s %-8s %-8s %-6s %-6s %-6s %-6s %-6s %-6s %-20s %-16s %s" \
      NAME CASC_A CASC_B IPRE_A IPRE_B OREG_A OREG_B CAS_A CAS_B BWE_A/B LOC REGION]
array set n_cas {}
foreach c $cells {
    set v {}
    foreach p $props { lappend v [get_property -quiet $p $c] }
    set loc [get_property -quiet LOC $c]
    set cr ""
    if {$loc ne ""} { set cr [get_property -quiet CLOCK_REGION [get_sites -quiet $loc]] }
    puts [format "%-60s %-8s %-8s %-6s %-6s %-6s %-6s %-6s %-6s %-20s %-16s %s" \
          $c [lindex $v 0] [lindex $v 1] [lindex $v 2] [lindex $v 3] [lindex $v 4] [lindex $v 5] \
          [lindex $v 6] [lindex $v 7] "[lindex $v 8]/[lindex $v 9]" $loc $cr]
    foreach k {6 7} { if {[lindex $v $k] eq "TRUE"} { incr n_cas($k) } }
}
puts "== REG_CAS_A = TRUE en [expr {[info exists n_cas(6)] ? $n_cas(6) : 0}] URAM; REG_CAS_B = TRUE en [expr {[info exists n_cas(7)] ? $n_cas(7) : 0}]"
puts "== registros que quedaron en la fabrica sobre el camino de lectura (r_rd*):"
puts "   [llength [get_cells -quiet -hierarchical -filter {NAME =~ *g_mem_infer.r_rd_reg* && IS_PRIMITIVE}]] FF"
