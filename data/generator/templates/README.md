# ngspice job templates

Rendered by `analoggym_generator.netlist_builder`, one DC and one AC job per newly sampled design.

| file | purpose |
|---|---|
| `tb_dc_op.cir.tmpl` | AnalogGym "DC ALL TB": `xop5` unity-gain buffer on `VVDDdc`, `.op` at the configured temperature. It writes node voltages, `i(VVDDdc)`, `@i.xop5.i0[current]` and 9 BSIM4 parameters per device (`vth vdsat id vds vgs vbs w l m`) through `wrdata`. |
| `tb_ac.cir.tmpl` | AnalogGym "ADM TB": `xop1` with DC feedback through `Lfb` (1 TH) and AC drive into the inverting input through `Cin` (1 TF). Open-loop `A(jw) = -v(opout)/v(signal_in)`. |
| `ideal_amp_calibration.sp` | Single-pole reference amplifier (60 dB, 1 kHz pole) that preflight runs through `tb_ac.cir.tmpl` to prove the sign/phase convention. |

Verified facts the templates rely on (ngspice 44.2, SKY130 AnalogGym PDK):

- SKY130 `xm...` devices are subcircuits. The internal BSIM4 instance is `@m.<inst>.<xm>.m<model>[param]`, e.g. `@m.xop5.xm8.msky130_fd_pr__pfet_01v8[vdsat]`.
- PMOS `vth`, `vdsat`, `id`, `vds` and `vgs` are reported type-normalized (positive); the collector converts them to physical signs.
- W/L parameters are in µm because the PDK sets `.option scale=1.0u`. `@m...[w]` reads back meters, and `m` already includes the subckt multiplier.
- After a failed `.op`, device `@`-parameters still print stale or NaN values, but vectors of the op plot (`v(tprobe)`) do not exist. That is why every DC `wrdata` includes `v(tprobe)`.
- ngspice's last-resort "transient op" can report success when no DC solution exists. The runner treats such solutions as unverified unless `simulation.dc.accept_transient_op_solution` is true.

Placeholders use `{{NAME}}`; rendering fails if any placeholder is left unfilled.
