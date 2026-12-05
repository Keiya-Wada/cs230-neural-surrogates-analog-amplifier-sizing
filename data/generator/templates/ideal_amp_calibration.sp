* Reference amplifier for the AC sign/phase calibration (preflight only).
* A(s) = A0 / (1 + s/(2*pi*fp)) with A0 = 1000 (60 dB) and fp = 1 kHz; same pin order as AnalogGym:
* gnda vdda vinn vinp vout
.subckt ideal_amp_calibration gnda vdda vinn vinp vout
G1 0 x vinp vinn 1m
R1 x 0 1Meg
C1 x 0 '1/(2*3.14159265358979*1e3*1e6)'
E1 vout 0 x 0 1
.ends ideal_amp_calibration
