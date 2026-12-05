# External circuit and process dependencies (not bundled)

For source-code reproducibility, select a single AnalogGym revision and pin it for the **new generation run**. The example configuration uses commit `0a9d139`; verify locally that it contains the intended netlist and testbench:

```bash
git clone https://github.com/CODA-Team/AnalogGym AnalogGym
cd AnalogGym
git checkout 0a9d139
```

The amplifier is expected under `AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3`, with design variables and the ACDC testbench under that checkout. Run validator `--netlist` on your chosen source before producing training records; connectivity and device polarity must match the 24-device manifest.

Install SKY130 PDK/model files **outside this template** and specify their paths locally. Check model licenses and never commit model files or raw simulations unintentionally.

**This directory is for circuit source, not training data.** The sampler will generate all dataset designs independently.
