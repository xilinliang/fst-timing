# FST timing study

Tools to look at the timing information (charge in each APV time bin) of the
STAR Forward Silicon Tracker (FST) raw hits and hits.

- `plot_fst_timing.py`: makes timing plots straight from a **MuDst**
  (`FstRawHit` / `FstHit` branches) or from the `fstTiming` tree written by the maker below.
- `StRoot/StFstTimingTreeMaker/`: optional STAR maker that writes a flat `fstTiming`
  tree from StEvent. **Draft, not compiled yet** against STAR libraries.
- `docs/example_plots_slowsim_mu/`: example output from a slow-simulation mu- MuDst.

## Python setup at SDCC

uproot and the STAR ROOT environment don't mix well, so run the script in a plain
Python venv **outside** `starver`:

```bash
python3 -m venv ~/fstenv
source ~/fstenv/bin/activate
pip install -r requirements.txt      # uproot awkward numpy matplotlib
```

## Making plots

```bash
source ~/fstenv/bin/activate
python plot_fst_timing.py input.MuDst.root plots/
# or, from the maker output
python plot_fst_timing.py fstTiming.root plots/
```

Output (`plots/`):

| file | content |
|---|---|
| `1_max_time_bin.png` | max-ADC time bin for all raw hits, seed strips, clusters; by disk and inner/outer sensor |
| `2_avg_pulse.png` | average normalized pulse shape of seed strips (1 time bin = 26.65 ns) |
| `3_ratio_scatter.png` | q(tb0)/q(tb1) vs q(tb2)/q(tb1) for seed strips with q1/err1 > 5 |
| `4_time_per_apv.png` | charge-weighted mean time per wedge r-strip row (geoId/128; one row spans 4 APV chips) |
| `5_time_vs_charge.png` | weighted time vs peak charge (time walk) |
| `6_time_map_geo.png` | mean time per APV chip (channelId/128) as a map: disk x sector x chip slot in wedge (0-3 inner, 4-7 outer, ordered in phi), labelled with each wedge's RDO/ARM/group |
| `6b_time_vs_rstrip.png` | time relative to the chip mean vs r-strip (radius) |
| `7_time_vs_readout.png` | mean time per APV in readout order (RDO/ARM/APV), and per readout group (8 APVs) vs per wedge inner/outer half |
| `8_early_fraction_map.png` | fraction of hits in the "early" box of the ratio plot, same map as plot 6 |
| `9_early_vs_readout.png` | early fraction in readout order, and early fraction vs APV mean time |
| `10_ratio_by_rdo.png` | bin-ratio scatter split by RDO (log colour) |
| `11_early_hit_properties.png` | charge of early vs other hits; per-event early fraction vs a binomial (independent hits); early fraction vs event order |
| `apv_timing_table.csv` | one row per APV chip: RDO/ARM/APV, wedge, sensor, phi slot, counts, mean time, early fraction, fraction peaking in TB0 |
| `group_timing_table.csv` | one row per readout group (RDO/ARM/APV 0-7 or 8-15 = one wedge): mean time and offset from the median |

An APV chip reads 4 r-strips x 32 phi-strips, so chips are identified by channelId/128; their place in the detector is taken from their hits.
Unread time bins may be stored as 0 or -999; the script finds the number of read-out bins itself.

Several input files: `python plot_fst_timing.py "dir/*.MuDst.root" plots/` (quote the glob).
The "early" box is set by `EARLY_R0` / `EARLY_R2` at the top of the script. The script also prints a
summary: mean time and early fraction by disk, inner/outer, RDO, ARM and readout group, the APVs with the
most early hits, and whether early hits come in whole events (variance over binomial >> 1) or independently.

If the MuDst `FstRawHit` branches are empty in every event, the script stops with a
message: the chain did not save FST raw hits (see below).

## Getting FST raw hits into the MuDst (simulation)

The default `fstFastSim` produces no raw hits. Use the slow simulator and keep the raw hits:

```
_fstChain = "fstSlowSim,fst,fstMuRawHit"
```

In some library versions `StFstSlowSimMaker` ends up **after** the raw-hit maker in the
chain, and the raw-hit branches stay empty. Fix: in `StRoot/StBFChain/BigFullChain.h`,
move the `fstSlowSim` entry so it comes **above** the `fst` entry, then rebuild
StBFChain (`cons`) in your local area.

Note: the slow simulator uses a fixed pulse shape (borrowed from the IST), so the
simulated timing only checks the machinery. Real-data MuDsts are needed for the
actual timing study.

## Optional: `StFstTimingTreeMaker`

Writes tree `fstTiming` with per-event raw hits (all 9 time bins) and hits.

1. Copy `StRoot/StFstTimingTreeMaker` into your STAR work area and `cons`.
2. Add chain option `fstEvtRawHit` so `StFstRawHitMaker` copies raw hits into StEvent.
3. Add the maker after the FST makers, e.g.:

```cpp
gSystem->Load("StFstTimingTreeMaker");
StFstTimingTreeMaker *ft = new StFstTimingTreeMaker();
ft->setOutputFile("fstTiming.root");
// ft->setSeedOnly(true);   // smaller files: keep only seed strips
chain->AddAfter("FstClusterMaker" /* or the maker name in your chain */, ft);
```

### Tree `fstTiming`
- event: `runId`, `eventId`, `vz`
- raw hits (`nRaw`): `rDisk`, `rWedge`, `rRStrip` (0-3 inner, 4-7 outer), `rPhiStrip`, `rRdo`,
  `rArm`, `rApv` (electronic, 0-15 per ARM), `rChan`, `rGeoId` (geoId/128 = geometric APV 0-287),
  `rChannelId`, `rNTb` (filled time bins), `rMaxTb`, `rSeed`, `rIdTruth`,
  `rQ[9]`, `rQErr[9]` (ped+CMN subtracted, gain applied; unfilled bins = -999)
- hits (`nHit`): `hDisk`, `hWedge`, `hSensor`, `hApv`, `hMaxTb`, `hNRaw`, `hNRawR`, `hNRawPhi`,
  `hIdTruth`, `hQ`, `hQErr`, `hMeanR`, `hMeanPhi`, `hX`, `hY`, `hZ`

Written against the FST classes in StEvent (`StFstRawHit`, `StFstHit`, `StFstEvtCollection`).

## Reference
FST NIM paper: arXiv:2407.09952.
