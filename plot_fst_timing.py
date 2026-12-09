#!/usr/bin/env python3
"""First FST timing plots from a MuDst (FstRawHit/FstHit branches) or from the
fstTiming tree written by StFstTimingTreeMaker.

Usage: python plot_fst_timing.py file.MuDst.root|fstTiming.root [outdir]
Needs: uproot, awkward, numpy, matplotlib
"""
import sys, os
import numpy as np, awkward as ak, uproot
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

fn = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "fst_timing_plots"
os.makedirs(out, exist_ok=True)
f = uproot.open(fn)
if "MuDst" in f:
    # Read FST raw hits / hits straight from a MuDst (StMuFstRawHit / StMuFstHit)
    t = f["MuDst"]
    R, Hh = "FstRawHit/FstRawHit.", "FstHit/FstHit."
    raw = t.arrays([R + "mCharge[9]", R + "mChargeErr[9]", R + "mMaxTimeBin", R + "mSeedhitflag", R + "mGeoId",
                    Hh + "mMaxTimeBin"], library="ak")
    if ak.sum(ak.num(raw[R + "mGeoId"])) == 0:
        sys.exit("MuDst has FstRawHit branches but they are empty in every event: "
                 "the chain did not write FST raw hits (needs StFstRawHitMaker with fstEvtRawHit).")
    geo = raw[R + "mGeoId"]
    q9 = raw[R + "mCharge[9]"]
    a = ak.zip({"rQ": q9, "rQErr": raw[R + "mChargeErr[9]"],
                "rNTb": ak.sum(q9 > -998, axis=-1), "rMaxTb": raw[R + "mMaxTimeBin"],
                "rSeed": raw[R + "mSeedhitflag"], "rGeoId": geo,
                "rDisk": 1 + geo // 12288, "rRStrip": (geo % 1024) // 128}, depth_limit=1)
    a = ak.Array({**{k: a[k] for k in a.fields}, "hMaxTb": raw[Hh + "mMaxTimeBin"]})
else:
    a = f["fstTiming"].arrays(library="ak")

# ---- raw hits, flattened
q    = ak.to_numpy(ak.flatten(a.rQ))          # (N, 9)
qe   = ak.to_numpy(ak.flatten(a.rQErr))
ntb  = ak.to_numpy(ak.flatten(a.rNTb))
mtb  = ak.to_numpy(ak.flatten(a.rMaxTb))
seed = ak.to_numpy(ak.flatten(a.rSeed))
disk = ak.to_numpy(ak.flatten(a.rDisk))
rstr = ak.to_numpy(ak.flatten(a.rRStrip))
apvg = (ak.to_numpy(ak.flatten(a.rGeoId)) // 128)   # geometric APV index 0..287
NTB  = int(np.bincount(ntb).argmax()) if len(ntb) else 0
print(f"{len(q)} raw hits, time bins per hit: {dict(zip(*np.unique(ntb, return_counts=True)))}")
sel = ntb == NTB
q, qe, mtb, seed, disk, rstr, apvg = q[sel], qe[sel], mtb[sel], seed[sel], disk[sel], rstr[sel], apvg[sel]
q = q[:, :NTB]; qe = qe[:, :NTB]
inner = rstr < 4
tb = np.arange(NTB)

def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(out, name), dpi=120); plt.close()

# 1) max time bin: hits / seed strips / all strips
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bins = np.arange(NTB + 1) - 0.5
hm = ak.to_numpy(ak.flatten(a.hMaxTb))
for x, lab in [(mtb, "all raw hits"), (mtb[seed == 1], "seed strips"), (hm, "clusters (StFstHit)")]:
    ax[0].hist(x, bins=bins, histtype="step", density=True, label=lab)
ax[0].set(xlabel="max-ADC time bin", ylabel="fraction", title="Max time bin"); ax[0].legend()
for d in (1, 2, 3):
    for inn, ls in [(True, "-"), (False, "--")]:
        m = (disk == d) & (inner == inn) & (seed == 1)
        if m.any(): ax[1].hist(mtb[m], bins=bins, histtype="step", ls=ls, density=True,
                               label=f"disk {d} {'inner' if inn else 'outer'}")
ax[1].set(xlabel="max-ADC time bin", title="Seed strips by disk / sensor"); ax[1].legend(fontsize=7)
save("1_max_time_bin.png")

# 2) average normalized pulse shape (seed strips)
qmax = q.max(axis=1, keepdims=True); qmax[qmax <= 0] = np.nan
qn = q / qmax
fig, ax = plt.subplots(figsize=(5, 4))
for inn, lab in [(True, "inner"), (False, "outer")]:
    m = (seed == 1) & (inner == inn)
    if m.any():
        ax.errorbar(tb * 26.65, np.nanmean(qn[m], 0), yerr=np.nanstd(qn[m], 0) / np.sqrt(m.sum()), marker="o", label=lab)
ax.set(xlabel="time (ns) = time bin x 26.65", ylabel="<q(tb)/q(max)>", title="Average pulse, seed strips"); ax.legend()
save("2_avg_pulse.png")

# 3) ratio scatter q0/q1 vs q2/q1 (3 bins) or neighbour ratios around the peak
if NTB >= 3:
    good = (seed == 1) & (q[:, 1] / np.where(qe[:, 1] > 0, qe[:, 1], np.nan) > 5)
    r0 = q[good, 0] / q[good, 1]; r2 = q[good, 2] / q[good, 1]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    h = ax.hist2d(r0, r2, bins=60, range=[[0, 2], [0, 2]], cmin=1)
    plt.colorbar(h[3], ax=ax)
    ax.set(xlabel="q(tb0)/q(tb1)", ylabel="q(tb2)/q(tb1)", title="Bin ratios (seed, q1/err1>5)")
    save("3_ratio_scatter.png")

# 4) weighted mean time per geometric APV
qp = np.clip(q, 0, None); w = qp.sum(1)
tbar = np.where(w > 0, (qp * tb).sum(1) / np.where(w > 0, w, 1), np.nan)
m = seed == 1
cnt = np.bincount(apvg[m], minlength=288)
mean = np.bincount(apvg[m], weights=np.nan_to_num(tbar[m]), minlength=288) / np.where(cnt > 0, cnt, np.nan)
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(np.arange(288), mean, ".", ms=4)
for k in (96, 192): ax.axvline(k, color="gray", lw=0.5)
ax.set(xlabel="geometric APV index (geoId/128; 96 per disk)", ylabel="<weighted time bin>", title="Mean time per APV (seed strips)")
save("4_time_per_apv.png")

# 5) time vs charge (walk)
fig, ax = plt.subplots(figsize=(5, 4))
qpk = q[m].max(1)
h = ax.hist2d(qpk, tbar[m], bins=[50, 40], range=[[0, np.nanpercentile(qpk, 99) if len(qpk) else 1], [0, NTB - 1]], cmin=1)
plt.colorbar(h[3], ax=ax)
ax.set(xlabel="peak charge (ADC x gain)", ylabel="weighted time bin", title="Time vs charge (seed strips)")
save("5_time_vs_charge.png")
print("plots written to", out)
