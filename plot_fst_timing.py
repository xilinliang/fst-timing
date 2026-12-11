#!/usr/bin/env python3
"""FST timing plots from a MuDst (FstRawHit/FstHit branches) or from the
fstTiming tree written by StFstTimingTreeMaker.

Usage: python plot_fst_timing.py file.MuDst.root|fstTiming.root [outdir]
       several inputs: python plot_fst_timing.py "dir/*.MuDst.root" outdir   (quote the glob)
Needs: uproot, awkward, numpy, matplotlib

Plots 1-5: basic timing. Plots 6-11: per-APV offsets mapped to disk / sector /
inner-outer and to the readout (RDO / ARM / APV group), plus where the "early"
population of the bin-ratio plot comes from. Tables are written to
apv_timing_table.csv (per chip) and group_timing_table.csv (per readout group) and a text summary is printed.

Mapping (StFstConsts.h / StFstRawHit.cxx):
  geoId:     disk = 1 + geoId/12288, wedge = 1 + geoId/1024 (1-36), sector = (wedge-1)%12 + 1,
             rstrip = (geoId%1024)/128 (0-3 inner sensor, 4-7 outer sensors), phistrip = geoId%128.
             One APV chip reads 4 r-strips x 32 phi-strips, so a chip is channelId/128, not geoId/128;
             each chip's wedge / sensor / phi slot is taken from its hits.
  channelId: rdo = 1 + ch/6144 (1-6), arm = (ch%6144)/2048 (0-2), apv = (ch%2048)/128 (0-15),
             readout group = apv/8 (0: APV 0-7, 1: APV 8-15); electronic APV index = ch/128 (0-287)
"""
import sys, os, glob
import numpy as np, awkward as ak, uproot
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# "early" population in q0/q1 vs q2/q1 (box around the second blob seen in pp508 data)
EARLY_R0 = (1.15, 1.45)
EARLY_R2 = (0.60, 0.92)
MIN_HITS_APV = 30          # APVs with fewer good seed hits are left blank in the maps

args = sys.argv[1:]
files = sorted(sum([glob.glob(p) or [p] for p in args[0].split()], []))
out = args[1] if len(args) > 1 else "fst_timing_plots"
os.makedirs(out, exist_ok=True)

# ------------------------------------------------------------------ read input
def read_one(fn, ev0):
    f = uproot.open(fn)
    if "MuDst" in f:
        t = f["MuDst"]
        R, Hh = "FstRawHit/FstRawHit.", "FstHit/FstHit."
        raw = t.arrays([R + "mCharge[9]", R + "mChargeErr[9]", R + "mMaxTimeBin", R + "mSeedhitflag",
                        R + "mGeoId", R + "mChannelId", Hh + "mMaxTimeBin"], library="ak")
        d = dict(q=raw[R + "mCharge[9]"], qe=raw[R + "mChargeErr[9]"], mtb=raw[R + "mMaxTimeBin"],
                 seed=raw[R + "mSeedhitflag"], geo=raw[R + "mGeoId"], ch=raw[R + "mChannelId"])
        hm = raw[Hh + "mMaxTimeBin"]
    else:
        a = f["fstTiming"].arrays(library="ak")
        d = dict(q=a.rQ, qe=a.rQErr, mtb=a.rMaxTb, seed=a.rSeed, geo=a.rGeoId, ch=a.rChannelId)
        hm = a.hMaxTb
    ev = ak.broadcast_arrays(ev0 + ak.local_index(d["geo"], axis=0), d["geo"])[0]
    flat = {k: ak.to_numpy(ak.flatten(v)) for k, v in d.items()}
    flat["ev"] = ak.to_numpy(ak.flatten(ev))
    return flat, ak.to_numpy(ak.flatten(hm)), len(d["geo"])

parts, hms, nev = [], [], 0
for fn in files:
    p, h, n = read_one(fn, nev); parts.append(p); hms.append(h); nev += n
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
hm = np.concatenate(hms)
if len(D["geo"]) == 0:
    sys.exit("FST raw-hit branches are empty in every event: the chain did not write FST raw hits "
             "(needs StFstRawHitMaker with fstEvtRawHit).")

q9 = D["q"].astype(float)
filled = (q9 > -998)
# unread time bins are -999 in some productions and 0 in others: count a bin as read out if it is
# non-zero in more than 1% of the hits
NTB_READ = int(np.max(np.nonzero(((q9 != 0) & filled).mean(0) > 0.01)[0], initial=-1)) + 1
ntb = np.minimum(filled.sum(1), NTB_READ)
NTB = int(np.bincount(ntb).argmax())
print(f"{len(files)} file(s), {nev} events, {len(q9)} raw hits, time bins per hit: "
      f"{dict(zip(*np.unique(ntb, return_counts=True)))}")
sel = ntb == NTB
q, qe = q9[sel, :NTB], D["qe"][sel, :NTB].astype(float)
mtb, seed, geo, ch, ev = (D[k][sel].astype(int) for k in ("mtb", "seed", "geo", "ch", "ev"))
disk   = 1 + geo // 12288
wedge  = 1 + geo // 1024                 # 1-36
rstr   = (geo % 1024) // 128             # 0-7 (= geometric APV within the wedge)
apvg   = geo // 128                      # r-strip row of a wedge 0-287 (NOT a chip: spans 4 APVs)
inner  = rstr < 4
rdo    = 1 + ch // 6144
arm    = (ch % 6144) // 2048
apve   = (ch % 2048) // 128              # electronic APV 0-15 on the ARM
grp    = apve // 8                       # readout group on the ARM
apvx   = ch // 128                       # electronic APV index 0-287 = (rdo-1)*48 + arm*16 + apv
tb = np.arange(NTB)

def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(out, name), dpi=120); plt.close()

# per-hit quantities
qp = np.clip(q, 0, None); w = qp.sum(1)
tbar = np.where(w > 0, (qp * tb).sum(1) / np.where(w > 0, w, 1), np.nan)   # charge-weighted time bin
qpk = q.max(1)
m = seed == 1
pk = min(1, NTB - 1)
good = m & (q[:, pk] / np.where(qe[:, pk] > 0, qe[:, pk], np.nan) > 5)       # seed strips, q1/err1 > 5
with np.errstate(divide="ignore", invalid="ignore"):
    r0 = q[:, 0] / q[:, pk] if NTB >= 2 else np.full(len(q), np.nan)
    r2 = q[:, 2] / q[:, pk] if NTB >= 3 else np.full(len(q), np.nan)
early = good & (r0 > EARLY_R0[0]) & (r0 < EARLY_R0[1]) & (r2 > EARLY_R2[0]) & (r2 < EARLY_R2[1])

# ------------------------------------------------------------------ plots 1-5
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bins = np.arange(NTB + 1) - 0.5
for x, lab in [(mtb, "all raw hits"), (mtb[m], "seed strips"), (hm, "clusters (StFstHit)")]:
    ax[0].hist(x, bins=bins, histtype="step", density=True, label=lab)
ax[0].set(xlabel="max-ADC time bin", ylabel="fraction", title="Max time bin"); ax[0].legend()
for d in (1, 2, 3):
    for inn, ls in [(True, "-"), (False, "--")]:
        mm = (disk == d) & (inner == inn) & m
        if mm.any(): ax[1].hist(mtb[mm], bins=bins, histtype="step", ls=ls, density=True,
                                label=f"disk {d} {'inner' if inn else 'outer'}")
ax[1].set(xlabel="max-ADC time bin", title="Seed strips by disk / sensor"); ax[1].legend(fontsize=7)
save("1_max_time_bin.png")

qmax = q.max(axis=1, keepdims=True); qmax[qmax <= 0] = np.nan
qn = q / qmax
fig, ax = plt.subplots(figsize=(5, 4))
for inn, lab in [(True, "inner"), (False, "outer")]:
    mm = m & (inner == inn)
    if mm.any():
        ax.errorbar(tb * 26.65, np.nanmean(qn[mm], 0), yerr=np.nanstd(qn[mm], 0) / np.sqrt(mm.sum()), marker="o", label=lab)
ax.set(xlabel="time (ns) = time bin x 26.65", ylabel="<q(tb)/q(max)>", title="Average pulse, seed strips"); ax.legend()
save("2_avg_pulse.png")

if NTB >= 3:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    h = ax.hist2d(r0[good], r2[good], bins=60, range=[[0, 2], [0, 2]], cmin=1)
    plt.colorbar(h[3], ax=ax)
    ax.add_patch(plt.Rectangle((EARLY_R0[0], EARLY_R2[0]), np.ptp(EARLY_R0), np.ptp(EARLY_R2), fill=False, ec="r", lw=1))
    ax.set(xlabel="q(tb0)/q(tb1)", ylabel="q(tb2)/q(tb1)", title="Bin ratios (seed, q1/err1>5); red: 'early' box")
    save("3_ratio_scatter.png")

def per_index(idx, n, x, sel):
    """count, mean and error of the mean of x per index, for hits in sel"""
    i, v = idx[sel], np.nan_to_num(x[sel])
    c = np.bincount(i, minlength=n).astype(float)
    s = np.bincount(i, weights=v, minlength=n); s2 = np.bincount(i, weights=v * v, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = s / c; err = np.sqrt(np.maximum(s2 / c - mu * mu, 0) / c)
    return c, mu, err

cnt_g, mean_g, err_g = per_index(apvg, 288, tbar, m)   # per r-strip row of a wedge (128 phi strips, 4 chips)
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(np.arange(288), mean_g, ".", ms=4)
for k in (96, 192): ax.axvline(k, color="gray", lw=0.5)
ax.set(xlabel="wedge r-strip row = geoId/128 (8 per wedge, 96 per disk)", ylabel="<weighted time bin>", title="Mean time per wedge r-strip row (seed strips)")
save("4_time_per_apv.png")

fig, ax = plt.subplots(figsize=(5, 4))
h = ax.hist2d(qpk[m], tbar[m], bins=[50, 40], range=[[0, np.nanpercentile(qpk[m], 99) if m.any() else 1], [0, NTB - 1]], cmin=1)
plt.colorbar(h[3], ax=ax)
ax.set(xlabel="peak charge (ADC x gain)", ylabel="weighted time bin", title="Time vs charge (seed strips)")
save("5_time_vs_charge.png")

# ------------------------------------------------------------------ per-APV (chip) table
# A chip (APV, 128 channels) is channelId/128. It does NOT equal geoId/128: one APV reads
# 4 r-strips x 32 phi-strips (the CMN is computed per APV per r-strip), so geoId/128 (one r-strip
# row of a wedge, 128 phi strips) is spread over 4 chips. Each chip's place in the detector is
# taken from its hits: wedge, inner/outer sensor, and its phi position (slot 0-3) on that sensor.
chips = np.arange(288)
def modal(x, n):
    c = np.zeros((288, n), int); np.add.at(c, (apvx, x), 1)
    return c.argmax(1), c.sum(1) > 0, (c.max(1) / np.maximum(c.sum(1), 1))
c_w, has, pur_w = modal(wedge - 1, 36)
c_o, _, pur_o = modal((~inner).astype(int), 2)
phis = geo % 128
c_phi = np.array([np.median(phis[apvx == k]) if h else np.nan for k, h in zip(chips, has)])
c_slot = np.full(288, -1)
for wv in range(36):
    for ov in (0, 1):
        ks = chips[has & (c_w == wv) & (c_o == ov)]
        for r_, k in enumerate(ks[np.argsort(c_phi[ks])]): c_slot[k] = 4 * ov + min(r_, 3)
bad = has & ((pur_w < 0.99) | (pur_o < 0.99))
if bad.any(): print(f"WARNING: {bad.sum()} chips have hits in more than one wedge or sensor, e.g. elecApv {chips[bad][:5]}")

cnt, mu_t, er_t = per_index(apvx, 288, tbar, good)
_, fr_e, _ = per_index(apvx, 288, early.astype(float), good)
_, fr_tb0, _ = per_index(apvx, 288, (mtb == 0).astype(float), good)
_, mu_q, _ = per_index(apvx, 288, qpk, good)
ok = (cnt >= MIN_HITS_APV) & has
c_disk, c_sec = 1 + c_w // 12, c_w % 12 + 1
c_rdo, c_arm, c_apv = 1 + chips // 48, (chips % 48) // 16, chips % 16
with open(os.path.join(out, "apv_timing_table.csv"), "w") as fo:
    fo.write("elecApv,rdo,arm,apv,group,disk,sector,wedge,sensor,slot,medianPhiStrip,nGoodSeed,meanTime,meanTimeErr,fracEarly,fracMaxTb0,meanPeakQ\n")
    for k in chips:
        if not has[k]: continue
        fo.write(f"{k},{c_rdo[k]},{c_arm[k]},{c_apv[k]},{c_apv[k] // 8},{c_disk[k]},{c_sec[k]},{c_w[k] + 1},"
                 f"{'outer' if c_o[k] else 'inner'},{c_slot[k]},{c_phi[k]:.0f},{int(cnt[k])},{mu_t[k]:.4f},{er_t[k]:.4f},"
                 f"{fr_e[k]:.4f},{fr_tb0[k]:.4f},{mu_q[k]:.1f}\n")

def wedge_label(d, s):
    k = chips[has & (c_w == d * 12 + s)]
    return f"R{c_rdo[k[0]]}\nA{c_arm[k[0]]}G{c_apv[k[0]] // 8}" if len(k) else ""

def geo_maps(val, title, fname, cmap="viridis", vmin=None, vmax=None):
    """3 panels (disks): columns = sector 1-12, rows = chip slot in wedge (0-3 inner, 4-7 outer, ordered in phi)"""
    v = np.full((3, 12, 8), np.nan)
    for k in chips[ok & (c_slot >= 0)]: v[c_disk[k] - 1, c_sec[k] - 1, c_slot[k]] = val[k]
    lo = np.nanmin(v) if vmin is None else vmin; hi = np.nanmax(v) if vmax is None else vmax
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for d in range(3):
        im = ax[d].imshow(v[d].T, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, extent=[0.5, 12.5, -0.5, 7.5])
        ax[d].axhline(3.5, color="w", lw=1.5)
        for s in range(12): ax[d].text(s + 1, 7.7, wedge_label(d, s), ha="center", va="bottom", fontsize=5.5)
        ax[d].set(xlabel="sector", ylabel="APV chip in wedge (0-3 inner | 4-7 outer, by phi)", xticks=range(1, 13))
        ax[d].set_title(f"disk {d + 1}", pad=24)
        plt.colorbar(im, ax=ax[d])
    fig.suptitle(title + "   (labels: RDO / ARM / group of each wedge)")
    save(fname)

def elec_plot(ax, val, err, ylabel):
    """value vs electronic APV index 0-287, coloured by disk; ARM and RDO boundaries, group-1 shading"""
    for k in range(0, 288, 16): ax.axvspan(k + 7.5, k + 15.5, color="0.93", lw=0)
    for k in range(16, 288, 16): ax.axvline(k - 0.5, color="0.7", lw=0.5)
    for k in range(48, 288, 48): ax.axvline(k - 0.5, color="k", lw=1)
    for d, c in zip((1, 2, 3), ("C0", "C1", "C2")):
        s = ok & (c_disk == d)
        ax.errorbar(chips[s], val[s], yerr=None if err is None else err[s], fmt=".", ms=4, color=c, label=f"disk {d}")
    for r in range(6): ax.text(r * 48 + 24, 1.0, f"RDO {r + 1}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.set(xlim=(-1, 288), xlabel="electronic APV index = (RDO-1)*48 + ARM*16 + APV   (thin lines: ARMs, grey: APV 8-15 group)", ylabel=ylabel)
    ax.legend(fontsize=7, ncol=3)

# 6) mean time map: disk x sector x chip, and per r-strip row (time vs radius inside the wedge)
geo_maps(mu_t, "Mean weighted time bin per APV chip (good seed strips)", "6_time_map_geo.png", cmap="coolwarm")
c8, m8, e8 = per_index(rstr, 8, tbar, good)
dev = tbar - np.array([np.nan if cnt[k] == 0 else mu_t[k] for k in range(288)])[apvx]   # time relative to own chip mean
_, d8, de8 = per_index(rstr, 8, dev, good & np.isfinite(dev))
fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(np.arange(8), d8, yerr=de8, fmt="o")
ax.axvline(3.5, color="gray", lw=0.5)
ax.set(xlabel="r-strip (0-3 inner sensor, 4-7 outer), 2.875 cm pitch from r = 5 cm", ylabel="<time - chip mean> (time bins)",
       title="Time vs radius inside the chip")
save("6b_time_vs_rstrip.png")

# 7) mean time vs readout order, and per readout group / per wedge sensor
fig, ax = plt.subplots(2, 1, figsize=(12, 7.5))
elec_plot(ax[0], mu_t, er_t, "<weighted time bin>")
ax[0].set_title("Mean time per APV chip in readout order", pad=14)
gsel = good & (rdo >= 1)
kh = (rdo - 1) * 6 + arm * 2 + grp
c36, m36, e36 = per_index(np.where(gsel, kh, 0), 36, tbar, gsel)
o36 = c36 >= MIN_HITS_APV
ax[1].errorbar(np.arange(36)[o36], m36[o36], yerr=e36[o36], fmt="o", ms=4, label="per RDO/ARM/group (8 APVs)")
cw, mw, ew = per_index((wedge - 1) * 2 + (~inner), 72, tbar, good)
gpos = np.full(72, np.nan)                       # readout-group position of each wedge sensor half
for k in chips[has]: gpos[c_w[k] * 2 + c_o[k]] = (c_rdo[k] - 1) * 6 + c_arm[k] * 2 + c_apv[k] // 8
okw = (cw >= MIN_HITS_APV) & np.isfinite(gpos)
ax[1].errorbar(gpos[okw] + 0.15, mw[okw], yerr=ew[okw], fmt="x", ms=4, color="C3", label="per wedge inner / outer (4 APVs)")
ax[1].set_xticks(np.arange(36)); ax[1].set_xticklabels([f"R{1 + k // 6}A{(k % 6) // 2}G{k % 2}" for k in range(36)], rotation=90, fontsize=7)
ax[1].set(ylabel="<weighted time bin>", title="Mean time per readout group (G0 = APV 0-7, G1 = APV 8-15)")
ax[1].legend(fontsize=7)
save("7_time_vs_readout.png")
with open(os.path.join(out, "group_timing_table.csv"), "w") as fo:
    fo.write("rdo,arm,group,disk,sector,nGoodSeed,meanTime,meanTimeErr,offsetFromMedian\n")
    med = np.nanmedian(m36[o36]) if o36.any() else np.nan
    for k in range(36):
        cs = chips[has & ((c_rdo - 1) * 6 + c_arm * 2 + c_apv // 8 == k)]
        dsl = f"{c_disk[cs[0]]},{c_sec[cs[0]]}" if len(cs) else "-1,-1"
        fo.write(f"{1 + k // 6},{(k % 6) // 2},{k % 2},{dsl},{int(c36[k])},{m36[k]:.4f},{e36[k]:.4f},{m36[k] - med:.4f}\n")

# 8, 9) early-population fraction per APV chip
geo_maps(fr_e, f"Fraction of good seed hits in the 'early' box (r0 {EARLY_R0}, r2 {EARLY_R2})",
         "8_early_fraction_map.png", cmap="magma", vmin=0)
fig, ax = plt.subplots(2, 1, figsize=(12, 7))
elec_plot(ax[0], fr_e, None, "fraction in early box")
ax[0].set_title("'Early' fraction per APV chip in readout order", pad=14)
for d, c in zip((1, 2, 3), ("C0", "C1", "C2")):
    ss = ok & (c_disk == d)
    ax[1].plot(mu_t[ss], fr_e[ss], ".", color=c, label=f"disk {d}")
rho = np.corrcoef(mu_t[ok], fr_e[ok])[0, 1] if ok.sum() > 2 else np.nan
ax[1].set(xlabel="chip mean weighted time bin", ylabel="fraction in early box", title=f"Per chip: early fraction vs mean time (corr = {rho:.2f})")
ax[1].legend(fontsize=7)
save("9_early_vs_readout.png")
# 10) bin-ratio scatter per RDO
if NTB >= 3:
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for r in range(1, 7):
        a_ = ax.flat[r - 1]; ss = good & (rdo == r)
        if ss.any():
            h = a_.hist2d(r0[ss], r2[ss], bins=60, range=[[0, 2], [0, 2]], norm=LogNorm(), cmin=1)
            plt.colorbar(h[3], ax=a_)
        a_.add_patch(plt.Rectangle((EARLY_R0[0], EARLY_R2[0]), np.ptp(EARLY_R0), np.ptp(EARLY_R2), fill=False, ec="r", lw=1))
        a_.set(title=f"RDO {r}: early frac {early[ss].sum() / max(ss.sum(), 1):.3f}", xlabel="q0/q1", ylabel="q2/q1")
    save("10_ratio_by_rdo.png")

# 11) what are the early hits: charge, event-by-event clustering, stability
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
hi = np.nanpercentile(qpk[good], 99) if good.any() else 1
for x, lab in [(qpk[good & ~early], "other good seed hits"), (qpk[early], "early box")]:
    ax[0].hist(x, bins=60, range=(0, hi), histtype="step", density=True, label=lab)
ax[0].set(xlabel="peak charge (ADC x gain)", ylabel="normalised", title="Charge of early vs other hits"); ax[0].legend(fontsize=7)
p_all = early.sum() / max(good.sum(), 1)
ng = np.bincount(ev[good], minlength=nev); ne = np.bincount(ev[early], minlength=nev)
NMIN = 5
e5 = ng >= NMIN
fobs = ne[e5] / ng[e5]
fexp = np.random.default_rng(1).binomial(ng[e5], p_all) / ng[e5] if e5.any() else np.array([])
ax[1].hist(fobs, bins=40, range=(0, 1), histtype="step", density=True, label="data")
ax[1].hist(fexp, bins=40, range=(0, 1), histtype="step", density=True, ls="--", label="independent hits (binomial)")
ax[1].set(xlabel="per-event fraction of early hits", ylabel="events (normalised)", yscale="log",
          title=f"Events with >= {NMIN} good seed hits ({e5.sum()})"); ax[1].legend(fontsize=7)
nb = max(1, min(50, nev // 200))
edges = np.linspace(0, nev, nb + 1)
gb = np.histogram(ev[good], edges)[0]; eb = np.histogram(ev[early], edges)[0]
with np.errstate(divide="ignore", invalid="ignore"):
    ax[2].errorbar(0.5 * (edges[1:] + edges[:-1]), eb / gb, yerr=np.sqrt(eb) / gb, fmt="o", ms=3)
ax[2].set(xlabel="event index in input", ylabel="early fraction", title="Early fraction vs event order")
save("11_early_hit_properties.png")

# ------------------------------------------------------------------ text summary
disp = fobs.var() / fexp.var() if len(fexp) > 1 and fexp.var() > 0 else np.nan
print(f"good seed hits: {good.sum()}, early-box hits: {early.sum()} ({100 * p_all:.1f}%)")
print(f"per-event early fraction: variance / binomial expectation = {disp:.2f} "
      "(~1: early hits are independent of each other; >>1: whole events are early, i.e. event/crossing-level timing)")
print(f"correlation over APVs between mean time and early fraction: {rho:.2f}")
for name, idx, n in [("disk", disk - 1, 3), ("inner/outer (0=inner)", (~inner).astype(int), 2),
                     ("RDO", rdo - 1, 6), ("ARM", arm, 3), ("group (APV 0-7 / 8-15)", grp, 2)]:
    _, mt_, _ = per_index(idx, n, tbar, good); _, fe_, _ = per_index(idx, n, early.astype(float), good)
    print(f"  by {name:24s} mean time " + " ".join(f"{x:.3f}" for x in mt_) + "   early frac " + " ".join(f"{x:.3f}" for x in fe_))
print("APV chips with the largest early fraction (elecApv RDO ARM APV disk sector sensor slot: frac, mean time):")
for k in np.argsort(np.where(ok, -fr_e, 1))[:10]:
    if ok[k]: print(f"  {k:3d}  RDO{c_rdo[k]} ARM{c_arm[k]} APV{c_apv[k]:2d}  d{c_disk[k]} s{c_sec[k]:2d} {'outer' if c_o[k] else 'inner'} slot{c_slot[k]}: {fr_e[k]:.3f}, {mu_t[k]:.3f}")
print("plots and apv_timing_table.csv written to", out)
