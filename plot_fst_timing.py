#!/usr/bin/env python3
"""FST timing plots from a MuDst (FstRawHit/FstHit branches) or from the
fstTiming tree written by StFstTimingTreeMaker.

Usage: python plot_fst_timing.py file.MuDst.root|fstTiming.root [outdir]
       several inputs: python plot_fst_timing.py "dir/*.MuDst.root" outdir   (quote the glob)
Needs: uproot, awkward, numpy, matplotlib

Plots 1-5: basic timing. Plots 6-11: per-APV offsets mapped to disk / sector /
inner-outer and to the readout (RDO / ARM / APV group), plus where the "early"
population of the bin-ratio plot comes from. A per-APV table is written to
apv_timing_table.csv and a text summary is printed.

Mapping (StFstConsts.h / StFstRawHit.cxx):
  geoId:     disk = 1 + geoId/12288, wedge = 1 + geoId/1024 (1-36), sector = (wedge-1)%12 + 1,
             rstrip = (geoId%1024)/128 (0-3 inner sensor, 4-7 outer sensors) = geometric APV in wedge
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
ntb = (q9 > -998).sum(1)
NTB = int(np.bincount(ntb).argmax())
print(f"{len(files)} file(s), {nev} events, {len(q9)} raw hits, time bins per hit: "
      f"{dict(zip(*np.unique(ntb, return_counts=True)))}")
sel = ntb == NTB
q, qe = q9[sel, :NTB], D["qe"][sel, :NTB].astype(float)
mtb, seed, geo, ch, ev = (D[k][sel].astype(int) for k in ("mtb", "seed", "geo", "ch", "ev"))
disk   = 1 + geo // 12288
wedge  = 1 + geo // 1024                 # 1-36
rstr   = (geo % 1024) // 128             # 0-7 (= geometric APV within the wedge)
apvg   = geo // 128                      # geometric APV 0-287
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

cnt_g, mean_g, err_g = per_index(apvg, 288, tbar, m)
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(np.arange(288), mean_g, ".", ms=4)
for k in (96, 192): ax.axvline(k, color="gray", lw=0.5)
ax.set(xlabel="geometric APV index (geoId/128; 96 per disk)", ylabel="<weighted time bin>", title="Mean time per APV (seed strips)")
save("4_time_per_apv.png")

fig, ax = plt.subplots(figsize=(5, 4))
h = ax.hist2d(qpk[m], tbar[m], bins=[50, 40], range=[[0, np.nanpercentile(qpk[m], 99) if m.any() else 1], [0, NTB - 1]], cmin=1)
plt.colorbar(h[3], ax=ax)
ax.set(xlabel="peak charge (ADC x gain)", ylabel="weighted time bin", title="Time vs charge (seed strips)")
save("5_time_vs_charge.png")

# ------------------------------------------------------------------ per-APV table
geo2el = {}
for g_, e_ in set(zip(apvg.tolist(), apvx.tolist())):
    geo2el.setdefault(g_, set()).add(e_)
amb = {g_: e_ for g_, e_ in geo2el.items() if len(e_) > 1}
if amb: print(f"WARNING: {len(amb)} geometric APVs map to more than one electronic APV, e.g. {list(amb.items())[:3]}")

cnt, mu_t, er_t = per_index(apvg, 288, tbar, good)
_, fr_e, _ = per_index(apvg, 288, early.astype(float), good)
_, fr_tb0, _ = per_index(apvg, 288, (mtb == 0).astype(float), good)
_, mu_q, _ = per_index(apvg, 288, qpk, good)
ok = cnt >= MIN_HITS_APV
T = np.full((288, 10), -1, int)   # geoApv disk sector wedge rstrip rdo arm apv group elecApv
with open(os.path.join(out, "apv_timing_table.csv"), "w") as fo:
    fo.write("geoApv,disk,sector,wedge,rstrip,sensor,rdo,arm,apv,group,elecApv,nGoodSeed,meanTime,meanTimeErr,fracEarly,fracMaxTb0,meanPeakQ\n")
    for g_ in range(288):
        e_ = min(geo2el.get(g_, {-1}))
        w_ = 1 + g_ // 8
        T[g_, :5] = (g_, 1 + g_ // 96, (w_ - 1) % 12 + 1, w_, g_ % 8)
        if e_ >= 0: T[g_, 5:] = (1 + e_ // 48, (e_ % 48) // 16, e_ % 16, (e_ % 16) // 8, e_)
        c = [str(x) for x in T[g_]]
        fo.write(",".join(c[:5] + ["inner" if g_ % 8 < 4 else "outer"] + c[5:]) +
                 f",{int(cnt[g_])},{mu_t[g_]:.4f},{er_t[g_]:.4f},{fr_e[g_]:.4f},{fr_tb0[g_]:.4f},{mu_q[g_]:.1f}\n")

def geo_maps(val, title, fname, cmap="viridis", vmin=None, vmax=None):
    """3 panels (disks): rows = geometric APV in wedge (0-3 inner, 4-7 outer), columns = sector 1-12"""
    v = np.where(ok, val, np.nan).reshape(3, 12, 8)
    lo = np.nanmin(v) if vmin is None else vmin; hi = np.nanmax(v) if vmax is None else vmax
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for d in range(3):
        im = ax[d].imshow(v[d].T, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi,
                          extent=[0.5, 12.5, -0.5, 7.5])
        ax[d].axhline(3.5, color="w", lw=1.5)
        for s in range(12):
            el = T[d * 96 + s * 8, 5:7]
            if el[0] > 0: ax[d].text(s + 1, 7.7, f"R{el[0]}\nA{el[1]}", ha="center", va="bottom", fontsize=6)
        ax[d].set(xlabel="sector", ylabel="APV in wedge (0-3 inner | 4-7 outer)", xticks=range(1, 13))
        ax[d].set_title(f"disk {d + 1}", pad=22)
        plt.colorbar(im, ax=ax[d])
    fig.suptitle(title + "   (labels: RDO / ARM of each wedge)")
    save(fname)

def elec_plot(ax, val, err, ylabel):
    """value vs electronic APV index 0-287, coloured by disk; ARM and RDO boundaries, group-1 shading"""
    e = T[:, 9]; dk = T[:, 1]
    for k in range(0, 288, 16): ax.axvspan(k + 7.5, k + 15.5, color="0.93", lw=0)
    for k in range(16, 288, 16): ax.axvline(k - 0.5, color="0.7", lw=0.5)
    for k in range(48, 288, 48): ax.axvline(k - 0.5, color="k", lw=1)
    for d, c in zip((1, 2, 3), ("C0", "C1", "C2")):
        s = ok & (dk == d) & (e >= 0)
        ax.errorbar(e[s], val[s], yerr=None if err is None else err[s], fmt=".", ms=4, color=c, label=f"disk {d}")
    for r in range(6): ax.text(r * 48 + 24, 1.0, f"RDO {r + 1}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.set(xlim=(-1, 288), xlabel="electronic APV index = (RDO-1)*48 + ARM*16 + APV   (thin lines: ARMs, grey: APV 8-15 group)", ylabel=ylabel)
    ax.legend(fontsize=7, ncol=3)

# 6) mean time map: disk x sector x inner/outer
geo_maps(mu_t, "Mean weighted time bin per APV (good seed strips)", "6_time_map_geo.png", cmap="coolwarm")

# 7) mean time vs readout order, and per readout group / per wedge sensor
fig, ax = plt.subplots(2, 1, figsize=(12, 7.5))
elec_plot(ax[0], mu_t, er_t, "<weighted time bin>")
ax[0].set_title("Mean time per APV in readout order", pad=14)
gsel = good & (rdo >= 1)
kh = (rdo - 1) * 6 + arm * 2 + grp
c36, m36, e36 = per_index(np.where(gsel, kh, 0), 36, tbar, gsel)
o36 = c36 >= MIN_HITS_APV
ax[1].errorbar(np.arange(36)[o36], m36[o36], yerr=e36[o36], fmt="o", ms=4, label="per RDO/ARM/group (8 APVs)")
cw, mw, ew = per_index((wedge - 1) * 2 + (~inner), 72, tbar, good)
gpos = np.full(72, np.nan)                       # readout-group position of each wedge sensor half
for g_ in range(288):
    if T[g_, 5] > 0: gpos[(T[g_, 3] - 1) * 2 + (T[g_, 4] >= 4)] = (T[g_, 5] - 1) * 6 + T[g_, 6] * 2 + T[g_, 8]
okw = (cw >= MIN_HITS_APV) & np.isfinite(gpos)
ax[1].errorbar(gpos[okw] + 0.15, mw[okw], yerr=ew[okw], fmt="x", ms=4, color="C3", label="per wedge inner / outer (4 APVs)")
ax[1].set_xticks(np.arange(36)); ax[1].set_xticklabels([f"R{1 + k // 6}A{(k % 6) // 2}G{k % 2}" for k in range(36)], rotation=90, fontsize=7)
ax[1].set(ylabel="<weighted time bin>", title="Mean time per readout group (G0 = APV 0-7, G1 = APV 8-15)")
ax[1].legend(fontsize=7)
save("7_time_vs_readout.png")

# 8, 9) early-population fraction per APV
geo_maps(fr_e, f"Fraction of good seed hits in the 'early' box (r0 {EARLY_R0}, r2 {EARLY_R2})",
         "8_early_fraction_map.png", cmap="magma", vmin=0)
fig, ax = plt.subplots(2, 1, figsize=(12, 7))
elec_plot(ax[0], fr_e, None, "fraction in early box")
ax[0].set_title("'Early' fraction per APV in readout order", pad=14)
s = ok & (T[:, 9] >= 0)
for d, c in zip((1, 2, 3), ("C0", "C1", "C2")):
    ss = s & (T[:, 1] == d)
    ax[1].plot(mu_t[ss], fr_e[ss], ".", color=c, label=f"disk {d}")
rho = np.corrcoef(mu_t[s], fr_e[s])[0, 1] if s.sum() > 2 else np.nan
ax[1].set(xlabel="APV mean weighted time bin", ylabel="fraction in early box", title=f"Per APV: early fraction vs mean time (corr = {rho:.2f})")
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
print("APVs with the largest early fraction (geoApv disk sector rstrip RDO ARM APV: frac, mean time):")
for g_ in np.argsort(np.where(ok, -fr_e, 1))[:10]:
    if ok[g_]: print(f"  {g_:3d}  d{T[g_,1]} s{T[g_,2]:2d} r{T[g_,4]}  RDO{T[g_,5]} ARM{T[g_,6]} APV{T[g_,7]:2d}: {fr_e[g_]:.3f}, {mu_t[g_]:.3f}")
print("plots and apv_timing_table.csv written to", out)
