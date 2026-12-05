"""Generate publication-grade Figure 4 (4A, 4B, and combined) for the EE 194 final report.

Outputs in analysis/out/:
  - fig4a_cosine_representations.png / .svg
  - fig4b_weak_contractions.png / .svg
  - fig4_combined.png / .svg
"""
import csv
import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

SESSIONS = [
    ("S1 (Julia 1)", "20261124-142454-5x0i-julia1"),
    ("S2 (Rafa 1)",  "20261124-150008-8hgb-rafa1"),
    ("S3 (Andy 1)",  "20261127-174918-zzcm-andy-right-arm-1"),
    ("S4 (Ria 1)",   "20261130-182613-t798-ria-right-1"),
    ("S5 (Julia 2)", "20261130-190855-6amy-julia-right-2"),
    ("S6 (Andy 2)",  "20261201-101641-e450-andy-right-2"),
]

LABELS = ["TF", "TE", "IF", "IE", "RLF", "RLE", "Bi", "Tri"]
FS = 250.0
BUTTER4_Q = [0.5411961, 1.306563]
BUTTER2_Q = math.sqrt(0.5)


def biquad_hp(f0, q):
    w = 2 * math.pi * f0 / FS
    a = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2])
    aa = np.array([1 + a, -2 * c, 1 - a])
    return b / aa[0], aa / aa[0]


def biquad_lp(f0, q):
    w = 2 * math.pi * f0 / FS
    a = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
    aa = np.array([1 + a, -2 * c, 1 - a])
    return b / aa[0], aa / aa[0]


def biquad_notch(f0, q):
    w = 2 * math.pi * f0 / FS
    a = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([1.0, -2 * c, 1.0])
    aa = np.array([1 + a, -2 * c, 1 - a])
    return b / aa[0], aa / aa[0]


def apply_biquad(x, b, a, prime=False):
    b0, b1, b2 = b
    a1, a2 = a[1], a[2]
    y = np.empty_like(x)
    if prime:
        dc = (b0 + b1 + b2) / (1 + a1 + a2)
        y0 = dc * x[0]
        z2 = b2 * x[0] - a2 * y0
        z1 = b1 * x[0] - a1 * y0 + z2
    else:
        z1 = np.zeros(x.shape[1])
        z2 = np.zeros(x.shape[1])
    for t in range(x.shape[0]):
        xt = x[t]
        yt = b0 * xt + z1
        z1 = b1 * xt - a1 * yt + z2
        z2 = b2 * xt - a2 * yt
        y[t] = yt
    return y


def run_pipeline(raw, car=False):
    y = raw.astype(np.float64).copy()
    for i, q in enumerate(BUTTER4_Q):
        b, a = biquad_hp(20.0, q)
        y = apply_biquad(y, b, a, prime=(i == 0))
    if car:
        mask = np.abs(y) <= 2000.0
        cnt = mask.sum(axis=1, keepdims=True)
        mean = np.where(cnt >= 3, (y * mask).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
        y = y - mean
    for f in (60.0, 60.0, 120.0, 120.0):
        b, a = biquad_notch(f, 10.0)
        y = apply_biquad(y, b, a)
    b, a = biquad_lp(5.0, BUTTER2_Q)
    env = np.maximum(apply_biquad(np.abs(y), b, a), 0.0)
    return y, env


def cos_matrix(M):
    n = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    Mn = M / n
    return Mn @ Mn.T


def compute_session_cosines():
    db_mats, z_mats, featc_mats = [], [], []
    for label, folder in SESSIONS:
        d = ROOT / "recordings" / folder
        meta = json.loads((d / "meta.json").read_text())
        car = bool(meta.get("car", False))
        with open(d / "samples.csv") as fh:
            rows = list(csv.DictReader(fh))
        raw = np.array([[float(r[f"ch{c+1}_uV"]) for c in range(8)] for r in rows], dtype=np.float64)
        step = np.array([r["step_name"] for r in rows])
        mv = np.array([int(r["movement"]) if r["movement"] not in ("", None) else -1 for r in rows])
        phase = np.array([r["phase_name"] for r in rows])
        check = np.array([r["check_name"] for r in rows])
        posture = np.array([r["posture"] for r in rows])
        rec = np.array([r["recording"] == "1" for r in rows])

        filt, env = run_pipeline(raw, car=car)

        rest_limp = rec & (phase == "record") & (step == "rest") & (posture == "limp") & (check == "clean")
        rest_rms = np.sqrt(np.mean(filt[rest_limp] ** 2, axis=0))
        rest_env_mean = np.mean(env[rest_limp], axis=0)
        rest_env_std = np.maximum(np.std(env[rest_limp], axis=0), 0.5)

        rms_mat, env_mat, corr_mat = [], [], []
        for g in range(8):
            hm = rec & (phase == "record") & (step == "hard") & (mv == g) & (check == "clean")
            seg = filt[hm]
            rms_mat.append(np.sqrt(np.mean(seg ** 2, axis=0)))
            env_mat.append(np.mean(env[hm], axis=0))
            cov = (seg.T @ seg) / max(len(seg), 1)
            sd = np.sqrt(np.maximum(np.diag(cov), 0.0) + 0.1)
            R = cov / np.outer(sd, sd)
            iu = np.triu_indices(8, 1)
            corr_mat.append(np.arctanh(np.clip(R[iu], -0.98, 0.98)))

        rms_mat = np.array(rms_mat)
        env_mat = np.array(env_mat)
        corr_mat = np.array(corr_mat)

        db = np.clip(20.0 * np.log10((rms_mat + 1e-6) / (rest_rms + 1e-6)), 0.0, None)
        z_env = np.clip((env_mat - rest_env_mean) / rest_env_std, 0.0, None)
        log_rms = np.log(rms_mat + 1e-6)
        rel_log = log_rms - log_rms.mean(axis=1, keepdims=True)
        featc = np.hstack([rel_log, corr_mat])

        db_mats.append(cos_matrix(db))
        z_mats.append(cos_matrix(z_env))
        featc_mats.append(cos_matrix(featc))

    return np.mean(db_mats, axis=0), np.mean(z_mats, axis=0), np.mean(featc_mats, axis=0)


# Exact replay correct-only hold time (%) across all 6 sessions from `cargo test --release replay_recordings`
SCALES = [1.0, 0.5, 0.3, 0.15]
SCALE_LABELS = ["1.0×\n(full)", "0.5×\n(half)", "0.3×", "0.15×\n(faint)"]
REPLAY_LDA = {
    "S1 (Julia 1)": [70.9, 68.6, 68.4, 40.3],
    "S2 (Rafa 1)":  [94.6, 64.6, 38.6,  2.3],
    "S3 (Andy 1)":  [94.8, 67.5, 46.2, 17.5],
    "S4 (Ria 1)":   [83.0, 63.1, 59.1, 18.9],
    "S5 (Julia 2)": [89.7, 91.8, 86.3, 39.6],
    "S6 (Andy 2)":  [84.2, 85.9, 77.1, 28.4],
}
REPLAY_NNLS = {
    "S1 (Julia 1)": [40.9, 32.8, 22.7,  9.9],
    "S2 (Rafa 1)":  [54.8, 17.1, 10.0,  0.0],
    "S3 (Andy 1)":  [65.7, 50.0, 28.9, 10.2],
    "S4 (Ria 1)":   [20.0,  7.9,  0.0,  0.0],
    "S5 (Julia 2)": [47.7, 39.9, 22.3,  4.9],
    "S6 (Andy 2)":  [49.7, 36.1, 24.0,  9.8],
}


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 12,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def draw_panel_a(axes, mats, titles, cax=None):
    cmap = plt.get_cmap("RdYlBu_r")
    vmin, vmax = 0.0, 1.0
    im = None
    for idx, (ax, M, title) in enumerate(zip(axes, mats, titles)):
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=11)
        if idx == 0:
            ax.set_yticklabels(LABELS, fontsize=11)
        else:
            ax.set_yticklabels([])
        # Dashed divider separating forearm finger movements (0..5) from arm (6..7)
        ax.axhline(5.5, color="#1f2937", lw=1.4, ls="--", alpha=0.85)
        ax.axvline(5.5, color="#1f2937", lw=1.4, ls="--", alpha=0.85)
        # Annotate cells
        for i in range(8):
            for j in range(8):
                val = M[i, j]
                if i == j:
                    txt = "1.0"
                else:
                    txt = f"{val:.2f}".replace("0.", ".") if val >= 0 else f"{val:.2f}"
                # Choose text color for legibility against RdYlBu_r
                text_col = "white" if (val >= 0.80 or val <= 0.14) else "#111827"
                ax.text(
                    j, i, txt,
                    ha="center", va="center",
                    fontsize=8.8,
                    fontweight="bold" if (i != j and val >= 0.90) else "normal",
                    color=text_col,
                )
        for sp in ax.spines.values():
            sp.set_edgecolor("#9ca3af")
            sp.set_linewidth(0.8)

        # Summary median subtitle under each heatmap
        iu = np.triu_indices(8, 1)
        fiu = np.triu_indices(6, 1)
        med_all = float(np.median(M[iu]))
        med_fing = float(np.median(M[:6, :6][fiu]))
        med_af = float(np.median(M[:6, 6:]))
        ax.set_xlabel(
            f"All med {med_all:.2f} | Fingers {med_fing:.2f} | Arm–Fing {med_af:.2f}",
            fontsize=10.2,
            labelpad=8,
            color="#374151",
        )

    if cax is not None:
        cb = plt.colorbar(im, cax=cax)
    else:
        cb = plt.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cb.set_label("Cosine similarity (6-session mean)", fontsize=12.5)
    cb.ax.tick_params(labelsize=11)


def draw_panel_b(ax):
    x = np.arange(len(SCALES))
    lda_arr = np.array([REPLAY_LDA[s] for s in REPLAY_LDA])
    nnls_arr = np.array([REPLAY_NNLS[s] for s in REPLAY_NNLS])

    c_lda = "#1d4ed8"   # crisp royal blue
    c_nnls = "#d95f02"  # burnt orange

    # Individual session lines (subtle)
    for row in lda_arr:
        ax.plot(x, row, color=c_lda, alpha=0.22, lw=1.2, zorder=2)
    for row in nnls_arr:
        ax.plot(x, row, color=c_nnls, alpha=0.22, lw=1.2, ls="--", zorder=2)

    # Min-max shaded bands
    ax.fill_between(x, lda_arr.min(0), lda_arr.max(0), color=c_lda, alpha=0.12, zorder=1)
    ax.fill_between(x, nnls_arr.min(0), nnls_arr.max(0), color=c_nnls, alpha=0.12, zorder=1)

    # Mean curves
    lda_mean = lda_arr.mean(0)
    nnls_mean = nnls_arr.mean(0)
    ax.plot(
        x, lda_mean, color=c_lda, lw=3.0, marker="o", ms=8,
        label="LDA-gated hybrid", zorder=4,
    )
    ax.plot(
        x, nnls_mean, color=c_nnls, lw=2.6, ls="--", marker="s", ms=7.5,
        label="NNLS baseline only", zorder=4,
    )

    # Direct range annotations — placed cleanly outside bands with subtle white backing
    pill = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5)
    nnls_y = [11.0, 52.5, 31.5, 12.5]  # cleanly in open space for each scale
    for i in range(len(SCALES)):
        l_lo, l_hi = round(lda_arr[:, i].min()), round(lda_arr[:, i].max())
        n_lo, n_hi = round(nnls_arr[:, i].min()), round(nnls_arr[:, i].max())
        ax.annotate(
            f"{l_lo}–{l_hi}%",
            xy=(x[i], lda_arr[:, i].max()),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=c_lda,
            bbox=pill, zorder=6,
        )
        ax.text(
            x[i], nnls_y[i], f"{n_lo}–{n_hi}%",
            ha="center", va="center",
            fontsize=11, fontweight="bold", color=c_nnls,
            bbox=pill, zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(SCALE_LABELS, fontsize=13)
    ax.set_xlim(-0.3, 3.35)
    ax.set_ylim(-5, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Replay amplitude scale", fontsize=14, labelpad=10)
    ax.set_ylabel("Correct-only hold time (%)", fontsize=14, labelpad=8)
    ax.grid(axis="y", color="#e5e7eb", lw=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#6b7280")
    ax.spines["bottom"].set_color("#6b7280")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.01),
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d1d5db",
        fontsize=11.5, title="Mean & min–max (n = 6)", title_fontsize=10.5,
    )


def main():
    setup_style()
    M_db, M_z, M_fc = compute_session_cosines()
    mats = [M_db, M_z, M_fc]
    titles = [
        "Uncentered dB above rest\n(log floor compresses contrast)",
        "Linear z-scored templates\n(NNLS baseline input)",
        "Feature set C (36D)\n(rel. log-RMS + 28D corr.)",
    ]

    # Print summary table for verification
    iu = np.triu_indices(8, 1)
    fiu = np.triu_indices(6, 1)
    for t, M in zip(["dB", "z-env", "FeatC"], mats):
        print(
            f"{t:<6}: all=[{M[iu].min():.2f}, med {np.median(M[iu]):.2f}, max {M[iu].max():.2f}] | "
            f"fingers=[med {np.median(M[:6,:6][fiu]):.2f}, max {M[:6,:6][fiu].max():.2f}] | "
            f"arm-fing=[med {np.median(M[:6,6:]):.2f}]"
        )

    # 1. Standalone Figure 4A
    figA = plt.figure(figsize=(14.5, 4.9))
    gsA = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.055], wspace=0.14)
    axesA = [figA.add_subplot(gsA[0, i]) for i in range(3)]
    caxA = figA.add_subplot(gsA[0, 3])
    draw_panel_a(axesA, mats, titles, cax=caxA)
    figA.suptitle(
        "Pairwise movement cosine similarity across signal representations (mean over 6 sessions)",
        fontsize=14.5, fontweight="bold", x=0.015, ha="left", y=0.99,
    )
    figA.subplots_adjust(left=0.045, right=0.935, top=0.82, bottom=0.16)
    for ext in ("png", "svg"):
        figA.savefig(OUT / f"fig4a_cosine_representations.{ext}", dpi=300)
    plt.close(figA)

    # 2. Standalone Figure 4B
    figB, axB = plt.subplots(figsize=(8.6, 5.2))
    draw_panel_b(axB)
    axB.set_title(
        "B. Correct-only hold time under weak contractions (6-session replay)",
        fontsize=14, fontweight="bold", loc="left", pad=12,
    )
    figB.tight_layout()
    for ext in ("png", "svg"):
        figB.savefig(OUT / f"fig4b_weak_contractions.{ext}", dpi=300)
    plt.close(figB)

    # 3. Combined Figure 4 (A top, B bottom)
    fig = plt.figure(figsize=(14.2, 9.8))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.38)
    top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], width_ratios=[1, 1, 1, 0.05], wspace=0.14)
    axes_top = [fig.add_subplot(top[0, i]) for i in range(3)]
    cax_top = fig.add_subplot(top[0, 3])
    draw_panel_a(axes_top, mats, titles, cax=cax_top)
    axes_top[0].text(
        -0.16, 1.18, "A", transform=axes_top[0].transAxes,
        fontsize=18, fontweight="bold", va="top", ha="left", color="#111827",
    )

    bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.12, 0.76, 0.12])
    ax_bot = fig.add_subplot(bot[0, 1])
    draw_panel_b(ax_bot)
    ax_bot.set_title(
        "Replay correct-only hold time across effort scaling (6 sessions)",
        fontsize=13.5, fontweight="bold", pad=10,
    )
    ax_bot.text(
        -0.12, 1.12, "B", transform=ax_bot.transAxes,
        fontsize=18, fontweight="bold", va="top", ha="left", color="#111827",
    )

    fig.subplots_adjust(left=0.05, right=0.935, top=0.93, bottom=0.10)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig4_combined.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote fig4a, fig4b, and fig4_combined (png + svg) to", OUT)


if __name__ == "__main__":
    main()
