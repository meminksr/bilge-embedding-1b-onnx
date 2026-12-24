import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent

# Cohesive publication palette
COLOR_BILGE_PT = "#94A3B8"     # Slate gray (PyTorch CPU baseline)
COLOR_BILGE_FP32 = "#64748B"   # Darker slate (ONNX FP32)
COLOR_BILGE_INT8 = "#38BDF8"   # Sky blue (ONNX INT8 MatMul)
COLOR_BILGE_FULL = "#2563EB"   # Royal blue (ONNX INT8-Full hero)
COLOR_BILGE_INT4 = "#0D9488"   # Teal (ONNX INT4 ultra-light)
COLOR_E5 = "#F59E0B"           # Amber (multilingual-e5-large)
COLOR_BGE = "#E11D48"          # Rose (BAAI/bge-m3)
COLOR_DARK = "#0F172A"
COLOR_MUTED = "#475569"
COLOR_GRID = "#E2E8F0"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": COLOR_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": COLOR_DARK,
            "xtick.color": COLOR_MUTED,
            "ytick.color": COLOR_MUTED,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.8,
        }
    )


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Gerekli benchmark dosyası bulunamadı: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_cpu_performance(bench_dir: Path, out_dir: Path) -> Path:
    cpu_bilge = load_json(bench_dir / "cpu_performance.json")
    cpu_comp = load_json(bench_dir / "competitors_cpu_performance.json")

    b_map = {r["variant"]: r for r in cpu_bilge["results"]}
    c_map = {r["variant"]: r for r in cpu_comp["results"]}

    ordered = [
        ("Bilge PyTorch\nFP32 (CPU)", b_map["pytorch_fp32_cpu"], COLOR_BILGE_PT),
        ("Bilge ONNX\nFP32 (CPU)", b_map["onnx_fp32_cpu"], COLOR_BILGE_FP32),
        ("Bilge ONNX\nINT8 (CPU)", b_map["onnx_int8_cpu"], COLOR_BILGE_INT8),
        ("Bilge ONNX\nINT8-Full ★", b_map["onnx_int8_full_cpu"], COLOR_BILGE_FULL),
        ("Bilge ONNX\nINT4 ★", b_map["onnx_int4_cpu"], COLOR_BILGE_INT4),
        ("e5-large\nPyTorch CPU", c_map["multilingual-e5-large"], COLOR_E5),
        ("BGE-M3\nPyTorch CPU", c_map["bge-m3"], COLOR_BGE),
    ]

    labels = [x[0] for x in ordered]
    colors = [x[2] for x in ordered]
    lat_p50 = [x[1]["scenarios"]["b1_s64"]["p50_ms"] for x in ordered]
    peak_ram = [x[1]["peak_ram_mb"] for x in ordered]
    tok_s = [x[1]["scenarios"]["b8_s256"]["tokens_per_sec"] for x in ordered]

    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharey=True)
    fig.suptitle(
        "İzole CPU Performans Karşılaştırması (AMD Ryzen 7 6800H, 8 Thread)",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.98,
    )

    # Panel 1: Single query latency
    ax = axes[0]
    bars = ax.barh(y, lat_p50, color=colors, height=0.64, edgecolor="white", linewidth=0.8)
    ax.set_title("Tek Sorgu Gecikmesi (b=1, 64 tok)\n↓ Düşük daha iyi")
    ax.set_xlabel("Medyan Gecikme p50 (ms)")
    ax.set_xlim(0, max(lat_p50) * 1.24)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color=COLOR_DARK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for bar, val in zip(bars, lat_p50):
        ax.text(
            val + 18,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f} ms",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if val < 250 else "normal",
            color=COLOR_DARK,
        )

    # Panel 2: Peak RAM
    ax = axes[1]
    bars = ax.barh(y, peak_ram, color=colors, height=0.64, edgecolor="white", linewidth=0.8)
    ax.set_title("Tepe RAM Kullanımı (Peak RSS)\n↓ Düşük daha iyi")
    ax.set_xlabel("Bellek (MB)")
    ax.set_xlim(0, max(peak_ram) * 1.24)
    ax.grid(axis="y", visible=False)
    for bar, val in zip(bars, peak_ram):
        ax.text(
            val + 110,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f} MB",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if val < 1300 else "normal",
            color=COLOR_DARK,
        )

    # Panel 3: Batch throughput
    ax = axes[2]
    bars = ax.barh(y, tok_s, color=colors, height=0.64, edgecolor="white", linewidth=0.8)
    ax.set_title("Toplu İşleme Hızı (b=8, 256 tok)\n↑ Yüksek daha iyi")
    ax.set_xlabel("Verim (token / saniye)")
    ax.set_xlim(0, max(tok_s) * 1.24)
    ax.grid(axis="y", visible=False)
    for bar, val in zip(bars, tok_s):
        ax.text(
            val + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f} tok/s",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if val > 500 or (280 <= val <= 290) else "normal",
            color=COLOR_DARK,
        )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = out_dir / "fig1_cpu_performance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_pareto_trmteb(bench_dir: Path, out_dir: Path) -> Path:
    comp = load_json(bench_dir / "competitors_trmteb_results.json")
    cpu_bilge = load_json(bench_dir / "cpu_performance.json")
    cpu_comp = load_json(bench_dir / "competitors_cpu_performance.json")
    stsb = load_json(bench_dir / "stsb_tr_results.json")

    c_res = {r["key"]: r for r in comp["results"]}
    b_cpu = {r["variant"]: r for r in cpu_bilge["results"]}
    comp_cpu = {r["variant"]: r for r in cpu_comp["results"]}
    stsb_map = {r["variant"]: r["float32"]["spearman_pct"] for r in stsb["results"]}

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.suptitle(
        "Standart TR-MTEB Doğruluk Karşılaştırması ve CPU Pareto Sınırı",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.98,
    )

    # Panel A: 5 TR-MTEB datasets grouped bars
    ax = axes[0]
    ds_labels = ["STSb-TR\n(Spearman)", "TQuAD\n(nDCG@10)", "SQuAD-TR\n(nDCG@10)", "SciFact-TR\n(nDCG@10)", "NFCorpus-TR\n(nDCG@10)", "Genel\nOrt."]

    def extract_scores(key: str) -> list[float]:
        r = c_res[key]
        vals = [
            r["stsb_tr"]["spearman_pct"],
            r["retrieval"]["tquad"]["ndcg_at_10"],
            r["retrieval"]["squad-tr"]["ndcg_at_10"],
            r["retrieval"]["scifact-tr"]["ndcg_at_10"],
            r["retrieval"]["nfcorpus-tr"]["ndcg_at_10"],
        ]
        overall = (vals[0] + r["retrieval_mean_ndcg_at_10"]) / 2.0
        vals.append(round(overall, 2))
        return vals

    s_bilge = extract_scores("bilge-1b")
    s_e5 = extract_scores("multilingual-e5-large")
    s_bge = extract_scores("bge-m3")

    x = np.arange(len(ds_labels))
    w = 0.26
    b1 = ax.bar(x - w, s_bilge, width=w, label="Bilge-embedding-1B (1.27B)", color=COLOR_BILGE_FULL, edgecolor="white")
    b2 = ax.bar(x, s_e5, width=w, label="multilingual-e5-large (560M)", color=COLOR_E5, edgecolor="white")
    b3 = ax.bar(x + w, s_bge, width=w, label="BAAI/bge-m3 (568M)", color=COLOR_BGE, edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=COLOR_DARK,
                rotation=0,
            )

    ax.set_title("5 Standart TR-MTEB Veri Seti (Resmi Promptlarla)")
    ax.set_ylabel("Skor (× 100)")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=9)
    ax.set_ylim(0, 102)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=1)

    # Panel B: Pareto Frontier (Latency vs STSb-TR, bubble size = Peak RAM)
    ax = axes[1]
    points = [
        (
            "Bilge PyTorch CPU",
            b_cpu["pytorch_fp32_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
            stsb_map["pytorch_bf16_gpu"],
            b_cpu["pytorch_fp32_cpu"]["peak_ram_mb"],
            COLOR_BILGE_PT,
            (-118, -32),
        ),
        (
            "Bilge ONNX FP32",
            b_cpu["onnx_fp32_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
            stsb_map["onnx_fp32"],
            b_cpu["onnx_fp32_cpu"]["peak_ram_mb"],
            COLOR_BILGE_FP32,
            (46, -12),
        ),
        (
            "Bilge ONNX INT8-Full ★",
            b_cpu["onnx_int8_full_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
            stsb_map["onnx_int8_full"],
            b_cpu["onnx_int8_full_cpu"]["peak_ram_mb"],
            COLOR_BILGE_FULL,
            (12, -38),
        ),
        (
            "Bilge ONNX INT4 ★",
            b_cpu["onnx_int4_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
            stsb_map["onnx_int4"],
            b_cpu["onnx_int4_cpu"]["peak_ram_mb"],
            COLOR_BILGE_INT4,
            (22, 18),
        ),
        (
            "e5-large (CPU)",
            comp_cpu["multilingual-e5-large"]["scenarios"]["b1_s64"]["p50_ms"],
            c_res["multilingual-e5-large"]["stsb_tr"]["spearman_pct"],
            comp_cpu["multilingual-e5-large"]["peak_ram_mb"],
            COLOR_E5,
            (18, -6),
        ),
        (
            "BGE-M3 (CPU)",
            comp_cpu["bge-m3"]["scenarios"]["b1_s64"]["p50_ms"],
            c_res["bge-m3"]["stsb_tr"]["spearman_pct"],
            comp_cpu["bge-m3"]["peak_ram_mb"],
            COLOR_BGE,
            (18, -4),
        ),
    ]

    for name, lat, acc, ram, col, (dx, dy) in points:
        size = max(ram / 6.2, 95)
        ax.scatter(lat, acc, s=size, color=col, alpha=0.88, edgecolors=COLOR_DARK, linewidths=1.1, zorder=4)
        ax.annotate(
            f"{name}\n({lat:.0f} ms | {ram:.0f} MB)",
            xy=(lat, acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "★" in name else "normal",
            color=COLOR_DARK,
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8},
            zorder=5,
        )

    # Highlight Pareto frontier line (BGE-M3 -> Bilge INT8-Full -> Bilge INT4)
    pareto_x = [
        comp_cpu["bge-m3"]["scenarios"]["b1_s64"]["p50_ms"],
        b_cpu["onnx_int8_full_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
        b_cpu["onnx_int4_cpu"]["scenarios"]["b1_s64"]["p50_ms"],
    ]
    pareto_y = [
        c_res["bge-m3"]["stsb_tr"]["spearman_pct"],
        stsb_map["onnx_int8_full"],
        stsb_map["onnx_int4"],
    ]
    ax.plot(pareto_x, pareto_y, linestyle="--", color=COLOR_BILGE_FULL, linewidth=1.3, alpha=0.65, zorder=2, label="Pareto Sınırı")

    ax.set_title("CPU Pareto Sınırı (Daire Boyutu = Tepe RAM)\n↖ Sol-üst daha iyi (Daha hızlı + Daha doğru)")
    ax.set_xlabel("Tek Sorgu Gecikmesi p50 (ms, b=1, 64 tok)")
    ax.set_ylabel("STSb-TR Spearman (× 100)")
    ax.set_xlim(140, 1220)
    ax.set_ylim(78.6, 85.4)
    ax.legend(loc="lower right")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = out_dir / "fig2_pareto_trmteb.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_vector_quant_twostage(bench_dir: Path, out_dir: Path) -> Path:
    vq = load_json(bench_dir / "vector_quant_analysis.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))
    fig.suptitle(
        "Vektör Niceleme Analizi: Kalibrasyon Boyutu ve İki Aşamalı Arama (SciFact-TR, 5.183 Belge)",
        fontsize=13.2,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.98,
    )

    # Panel A: Calibration set size vs range inflation & SciFact nDCG@10
    ax = axes[0]
    sweep = [row for row in vq["calibration_sweep"] if row["label"] != "orig_167_minmax"]
    ns = [50, 200, 1000, 5000]
    x_pos = np.arange(len(ns))

    def series_for(method: str, field: str) -> list[float]:
        out = []
        for n in ns:
            row = next(r for r in sweep if r["num_samples"] == n and r["method"] == method)
            out.append(row[field] if field == "mean_dim_range" else row["scifact_tr"]["ndcg_at_10"])
        return out

    r_mm = series_for("minmax_0_100", "mean_dim_range")
    r_p05 = series_for("p0.5_99.5", "mean_dim_range")
    r_p10 = series_for("p1.0_99.0", "mean_dim_range")

    ax.plot(x_pos, r_mm, marker="o", linewidth=2.3, color=COLOR_BGE, label="Min-Max (0–100%) — Uç değer şişmesi")
    ax.plot(x_pos, r_p05, marker="s", linewidth=2.3, color=COLOR_BILGE_FULL, label="Yüzdelik Kırpma (p0.5–99.5) ★")
    ax.plot(x_pos, r_p10, marker="^", linewidth=2.0, color=COLOR_BILGE_INT4, linestyle="--", label="Yüzdelik Kırpma (p1.0–99.0)")

    for i, (v_mm, v_p05) in enumerate(zip(r_mm, r_p05)):
        ax.annotate(f"{v_mm:.3f}", (x_pos[i], v_mm), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.4, color=COLOR_BGE, fontweight="bold")
        if i == 0:
            ax.annotate(f"{v_p05:.3f}", (x_pos[i], v_p05), xytext=(22, -2), textcoords="offset points", ha="left", va="center", fontsize=8.4, color=COLOR_BILGE_FULL, fontweight="bold")
        else:
            ax.annotate(f"{v_p05:.3f}", (x_pos[i], v_p05), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.4, color=COLOR_BILGE_FULL, fontweight="bold")

    ax.set_title("Kalibrasyon Örnek Sayısı vs. Ortalama Aralık Genişliği\n(Uç değerler Min-Max aralığını şişirir)")
    ax.set_xlabel("Kalibrasyon Kümesi Boyutu (N)")
    ax.set_ylabel("Ortalama Boyut Aralığı (max - min)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N = {n}" for n in ns])
    ax.set_ylim(0.072, 0.165)
    ax.legend(loc="upper left")

    # Panel B: Two-stage k-Recall / nDCG curve
    ax = axes[1]
    ts_int8 = vq["two_stage_ubinary_to_int8"]
    ts_fp32 = vq["two_stage_ubinary_to_fp32"]
    ks = [r["top_k_candidates"] for r in ts_int8]
    kx = np.arange(len(ks))

    ndcg_i8 = [r["ndcg_at_10"] for r in ts_int8]
    ndcg_f32 = [r["ndcg_at_10"] for r in ts_fp32]
    fp32_base = vq["baselines"]["scifact_tr_fp32"]["ndcg_at_10"]
    bin_base = vq["baselines"]["scifact_tr_pure_ubinary"]["ndcg_at_10"]

    ax.axhline(fp32_base, color=COLOR_DARK, linestyle="--", linewidth=1.3, label=f"Tam FP32 Referans ({fp32_base:.2f})")
    ax.axhline(bin_base, color=COLOR_E5, linestyle=":", linewidth=1.6, label=f"Saf 1-Aşamalı ubinary ({bin_base:.2f})")

    ax.plot(kx, ndcg_i8, marker="o", markersize=7.5, linewidth=2.4, color=COLOR_BILGE_FULL, label="2-Aşamalı ubinary → int8 ★")
    ax.plot(kx, ndcg_f32, marker="s", markersize=6.2, linewidth=2.0, color=COLOR_BILGE_INT4, linestyle="-.", label="2-Aşamalı ubinary → fp32")

    # Highlight k=50 saturation point
    idx_50 = ks.index(50)
    ax.scatter([kx[idx_50]], [ndcg_i8[idx_50]], s=140, facecolors="none", edgecolors=COLOR_BGE, linewidths=2.0, zorder=6)
    ax.annotate(
        f"Doyum Noktası: k=50 (%0.96)\nnDCG@10 = {ndcg_i8[idx_50]:.2f} (%100.4)",
        xy=(kx[idx_50], ndcg_i8[idx_50]),
        xytext=(16, -64),
        textcoords="offset points",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_BGE,
        arrowprops={"arrowstyle": "->", "color": COLOR_BGE, "lw": 1.2},
    )

    for i, val in enumerate(ndcg_i8):
        if ks[i] in (10, 20, 50, 500):
            ax.annotate(f"{val:.2f}", (kx[i], val), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.3, color=COLOR_BILGE_FULL, fontweight="bold")

    ax.set_title("İki Aşamalı Arama: Aday Sayısı (k) vs. Doğruluk\n(5.183 belgede sadece %1 adayla tam doğruluk)")
    ax.set_xlabel("1. Aşama ubinary Aday Sayısı (k)")
    ax.set_ylabel("SciFact-TR nDCG@10")
    ax.set_xticks(kx)
    ax.set_xticklabels([f"k={k}\n({k/5183*100:.1f}%)" for k in ks], fontsize=8.6)
    ax.set_ylim(62.2, 66.6)
    ax.legend(loc="lower right", fontsize=8.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = out_dir / "fig3_vector_quant_twostage.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_long_context_chunking(bench_dir: Path, out_dir: Path) -> Path:
    lc = load_json(bench_dir / "long_context_results.json")

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.5), gridspec_kw={"width_ratios": [1.0, 1.28]})
    fig.suptitle(
        "Uzun Metin (2048+ Token) Performans Bozulması ve Parçalama Stratejileri",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.98,
    )

    # Panel A: Length degradation curve
    ax = axes[0]
    curve = lc["length_degradation_curve"]
    lens = [r["target_doc_tokens"] for r in curve]
    lx = np.arange(len(lens))
    ndcg = [r["ndcg_at_10"] for r in curve]
    r10 = [r["recall_at_10"] for r in curve]
    r1 = [r["recall_at_1"] for r in curve]

    ax.plot(lx, r10, marker="s", linewidth=2.2, color=COLOR_BILGE_INT4, linestyle="--", label="Recall@10")
    ax.plot(lx, ndcg, marker="o", linewidth=2.6, color=COLOR_BILGE_FULL, label="nDCG@10")
    ax.plot(lx, r1, marker="^", linewidth=2.0, color=COLOR_BGE, linestyle=":", label="Recall@1")
    ax.axvline(2, color=COLOR_E5, linestyle="--", linewidth=1.6, alpha=0.9)
    ax.text(2.06, 86, "2048 Token\nEğitim Sınırı", fontsize=8.5, fontweight="bold", color="#B45309")

    for i in range(len(lens)):
        ax.annotate(f"{ndcg[i]:.1f}", (lx[i], ndcg[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.6, fontweight="bold", color=COLOR_BILGE_FULL)
        ax.annotate(f"{r10[i]:.1f}", (lx[i], r10[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.3, color=COLOR_BILGE_INT4)

    ax.set_title("Doğrudan Kodlama Uzunluk Bozulma Eğrisi\n(Hedef paragraf ~%75 derinlikte, 60 belge)")
    ax.set_xlabel("Belge Uzunluğu (Token)")
    ax.set_ylabel("Skor (%)")
    ax.set_xticks(lx)
    ax.set_xticklabels([f"{n}\ntok" for n in lens])
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left")

    # Panel B: Strategy comparison with Start / Middle / End breakdown
    ax = axes[1]
    st = lc["strategies_3800_tokens"]
    strat_items = [
        ("trunc\n2048", st["trunc_2048"]),
        ("direct\n4096", st["direct_4096"]),
        ("chunk1024\nMean", st["chunk_1024_ov128"]["mean_pool"]),
        ("chunk512\nMean", st["chunk_512_ov64"]["mean_pool"]),
        ("chunk1024\nMax", st["chunk_1024_ov128"]["max_score"]),
        ("chunk512\nMax ★", st["chunk_512_ov64"]["max_score"]),
    ]

    s_labels = [x[0] for x in strat_items]
    s_start = [x[1]["by_position"]["start"]["ndcg_at_10"] for x in strat_items]
    s_mid = [x[1]["by_position"]["middle"]["ndcg_at_10"] for x in strat_items]
    s_end = [x[1]["by_position"]["end"]["ndcg_at_10"] for x in strat_items]
    s_overall = [x[1]["overall"]["ndcg_at_10"] for x in strat_items]

    sx = np.arange(len(s_labels))
    w = 0.21
    ax.bar(sx - 1.5 * w, s_start, width=w, label="Başta (~%8)", color="#60A5FA", edgecolor="white")
    ax.bar(sx - 0.5 * w, s_mid, width=w, label="Ortada (~%62)", color="#F59E0B", edgecolor="white")
    ax.bar(sx + 0.5 * w, s_end, width=w, label="Sonda (~%90)", color="#10B981", edgecolor="white")
    b_ov = ax.bar(sx + 1.5 * w, s_overall, width=w, label="Genel nDCG@10", color=COLOR_DARK, edgecolor="white")

    for bar, val in zip(b_ov, s_overall):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.4,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=COLOR_DARK,
        )

    ax.set_title("~4.000 Token Belgelerde Strateji & Konum Analizi\n(chunk512 + Max-Score 'Ortada Kaybolma'yı yok eder)")
    ax.set_ylabel("nDCG@10")
    ax.set_xticks(sx)
    ax.set_xticklabels(s_labels, fontsize=9)
    ax.set_ylim(0, 102)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = out_dir / "fig4_long_context_chunking.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 7: Generate publication-quality benchmark figures.")
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx" / "benchmarks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx" / "assets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bench_dir = args.benchmarks_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    generated = [
        plot_fig1_cpu_performance(bench_dir, out_dir),
        plot_fig2_pareto_trmteb(bench_dir, out_dir),
        plot_fig3_vector_quant_twostage(bench_dir, out_dir),
        plot_fig4_long_context_chunking(bench_dir, out_dir),
    ]
    for p in generated:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
