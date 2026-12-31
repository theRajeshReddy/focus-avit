"""Generate paper tables and figures from the verified evidence archive.

Usage: python build_evidence.py --evidence <completed local study archive>
The archive is read-only. All derived files are written beside the manuscript.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
# Figure-specific dependencies are loaded only when generating figures.

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
def figure_dependencies():
    import reportlab
    from reportlab.lib import colors as rl_colors
    from reportlab.pdfbase import pdfmetrics as rl_metrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas as rl_canvas
    global colors, canvas, pdfmetrics
    colors, canvas, pdfmetrics = rl_colors, rl_canvas, rl_metrics
    font_dir = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("FigureSans", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("FigureSansBold", str(font_dir / "VeraBd.ttf")))


def read(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def esc(value):
    return str(value).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def number(row, key, decimals=2):
    value = row.get(key, "")
    return "--" if value == "" else f"{float(value):.{decimals}f}"


def select(rows, arm, dataset=None):
    matches = [r for r in rows if r["arm"] == arm and (dataset is None or r["dataset"] == dataset)]
    assert len(matches) == 1, (arm, dataset)
    return matches[0]


def write_table(name, columns, header, rows, groups=None):
    lines = [
        r"\begin{tabular}{" + columns + "}", r"\toprule",
    ]
    if groups:
        left, left_count, right, right_count = groups
        lines.extend([
            r" & \multicolumn{" + str(left_count) + "}{c}{" + left +
            r"} & \multicolumn{" + str(right_count) + "}{c}{" + right + r"} \\",
            r"\cmidrule(lr){2-" + str(left_count + 1) + r"}\cmidrule(lr){" +
            str(left_count + 2) + "-" + str(left_count + right_count + 1) + "}",
        ])
    lines.extend([" & ".join(header) + r" \\", r"\midrule"])
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def paired_objects(rows_a, rows_b, metric, arm_a, arm_b, dataset=None):
    def index(rows, arm):
        return {
            (r["video"], r["object"]): float(r[metric])
            for r in rows
            if r["arm"] == arm and (dataset is None or r.get("dataset") == dataset)
        }
    a, b = index(rows_a, arm_a), index(rows_b, arm_b)
    assert a.keys() == b.keys()
    videos = sorted({key[0] for key in a})
    diffs = [[a[k] - b[k] for k in a if k[0] == v] for v in videos]
    sums = np.array([sum(d) for d in diffs])
    counts = np.array([len(d) for d in diffs])
    ix = np.random.default_rng(42).integers(0, len(videos), size=(10000, len(videos)))
    samples = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return float(sums.sum() / counts.sum()), *map(float, np.percentile(samples, [2.5, 97.5]))


def interval(values):
    est, low, high = values
    lower = f"{low:+.3f}" if -0.005 < low < 0 else f"{low:+.2f}"
    return f"${est:+.2f}$ [${lower}$, ${high:+.2f}$]"


def architecture():
    """Causal spatial and temporal pathways, with a schematic mixed-resolution layout."""
    import math
    figure_dependencies()
    pdf=canvas.Canvas(str(FIGURES/"architecture.pdf"),pagesize=(448,287),initialFontName="FigureSans")
    ink=colors.HexColor("#15243A")
    muted=colors.HexColor("#526479")
    blue=colors.HexColor("#225D91")
    teal=colors.HexColor("#0E766E")
    orange=colors.HexColor("#B56424")
    purple=colors.HexColor("#6C5097")
    pale=colors.HexColor("#E4EAF1")

    def text(x,y,body,size=7.8,bold=False,color=ink):
        pdf.setFont("FigureSansBold" if bold else "FigureSans",size)
        pdf.setFillColor(color);pdf.drawString(x,y,body)

    def box(x,y,w,h,label,lines,fill,accent):
        pdf.setFillColor(colors.HexColor(fill));pdf.setStrokeColor(accent)
        pdf.setLineWidth(.7);pdf.roundRect(x,y,w,h,5,fill=1,stroke=1)
        label_size = 8.3
        while pdfmetrics.stringWidth(label, "FigureSansBold", label_size) > w-14:
            label_size -= 0.1
        text(x+7,y+h-13,label,label_size,True,accent)
        for i,line in enumerate(lines):text(x+7,y+h-25-i*9.4,line,7.1)

    def arrow(points,color=muted,dashed=False):
        pdf.setStrokeColor(color);pdf.setFillColor(color);pdf.setLineWidth(1.3)
        if dashed:pdf.setDash(3,2)
        path=pdf.beginPath();path.moveTo(*points[0])
        for point in points[1:]:path.lineTo(*point)
        pdf.drawPath(path,fill=0,stroke=1);pdf.setDash()
        (xa,ya),(xb,yb)=points[-2:]
        angle=math.atan2(yb-ya,xb-xa)
        head=pdf.beginPath();head.moveTo(xb,yb)
        for shift in (2.65,-2.65):head.lineTo(xb+5.5*math.cos(angle+shift),yb+5.5*math.sin(angle+shift))
        head.close();pdf.drawPath(head,fill=1,stroke=0)

    text(12,276,"Spatial computation",9.2,True,teal)
    text(12,266,"Current RGB and previous predictions determine a single layout.",7.5,color=muted)
    box(12,192,89,59,"Input / history",["Frame t RGB","Prior masks + RGB","Tracking statistics"],"#F1F5F9",muted)
    box(114,192,105,59,"Conditional policy",["Mask / periodic RGB: 256","Recovery RGB: 384","Anchor / fallback: full"],"#E6F4F1",teal)
    arrow([(101,221),(114,221)],teal)
    box(233,192,86,59,"Priority quadtree",["Fine / coarse tiles"],"#E6F4F1",teal)
    # Schematic mosaic: a high-detail region enclosed by coarser boxes.
    x,y=252,196;cell=8
    for i in range(6):
        for j in range(3):
            if i in (2,3) or j==1 and i==4:
                pdf.setFillColor(colors.HexColor("#8BCFC0"));pdf.setStrokeColor(teal)
                pdf.rect(x+i*cell,y+j*cell,cell,cell,stroke=1,fill=1)
    for x0,y0,w0,h0 in [(0,0,2,3),(4,0,2,1),(4,2,2,1),(5,1,1,1)]:
        pdf.setFillColor(colors.HexColor("#EDF4F3"));pdf.setStrokeColor(teal)
        pdf.rect(x+x0*cell,y+y0*cell,w0*cell,h0*cell,stroke=1,fill=1)
    arrow([(219,221),(233,221)],teal)
    box(333,192,103,59,"Frozen aViT-B",["Mixed-resolution layout","Dense feature lattice","Canvas reset each frame"],"#E8F0FA",blue)
    arrow([(319,221),(333,221)],teal)

    pdf.setStrokeColor(pale);pdf.setLineWidth(.7);pdf.line(12,174,436,174)
    text(12,163,"Segmentation and temporal memory",9.2,True,blue)
    text(12,153,"Current prediction is produced before memory admission.",7.5,color=muted)
    box(333,94,103,43,"Feature adapter",["Trained projections","Multiscale features"],"#F0EBF8",purple)
    arrow([(385,192),(385,137)],blue)
    box(208,94,111,43,"Cutie readout",["Joint mask decoder","Reads prior object state"],"#E8F0FA",blue)
    arrow([(333,115),(319,115)],blue)
    box(83,94,110,43,"Prediction at frame t",["Mask + probabilities","Tracking evidence"],"#F1F5F9",muted)
    arrow([(208,115),(193,115)],blue)
    box(83,24,110,45,"Object reliability gate",["Eligible subset writes","Selective sensory update"],"#FFF2E5",orange)
    arrow([(138,94),(138,69)],orange)
    box(208,24,111,45,"Object memory",["Persistent histories","Read on next frame"],"#FFF2E5",orange)
    arrow([(193,46),(208,46)],orange)
    arrow([(264,69),(264,94)],orange)
    text(271,79,"prior state",7.0,color=orange)
    # Next-frame spatial feedback stays outside the instantaneous computation.
    arrow([(83,115),(5,115),(5,221),(12,221)],teal,True)
    text(13,123,"t+1",7.2,True,teal)
    text(12,9,"Teal: spatial policy   Blue: frozen encoder / Cutie interfaces   Orange: temporal admission",7.0,color=muted)
    pdf.save()


def effect_figure(baseline, paired, contrasts, external, segtrack, cross_device):
    """Two panels use verified paired effects and observed token ratios."""
    figure_dependencies()
    pdf = canvas.Canvas(str(FIGURES / "quality_tokens.pdf"), pagesize=(448, 240), initialFontName="FigureSans")
    dark = colors.HexColor("#15243A")
    blue = colors.HexColor("#246B95")
    orange = colors.HexColor("#BB6337")
    pale = colors.HexColor("#DFE7ED")
    pdf.saveState()
    pdf.translate(0,63)
    pdf.setFillColor(dark)
    pdf.setFont("FigureSansBold", 9.3)
    pdf.drawString(10, 160, "Paired quality difference")
    pdf.drawString(298, 160, "Tokens per frame")
    pdf.setFont("FigureSans", 7.4)
    pdf.drawString(10, 147, "Focus-aViT minus optimized dense (points)")
    pdf.drawString(298, 147, "Dense = 100%")
    labels = ["DAVIS J&F", "VOST J", "VOST J-last", "LVOS V1 J&F", "SegTrack J"]
    effects = []
    for dataset, metric in (("davis", "JF"), ("vost", "J"), ("vost", "Jlast")):
        row = next(r for r in paired if r["dataset"] == dataset and r["metric"] == metric and
                   r["arm"] == "dense_default_fast" and r["baseline"] == "latest")
        effects.append((-float(row["delta"]), -float(row["hi"]), -float(row["lo"])))
    effects.extend(tuple(r[-3:]) for r in contrasts if r[0] in ("lvos_v1", "segtrack"))
    scale = lambda v: 108 + (v + 8) / 18 * 170
    pdf.setStrokeColor(pale)
    pdf.line(scale(0), 34, scale(0), 137)
    for index, (label, (delta, lo, hi)) in enumerate(zip(labels, effects)):
        y = 127 - index * 21
        pdf.setFillColor(dark)
        pdf.setFont("FigureSans", 8.0)
        pdf.drawString(10, y - 3, label)
        color = orange if delta < 0 else blue
        pdf.setStrokeColor(color)
        pdf.setFillColor(color)
        pdf.setLineWidth(1.6)
        pdf.line(scale(lo), y, scale(hi), y)
        pdf.line(scale(lo), y - 3, scale(lo), y + 3)
        pdf.line(scale(hi), y - 3, scale(hi), y + 3)
        pdf.circle(scale(delta), y, 3.0, fill=1, stroke=0)
    pdf.setFillColor(dark)
    pdf.setFont("FigureSans", 7.4)
    for v in (-8, -4, 0, 4, 8):
        pdf.drawCentredString(scale(v), 23, str(v))
    pdf.drawString(10, 10, "Video-cluster bootstrap 95% intervals; no adjustment for multiple contrasts.")
    ratios = []
    for ds in ("davis", "vost"):
        dense, latest = select(baseline, "dense_default_fast", ds), select(baseline, "latest", ds)
        ratios.append(float(latest["tokens"]) / float(dense["tokens"]))
    for source in (external, segtrack):
        dense, latest = select(source, "dense_default_fast"), select(source, "latest")
        ratios.append(float(latest["tokens"]) / float(dense["tokens"]))
    for i, (name, ratio) in enumerate(zip(("DAVIS", "VOST", "LVOS V1", "SegTrack"), ratios)):
        y = 127 - 26 * i
        pdf.setFont("FigureSansBold", 7.5)
        pdf.setFillColor(dark)
        pdf.drawString(298, y + 3, name)
        pdf.setFillColor(pale)
        pdf.roundRect(298, y - 9, 135, 8, 3, stroke=0, fill=1)
        pdf.setFillColor(blue)
        pdf.roundRect(298, y - 9, 135 * ratio, 8, 3, stroke=0, fill=1)
        pdf.setFont("FigureSans", 7.4)
        pdf.setFillColor(dark)
        pdf.drawRightString(433, y + 3, f"{ratio*100:.1f}%")
    pdf.restoreState()
    pdf.setStrokeColor(pale)
    pdf.line(10,61,435,61)
    pdf.setFillColor(dark)
    pdf.setFont("FigureSansBold",9)
    pdf.drawString(10,48,"Within-device step speedup (dense / Focus-aViT)")
    pdf.setFont("FigureSans",7.5)
    pdf.drawString(10,35,"DAVIS / VOST; >1x favors Focus-aViT")
    for i,gpu in enumerate(("RTX 3050","T4","L4")):
        rows=baseline if gpu=="RTX 3050" else [r for r in cross_device if r["gpu"]==gpu]
        values=[]
        for ds in ("davis","vost"):
            d=select(rows,"dense_default_fast",ds)
            a=select(rows,"latest",ds)
            values.append(float(d["step_ms"])/float(a["step_ms"]))
        x=10+142*i
        pdf.setFillColor(dark)
        pdf.setFont("FigureSansBold",8.2)
        pdf.drawString(x,19,gpu)
        pdf.setFillColor(blue if min(values)>=1 else orange)
        pdf.setFont("FigureSansBold",10)
        pdf.drawString(x+49,19,f"{values[0]:.2f}x / {values[1]:.2f}x")
    pdf.save()


def qualitative_figure(root, davis):
    """Select signed per-video quality extremes, then the fixed middle frame."""
    video_rows = read(root / "baseline/video_results.csv")
    dense = {r["video"]: r for r in video_rows
             if r["dataset"] == "davis" and r["arm"] == "dense_default_fast"}
    enhanced = {r["video"]: r for r in video_rows
                if r["dataset"] == "davis" and r["arm"] == "latest"}
    differences = {v: float(enhanced[v]["JF"]) - float(dense[v]["JF"]) for v in dense}
    examples = [max(differences, key=differences.get), min(differences, key=differences.get)]
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    figure_dependencies()
    pdf = canvas.Canvas(str(FIGURES / "qualitative.pdf"), pagesize=(448, 237), initialFontName="FigureSans")
    palette = np.array([[0, 0, 0], [36, 196, 214], [241, 146, 71], [162, 134, 240],
                        [112, 205, 110], [240, 103, 151], [231, 209, 89]], dtype=float)
    for row, video in enumerate(examples):
        with np.load(root / "baseline/davis/latest" / f"{video}.npz") as source:
            pred = source["preds"]
        with np.load(root / "baseline/davis/dense_default_fast" / f"{video}.npz") as source:
            reference = source["preds"]
        frame = len(pred) // 2
        image_paths = sorted((davis / "JPEGImages/480p" / video).glob("*.jpg"))
        annotation_paths = sorted((davis / "Annotations/480p" / video).glob("*.png"))
        assert len(image_paths) == len(pred) == len(annotation_paths)
        rgb = np.asarray(Image.open(image_paths[frame]).convert("RGB"))
        gt = np.asarray(Image.open(annotation_paths[frame]))
        assert rgb.shape[:2] == gt.shape == pred[frame].shape == reference[frame].shape
        y = 123 - row * 120
        pdf.setFillColor(colors.HexColor("#15243A"))
        pdf.setFont("FigureSansBold", 9)
        pdf.drawString(3, y+99,
                       f"{video}, frame {frame}  |  full-video J&F difference {differences[video]:+.2f}")
        for i, (title, mask) in enumerate((("Ground truth", gt), ("Optimized dense", reference[frame]),
                                           ("Focus-aViT", pred[frame]))):
            out = rgb.astype(float).copy()
            for oid in np.unique(mask):
                if 0 < oid < 255:
                    region = mask == oid
                    out[region] = 0.55 * out[region] + 0.45 * palette[1 + (int(oid) - 1) % (len(palette) - 1)]
            im = Image.fromarray(out.astype(np.uint8))
            x = 3 + i * 149
            pdf.setFont("FigureSans", 8)
            pdf.drawString(x, y+86, title)
            pdf.drawImage(ImageReader(im), x, y, 144, 81, preserveAspectRatio=True, anchor="c")
    pdf.save()
    (HERE / "qualitative_selection.json").write_text(json.dumps({
        "selection": "largest positive and negative per-video DAVIS J&F deltas, midpoint frame",
        "examples": [{"video": v, "delta": differences[v], "frame": int(enhanced[v]["frames"]) // 2}
                     for v in examples],
    }, indent=2))


def flops_table():
    audit = HERE / "flops_audit_replay" / "per_frame.csv"
    if not audit.exists():
        return
    records = read(audit)
    keys = ("dataset", "video", "frame")
    def key(row):
        return tuple(row[k] for k in keys)
    selected = [r for r in records if r["arm"] == "latest" and r["layout_match"] == "True"]
    assert len(records) == 93 and len(selected) == 28
    rows = []
    for scope in ("Layout matched", "Layout and memory matched"):
        chosen = selected if scope == "Layout matched" else [
            r for r in selected if r["replay_memory_parity"] == "True"
        ]
        for arm, name in (("dense_default_fast", "Dense default"),
                          ("dense_tf32_fast", "Dense TF32"), ("latest", "Focus-aViT")):
            dataset = {key(r): r for r in records if r["arm"] == arm}
            observations = [dataset[key(r)] for r in chosen]
            assert all(r["layout_match"] == "True" for r in observations)
            values = [float(np.mean([float(r[k]) for r in observations])) for k in
                      ("tokens", "avit_gflops", "planner_gflops", "step_gflops")]
            rows.append([scope, name, len(observations), f"{values[0]:.1f}",
                         f"{values[1]:.2f}", f"{values[2]:.3f}", f"{values[3]:.2f}"])
    write_table("flops", "@{}llrrrrr@{}", ["Subset", "Method", "Frames", "Tokens",
                "Encoder", "Planner", "Step"], rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--davis-data", type=Path, help="Official DAVIS directory with JPEGImages and Annotations")
    parser.add_argument("--tables-only", action="store_true", help="Regenerate tables only; no figure dependencies needed")
    args = parser.parse_args()
    root = args.evidence.resolve()
    assert all(json.loads((root / "verification_status.json").read_text())["status"].values())
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    baseline = read(root / "baseline/summary.csv")
    adaptive = read(root / "adaptive/summary.csv")
    detector = read(root / "detector/summary.csv")
    memory = read(root / "memory/summary.csv")
    controls = read(root / "memory_controls/full/summary.csv")
    projections = read(root / "projection_eval/summary.csv")
    external = read(root / "lvos_v1/summary.csv")
    segtrack = read(root / "segtrack/summary.csv")
    base_objs = read(root / "baseline/object_results.csv")
    control_objs = read(root / "memory_controls/full/object_results.csv")
    lvos_objs = read(root / "lvos_v1/objects.csv")
    segtrack_objs = read(root / "segtrack/objects.csv")

    labels = [
        ("dense_default", "Dense, default"),
        ("dense_default_fast", "Dense, default + exact"),
        ("dense_tf32", "Dense, TF32"),
        ("dense_tf32_fast", "Dense, TF32 + exact"),
        ("original_focus", "Fixed-budget focus"),
        ("original_focus_fast", "Fixed-budget focus + exact"),
        ("latest", r"\textbf{Focus-aViT}"),
    ]
    rows = []
    for arm, label in labels:
        d, v = select(baseline, arm, "davis"), select(baseline, arm, "vost")
        rows.append([label, number(d, "JF"), number(d, "tokens", 1), number(d, "step_ms"),
                     number(v, "J"), number(v, "Jlast"), number(v, "tokens", 1), number(v, "step_ms")])
    heading = [r"Method", r"$J\&F$", "Tokens", "ms", "$J$", r"$J_{\mathrm{last}}$", "Tokens", "ms"]
    write_table("baseline", "@{}lrrrrrrr@{}", heading, rows, ("DAVIS", 3, "VOST", 4))

    rows = []
    for arm, name in [("uiid1_reset","U-IID 1 reset"),("uiid3_reset","U-IID 3 reset"),
                      ("uiid3_carry","U-IID 3 carry"),("obj_tile_mask_proxy","Object-tile mask proxy"),
                      ("obj_tile_detector","Object-tile YOLO + tracker"),("latest","Focus-aViT")]:
        source = detector if arm == "obj_tile_detector" else adaptive
        d, v = select(source, arm, "davis"), select(source, arm, "vost")
        rows.append([name, number(d, "JF"), number(d, "tokens", 1), number(d, "step_ms"),
                     number(v, "J"), number(v, "Jlast"), number(v, "tokens", 1), number(v, "step_ms")])
    write_table("adaptive", "@{}lrrrrrrr@{}", heading, rows, ("DAVIS", 3, "VOST", 4))

    rows = []
    memory_labels = [
        ("anchor_none", "Anchor, no guard"), ("noanchor_none", "No anchor, no guard"),
        ("anchor_strict_off", "Anchor, strict, recovery off"),
        ("anchor_strict_on", "Anchor, strict, recovery on"),
        ("noanchor_strict_off", "No anchor, strict, recovery off"),
        ("noanchor_strict_on", "No anchor, strict, recovery on"),
        ("anchor_partial_off", "Anchor, partial, recovery off"),
        ("noanchor_partial_off", "No anchor, partial, recovery off"),
        ("noanchor_partial_on", "No anchor, partial, recovery on"),
        ("latest", "Anchor, partial, recovery on"),
    ]
    for arm, name in memory_labels:
        d, v = select(memory, arm, "davis"), select(memory, arm, "vost")
        rows.append([name, number(d, "JF"), number(d, "step_ms"), number(v, "J"),
                     number(v, "Jlast"), number(v, "step_ms")])
    write_table("memory", "@{}lrrrrr@{}", ["Method", r"$J\&F$", "ms", "$J$", r"$J_{\mathrm{last}}$", "ms"], rows,
                ("DAVIS", 2, "VOST", 3))

    rows = []
    contrasts = []
    for arm, name in [("random_membership", "Random membership"),
                      ("periodic_membership", "Periodic membership")]:
        d, v = select(controls, arm, "davis"), select(controls, arm, "vost")
        for ds, metrics in (("davis", ("JF",)), ("vost", ("J", "Jlast"))):
            for metric in metrics:
                value = paired_objects(control_objs, base_objs, metric, arm, "latest", ds)
                contrasts.append([ds, arm, "latest", metric, *value])
        rows.append([name, number(d, "JF"), number(d, "step_ms"), number(v, "J"),
                     number(v, "Jlast"), number(v, "step_ms")])
    d, v = select(baseline, "latest", "davis"), select(baseline, "latest", "vost")
    rows.insert(0, ["Focus-aViT (online)", number(d, "JF"), number(d, "step_ms"),
                    number(v, "J"), number(v, "Jlast"), number(v, "step_ms")])
    write_table("controls", "@{}lrrrrr@{}", ["Method", r"$J\&F$", "ms", "$J$", r"$J_{\mathrm{last}}$", "ms"], rows,
                ("DAVIS", 2, "VOST", 3))

    rows = []
    for arm, name in [("dense_default_fast","Dense, default + exact"),
                      ("dense_tf32_fast","Dense, TF32 + exact"),("latest","Focus-aViT")]:
        l, t = select(external, arm), select(segtrack, arm)
        rows.append([name, number(l, "JF"), number(l, "tokens", 1), number(l, "step_ms"),
                     number(t, "J_object"), number(t, "tokens", 1), number(t, "step_ms")])
    write_table("external", "@{}lrrrrrr@{}", ["Method", r"$J\&F$", "Tokens", "ms",
                                             "$J$", "Tokens", "ms"], rows, ("LVOS V1", 3, "SegTrack V2", 3))
    for dataset, rows_obj, metric in [("lvos_v1", lvos_objs, "JF"), ("segtrack", segtrack_objs, "J")]:
        delta = paired_objects(rows_obj, rows_obj, metric, "latest", "dense_default_fast")
        contrasts.append([dataset, "latest", "dense_default_fast", metric, *delta])

    rows = []
    for arm, label in [("seed17","Seed 17"),("seed42","Seed 42"),("seed73","Seed 73"),
                      ("latest","Reference projection")]:
        d, v = select(projections, arm, "davis"), select(projections, arm, "vost")
        rows.append([label, number(d, "JF"), number(d, "step_ms"), number(v, "J"),
                     number(v, "Jlast"), number(v, "step_ms")])
    write_table("seeds", "@{}lrrrrr@{}", ["Projection", r"$J\&F$", "ms", "$J$", r"$J_{\mathrm{last}}$", "ms"], rows,
                ("DAVIS", 2, "VOST", 3))

    rows = []
    for ds in ("davis", "vost"):
        for arm, label in [("dense_default_fast", "Dense, default + exact"), ("latest", "Focus-aViT")]:
            r = select(baseline, arm, ds)
            rows.append([ds.upper(), label, number(r, "encoder_ms"), number(r, "host_ms"),
                         number(r, "first_ms"), number(r, "p95"), number(r, "peak_increment_MiB", 1)])
    write_table("timing", "@{}llrrrrr@{}", ["Data", "Method", "Encoder", "Host", "First", "P95", "MiB"], rows)

    with (HERE / "new_paired_contrasts.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "arm", "reference", "metric", "delta", "lo", "hi"])
        writer.writerows(contrasts)
    lines = []
    for ds, arm, _, metric, delta, lo, hi in contrasts:
        labels = {"davis": "DAVIS", "vost": "VOST", "lvos_v1": "LVOS V1", "segtrack": "SegTrack"}
        arms = {"random_membership": "Random membership", "periodic_membership": "Periodic membership", "latest": "Focus-aViT"}
        metrics = {"JF": r"J\&F", "Jlast": r"$J_{\mathrm{last}}$", "J": "J"}
        lines.append([labels.get(ds,esc(ds)), arms.get(arm,esc(arm)), metrics.get(metric,esc(metric)), interval((delta, lo, hi))])
    write_table("contrasts", "@{}lllr@{}", ["Dataset", "Arm", "Metric", r"Paired effect [95\% CI]"], lines)
    flops_table()
    if not args.tables_only:
        architecture()
        effect_figure(baseline, read(root / "baseline/paired.csv"), contrasts, external, segtrack,
                      read(root / "cross_device/combined_summary.csv"))
        if args.davis_data:
            qualitative_figure(root, args.davis_data)
    print("Generated", len(list(TABLES.glob("*.tex"))), "tables"
          + ("" if args.tables_only else " and figures"))


if __name__ == "__main__":
    main()
