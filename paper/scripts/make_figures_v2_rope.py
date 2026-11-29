"""Figures, example samples and table numbers for the RoPE version of paper v2 (main-v2-rope.tex).

Source: runs/colab-rope/, the work directory of the Colab queue (colab/queue_all.py), unpacked from
BPLM-colab-work.zip; the example samples are written locally by stage2.mask.examples into
runs/colab-rope/rope-5k/. Every number the paper uses is cached in data/v2rope.json, so the paper still
builds when runs/ is absent. Figures are pgfplots sources written to figures/v2rope_*.tex.

  D:\\Code\\venv313\\Scripts\\python.exe paper/scripts/make_figures_v2_rope.py

The script also prints the rows of every table in main-v2-rope.tex, so the tables can be checked
against the runs.
"""

import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_examples import MOJIBAKE, latex  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
RUNS = ROOT / "runs/colab-rope"
CACHE = HERE / "data/v2rope.json"
FIGURES = HERE / "figures"
L = 16
SEEDS = (42, 43, 44)
ARMS = ["causal", "reverse16g8", "reverse8g8", "reverse16", "reverse8", "forward8", "reverse0", "landing",
        "forward0"]
# Rows of the main likelihood table: (label, arm, order-only arm or None, tokens per step, closest pair).
MAIN_ROWS = [
    ("SkipFill", "reverse8g8", "reverse16g8", 1.75, 17),
    ("Reverse", "reverse8", "reverse16", 1.75, 24),
    ("Forward", "forward8", None, 1.75, 1),
    ("Reverse", "reverse0", "reverse16", 7.00, 16),
    ("Landing", "landing", "-", 7.00, 2),
    ("Forward", "forward0", None, 7.00, 1),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def short(run):
    return run.replace("\\", "/").rstrip("/").split("/")[-1]


# ---------------------------------------------------------------------------------------------------
# Collecting the runs into one cache


def collect():
    d = {"ce5k": {}, "slots5k": {}, "ce1m": {}, "slots1m": {}, "base5k": {}, "base1m": {},
         "samples": {}, "qwen": {}, "probe": {}, "params": {}}
    for arm in ARMS:
        for seed in SEEDS:
            run = f"{arm}-s{seed}"
            final = read(RUNS / "rope-5k" / run / "final.json")
            d["ce5k"][run] = final["steady_ce"]
            d["slots5k"][run] = final["steady_ce_by_slot"]
    for path in sorted((RUNS / "rope-1m").iterdir()):
        if path.is_dir():
            final = read(path / "final.json")
            d["ce1m"][path.name] = final["steady_ce"]
            d["slots1m"][path.name] = final["steady_ce_by_slot"]
    for tag, root in (("base5k", "baselines-5k"), ("base1m", "baselines-1m")):
        for path in sorted((RUNS / root).iterdir()):
            if path.is_dir():
                final = read(path / "final.json")
                d[tag][path.name] = {k: v for k, v in final.items()
                                     if isinstance(v, (int, float)) or k.endswith("by_slot")}
    for root in ("rope-5k", "rope-1m", "baselines-5k", "baselines-1m"):
        for path in sorted((RUNS / root).iterdir()):
            config = path / "config.json"
            if config.exists() and "parameters" in (c := read(config)):
                d["params"][f"{root}/{path.name}"] = c["parameters"]
    for budget, roots in (("5k", ("rope-5k", "baselines-5k")), ("1m", ("rope-1m", "baselines-1m"))):
        d["samples"][budget] = {}
        for root in roots:
            for label, rec in read(RUNS / root / "sample-eval-s42-judge-s43.json").items():
                d["samples"][budget][label] = {k: v for k, v in rec.items() if k != "examples"}
        qwen = read(RUNS / "lm-judge" / f"qwen3-0.6b-base-{budget}.json")
        d["qwen"][budget] = {k.split(":", 1)[1]: v for k, v in qwen.items() if k != "judge"}
        d["probe"][budget] = {}
        for top_p in ("1.0", "0.9"):
            probe = read(RUNS / ("rope-5k" if budget == "5k" else "rope-1m") / f"probe-p{top_p}.json")
            d["probe"][budget][top_p] = {
                short(run): {"excess": rec["A1 excess | rope-5k/causal-s43"], "left": rec["real | left"],
                             "back": rec["real | back"], "same": rec["A1 same-as-real"]}
                for run, rec in probe.items()}
    examples = {}
    for name in ("sample-examples-s42-judge-s43.json", "sample-examples-parallel-s42-judge-s43.json"):
        path = RUNS / "rope-5k" / name
        if path.exists():
            examples[name] = read(path)
    d["examples"] = examples
    return d


def load():
    if RUNS.exists():
        d = collect()
        if not d["examples"] and CACHE.exists():
            d["examples"] = read(CACHE).get("examples", {})
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(d, indent=1), encoding="utf-8")
        return d
    return read(CACHE)


# ---------------------------------------------------------------------------------------------------
# Derived numbers


def delta5k(d, arm):
    """Paired cost over Causal at 5000 steps: (mean, sd) over seeds 42-44."""
    xs = [d["ce5k"][f"{arm}-s{s}"] - d["ce5k"][f"causal-s{s}"] for s in SEEDS]
    return statistics.mean(xs), statistics.stdev(xs)


def delta1m(d, run):
    return d["ce1m"][run] - d["ce1m"]["causal-ep1-s42"]


def slots5k(d, arm):
    rows = [d["slots5k"][f"{arm}-s{s}"] for s in SEEDS]
    return [statistics.mean(col) for col in zip(*rows)]


def sample(d, budget, label):
    return d["samples"][budget][label]


def run_label(budget, arm, seed=42):
    return f"{arm}-s{seed}" if budget == "5k" else f"{arm}-ep1-s{seed}"


def base_label(budget, model, decoding, seed=42):
    return f"{model}-s{seed}:{decoding}" if budget == "5k" else f"{model}-ep1-s{seed}:{decoding}"


# Speed-quality points: (key, legend label, family, marker style, [(sample label template, decoding)]).
# Families take the first three slots of the categorical palette (all pairs pass the dataviz checks):
# ours = blue, left-to-right staggering baselines = orange, external baselines = aqua; Causal is neutral.
# The individual method is told apart by marker, line style and a direct label.
def speed_series(budget):
    r = lambda arm: run_label(budget, arm)  # noqa: E731
    b = lambda model, dec: base_label(budget, model, dec)  # noqa: E731
    return [
        ("causal", "\\textsc{Causal}", "black!80", "mark=*, mark size=2.2pt", [r("causal")]),
        ("sfill", "\\textsc{SkipFill} (ours)", "cBlue", "mark=*, mark size=2.6pt", [r("reverse8g8")]),
        ("rev", "\\textsc{Reverse} (ours)", "cBlue", "mark=diamond*, mark size=3pt",
         [r("reverse8"), r("reverse0")]),
        ("fwd", "\\textsc{Forward} (LCLM/LatLM)", "cOrange", "mark=triangle*, mark size=2.8pt",
         [r("forward8"), r("forward0")]),
        ("landing", "\\textsc{Landing} (PSF, non-causal)", "cOrange",
         "mark=square*, mark size=2.2pt", [r("landing")]),
        ("mtp2", "MTP-2, lossy", "cAqua", "mark=pentagon*, mark size=2.6pt",
         [b("mtp2", "ar"), b("mtp2", "lossy2")]),
        ("mtp7", "MTP-7, lossy", "cAqua", "mark=pentagon*, mark size=2.6pt, densely dashed",
         [b("mtp7", "ar"), b("mtp7", "lossy2"), b("mtp7", "lossy7")]),
        ("spec", "MTP, self-spec. (lossless)", "cAqua", "mark=star, mark size=3.4pt, only marks",
         [b("mtp2", "spec"), b("mtp7", "spec")]),
        ("bd3r", "BD3-LM, random", "cAqua", "mark=x, mark size=3pt, densely dotted",
         [b("bd3", f"T{t}-random") for t in (16, 8, 4, 2)]),
        ("bd3c", "BD3-LM, confidence", "cAqua",
         "mark=o, mark size=2.4pt, dashed, mark options={solid, fill=white}",
         [b("bd3", f"T{t}-confidence") for t in (16, 8, 4, 2)]),
    ]


def speed(rec):
    return rec.get("tokens_per_step", rec.get("tokens_per_forward", 1.0))


# ---------------------------------------------------------------------------------------------------
# Figures


def teaser_bars(d):
    """Cost decomposition (5k, 3 seeds) and sample seam judge NLL (5k, seed 42) at 1.75 tokens/step."""
    rows = [("Forward", "forward8", None), ("Reverse", "reverse8", "reverse16"),
            ("SkipFill", "reverse8g8", "reverse16g8")]
    order, info, total, seam = [], [], [], []
    for _, arm, oo in rows:
        t = delta5k(d, arm)[0]
        o = delta5k(d, oo)[0] if oo else 0.0
        order.append(o)
        info.append(t - o)
        total.append(t)
        seam.append(sample(d, "5k", run_label("5k", arm))["judge_steady_first_ce"])
    causal_seam = sample(d, "5k", "causal-s42")["judge_steady_first_ce"]
    names = ",".join(f"\\textsc{{{n}}}" for n, *_ in rows)
    xmax = max(total) * 1.32
    out = [
        "% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.6cm},",
        "  scale only axis, width=0.34\\textwidth, height=2.0cm, ymin=0.45, ymax=3.55, ytick={1,2,3},"
        " y dir=reverse,",
        "  axis line style={black!40}, tick style={black!40}, xmajorgrids, grid style={black!10},",
        "  tick label style={font=\\footnotesize}, title style={font=\\small}]",
        f"\\nextgroupplot[xbar stacked, bar width=7pt, xmin=0, xmax={xmax:.2f}, yticklabels={{{names}}},",
        "  title={data CE excess (nats/token)}, legend columns=2, legend cell align=left,",
        "  legend style={font=\\scriptsize, draw=none, at={(0.5,-0.34)}, anchor=north,",
        "    /tikz/every even column/.append style={column sep=6pt}}]",
        "\\addplot[fill=cBlue, draw=none] coordinates {"
        + " ".join(f"({v:.3f},{i + 1})" for i, v in enumerate(order)) + "};",
        "\\addlegendentry{ordering cost}",
        "\\addplot[fill=cOrange, draw=none] coordinates {"
        + " ".join(f"({v:.3f},{i + 1})" for i, v in enumerate(info)) + "};",
        "\\addlegendentry{information cost}",
    ]
    for i, (o, inf) in enumerate(zip(order, info)):
        text = f"{inf:.3f}" if o == 0 else f"+{inf:.3f}"
        out.append(f"\\node[anchor=west, font=\\scriptsize, text=cOrange!80!black] at "
                   f"(axis cs:{o + inf:.3f},{i + 1}) {{{text}}};")
    out += [
        "\\nextgroupplot[xbar, bar width=7pt, xmin=0, xmax=13.5, yticklabels={},",
        "  title={sample seam (judge NLL, nats)}, point meta=x, nodes near coords align={horizontal},",
        "  nodes near coords={\\pgfmathprintnumber[fixed,precision=1]{\\pgfplotspointmeta}},",
        "  every node near coord/.append style={font=\\scriptsize}]",
        "\\addplot[fill=black!45, draw=none] coordinates {"
        + " ".join(f"({v:.2f},{i + 1})" for i, v in enumerate(seam)) + "};",
        f"\\draw[black!60, dashed, line width=0.8pt] (axis cs:{causal_seam:.2f},0.45) -- "
        f"(axis cs:{causal_seam:.2f},3.55);",
        f"\\node[anchor=west, font=\\scriptsize, text=black!65] at (axis cs:{causal_seam:.2f},0.62) "
        f"{{causal ({causal_seam:.1f})}};",
        "\\end{groupplot}", "\\end{tikzpicture}", "",
    ]
    return "\n".join(out)


SLOT_SERIES = [
    ("causal", "\\textsc{Causal}", "black!55", "none"),
    ("forward8", "\\textsc{Forward}", "cOrange", "triangle*"),
    ("reverse16", "\\textsc{Reverse}, order only", "cAqua", "diamond*"),
    ("reverse16g8", "\\textsc{SkipFill}, order only", "cYellow", "square*"),
    ("reverse8g8", "\\textsc{SkipFill}", "cBlue", "*"),
]


def per_slot(d):
    panels = [("5000 steps, 22M tokens, 3 seeds (mean)", {n: slots5k(d, n) for n, *_ in SLOT_SERIES}),
              ("One epoch, 219M tokens, seed 42",
               {n: d["slots1m"][f"{n}-ep1-s42"] for n, *_ in SLOT_SERIES})]
    out = [
        "% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.4cm},",
        "  width=0.5\\textwidth, height=4.6cm, xmin=0.5, xmax=16.5, ymin=0.6, ymax=5.8,",
        "  xtick={1,4,8,9,12,16}, ytick={1,2,3,4,5},",
        "  xlabel={in-block slot $j+1$ (text position)}, ylabel={data CE (nats/token)},",
        "  grid=major, grid style={black!10}, axis line style={black!40},",
        "  tick style={black!40}, label style={font=\\small}, tick label style={font=\\footnotesize},",
        "  title style={font=\\small}, every axis plot/.append style={line width=1pt, mark size=1.6pt},",
        "  legend style={font=\\footnotesize, draw=black!20,",
        "    legend columns=3, /tikz/every even column/.append style={column sep=8pt}}]",
    ]
    for index, (title, rows) in enumerate(panels):
        out.append(f"\\nextgroupplot[title={{{title}}}"
                   + ("" if index == 0 else ", ylabel={}, yticklabels={}, legend to name=ropeslotlegend")
                   + "]")
        out.append("\\draw[black!35, dotted, line width=0.8pt] (axis cs:8.5,0.6) -- (axis cs:8.5,5.8);")
        for name, label, colour, mark in SLOT_SERIES:
            style = f"color={colour}, mark={mark}" + (", dashed" if name == "causal" else "")
            coords = " ".join(f"({j + 1},{v:.2f})" for j, v in enumerate(rows[name]))
            out.append(f"\\addplot[{style}] coordinates {{{coords}}};")
            if index == 1:
                out.append(f"\\addlegendentry{{{label}}}")
    out += ["\\end{groupplot}", "\\end{tikzpicture}", "",
            "\\par\\smallskip\\pgfplotslegendfromname{ropeslotlegend}", ""]
    return "\n".join(out)


def speed_quality(d, budget="1m"):
    # Ten series crowd around 1.75-2 tokens per step at half the text width, so points carry no
    # direct labels: the shared legend below the panels identifies them by colour, marker and dash.
    judges = [("independent \\textsc{Causal} judge (ours, 7.2M)", d["samples"][budget]),
              ("Qwen3-0.6B-Base", d["qwen"][budget])]
    out = [
        "% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.1cm},",
        "  width=0.465\\textwidth, height=5.0cm, xmode=log, log basis x=2, xmin=0.85, xmax=9.6,",
        "  xtick={1,2,4,8}, xticklabels={1,2,4,8},",
        "  xlabel={tokens per serial step}, ylabel={sample judge NLL (nats/token)},",
        "  grid=major, grid style={black!10}, axis line style={black!40},",
        "  tick style={black!40}, label style={font=\\small}, tick label style={font=\\footnotesize},",
        "  title style={font=\\small}, every axis plot/.append style={line width=1pt},",
        "  legend cell align=left, legend style={font=\\footnotesize, draw=black!20, legend columns=3,",
        "    /tikz/every even column/.append style={column sep=6pt}}]",
    ]
    for index, (title, records) in enumerate(judges):
        real = records["reference_real_text"]["judge_ce"]
        ymin, ymax = (1.0, 9.0) if index == 0 else (1.5, 7.0)
        out.append(f"\\nextgroupplot[title={{{title}}}, ymin={ymin}, ymax={ymax}"
                   + (", ylabel={}, legend to name=speedlegend" if index else "") + "]")
        out.append(f"\\draw[black!45, densely dotted, line width=0.9pt] (axis cs:0.85,{real:.3f}) -- "
                   f"(axis cs:9.6,{real:.3f}) node[pos=0.98, anchor=south east, font=\\scriptsize, "
                   f"text=black!60] {{real text}};")
        for key, label, colour, style, labels in speed_series(budget):
            points = [(speed(d["samples"][budget][lab]), records[lab]["judge_ce"]) for lab in labels]
            coords = " ".join(f"({x:.3f},{y:.3f})" for x, y in points)
            out.append(f"\\addplot[color={colour}, {style}] coordinates {{{coords}}};")
            if index:
                out.append(f"\\addlegendentry{{{label}}}")
    out += ["\\end{groupplot}", "\\end{tikzpicture}", "",
            "\\par\\smallskip\\pgfplotslegendfromname{speedlegend}", ""]
    return "\n".join(out)


def sample_slots(d):
    stages = [("5k", "5000 steps", "o"), ("1m", "one epoch", "square*")]
    ramps = {"sfill": ["sBlueA", "sBlueB"], "rev": ["sAquaA", "sAquaB"]}
    arms = {"sfill": "reverse8g8", "rev": "reverse8"}
    out = [
        "% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.2cm},",
        "  width=0.5\\textwidth, height=4.3cm, xmax=16.5, ymin=1.6, ymax=7.0,",
        "  xtick={1,4,8,9,12,16}, ytick={2,3,4,5,6,7},",
        "  xlabel={in-block slot (text position)}, ylabel={sample judge NLL (nats)},",
        "  grid=major, grid style={black!10}, axis line style={black!40},",
        "  tick style={black!40}, label style={font=\\small}, tick label style={font=\\footnotesize},",
        "  title style={font=\\small}, every axis plot/.append style={line width=1pt, mark size=1.7pt},",
        "  legend style={font=\\footnotesize, draw=black!20,",
        "    legend columns=4, /tikz/every even column/.append style={column sep=8pt}}]",
    ]
    references = [("reference_real_text", "real text", "color=black!40, densely dotted, mark=none"),
                  ("causal-ep1-s42", "\\textsc{Causal}, one epoch", "color=black!60, dashed, mark=none")]
    legend_images = [style for _, _, style in references] + [
        "color=black!35, mark=o, mark options={fill=white}", "color=black!75, mark=square*"]
    legend_labels = [label for _, label, _ in references] + [label for _, label, _ in stages]
    panels = [("sfill", "\\textsc{SkipFill}: join between slots 8 and 9"),
              ("rev", "\\textsc{Reverse}: junction at the head (slot 1)")]
    for index, (name, title) in enumerate(panels):
        out.append(f"\\nextgroupplot[title={{{title}}}, xmin=0.5"
                   + (", ylabel={}, legend to name=ropesamplelegend" if index else "") + "]")
        if name == "sfill":
            out.append("\\draw[black!35, dotted, line width=0.8pt] (axis cs:8.5,1.6) -- (axis cs:8.5,7.0);")
        if index:
            for style, label in zip(legend_images, legend_labels):
                out.append(f"\\addlegendimage{{{style}}}")
                out.append(f"\\addlegendentry{{{label}}}")
        for key, _, style in references:
            values = d["samples"]["1m"][key]["judge_steady_by_slot"]
            coords = " ".join(f"({j + 1},{v:.2f})" for j, v in enumerate(values))
            out.append(f"\\addplot[{style}, forget plot] coordinates {{{coords}}};")
        for (budget, _, mark), colour in zip(stages, ramps[name]):
            values = d["samples"][budget][run_label(budget, arms[name])]["judge_steady_by_slot"]
            fill = ", mark options={fill=white}" if mark == "o" else ""
            coords = " ".join(f"({j + 1},{v:.2f})" for j, v in enumerate(values))
            out.append(f"\\addplot[color={colour}, mark={mark}{fill}, forget plot] coordinates {{{coords}}};")
    out += ["\\end{groupplot}", "\\end{tikzpicture}", "",
            "\\par\\smallskip\\pgfplotslegendfromname{ropesamplelegend}", ""]
    return "\n".join(out)


EXAMPLE_FILES = {
    "v2rope_examples.tex": ("sample-examples-s42-judge-s43.json",
                            [("causal-s42", "Causal"), ("forward8-s42", "Forward"),
                             ("reverse8-s42", "Reverse"), ("reverse8g8-s42", "SkipFill")]),
    "v2rope_examples_parallel.tex": ("sample-examples-parallel-s42-judge-s43.json",
                                     [("forward0-s42", "Forward"), ("reverse0-s42", "Reverse"),
                                      ("landing-s42", "Landing")]),
}


def tex(text):
    """make_examples.latex, after mapping TinyStories mojibake that it does not know: a lone "€" (the
    model sometimes samples the first half of â€\x9d on its own) becomes a double quote, and any other
    stray non-ASCII character is dropped."""
    for bad, good in MOJIBAKE.items():
        text = text.replace(bad, good)
    text = text.replace("€", '"')
    return latex("".join(ch for ch in text if ord(ch) < 128 or ch in "‖⟦⟧"))


def example_files(d, prompts=2):
    written = {}
    for name, (source, runs) in EXAMPLE_FILES.items():
        data = d["examples"].get(source)
        if not data:
            continue
        lines = [f"% Generated by scripts/make_figures_v2_rope.py from runs/colab-rope/rope-5k/{source}."]
        for i in range(prompts):
            lines += [r"\par\medskip\noindent\textbf{Prompt %d.} \emph{%s}" % (i + 1, tex(data["prompts"][i])),
                      r"\begin{itemize}\setlength{\itemsep}{2pt}"]
            for run, label in runs:
                lines.append(r"  \item \textsc{%s}: %s" % (label, tex(data["runs"][run]["examples"][i])))
            lines.append(r"\end{itemize}")
        written[name] = "\n".join(lines) + "\n"
    return written


# ---------------------------------------------------------------------------------------------------
# Main-text tables: every decoder, ours and the baselines, grouped by speed band. Bold marks the lowest
# value of a column within a band of two or more rows (the 1-token band is a reference and unmarked).

# Likelihood rows: (label, kind, spec, closest pair). kind "mask": spec = (arm, order-only arm or None for
# natural order, or "-" when undefined); kind "base": spec = (model, final.json key).
LIKELIHOOD_BANDS = [
    [("\\sfill (ours)", "mask", ("reverse8g8", "reverse16g8"), "17"),
     ("\\rev (ours)", "mask", ("reverse8", "reverse16"), "24"),
     ("\\fwd", "mask", ("forward8", None), "1"),
     ("MTP-2, self-spec.", "base", ("mtp2", "steady_ce"), "$-$"),
     ("MTP-7, self-spec.", "base", ("mtp7", "steady_ce"), "$-$"),
     ("MTP-2, lossy", "base", ("mtp2", "steady_lossy2"), "1"),
     ("MTP-7, lossy", "base", ("mtp7", "steady_lossy2"), "1")],
    [("MTP-7, lossy", "base", ("mtp7", "steady_lossy4"), "1")],
    [("\\rev (ours)", "mask", ("reverse0", "reverse16"), "16"),
     ("\\name{Landing}$^\\dagger$", "mask", ("landing", "-"), "2"),   # no \xspace before the dagger
     ("\\fwd", "mask", ("forward0", None), "1"),
     ("MTP-7, lossy", "base", ("mtp7", "steady_lossy7"), "1")],
    [("BD3-LM$^\\ast$, any $T$", "base", ("bd3", "steady_nelbo"), "$-$")],   # * upper bound
]
# Speed of each likelihood row: mask-only schedules by their stagger; MTP by its decoding.
LIKELIHOOD_SPEED = {("reverse8g8",): "1.75", ("reverse8",): "1.75", ("forward8",): "1.75",
                    ("reverse0",): "7.00", ("landing",): "7.00", ("forward0",): "7.00",
                    ("mtp2", "steady_ce"): ("mtp2", "spec"), ("mtp7", "steady_ce"): ("mtp7", "spec"),
                    ("mtp2", "steady_lossy2"): "2.00", ("mtp7", "steady_lossy2"): "2.00",
                    ("mtp7", "steady_lossy4"): "4.00", ("mtp7", "steady_lossy7"): "7.00",
                    ("bd3", "steady_nelbo"): "$16/T$"}

# Sample rows: (label, kind, spec). kind "real", "mask" (arm) or "base" ((model, decoding)).
SAMPLE_BANDS = [
    [("Real text", "real", None),
     ("\\causal", "mask", "causal"),
     ("\\sfill, order only", "mask", "reverse16g8"),
     ("\\rev, order only", "mask", "reverse16"),
     ("MTP-2, head 1", "base", ("mtp2", "ar")),
     ("MTP-7, head 1", "base", ("mtp7", "ar")),
     ("BD3-LM, random, $T{=}16$", "base", ("bd3", "T16-random")),
     ("BD3-LM, conf., $T{=}16$", "base", ("bd3", "T16-confidence"))],
    [("MTP-2, self-spec.", "base", ("mtp2", "spec")),
     ("\\sfill (ours)", "mask", "reverse8g8"),
     ("\\rev (ours)", "mask", "reverse8"),
     ("\\fwd", "mask", "forward8"),
     ("MTP-7, self-spec.", "base", ("mtp7", "spec")),
     ("MTP-2, lossy", "base", ("mtp2", "lossy2")),
     ("MTP-7, lossy", "base", ("mtp7", "lossy2")),
     ("BD3-LM, random, $T{=}8$", "base", ("bd3", "T8-random")),
     ("BD3-LM, conf., $T{=}8$", "base", ("bd3", "T8-confidence"))],
    [("BD3-LM, random, $T{=}4$", "base", ("bd3", "T4-random")),
     ("BD3-LM, conf., $T{=}4$", "base", ("bd3", "T4-confidence"))],
    [("\\rev (ours)", "mask", "reverse0"),
     ("\\name{Landing}$^\\dagger$", "mask", "landing"),
     ("\\fwd", "mask", "forward0"),
     ("MTP-7, lossy", "base", ("mtp7", "lossy7")),
     ("BD3-LM, random, $T{=}2$", "base", ("bd3", "T2-random")),
     ("BD3-LM, conf., $T{=}2$", "base", ("bd3", "T2-confidence"))],
]


def sample_key(budget, kind, spec):
    if kind == "real":
        return "reference_real_text"
    if kind == "mask":
        return run_label(budget, spec)
    return base_label(budget, *spec)


def bold_min(rows, columns, digits, skip_first_band=False):
    """Bold the lowest value of each column within each band of 2+ rows, comparing at the printed
    precision (`digits`) so that printed ties are all bold.

    rows: list of bands, each a list of [cells]; numeric cells are (value, text) pairs."""
    for index, band in enumerate(rows):
        if len(band) < 2 or (skip_first_band and index == 0):
            continue
        for col in columns:
            values = [round(row[col][0], digits) for row in band if isinstance(row[col], tuple)]
            if not values:
                continue
            best = min(values)
            for row in band:
                cell = row[col]
                if isinstance(cell, tuple) and round(cell[0], digits) == best:
                    text = cell[1]
                    text = (f"$\\mathbf{{{text[1:-1]}}}$" if text.startswith("$") and text.endswith("$")
                            else f"\\textbf{{{text}}}")
                    row[col] = (cell[0], text)
    return rows


def render_rows(rows):
    out = []
    for index, band in enumerate(rows):
        if index:
            out.append("    \\midrule")
        for row in band:
            cells = [c[1] if isinstance(c, tuple) else c for c in row]
            out.append("    " + " & ".join(cells) + " \\\\")
    return out


def likelihood_table(d):
    causal1 = d["ce1m"]["causal-ep1-s42"]
    rows = []
    for band in LIKELIHOOD_BANDS:
        rendered = []
        for label, kind, spec, closest in band:
            if kind == "mask":
                arm, order_only = spec
                m, sd = delta5k(d, arm)
                one = delta1m(d, f"{arm}-ep1-s42")
                speed_text = LIKELIHOOD_SPEED[(arm,)]
                if order_only is None:
                    o5 = o1 = 0.0
                elif order_only == "-":
                    o5 = o1 = None
                else:
                    o5, o1 = delta5k(d, order_only)[0], delta1m(d, f"{order_only}-ep1-s42")
            else:
                model, key = spec
                ds = [d["base5k"][f"{model}-s{s}"][key] - d["ce5k"][f"causal-s{s}"] for s in SEEDS]
                m, sd = statistics.mean(ds), statistics.stdev(ds)
                one = d["base1m"][f"{model}-ep1-s42"][key] - causal1
                o5 = o1 = None
                speed_spec = LIKELIHOOD_SPEED[spec]
                speed_text = (f"{speed(sample(d, '1m', base_label('1m', *speed_spec))):.2f}"
                              if isinstance(speed_spec, tuple) else speed_spec)
            natural = kind == "mask" and spec[1] is None       # natural order: no ordering cost
            fmt = lambda x: "0" if natural and x == 0.0 else f"{x:.3f}"  # noqa: E731
            cells = [label, speed_text, closest,
                     (m, f"${m:.3f}_{{\\pm{sd:.3f}}}$"),          # seed std as a subscript
                     "$-$" if o5 is None else fmt(o5),
                     "$-$" if o5 is None else f"{m - o5:.3f}",
                     (one, f"{one:.3f}"),
                     "$-$" if o1 is None else fmt(o1),
                     "$-$" if o1 is None else f"{one - o1:.3f}"]
            rendered.append(cells)
        rows.append(rendered)
    bold_min(rows[:-1], (3, 6), 3)   # the bound row is not compared
    lines = ["% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
             "  \\begin{tabular}{lcrrrr@{\\hspace{8pt}}rrr}", "    \\toprule",
             "    & & & \\multicolumn{3}{c}{5000 steps, 3 seeds} & \\multicolumn{3}{c}{One epoch} \\\\",
             "    \\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
             "    Decoder & \\makecell{Tokens\\\\per step} & \\makecell{Closest\\\\pair} & $\\Delta$ & Ordering"
             " & Information & $\\Delta$ & Ordering & Information \\\\",
             "    \\midrule"]
    lines += render_rows(rows)
    lines += ["    \\bottomrule", "  \\end{tabular}", ""]
    return "\n".join(lines)


def samples_table(d):
    rows = []
    for band in SAMPLE_BANDS:
        rendered = []
        for label, kind, spec in band:
            a = sample(d, "5k", sample_key("5k", kind, spec))
            b = sample(d, "1m", sample_key("1m", kind, spec))
            qa = d["qwen"]["5k"][sample_key("5k", kind, spec)]
            qb = d["qwen"]["1m"][sample_key("1m", kind, spec)]
            tps = "$-$" if kind == "real" else f"{speed(b):.2f}"
            num = lambda x: (x, f2(x))  # noqa: E731
            rendered.append([label, tps,
                             num(a["judge_ce"]), num(a["judge_steady_first_ce"]), num(qa["judge_ce"]),
                             num(b["judge_ce"]), num(b["judge_steady_first_ce"]), num(qb["judge_ce"]),
                             f"{qb['unigram_entropy']:.2f}", f"{100 * b['repeated_4gram']:.2f}\\%"])
        rows.append(rendered)
    bold_min(rows, (2, 3, 4, 5, 6, 7), 2, skip_first_band=True)
    lines = ["% Generated by scripts/make_figures_v2_rope.py -- do not edit by hand.",
             "  \\begin{tabular}{lcrrrrrrcr}", "    \\toprule",
             "    & & \\multicolumn{3}{c}{5000 steps} & \\multicolumn{5}{c}{One epoch} \\\\",
             "    \\cmidrule(lr){3-5}\\cmidrule(lr){6-10}",
             "    Decoder & \\makecell{Tokens\\\\per step} & Judge & Seam & Qwen & Judge & Seam & Qwen"
             " & Entropy & Rep. \\\\",
             "    \\midrule"]
    lines += render_rows(rows)
    lines += ["    \\bottomrule", "  \\end{tabular}", ""]
    return "\n".join(lines)


def tables(d):
    return {"v2rope_table_likelihood.tex": likelihood_table(d), "v2rope_table_samples.tex": samples_table(d)}


# ---------------------------------------------------------------------------------------------------
# Printed table rows


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def report(d):
    print("== parameters", {k: v for k, v in d["params"].items() if k.endswith(("-s42", "ep1-s42"))
                            and ("causal" in k or "mtp" in k or "bd3" in k)})
    c5 = [d["ce5k"][f"causal-s{s}"] for s in SEEDS]
    print(f"== Table main: causal CE 5k {statistics.mean(c5):.3f}+-{statistics.stdev(c5):.3f};"
          f" 1ep {d['ce1m']['causal-ep1-s42']:.3f}")
    for label, arm, oo, tps, closest in MAIN_ROWS:
        m, sd = delta5k(d, arm)
        if oo is None:
            o5, o1 = 0.0, 0.0
        elif oo == "-":
            o5 = o1 = None
        else:
            o5, o1 = delta5k(d, oo)[0], delta1m(d, f"{oo}-ep1-s42")
        t1 = delta1m(d, f"{arm}-ep1-s42")
        cells = [label, f"{tps:.2f}", str(closest), f"{m:.3f}+-{sd:.3f}",
                 "-" if o5 is None else f3(o5), "-" if o5 is None else f3(m - o5),
                 f3(t1), "-" if o1 is None else f3(o1), "-" if o1 is None else f3(t1 - o1)]
        print("  " + " & ".join(cells))
    for arm in ("reverse16g8", "reverse16"):
        m, sd = delta5k(d, arm)
        print(f"  order-only {arm}: 5k {m:.3f}+-{sd:.3f}; 1ep {delta1m(d, f'{arm}-ep1-s42'):.3f}")
    for run in ("reverse8g8-ep1-s43", "reverse8-ep1-s43"):
        print(f"  second seed {run}: {delta1m(d, run):.3f} (vs causal-ep1-s42)")
    print("  per-seed 5k deltas:", {arm: [round(d['ce5k'][f'{arm}-s{s}'] - d['ce5k'][f'causal-s{s}'], 3)
                                          for s in SEEDS] for arm in ARMS[1:]})

    print("== Table samples (judge_ce whole, seam=first slot; qwen judge_ce, gen_ppl)")
    rows = [("Real text", "reference_real_text", "reference_real_text", "-"),
            ("Causal", "causal-s42", "causal-ep1-s42", "1.00"),
            ("SkipFill, order only", "reverse16g8-s42", "reverse16g8-ep1-s42", "1.00"),
            ("Reverse, order only", "reverse16-s42", "reverse16-ep1-s42", "1.00"),
            ("SkipFill", "reverse8g8-s42", "reverse8g8-ep1-s42", "1.75"),
            ("Reverse", "reverse8-s42", "reverse8-ep1-s42", "1.75"),
            ("Forward", "forward8-s42", "forward8-ep1-s42", "1.75"),
            ("Reverse", "reverse0-s42", "reverse0-ep1-s42", "7.00"),
            ("Landing", "landing-s42", "landing-ep1-s42", "7.00"),
            ("Forward", "forward0-s42", "forward0-ep1-s42", "7.00")]
    for label, k5, k1, tps in rows:
        a, b = sample(d, "5k", k5), sample(d, "1m", k1)
        qa, qb = d["qwen"]["5k"][k5], d["qwen"]["1m"][k1]
        slot9 = (a["judge_steady_by_slot"][8], b["judge_steady_by_slot"][8])
        print(f"  {label:22s} {tps} | 5k {f2(a['judge_ce'])} seam {f2(a['judge_steady_first_ce'])}"
              f" s9 {f2(slot9[0])} qwen {f2(qa['judge_ce'])} ppl {qa['gen_ppl']:.1f}"
              f" | 1ep {f2(b['judge_ce'])} seam {f2(b['judge_steady_first_ce'])} s9 {f2(slot9[1])}"
              f" qwen {f2(qb['judge_ce'])} ppl {qb['gen_ppl']:.1f} ent {qb['unigram_entropy']:.2f}"
              f" rep {100 * b['repeated_4gram']:.2f}%")

    print("== Baselines likelihood (steady CE / NELBO); 5k mean+-sd over seeds, 1ep seed 42")
    for model, keys in (("mtp2", ("steady_ce", "steady_lossy2")),
                        ("mtp7", ("steady_ce", "steady_lossy2", "steady_lossy4", "steady_lossy7")),
                        ("bd3", ("steady_nelbo",))):
        for key in keys:
            xs = [d["base5k"][f"{model}-s{s}"][key] for s in SEEDS]
            ds = [d["base5k"][f"{model}-s{s}"][key] - d["ce5k"][f"causal-s{s}"] for s in SEEDS]
            one = d["base1m"][f"{model}-ep1-s42"][key]
            print(f"  {model} {key:14s} 5k {statistics.mean(xs):.3f}+-{statistics.stdev(xs):.3f}"
                  f" (delta {statistics.mean(ds):+.3f}+-{statistics.stdev(ds):.3f})"
                  f" | 1ep {one:.3f} (delta {one - d['ce1m']['causal-ep1-s42']:+.3f})")

    print("== Baseline samples (tok/step, judge_ce, seam, qwen judge_ce, gen_ppl, entropy, rep4)")
    for budget in ("5k", "1m"):
        print("  --", budget)
        for model, decs in (("mtp2", ("ar", "spec", "lossy2")), ("mtp7", ("ar", "spec", "lossy2", "lossy7")),
                            ("bd3", tuple(f"T{t}-{m}" for m in ("random", "confidence") for t in (16, 8, 4, 2)))):
            for dec in decs:
                lab = base_label(budget, model, dec)
                a, q = sample(d, budget, lab), d["qwen"][budget][lab]
                print(f"  {lab:28s} {speed(a):.2f} {f2(a['judge_ce'])} seam {f2(a['judge_steady_first_ce'])}"
                      f" qwen {f2(q['judge_ce'])} ppl {q['gen_ppl']:.1f} ent {q['unigram_entropy']:.2f}"
                      f" rep {100 * a['repeated_4gram']:.2f}%")
        real = d["qwen"][budget]["reference_real_text"]
        print(f"  real text ent {real['unigram_entropy']:.2f} rep {100 * real['repeated_4gram']:.2f}%")

    print("== Infill probe (excess per slot, text order); dependence on previous block (real | left)")
    for budget in ("5k", "1m"):
        for top_p in ("1.0", "0.9"):
            for run, rec in d["probe"][budget][top_p].items():
                ex = rec["excess"]
                print(f"  {budget} p{top_p} {run:20s} " + " ".join(f"{x:+.2f}" for x in ex)
                      + f" | left {rec['left'][0]:.2f} {rec['left'][1]:.2f}")

    for name, (source, runs) in EXAMPLE_FILES.items():
        data = d["examples"].get(source)
        if data:
            print("== flagged tokens", source)
            for run, label in runs:
                share = data["runs"][run]["break_share_by_slot"]
                print(f"  {label:9s} {data['runs'][run]['breaks_per_sample']:.1f} per sample;"
                      f" slots 1,2,8,9,10: " + " ".join(f"{100 * share[j]:.0f}" for j in (0, 1, 7, 8, 9)))


def main():
    d = load()
    FIGURES.mkdir(exist_ok=True)
    outputs = {"v2rope_teaser_bars.tex": teaser_bars(d), "v2rope_per_slot_ce.tex": per_slot(d),
               "v2rope_speed_quality.tex": speed_quality(d), "v2rope_sample_slots.tex": sample_slots(d)}
    outputs.update(example_files(d))
    outputs.update(tables(d))
    for name, text in outputs.items():
        (FIGURES / name).write_text(text, encoding="utf-8", newline="\n")
    print("wrote", ", ".join(outputs))
    report(d)


if __name__ == "__main__":
    main()
