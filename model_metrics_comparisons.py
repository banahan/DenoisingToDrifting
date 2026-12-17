# -*- coding: utf-8 -*-
""" 
    model_metrics_comparisons.py -> collating the computational metrics for comparative assessment
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    Under review at MIDL 2027
"""
from pathlib import Path
from glob import glob
import pandas as pd

"""
Average image-quality metrics across experiment CSVs and export:
  1. a spreadsheet (.csv or .xlsx) of per-experiment averages
  2. a LaTeX table with the best value per metric in bold
"""

# Direction of "better" for each metric: True = higher is better
METRIC_DIRECTION = {
            "ssim": True,
            "ms_ssim": True,
            "psnr": True,
            "lpips": False,
            "cw_ssim": True,
            "fsim": True,
            "dists": False,
            "mae": False,
            "mse": False,
            "gmsd": False,
            # "hfen": False,
        }

# Pretty column headers for LaTeX
METRIC_LABELS = {
            "ssim": "SSIM",
            "ms_ssim": "MS-SSIM",
            "psnr": "PSNR",
            "lpips": "LPIPS",
            "cw_ssim": "CW-SSIM",
            "fsim": "FSIM",
            "dists": "DISTS",
            "mae": "MAE",
            "mse": "MSE",
            "gmsd": "GMSD",
            # "hfen": "HFEN",
        }


def _latex_escape(text: str) -> str:
    """Escape characters that break LaTeX (common in file names)."""
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(c, c) for c in text)


def summarize_experiments(
        csv_paths,
        output_path="experiment_averages.csv",
        latex_path="experiment_averages.tex",
        decimals=4,
        transpose=False,
        caption="Average metric scores per experiment. Best results in \\textbf{bold}.",
        label="tab:experiment_averages",
    ):
    """
    Average every metric in each CSV and write a summary spreadsheet + LaTeX table.

        Parameters
        ----------
            csv_paths : list[str | Path]
                Paths to the per-experiment CSV files. The file name (without
                extension) is used as the experiment name.
            output_path : str | Path
                Summary spreadsheet. Use '.xlsx' for Excel (needs openpyxl), else CSV.
            latex_path : str | Path | None
                Where to save the LaTeX table. None = don't save (still returned).
            decimals : int | dict
                Decimal places for the LaTeX table. Either one int for all metrics, or
                a dict per metric, e.g. {"psnr": 2, "mse": 6}; missing metrics use 4.
            transpose : bool
                False -> experiments as rows, metrics as columns.
                True  -> metrics as rows, experiments as columns (better when you have
                         few experiments, since 11 metric columns get wide).
            caption, label : str
                LaTeX caption and label.
    
        Returns
        -------
            (pandas.DataFrame, str)
                The averages table (index = experiment name) and the LaTeX source.
    """
    metrics = list(METRIC_DIRECTION)
    rows = {}
    for path in csv_paths:
        path = Path(path)
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        present = [m for m in metrics if m in df.columns]
        missing = set(metrics) - set(present)
        if missing:
            print(f"Warning: {path.name} is missing columns: {sorted(missing)}")
        # Coerce to numeric so stray text / blank cells become NaN and are skipped
        values = df[present].apply(pd.to_numeric, errors="coerce")
        means = values.mean(axis=0, skipna=True)
        means["n_images"] = len(df)
        name = path.stem
        if name in rows:  # same file name in two folders -> keep both
            name = f"{path.parent.name}/{path.stem}"
        rows[name] = means
    averages = pd.DataFrame.from_dict(rows, orient="index")
    averages.index.name = "experiment"
    metric_cols = [m for m in metrics if m in averages.columns]
    averages = averages[metric_cols + ["n_images"]]
    averages["n_images"] = averages["n_images"].astype(int)
    # ---- Save spreadsheet ----
    output_path = Path(output_path)
    if output_path.suffix.lower() in (".xlsx", ".xls"):
        averages.to_excel(output_path)
    else:
        averages.to_csv(output_path)
    # ---- Build LaTeX table ----
    latex = _build_latex(averages[metric_cols], decimals, transpose, caption, label)
    if latex_path is not None:
        Path(latex_path).write_text(latex)
    return averages, latex


def _build_latex(avg, decimals, transpose, caption, label):
    def dp(metric):
        return decimals.get(metric, 4) if isinstance(decimals, dict) else decimals
    # Format each cell, bolding the best value(s) per metric (ties all bolded,
    # compared at the displayed precision so the bold matches what you see).
    cells = pd.DataFrame(index=avg.index, columns=avg.columns, dtype=object)
    for m in avg.columns:
        rounded = avg[m].round(dp(m))
        best = rounded.max() if METRIC_DIRECTION[m] else rounded.min()
        for exp, val in rounded.items():
            if pd.isna(val):
                cells.loc[exp, m] = "--"
                continue
            txt = f"{val:.{dp(m)}f}"
            cells.loc[exp, m] = rf"\textbf{{{txt}}}" if val == best else txt

    def header(m):
        arrow = r"$\uparrow$" if METRIC_DIRECTION[m] else r"$\downarrow$"
        return f"{METRIC_LABELS.get(m, m)} {arrow}"

    exp_names = [_latex_escape(str(e)) for e in avg.index]

    if not transpose:
        col_heads = ["\textbf{Experiment}"] + [header(m) for m in avg.columns]
        body = [
                [name] + list(cells.loc[exp]) for name, exp in zip(exp_names, avg.index)
            ]
    else:
        col_heads = ["Metric"] + exp_names
        body = [[header(m)] + list(cells[m]) for m in avg.columns]

    colspec = "l" + "c" * (len(col_heads) - 1)
    lines = [
            r"% Requires \usepackage{booktabs} and \usepackage{graphicx}",
            r"\begin{table}[t]",
            r"  \centering",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            r"  \resizebox{\textwidth}{!}{%",
            f"  \\begin{{tabular}}{{{colspec}}}",
            r"    %\toprule",
            "    " + " & ".join(col_heads) + r" \\",
            r"    %\midrule",
        ]
    lines += ["    " + " & ".join(r) + r" \\" for r in body]
    lines += [
            r"    %\bottomrule",
            r"  \end{tabular}%",
            r"  }",
            r"  \par\smallskip\footnotesize $\uparrow$: higher is better; $\downarrow$: lower is better.",
            r"\end{table}",
        ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    MODE = 'average' # "average" or "single-shot"
    all_metric_reports = glob(f"./ComputationalMetrics/{MODE}/*.csv")

    averages, latex = summarize_experiments(
                                            all_metric_reports,
                                            output_path="experiment_averages.xlsx",
                                            latex_path="experiment_averages.tex",
                                            decimals=3,#{"psnr": 2, "mse": 3},  # or just decimals=4
                                        )
    print("\n")
    print(averages)
    print("\n")
    print(latex)