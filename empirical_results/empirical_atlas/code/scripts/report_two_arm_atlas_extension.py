"""Regenerate merged-grid reports using the retained family-specific analyses.

The BB report and histogram source is adapted explicitly and saved alongside
the merged run. The frozen simulation sources and original reports are intact.
"""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/two-arm-extension-report-mpl")
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mpb.investigation.two_arm_replication_extension import OUTPUTS, PARENTS, link_file, verify
from mpb.investigation.nig_article_study import atomic_json, digest


def load_adapted(original, out, replacements):
    source = original.read_text()
    changes = {}
    for old, new in replacements:
        assert old in source, (original, old)
        changes[old] = dict(replacement=new, count=source.count(old))
        source = source.replace(old, new)
    target = out / "analysis_code" / original.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source)
    atomic_json(target.with_suffix(".adaptation.json"), dict(original=str(original.relative_to(ROOT)),
        original_sha256=digest(original), generated_sha256=digest(target), replacements=changes))
    name = "extended_" + original.stem
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def execute_book(book, analysis):
    """Execute top to bottom in this fresh process without a Jupyter socket."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.io import capture_output
    import nbformat
    shell = InteractiveShell.instance()
    count = 0
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        if result.error_before_exec:
            raise result.error_before_exec
        if result.error_in_exec:
            raise result.error_in_exec
        outputs = []
        for name, value in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if value:
                outputs.append(nbformat.v4.new_output("stream", name=name, text=value))
        for item in captured.outputs:
            outputs.append(nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata))
        cell.execution_count = count
        cell.outputs = outputs
    return book


def retain_inherited_raw(family, out):
    """Give each merged raw file an independent hard link to verified old bytes."""
    from mpb.investigation.nig_joint_tuning import receipt_read
    count = 0
    pattern = "*/*.json" if family == "BB" else "*/*.npz.json.gz"
    for receipt in (out / "evaluation/raw").glob(pattern):
        row = json.loads(receipt.read_text()) if family == "BB" else receipt_read(receipt)
        if "inherited_from" not in row:
            continue
        original = ROOT / row["inherited_from"]["receipt"]
        assert digest(original) == row["inherited_from"]["receipt_sha256"]
        name = original.stem + ".npz" if family == "BB" else original.name.removesuffix(".json.gz") + ".zst"
        source = original.with_name(name).resolve(strict=True)
        assert digest(source) == row["raw_sha256"]
        target = out / row["raw"]
        if target.is_symlink():
            temporary = target.with_name(target.name + ".retain")
            os.link(source, temporary)
            temporary.replace(target)
        else:
            assert target.samefile(source)
        assert digest(target) == row["raw_sha256"]
        count += 1
    expected = 81 * (1024 if family == "BB" else 128)
    assert count == expected
    atomic_json(out / "inherited_raw_retention.json", dict(status="verified", raw_files=count,
        all_original_receipt_and_raw_hashes_verified=True, hardlinks_survive_original_path_retirement=True))
    print(json.dumps(dict(inherited_raw_files_retained=count, family=family)), flush=True)


def bb_report(out):
    cfg = verify(ROOT, out)
    assert json.loads((out / "evaluation/progress.json").read_text())["status"] == "complete"
    retain_inherited_raw("BB", out)
    replacements = [
        ("ROOT=Path(__file__).resolve().parents[1]", f"ROOT=Path({str(ROOT)!r})"),
        ("from mpb.investigation.bb_article_grid81 import DEFAULT, verify", "from mpb.investigation.bb_article_grid81 import DEFAULT\nfrom mpb.investigation.two_arm_replication_extension import verify"),
        ("63*cfg['replications']", "81*cfg['replications']"),
        ("reused_cells=18,new_cells=63", "reused_cells=81,new_cells=0,additional_replications_per_cell=1024"),
        ("replications_per_cell=1024,raw_contexts_verified=81*1024", "replications_per_cell=2048,raw_contexts_verified=81*2048"),
        ("Eighteen identical cells reuse the original 1,024 evaluation replications and 63 cells have new matched replications.", "Every cell combines its original 1024 evaluation replications with 1024 additional paired replications using previously unused replication IDs."),
        ("There is no increase in the replication count within a cell and no claim that nine points establish smoothness between them.", "This extension doubles the replication count within every cell while preserving the fixed 81-cell estimand; nine points do not establish smoothness between them."),
        ("Eighteen original cells are reused and 63 cells are newly simulated with the unchanged evaluation seed law.", "All 81 cells combine the original 1024 draws and 1024 new paired draws under the unchanged evaluation seed law."),
        ("Eighteen original evaluation cells are reused; 63 cells are new. No retuning.", "All 81 cells combine old and additional paired evaluation draws. No retuning."),
        ("Question: does finer resolution clarify the dependence on gap and optimal mean?", "Question: do the fixed-grid findings persist with twice as many paired replications?"),
        ("1,024", "2,048"),
        ("NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(a)}}).execute()", "from report_two_arm_atlas_extension import execute_book\n    execute_book(nb,a)"),
    ]
    module = load_adapted(ROOT / "scripts/report_bb_article_grid81.py", out, replacements)
    atomic_json(out / "analysis_plan.json", dict(source_sha256={
        str(Path(module.__file__).relative_to(ROOT)): digest(module.__file__),
        "scripts/plot_bb_article_marginals.py": digest(ROOT / "scripts/plot_bb_article_marginals.py"),
        "scripts/report_two_arm_atlas_extension.py": digest(Path(__file__)),
    }, protocol_sha256=digest(out / "protocol.json"), analysis="All 2048 paired draws in each fixed cell; unchanged analysis definitions."))
    module.main(out)
    histogram = load_adapted(ROOT / "scripts/plot_bb_tail_histogram.py", out, [
        ("ROOT=Path(__file__).resolve().parents[1]", f"ROOT=Path({str(ROOT)!r})"),
        ("study=ROOT/'results/bb_article_grid81/20261105_T20000_R1024'", f"study=Path({str(out)!r})"),
        ("n==1024", "n==2048"), ("1,024", "2,048"), ("counts/1024", "counts/2048"),
        ("optimal_mean=.6 if theta_1 is None else theta_1", "optimal_mean=float(meta.set_index('environment').loc[pd.read_csv(a/'paired_comparisons.csv').query(\"contrast == 'selected_vs_TS'\").sort_values('mean_difference').iloc[-1].environment, 'theta_1']) if theta_1 is None else theta_1"),
        ("central_upper=central_peak*1.18 if theta_1 is None else .32", "central_upper=central_peak*1.18 if theta_1 is None else max(.32,central_peak*1.18)"),
    ])
    # Retain every previously saved histogram anchor, plus the atlas equal-variance anchor.
    anchors = {.525}
    parent = ROOT / cfg["replication_extension"]["parent"]
    for provenance in (parent / "analysis/tail_histogram_comparisons").glob("*/provenance.json"):
        anchors.add(json.loads(provenance.read_text())["theta"][0])
    for anchor in sorted(anchors):
        histogram.main(anchor)
    histogram.main(None)
    return out / "analysis/report.html"


def nig_report(out, workers):
    from mpb.investigation.nig_fixed_optimal_grid81_report import report
    from report_nig_grid81_retuning import execute
    verify(ROOT, out)
    for name in ["screen", "refine", "runtime.json"]:
        link_file(out / name, PARENTS["NIG"] / name)
    retain_inherited_raw("NIG", out)
    report(out, workers)
    # Make the extension provenance explicit in every narrative artifact.
    info_path = out / "analysis/interpretation.json"
    info = json.loads(info_path.read_text())
    old = info["interpretation"][0]
    new = old.replace("then evaluated on 2,048 new paired draws per environment", "the merged evaluation combines 1,024 original and 1,024 additional paired draws in each environment")
    assert new != old
    info["interpretation"][0] = new
    info["replication_extension"] = verify(ROOT, out)["replication_extension"]
    atomic_json(info_path, info)
    for name in ["interpretation.txt", "report.html"]:
        path = out / "analysis" / name
        path.write_text(path.read_text().replace(old, new))
    import nbformat
    notebook_path = out / "analysis/NIG_9x9_retuned_review.ipynb"
    book = nbformat.read(notebook_path, as_version=4)
    for cell in book.cells:
        cell.source = cell.source.replace(old, new)
    nbformat.write(book, notebook_path)
    execute(out)
    # Marginal plotting expects the simulation campaign to be complete.
    atomic_json(out / "campaign.json", dict(status="complete", phase="report_generated", family="NIG"))
    from plot_nig_fixed_optimal_marginals import main as profiles
    profiles(out)
    histogram = load_adapted(ROOT / "scripts/plot_nig_tail_histograms.py", out, [
        ("R==1024", "R==2048"),
        ("all 1024", "all 2048"),
        ("to 1024", "to 2048"),
    ])
    histogram.main(out)
    return out / "analysis/report.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["BB", "NIG"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = OUTPUTS[args.family]
    result = bb_report(out) if args.family == "BB" else nig_report(out, args.workers)
    atomic_json(out / "extension_analysis.json", dict(status="complete", family=args.family,
        replications_per_cell=2048, report=str(result), source_sha256=digest(Path(__file__))))
    print(json.dumps(dict(status="complete", report=str(result))), flush=True)
