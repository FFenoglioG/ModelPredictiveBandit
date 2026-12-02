"""Generate or execute the independent 9x9 NIG retuning report."""
import argparse
from pathlib import Path
from mpb.investigation.nig_grid81_retuning import DEFAULT
from mpb.investigation.nig_grid81_retuning_report import report


def execute(out):
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.io import capture_output
    from mpb.investigation.nig_article_study import atomic_json,digest
    path=out/'analysis/NIG_9x9_retuned_review.ipynb';book=nbformat.read(path,as_version=4);shell=InteractiveShell.instance();count=0
    for cell in book.cells:
        if cell.cell_type!='code':continue
        count+=1
        with capture_output() as captured:result=shell.run_cell(cell.source,store_history=True)
        if result.error_before_exec:raise result.error_before_exec
        if result.error_in_exec:raise result.error_in_exec
        outputs=[]
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value:outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
        for item in captured.outputs:outputs.append(nbformat.v4.new_output('display_data',data=item.data,metadata=item.metadata))
        cell.execution_count=count;cell.outputs=outputs
    nbformat.write(book,path);record=dict(status='passed',code_cells=count,notebook_sha256=digest(path),execution='Fresh IPython process; cells executed top to bottom, without communication sockets')
    atomic_json(out/'analysis/notebook_execution.json',record);return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--workers',type=int,default=6);p.add_argument('--execute-only',action='store_true')
    a=p.parse_args();print(execute(a.output) if a.execute_only else report(a.output,a.workers),flush=True)
