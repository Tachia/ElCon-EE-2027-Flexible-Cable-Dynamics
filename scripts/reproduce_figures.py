"""Regenerate figures/tables in a new directory; archived numerical inputs are read-only."""
import argparse,shutil,subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,default=REPO.parent/'outputs/reproduced-evidence');a=p.parse_args()
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new empty figure-output directory')
    shutil.copytree(REPO/'evidence',out,dirs_exist_ok=True)
    shutil.copytree(a.data/'manuscript-evidence',out,dirs_exist_ok=True)
    shutil.copytree(REPO/'codex_project',out/'01_Source_Code/source/codex_project',dirs_exist_ok=True)
    for f in ('08_Manuscript_Tables/render_tables.py','07_Figures/Figure_Scripts/render_figures.py'):
        subprocess.run([sys.executable,str(out/f)],check=True,cwd=out)
    print('Reproduced publication assets:',out/'07_Figures/Publication_Ready')
if __name__=='__main__':main()
