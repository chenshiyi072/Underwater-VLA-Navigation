"""Recalculate the navigation results from the supplied experiment archive."""
from pathlib import Path
import shutil, sys, tempfile, zipfile, csv, os, subprocess, math, io
if sys.version_info < (3, 11):
    sys.exit("Historical replay requires Python 3.11+ (see requirements.txt).")
import numpy, matplotlib, PIL

def rows(stream):
    return list(csv.DictReader(stream))

def equal(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)
    except ValueError:
        return False

def main():
    base = Path(__file__).resolve().parent
    archive = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base / "Experiments.zip"
    if not archive.is_file():
        sys.exit("Place Experiments.zip beside reproduce.py.")
    work = Path(tempfile.mkdtemp(prefix="replay_", dir=Path.cwd()))
    print("Run directory:", work, flush=True)
    with zipfile.ZipFile(archive) as z:
        for f in z.namelist():
            # Rebuild output tables and plots from raw evidence in an isolated folder.
            if f.startswith(("results/", "results600/", "figures/")) or "/analysis/" in f:
                continue
            if not f.lower().endswith((".py", ".pyc", ".pyd", ".so")):
                z.extract(f, work)
    for source in (base / "analysis").glob("*.py"):
        shutil.copy2(source, work / source.name)
    commands = [
        "audit.py nav40 nav40/analysis", "author_audit.py author40 author40/analysis",
        "plots.py", "export_names.py", "audit15.py pi15eval pi15eval/analysis",
        "compare15.py", "plotphase.py", "plot15.py",
        "audit15.py u15eval u15eval/analysis", "compare_u15.py", "plot_u15.py"]
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", PYTHONOPTIMIZE="0")
    with (work/"replay.log").open("w",encoding="utf8") as log:
        for cmd in commands:
            print(cmd, flush=True)
            print(cmd, file=log, flush=True)
            subprocess.run([sys.executable, *cmd.split()], cwd=work, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    tables = {}
    with zipfile.ZipFile(archive) as z:
        for name, count in {"summary":15, "cases":600, "pairs":105, "training":14, "group_names":15}.items():
            path = f"results600/{name}.csv"
            expected = rows(io.StringIO(z.read(path).decode("utf-8-sig")))
            with (work/path).open(encoding="utf-8-sig") as f:
                actual = rows(f)
            if len(expected)!=count or len(actual)!=count:
                raise ValueError(path)
            for i,(u,v) in enumerate(zip(actual,expected)):
                if u.keys()!=v.keys() or not all(equal(u[k], v[k]) for k in u):
                    raise ValueError(f"{path}, row {i+2}")
            tables[name]=actual
    for x in tables["summary"]:
        print(x["group"], x["wins"]+"/40")
    print("PASS: 15 groups, 600 cases, 105 pairs")
if __name__=="__main__":
    main()
