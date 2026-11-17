"""
Build the paper:  python build_paper.py      ->  paper/draft.pdf  (and a copy at ./draft.pdf)

What it does:
  1. Downloads the official NeurIPS 2025 style file (neurips_2025.sty) into paper/ if it isn't there yet.
     (If that download fails, draft.tex falls back to a plain article layout so you still get a PDF.)
  2. Compiles with latexmk/pdflatex if you already have a TeX install. Otherwise downloads Tectonic, a single-file
     LaTeX engine (~30 MB), into .tools/ and uses it. Tectonic fetches the LaTeX packages it needs on first run,
     so the first build needs internet and takes a minute or two; later builds are fast.

Numbers/tables/figures come from experiments.py (python experiments.py, ~40 min), which writes paper/tables and
paper/figures. Re-run this script afterwards to refresh the PDF.

No-install alternative: zip the paper/ folder, upload it to Overleaf (New Project -> Upload Project), and set
draft.tex as the main document. Upload neurips_2025.sty from the NeurIPS site into the same project.
"""
import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")
TOOLS = os.path.join(HERE, ".tools")
STYLE_URL = "https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip"
TECTONIC_VERSION = "0.15.0"
TECTONIC_ASSETS = {
    ("Windows", "AMD64"): "x86_64-pc-windows-msvc.zip",
    ("Darwin", "arm64"): "aarch64-apple-darwin.tar.gz",
    ("Darwin", "x86_64"): "x86_64-apple-darwin.tar.gz",
    ("Linux", "x86_64"): "x86_64-unknown-linux-musl.tar.gz",
}


def download(url):
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "build-paper-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def ensure_style():
    target = os.path.join(PAPER, "neurips_2025.sty")
    if os.path.exists(target):
        return
    print("Getting the NeurIPS 2025 style file...")
    try:
        z = zipfile.ZipFile(io.BytesIO(download(STYLE_URL)))
        member = next(n for n in z.namelist() if n.endswith("neurips_2025.sty"))
        with open(target, "wb") as f:
            f.write(z.read(member))
        print("  saved paper/neurips_2025.sty")
    except Exception as e:
        print(f"  could not get the style file ({e}).\n"
              f"  The PDF will use a plain fallback layout. To fix: download {STYLE_URL},\n"
              f"  and copy neurips_2025.sty into the paper/ folder.")


def find_tectonic():
    exe = "tectonic.exe" if os.name == "nt" else "tectonic"
    local = os.path.join(TOOLS, exe)
    if os.path.exists(local):
        return local
    if shutil.which("tectonic"):
        return shutil.which("tectonic")
    key = (platform.system(), platform.machine())
    if key not in TECTONIC_ASSETS:
        sys.exit(f"No Tectonic download known for {key}. Install a TeX distribution (MiKTeX / MacTeX / TeX Live) "
                 f"or use Overleaf (see the top of this file).")
    asset = f"tectonic-{TECTONIC_VERSION}-{TECTONIC_ASSETS[key]}"
    url = f"https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40{TECTONIC_VERSION}/{asset}"
    print("No LaTeX found; getting Tectonic (one-time)...")
    data = download(url)
    os.makedirs(TOOLS, exist_ok=True)
    if asset.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extract(exe, TOOLS)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            m = t.getmember(exe)
            with open(local, "wb") as f:
                f.write(t.extractfile(m).read())
    os.chmod(local, os.stat(local).st_mode | stat.S_IEXEC)
    return local


def main():
    if not os.path.exists(os.path.join(PAPER, "tables", "main_results.tex")):
        sys.exit("paper/tables/main_results.tex is missing -- run `python experiments.py` first.")
    ensure_style()
    if shutil.which("latexmk"):
        cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "draft.tex"]
    else:
        cmd = [find_tectonic(), "--keep-logs", "draft.tex"]
    print("Compiling:", " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)))
    res = subprocess.run(cmd, cwd=PAPER)
    pdf = os.path.join(PAPER, "draft.pdf")
    if res.returncode != 0 or not os.path.exists(pdf):
        sys.exit("LaTeX build failed -- see the messages above (and paper/draft.log).")
    shutil.copy(pdf, os.path.join(HERE, "draft.pdf"))
    print(f"\nDone: {os.path.join(HERE, 'draft.pdf')}")


if __name__ == "__main__":
    main()
