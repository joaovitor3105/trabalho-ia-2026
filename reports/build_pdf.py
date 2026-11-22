"""Compila o Relatório Técnico (reports/relatorio.tex) em reports/relatorio.pdf.

O texto do relatório existe em um único lugar, ``relatorio.tex``; este script apenas
roda ``pdflatex`` + ``bibtex`` + ``pdflatex`` (duas vezes, para resolver referências
cruzadas e citações) em um diretório temporário e copia o PDF final para ``reports/``.

Requisitos: uma distribuição TeX com ``pdflatex`` e ``bibtex`` no PATH (por exemplo,
``texlive-latex-extra`` + ``texlive-lang-portuguese`` no Debian/Ubuntu).

Uso::

    python reports/build_pdf.py      # ou: make report
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent
TEX_NAME = "relatorio"
SOURCES = (f"{TEX_NAME}.tex", "references.bib", "figures")
OUTPUT_PDF = REPORTS_DIR / f"{TEX_NAME}.pdf"


def _run(cmd: list[str], cwd: Path) -> None:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        log = cwd / f"{TEX_NAME}.log"
        tail = log.read_text(errors="replace")[-4000:] if log.exists() else result.stdout[-4000:]
        raise RuntimeError(f"Falha ao executar {' '.join(cmd)}:\n{tail}")


def build_pdf() -> Path:
    for tool in ("pdflatex", "bibtex"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"'{tool}' não encontrado no PATH; instale uma distribuição TeX.")

    with tempfile.TemporaryDirectory(prefix="relatorio-") as tmp:
        build_dir = Path(tmp)
        for name in SOURCES:
            src = REPORTS_DIR / name
            if src.is_dir():
                shutil.copytree(src, build_dir / name)
            else:
                shutil.copy2(src, build_dir / name)

        latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{TEX_NAME}.tex"]
        _run(latex, build_dir)
        _run(["bibtex", TEX_NAME], build_dir)
        _run(latex, build_dir)
        _run(latex, build_dir)

        shutil.copy2(build_dir / f"{TEX_NAME}.pdf", OUTPUT_PDF)
    return OUTPUT_PDF


def main() -> int:
    try:
        pdf = build_pdf()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Relatório gerado: {pdf.relative_to(REPORTS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
