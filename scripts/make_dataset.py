"""Build sample files from text in dataset_src/.

dataset_src/prompt.txt holds the shared prompt. dataset_src/<name>.<ext>.txt becomes
sample_submissions/<name>.<ext> (ext = pdf or docx). A first line '#PROMPT' prepends the
prompt. Paragraphs are separated by blank lines; a paragraph starting '#TABLE ' goes into
a DOCX table. Also writes the silent video and the zero-byte PDF.
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import docx
import imageio_ffmpeg
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "dataset_src", ROOT / "sample_submissions"


def write_pdf(path, paragraphs):
    style = getSampleStyleSheet()["BodyText"]

    def furniture(canvas, document):
        canvas.drawString(72, 810, "Case Competition Submission")
        canvas.drawString(290, 25, str(document.page))

    SimpleDocTemplate(str(path), invariant=1).build(
        [Paragraph(escape(p), style) for p in paragraphs],
        onFirstPage=furniture, onLaterPages=furniture)


def write_docx(path, paragraphs):
    document = docx.Document()
    for text in paragraphs:
        if text.startswith("#TABLE "):
            document.add_table(rows=1, cols=1).cell(0, 0).text = text[7:]
        else:
            document.add_paragraph(text)
    document.save(path)


def silent_video(path):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=10",
                    "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


def main():
    OUT.mkdir(exist_ok=True)
    prompt_file = SRC / "prompt.txt"
    prompt = prompt_file.read_text(encoding="utf-8").strip() if prompt_file.exists() else ""
    for source in sorted(SRC.glob("*.*.txt")):
        text = source.read_text(encoding="utf-8").strip()
        if text.startswith("#PROMPT"):
            if not prompt:
                raise SystemExit("dataset_src/prompt.txt is missing")
            text = prompt + "\n\n" + text[len("#PROMPT"):].strip()
        paragraphs = [" ".join(p.split()) for p in text.split("\n\n") if p.strip()]
        target = OUT / source.stem
        (write_pdf if target.suffix == ".pdf" else write_docx)(target, paragraphs)
        print("wrote", target.name)
    silent_video(OUT / "13.mp4")
    (OUT / "14.pdf").write_bytes(b"")
    print("wrote 13.mp4, 14.pdf")


if __name__ == "__main__":
    main()
