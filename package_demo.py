"""Package only the static demo, local study and licenses for the offline release."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tinychess.experiments import TAGS


def package_demo():
    web = Path("web")
    out = Path("dist")
    out.mkdir(exist_ok=True)
    files = [
        *web.glob("*.html"),
        *web.glob("*.css"),
        *web.glob("*.js"),
        web / "report.pdf",
        web / "CREDITS.md",
        *(p for p in (web / "assets").rglob("*") if p.is_file()),
    ]
    demo = out / "TinyChess-demo.zip"
    with ZipFile(demo, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(web))
    with ZipFile(demo) as archive:
        for file in (
            "index.html",
            "study.html",
            "tour.js",
            "assets/research.js",
            "assets/matches.js",
        ):
            archive.getinfo(file)
        for tag in TAGS:
            archive.getinfo(f"assets/{tag}.js")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt file in {demo}: {bad}")
    manifest = []
    for path in (demo, web / "report.pdf"):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append(f"{digest}  {path.name}\n")
    (out / "SHA256SUMS").write_text("".join(manifest))
    print(f"Verified {len(files)} files, {demo.stat().st_size / 2**20:.1f} MiB")
    return demo


if __name__ == "__main__":
    package_demo()
