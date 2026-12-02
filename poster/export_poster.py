"""Export poster/poster.html to an exact 48in x 36in vector PDF and preview PNGs.

Usage:
    python poster/export_poster.py
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
HTML_PATH = ROOT / "poster.html"
PDF_PATH = ROOT / "poster.pdf"
PNG_PATH = ROOT / "poster_preview.png"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
]


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if pathlib.Path(p).exists():
            return p
    raise FileNotFoundError("Chrome or Edge not found in standard Windows or macOS locations.")


def main() -> None:
    browser = find_browser()
    url = HTML_PATH.resolve().as_uri()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        url,
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        sys.exit(1)

    import fitz

    doc = fitz.open(PDF_PATH)
    print(f"Exported PDF: {PDF_PATH} ({len(doc)} page(s))")
    for i, page in enumerate(doc):
        r = page.rect
        print(f"  Page {i+1}: {r.width/72:.2f}in x {r.height/72:.2f}in ({r.width:.1f} x {r.height:.1f} pt)")
    # Render full preview PNG at readable resolution (~2400 x 1800)
    page0 = doc[0]
    pix = page0.get_pixmap(dpi=60)
    pix.save(PNG_PATH)
    print(f"Saved preview PNG: {PNG_PATH} ({pix.width} x {pix.height} px)")

    # Also render 3 column crops at higher DPI (110) for visual QA
    w, h = page0.rect.width, page0.rect.height
    crops = {
        "preview_col1.png": fitz.Rect(0, 0, w * 0.34, h),
        "preview_col2.png": fitz.Rect(w * 0.32, 0, w * 0.68, h),
        "preview_col3.png": fitz.Rect(w * 0.66, 0, w, h),
    }
    for name, rect in crops.items():
        c = page0.get_pixmap(dpi=90, clip=rect)
        c.save(ROOT / name)
        print(f"Saved crop: {ROOT / name} ({c.width} x {c.height} px)")


if __name__ == "__main__":
    main()
