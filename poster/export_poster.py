"""Export poster/poster.html to an exact A0 Portrait (841mm x 1189mm / 33.11in x 46.81in) vector PDF and preview PNGs.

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

    import pymupdf

    doc = pymupdf.open(PDF_PATH)
    print(f"Exported PDF: {PDF_PATH} ({len(doc)} page(s))")
    for i, page in enumerate(doc):
        r = page.rect
        w_in, h_in = r.width / 72, r.height / 72
        w_mm, h_mm = w_in * 25.4, h_in * 25.4
        print(
            f"  Page {i+1}: {w_mm:.1f}mm x {h_mm:.1f}mm | "
            f"{w_in:.2f}in x {h_in:.2f}in ({r.width:.1f} x {r.height:.1f} pt)"
        )
    # Render full preview PNG at readable resolution
    page0 = doc[0]
    pix = page0.get_pixmap(dpi=60)
    pix.save(PNG_PATH)
    print(f"Saved preview PNG: {PNG_PATH} ({pix.width} x {pix.height} px)")

    # Render 3 horizontal band crops at higher DPI for portrait visual QA
    w, h = page0.rect.width, page0.rect.height
    crops = {
        "preview_col1.png": pymupdf.Rect(0, 0, w, h * 0.38),
        "preview_col2.png": pymupdf.Rect(0, h * 0.35, w, h * 0.70),
        "preview_col3.png": pymupdf.Rect(0, h * 0.67, w, h),
    }
    for name, rect in crops.items():
        c = page0.get_pixmap(dpi=85, clip=rect)
        c.save(ROOT / name)
        print(f"Saved crop: {ROOT / name} ({c.width} x {c.height} px)")


if __name__ == "__main__":
    main()
