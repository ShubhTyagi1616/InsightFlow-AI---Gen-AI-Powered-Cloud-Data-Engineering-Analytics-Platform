
from pathlib import Path
import pymupdf

PREVIEW_DIR = Path(__file__).resolve().parent / "previews"
TARGET_WIDTH = 3840

for pdf_file in sorted(PREVIEW_DIR.glob("*.pdf")):
    with pymupdf.open(pdf_file) as document:
        for index, page in enumerate(document):
            zoom = TARGET_WIDTH / page.rect.width

            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(zoom, zoom),
                alpha=False
            )

            suffix = f"_page_{index + 1}" if len(document) > 1 else ""

            output = PREVIEW_DIR / f"{pdf_file.stem}{suffix}.png"
            pixmap.save(output)

            size_mb = output.stat().st_size / (1024 ** 2)

            print(f"Exported: {output.name}")
            print(f"Resolution: {pixmap.width} x {pixmap.height}")
            print(f"File size: {size_mb:.2f} MB")
            print("-" * 50)

print("Dashboard preview export completed.")
