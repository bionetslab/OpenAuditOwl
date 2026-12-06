"""Read or render numbered PDF pages."""

import argparse
import base64
from pathlib import Path

import pymupdf


def page_text(pdf: Path, page: int) -> str:
    with pymupdf.open(pdf) as document:
        if not 1 <= page <= len(document):
            raise ValueError(f"Page must be between 1 and {len(document)}")
        return document[page - 1].get_text(sort=True)


def page_image(pdf: Path, page: int, dpi: int = 120) -> str:
    if not 72 <= dpi <= 200:
        raise ValueError("DPI must be between 72 and 200")
    with pymupdf.open(pdf) as document:
        if not 1 <= page <= len(document):
            raise ValueError(f"Page must be between 1 and {len(document)}")
        png = document[page - 1].get_pixmap(dpi=dpi).tobytes("png")
    data = base64.b64encode(png).decode("ascii")
    return (
        f"PDF page {page}\n<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>"
        f"data:image/png;base64,{data}</MSWEA_MULTIMODAL_CONTENT>"
    )


def extract_text(pdf: Path) -> str:
    with pymupdf.open(pdf) as document:
        return "\n\n".join(f"--- PDF page {i + 1} ---\n{page.get_text(sort=True)}" for i, page in enumerate(document))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["text", "image"])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("page", type=int, help="One-based page number")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()
    print(page_image(args.pdf, args.page, args.dpi) if args.mode == "image" else page_text(args.pdf, args.page))


if __name__ == "__main__":
    main()
