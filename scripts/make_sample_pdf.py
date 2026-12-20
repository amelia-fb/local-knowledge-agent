"""Write a small two-page PDF into the sample notes, with no extra dependencies.

The text is made up. Run: python scripts/make_sample_pdf.py
"""
from pathlib import Path

PAGES = [
    [
        "Apartment lease summary (made-up)",
        "",
        "Address: Unit 4, 27 Wattle Street, Brunswick (fictional).",
        "Lease start: 1 February 2026. Lease end: 31 January 2027.",
        "Weekly rent: 530 AUD. Bond: 2,300 AUD held by the bond authority.",
        "Agent: Northside Rentals, contact person Daniel Shaw.",
    ],
    [
        "Rules and reminders",
        "",
        "Pets are allowed with written approval; we got approval for the cat.",
        "Give 28 days notice in writing before moving out.",
        "Routine inspection every 6 months; the next one is in March 2027.",
        "Report repairs through the agent's online portal, not by phone.",
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    objects: list[bytes] = []
    n_pages = len(pages)
    # 1: catalog, 2: pages, 3: font, then (page, content) pairs
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        content_id = 5 + 2 * i
        ops = ["BT", "/F1 12 Tf", "16 TL", "72 740 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "sample_notes" / "home" / "lease-summary.pdf"
    target.write_bytes(build_pdf(PAGES))
    print(f"wrote {target}")
