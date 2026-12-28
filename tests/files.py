"""Small real documents for the ingestion tests."""
import io

LEAVE = ("Employees receive twenty days of paid annual leave in each calendar year. Leave must be requested in the "
         "portal at least five working days before it starts. Unused leave of up to ten days moves to the next year. ")
LIBRARY = ("The central library is open from nine in the morning until eight in the evening on working days. Students "
           "may borrow four books for fourteen days. A fine of two rupees is charged for every day a book is late. ")


def pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one text page per entry."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        lines = [text[j:j + 90] for j in range(0, len(text), 90)]
        ops = " ".join(f"({l.replace('(', '').replace(')', '')}) Tj T*" for l in lines)
        stream = f"BT /F1 10 Tf 14 TL 40 780 Td {ops} ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents {5 + 2 * i} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode("latin-1")


def docx(pages: list[str]) -> bytes:
    from docx import Document

    d = Document()
    for i, text in enumerate(pages):
        if i:
            d.add_page_break()
        d.add_paragraph(text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
