from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


SRC = Path("ijert.docx")
OUT = Path("artifacts/Intelligent_Job_Recommender.docx")

def set_run_font(run, name, size_pt, bold=None, italic=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_paragraph_spacing(paragraph, *, first_line=True, before=0, after=0):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = 1
    fmt.first_line_indent = Inches(0.18) if first_line else None


def is_section_heading(text):
    stripped = text.strip()
    upper = stripped.upper()
    roman_prefixes = tuple(f"{r}. " for r in [
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"
    ])
    return (
        upper in {"ABSTRACT", "REFERENCES"}
        or upper.startswith(roman_prefixes)
        or (len(stripped) > 2 and stripped[:2].isalpha() and stripped[1:3] == ". ")
    )


def is_caption_or_equation(text):
    stripped = text.strip()
    return (
        stripped.startswith("Table ")
        or stripped.startswith("Fig. ")
        or stripped.startswith("where ")
        or stripped.startswith("• ")
        or stripped == ""
    )


def set_cols(section, num_cols):
    sect_pr = section._sectPr
    cols = sect_pr.xpath("./w:cols")
    cols = cols[0] if cols else OxmlElement("w:cols")
    if cols.getparent() is None:
        sect_pr.append(cols)
    cols.set(qn("w:space"), "432")
    cols.set(qn("w:equalWidth"), "1")
    cols.set(qn("w:num"), str(num_cols))
    if num_cols == 2:
        cols.set(qn("w:w"), "4723")
    elif qn("w:w") in cols.attrib:
        del cols.attrib[qn("w:w")]


def format_document():
    OUT.parent.mkdir(exist_ok=True)
    doc = Document(SRC)

    for section in doc.sections:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)
        section.header_distance = Inches(0.4)
        section.footer_distance = Inches(0.4)
        cols = section._sectPr.xpath("./w:cols")
        existing_num = cols[0].get(qn("w:num")) if cols else "1"
        set_cols(section, 2 if existing_num == "2" else 1)

    styles = doc.styles
    for style_name in ["Normal", "Body Text", "List Paragraph"]:
        if style_name in styles:
            style = styles[style_name]
            style.font.name = "Times New Roman"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            style.font.size = Pt(10)
            style.paragraph_format.space_before = Pt(0)
            style.paragraph_format.space_after = Pt(0)
            style.paragraph_format.line_spacing = 1

    for idx, paragraph in enumerate(doc.paragraphs):
        text = paragraph.text.strip()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        if idx == 0 and text:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_paragraph_spacing(paragraph, first_line=False, after=6)
            for run in paragraph.runs:
                set_run_font(run, "Bookman Old Style", 14, bold=True)
            continue

        if text.upper() == "ABSTRACT":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_paragraph_spacing(paragraph, first_line=False, before=3, after=0)
            for run in paragraph.runs:
                set_run_font(run, "Times New Roman", 10, bold=True)
            continue

        if text.startswith("Keywords:"):
            set_paragraph_spacing(paragraph, first_line=False)
            for run in paragraph.runs:
                set_run_font(run, "Times New Roman", 9)
            continue

        if is_section_heading(text):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if text.upper() == text else WD_ALIGN_PARAGRAPH.LEFT
            set_paragraph_spacing(paragraph, first_line=False, before=3, after=0)
            for run in paragraph.runs:
                set_run_font(run, "Times New Roman", 10, bold=True)
            continue

        no_indent = is_caption_or_equation(text)
        set_paragraph_spacing(paragraph, first_line=not no_indent)
        for run in paragraph.runs:
            set_run_font(run, "Times New Roman", 10)

    # Abstract body: first paragraph after the Abstract label.
    for i, paragraph in enumerate(doc.paragraphs[:-1]):
        if paragraph.text.strip().upper() == "ABSTRACT":
            abstract_para = doc.paragraphs[i + 1]
            set_paragraph_spacing(abstract_para, first_line=False)
            for run in abstract_para.runs:
                set_run_font(run, "Times New Roman", 10)
            break

    for table in doc.tables:
        table.autofit = True
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    set_paragraph_spacing(paragraph, first_line=False)
                    for run in paragraph.runs:
                        set_run_font(run, "Times New Roman", 10)

    doc.core_properties.title = "Developing Intelligent Job Recommendation System"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    format_document()
