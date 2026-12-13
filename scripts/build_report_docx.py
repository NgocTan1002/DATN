"""Dựng báo cáo ĐATN định dạng .docx từ bản thảo Markdown theo mẫu của trường."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pypandoc
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

REPORT_FILES: tuple[str, ...] = (
    "00_phan_dau.md",
    "01_gioi_thieu.md",
    "02_co_so_ly_thuyet.md",
    "03_du_lieu_giao_thuc.md",
    "04_phuong_phap.md",
    "05_ket_qua.md",
    "06_chuong_trinh_minh_hoa.md",
    "07_ket_luan.md",
    "90_tai_lieu_tham_khao.md",
    "95_phu_luc.md",
)

COVERB_FRONT_TITLES: frozenset[str] = frozenset(
    {
        "LỜI CAM ĐOAN",
        "LỜI CẢM ƠN",
        "MỤC LỤC",
    }
)

HEADING_1N_TITLES: frozenset[str] = frozenset(
    {
        "TÓM TẮT",
        "DANH MỤC CÁC HÌNH ẢNH",
        "DANH MỤC BẢNG BIỂU",
        "DANH MỤC CÁC TỪ VIẾT TẮT VÀ GIẢI THÍCH CÁC THUẬT NGỮ",
        "KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN",
        "TÀI LIỆU THAM KHẢO",
        "PHỤ LỤC",
    }
)

MAIN_TOC_FIELD = 'TOC \\o "3-3" \\h \\z \\t "Heading 1,1,Heading 2,2,Heading 1N,1"'

REQUIRED_STYLES: tuple[str, ...] = (
    "Heading 1",
    "Heading 2",
    "Heading 3",
    "Heading 1N",
    "Content",
    "Bullet",
    "Caption",
    "table of figures",
    "Cover",
    "CoverT",
    "CoverB",
    "Small",
    "BK_Table",
    "Bibliography",
)

PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "[CẦN ĐIỀN",
    "[NGƯỜI DÙNG VIẾT",
    "[CHỜ DỮ LIỆU",
    "(CẦN KIỂM)",
)

SENTINEL_INSERT_COVERS = "[[REPORT_INSERT_COVERS]]"
SENTINEL_PAGE_BREAK = "[[REPORT_PAGE_BREAK]]"
SENTINEL_SECTION_FRONT = "[[REPORT_SECTION_FRONT]]"
SENTINEL_SECTION_BODY = "[[REPORT_SECTION_BODY]]"
SENTINEL_TOC_MAIN = "[[REPORT_TOC_MAIN]]"
SENTINEL_TOC_FIGURES = "[[REPORT_TOC_FIGURES]]"
SENTINEL_TOC_TABLES = "[[REPORT_TOC_TABLES]]"
SENTINEL_COVER_PREFIX = "[[REPORT_COVER:"

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
CITATION_BRACKET_RE = re.compile(r"\[(@[A-Za-z0-9_:-]+(?:\s*[;,]\s*@[A-Za-z0-9_:-]+)*)\]")
CHAPTER_PREFIX_RE = re.compile(r"^CHƯƠNG\s+(\d+)\s+(.+)$", re.IGNORECASE)
H2_PREFIX_RE = re.compile(r"^(\d+)\.(\d+)\s+(.+)$")
H3_PREFIX_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\s+(.+)$")
TABLE_CAPTION_RE = re.compile(r"^Bảng\s+(?:PL)?\d+\.\d+\b")
CHAPTER_TABLE_CAPTION_RE = re.compile(r"^Bảng\s+(\d+)\.(\d+)\s+(.+)$")
APPENDIX_TABLE_CAPTION_RE = re.compile(r"^Bảng\s+PL(\d+)\.(\d+)\s+(.+)$")
FIGURE_CAPTION_RE = re.compile(r"^Hình\s+(\d+)\.(\d+)\s+(.+)$")

MAX_IMAGE_WIDTH_CM = 16.0
WIDE_TABLE_MIN_COLS = 7
SHORT_TABLE_MAX_ROWS = 15

LANDSCAPE_TABLE_WIDTHS_CM: dict[str, list[float]] = {
    "Bảng PL1.1": [4.9, 3.3, 1.85, 1.75, 1.85, 1.85, 1.75, 1.75, 1.85, 1.85, 2.0],
    "Bảng PL2.1": [5.5, 1.6, 1.9, 1.8, 2.3, 2.5, 3.1, 6.0],
}

ANNOTATION_CALLOUT_KEYWORDS: tuple[str, ...] = (
    "cỡ chữ",
    "ghi rõ ngành",
)


@dataclass
class CoverInfo:
    """Thông tin trích từ khối bìa của 00_phan_dau.md."""

    ministry_1: str = "BỘ GIÁO DỤC VÀ ĐÀO TẠO"
    ministry_2: str = "BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG"
    university: str = "TRƯỜNG ĐẠI HỌC THỦY LỢI"
    author: str = "NGUYỄN NGỌC TÂN"
    title: str = ""
    doc_type: str = "ĐỒ ÁN TỐT NGHIỆP"
    year_line: str = "HÀ NỘI, NĂM 2027"
    major: str = "Ngành: [CẦN ĐIỀN]"
    major_code: str = "Mã số: [CẦN ĐIỀN]"
    advisor: str = ""


@dataclass
class BuildMetadata:
    """Thông tin tổng hợp quá trình dựng báo cáo."""

    cited_keys: list[str] = field(default_factory=list)
    unused_keys: list[str] = field(default_factory=list)
    citation_occurrences: int = 0
    placeholders: list[dict[str, Any]] = field(default_factory=list)
    small_tables: list[str] = field(default_factory=list)
    landscape_tables: list[str] = field(default_factory=list)
    heading_number_checks: list[dict[str, str]] = field(default_factory=list)
    equation_numbers: list[str] = field(default_factory=list)
    figure_captions: list[str] = field(default_factory=list)
    table_captions: list[str] = field(default_factory=list)
    numbering_restored: list[dict[str, str]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def strip_html_comments(text: str) -> str:
    """Xóa toàn bộ chú thích ẩn <!-- ... --> khỏi văn bản Markdown."""
    return HTML_COMMENT_RE.sub("", text)


def scan_placeholders(filename: str, raw_text: str) -> list[dict[str, Any]]:
    """Tìm các dòng (ngoài chú thích ẩn) chứa dấu chỗ chưa hoàn thiện."""
    cleaned_lines: list[str] = []
    in_comment = False
    for line in raw_text.splitlines():
        work = line
        if in_comment:
            if "-->" in work:
                work = work.split("-->", 1)[1]
                in_comment = False
            else:
                work = ""
        while "<!--" in work:
            before, after = work.split("<!--", 1)
            if "-->" in after:
                work = before + after.split("-->", 1)[1]
            else:
                work = before
                in_comment = True
                break
        cleaned_lines.append(work)

    found: list[dict[str, Any]] = []
    for line_no, clean_line in enumerate(cleaned_lines, start=1):
        matched_markers = [m for m in PLACEHOLDER_MARKERS if m in clean_line]
        if matched_markers:
            found.append(
                {
                    "file": filename,
                    "line": line_no,
                    "markers": matched_markers,
                    "preview": clean_line.strip()[:80],
                }
            )
    return found


def parse_bibliography_table(bib_markdown: str) -> tuple[list[str], dict[str, str]]:
    """Đọc bảng khóa -> mục IEEE từ 90_tai_lieu_tham_khao.md."""
    cleaned = strip_html_comments(bib_markdown)
    keys_order: list[str] = []
    bib_map: dict[str, str] = {}
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        key, entry = cells[0], cells[1]
        if not key or key.lower() == "khóa" or set(key) <= {"-", ":"}:
            continue
        if key in bib_map:
            raise ValueError(f"Khóa tài liệu tham khảo bị trùng trong 90_tai_lieu_tham_khao.md: '{key}'")
        keys_order.append(key)
        bib_map[key] = entry
    if not bib_map:
        raise ValueError("Không đọc được mục nào trong bảng 90_tai_lieu_tham_khao.md.")
    return keys_order, bib_map


def resolve_citations(
    texts_by_file: list[tuple[str, str]],
    bib_keys_order: list[str],
    bib_map: dict[str, str],
) -> tuple[list[tuple[str, str]], list[str], list[str], int]:
    """Thay [@khoa] và [@a; @b] bằng [n] / [n], [m] theo thứ tự xuất hiện đầu tiên."""
    cited_order: list[str] = []
    key_to_num: dict[str, int] = {}
    occurrences = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal occurrences
        raw_group = match.group(1)
        keys = [part.strip().lstrip("@") for part in re.split(r"[;,]", raw_group) if part.strip()]
        nums: list[int] = []
        for key in keys:
            if key not in bib_map:
                raise ValueError(
                    f"Không tìm thấy khóa trích dẫn '@{key}' trong 90_tai_lieu_tham_khao.md."
                )
            if key not in key_to_num:
                cited_order.append(key)
                key_to_num[key] = len(cited_order)
            nums.append(key_to_num[key])
            occurrences += 1
        return ", ".join(f"\\[{n}\\]" for n in nums)

    updated: list[tuple[str, str]] = []
    for fname, content in texts_by_file:
        if fname == "90_tai_lieu_tham_khao.md":
            updated.append((fname, content))
        else:
            updated.append((fname, CITATION_BRACKET_RE.sub(_replace, content)))

    unused_keys = [k for k in bib_keys_order if k not in key_to_num]
    return updated, cited_order, unused_keys, occurrences


def build_bibliography_markdown(cited_order: list[str], bib_map: dict[str, str]) -> str:
    """Sinh lại nội dung 90_tai_lieu_tham_khao.md theo thứ tự số IEEE."""
    lines: list[str] = ["# TÀI LIỆU THAM KHẢO", ""]
    for idx, key in enumerate(cited_order, start=1):
        lines.append(f"\\[{idx}\\] {bib_map[key]}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_cover_info(raw_00_md: str) -> CoverInfo:
    """Đọc các giá trị bìa chính và bìa phụ từ 00_phan_dau.md."""
    cleaned = strip_html_comments(raw_00_md)
    lines = cleaned.splitlines()
    first_heading_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("# "):
            first_heading_idx = idx
            break
    if first_heading_idx is None:
        raise ValueError("Tệp 00_phan_dau.md không có tiêu đề '# ' cho phần mở đầu.")

    cover_lines = [ln.strip() for ln in lines[:first_heading_idx] if ln.strip()]
    info = CoverInfo()

    # Tách bìa chính và bìa phụ theo lần lặp lại của dòng đầu tiên
    split_idx: int | None = None
    if cover_lines:
        anchor = cover_lines[0]
        for idx in range(1, len(cover_lines)):
            if cover_lines[idx] == anchor:
                split_idx = idx
                break
    cover1 = cover_lines[:split_idx] if split_idx is not None else cover_lines
    cover2 = cover_lines[split_idx:] if split_idx is not None else []

    if cover1:
        parts = [p.strip() for p in re.split(r"\s*[—–-]\s*", cover1[0], maxsplit=1)]
        if len(parts) == 2:
            info.ministry_1, info.ministry_2 = parts[0], parts[1]
    if len(cover1) >= 2:
        info.university = cover1[1]
    if len(cover1) >= 3:
        info.author = cover1[2]
    if len(cover1) >= 4:
        info.title = cover1[3]
    if len(cover1) >= 5:
        info.doc_type = cover1[4]
    if len(cover1) >= 6:
        info.year_line = cover1[5]

    for ln in cover2:
        if ln.startswith("Ngành:"):
            info.major = ln
        elif ln.startswith("Mã số:"):
            info.major_code = ln
        elif ln.upper().startswith("NGƯỜI HƯỚNG DẪN"):
            info.advisor = ln
        elif ln.upper().startswith("HÀ NỘI"):
            info.year_line = ln

    if not info.title:
        raise ValueError("Không đọc được tên đề tài trong khối bìa của 00_phan_dau.md.")
    return info


def transform_front_matter(raw_00_md: str) -> tuple[str, CoverInfo]:
    """Tách bìa (để chép từ mẫu), chèn tờ nhiệm vụ và các mục lục vào 00_phan_dau.md."""
    info = parse_cover_info(raw_00_md)
    cleaned = strip_html_comments(raw_00_md)
    lines = cleaned.splitlines()

    first_heading_idx = next(
        (idx for idx, line in enumerate(lines) if line.strip().startswith("# ")),
        None,
    )
    if first_heading_idx is None:
        raise ValueError("Tệp 00_phan_dau.md không có tiêu đề '# ' cho phần mở đầu.")

    rest_lines = lines[first_heading_idx:]

    out_lines: list[str] = [
        SENTINEL_INSERT_COVERS,
        "",
        SENTINEL_PAGE_BREAK,
        "",
        f"{SENTINEL_COVER_PREFIX}Cover]][CHÈN BẢN QUÉT TỜ NHIỆM VỤ ĐỒ ÁN]",
        "",
        SENTINEL_SECTION_FRONT,
        "",
    ]

    toc_block = [
        "# MỤC LỤC",
        "",
        SENTINEL_TOC_MAIN,
        "",
        "# DANH MỤC CÁC HÌNH ẢNH",
        "",
        SENTINEL_TOC_FIGURES,
        "",
        "# DANH MỤC BẢNG BIỂU",
        "",
        SENTINEL_TOC_TABLES,
        "",
    ]
    inserted_toc = False
    for ln in rest_lines:
        if (not inserted_toc) and ln.strip().upper().startswith("# DANH MỤC CÁC TỪ VIẾT TẮT"):
            out_lines.extend(toc_block)
            inserted_toc = True
        out_lines.append(ln)
    if not inserted_toc:
        out_lines.append("")
        out_lines.extend(toc_block)

    out_lines.append("")
    out_lines.append(SENTINEL_SECTION_BODY)
    out_lines.append("")
    return "\n".join(out_lines), info


def _normalize_display_math_spacing(md_text: str) -> str:
    """Bảo đảm khối $$ ... $$ nằm thành đoạn riêng để pandoc tạo OMML chuẩn."""
    lines = md_text.splitlines()
    out: list[str] = []
    in_math = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "$$":
            if not in_math:
                if out and out[-1].strip() != "":
                    out.append("")
                out.append("$$")
                in_math = True
            else:
                out.append("$$")
                in_math = False
                if i + 1 < len(lines) and lines[i + 1].strip() != "":
                    out.append("")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def create_reference_doc(template_path: Path, ref_doc_path: Path) -> None:
    """Tạo tài liệu tham chiếu sạch thân từ mẫu của trường, giữ nguyên styles và lề A4."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mẫu của trường: {template_path}")

    shutil.copyfile(template_path, ref_doc_path)
    doc = Document(str(ref_doc_path))

    existing_styles = {s.name for s in doc.styles}
    missing_styles = [s for s in REQUIRED_STYLES if s not in existing_styles]
    if missing_styles:
        raise ValueError(
            f"Mẫu của trường thiếu các style bắt buộc: {', '.join(missing_styles)}"
        )

    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)

    doc.save(str(ref_doc_path))


def _set_update_fields(doc: Document) -> None:
    """Bật w:updateFields trong settings.xml để Word hỏi cập nhật trường khi mở."""
    settings = doc.settings.element
    existing = settings.find(qn("w:updateFields"))
    if existing is None:
        el = OxmlElement("w:updateFields")
        el.set(qn("w:val"), "true")
        settings.append(el)
    else:
        existing.set(qn("w:val"), "true")


def _append_field_runs(paragraph: Any, instr_text: str, display_text: str = "") -> None:
    """Chèn trường Word (begin / instrText / separate / text / end) vào một đoạn."""
    r_begin = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instr_text} "
    r_instr._r.append(instr)

    r_sep = paragraph.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    if display_text:
        paragraph.add_run(display_text)

    r_end = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def _set_paragraph_num_id(paragraph: Any, num_id: int) -> None:
    """Đặt w:numId trực tiếp trên đoạn (num_id=0 để tắt đánh số tự động)."""
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = p_pr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        p_pr.append(num_pr)
    for child in list(num_pr):
        num_pr.remove(child)
    el = OxmlElement("w:numId")
    el.set(qn("w:val"), str(num_id))
    num_pr.append(el)


def _remove_paragraph_num_pr(paragraph: Any) -> None:
    """Gỡ w:numPr trực tiếp để đoạn kế thừa định dạng từ style."""
    p_pr = paragraph._p.find(qn("w:pPr"))
    if p_pr is not None:
        num_pr = p_pr.find(qn("w:numPr"))
        if num_pr is not None:
            p_pr.remove(num_pr)


def _get_paragraph_num_id(paragraph: Any) -> str | None:
    """Đọc w:numId trực tiếp của đoạn nếu có."""
    p_pr = paragraph._p.find(qn("w:pPr"))
    if p_pr is None:
        return None
    num_pr = p_pr.find(qn("w:numPr"))
    if num_pr is None:
        return None
    num_id_el = num_pr.find(qn("w:numId"))
    if num_id_el is None:
        return None
    return num_id_el.get(qn("w:val"))


def _get_bullet_num_ids(doc: Document) -> set[str]:
    """Xác định các numId trong numbering.xml có numFmt == 'bullet'."""
    bullet_ids: set[str] = set()
    try:
        numbering_part = doc.part.numbering_part
    except NotImplementedError:
        return bullet_ids
    root = numbering_part.element
    abstract_is_bullet: dict[str, bool] = {}
    for ab in root.findall(qn("w:abstractNum")):
        aid = ab.get(qn("w:abstractNumId"))
        lvl0 = ab.find(qn("w:lvl"))
        fmt_el = lvl0.find(qn("w:numFmt")) if lvl0 is not None else None
        abstract_is_bullet[str(aid)] = (
            fmt_el is not None and fmt_el.get(qn("w:val")) == "bullet"
        )
    for num in root.findall(qn("w:num")):
        nid = num.get(qn("w:numId"))
        ab_ref = num.find(qn("w:abstractNumId"))
        if ab_ref is not None and abstract_is_bullet.get(str(ab_ref.get(qn("w:val"))), False):
            bullet_ids.add(str(nid))
    return bullet_ids


def _replace_paragraph_text(paragraph: Any, new_text: str) -> None:
    """Thay nội dung văn bản của một đoạn, giữ nguyên style."""
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.add_run(new_text)


def _highlight_paragraph_yellow(paragraph: Any) -> None:
    """Tô nền vàng cho toàn bộ các run trong đoạn."""
    for run in paragraph.runs:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def _highlight_p_xml_yellow(p_el: Any) -> None:
    """Tô nền vàng cho mọi run có chữ trong phần tử XML <w:p>."""
    for r in p_el.findall(qn("w:r")):
        if "".join(t.text or "" for t in r.findall(qn("w:t"))):
            r_pr = r.find(qn("w:rPr"))
            if r_pr is None:
                r_pr = OxmlElement("w:rPr")
                r.insert(0, r_pr)
            for old in r_pr.findall(qn("w:highlight")):
                r_pr.remove(old)
            hl = OxmlElement("w:highlight")
            hl.set(qn("w:val"), "yellow")
            r_pr.append(hl)


def _set_style_tnr(style: Any, size_pt: float, *, bold: bool | None = None) -> None:
    """Đặt phông Times New Roman đầy đủ (ascii/hAnsi/cs/eastAsia) cho một style."""
    style.font.name = "Times New Roman"
    style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), "Times New Roman")
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if qn(attr) in r_fonts.attrib:
            del r_fonts.attrib[qn(attr)]


def _configure_custom_styles(doc: Document) -> None:
    """Tạo/cấu hình các style Bang Noi Dung, Small, Bibliography, Source Code, Verbatim Char."""
    style_names = {s.name for s in doc.styles}

    # 1. Style Bang Noi Dung (Times New Roman 12, không đậm, single, 0/0 pt, không thụt)
    if "Bang Noi Dung" not in style_names:
        bnd = doc.styles.add_style("Bang Noi Dung", WD_STYLE_TYPE.PARAGRAPH)
        bnd.base_style = doc.styles["Normal"]
    else:
        bnd = doc.styles["Bang Noi Dung"]
    _set_style_tnr(bnd, 12, bold=False)
    bnd.paragraph_format.line_spacing = 1.0
    bnd.paragraph_format.space_before = Pt(0)
    bnd.paragraph_format.space_after = Pt(0)
    bnd.paragraph_format.first_line_indent = Cm(0)
    bnd.paragraph_format.left_indent = Cm(0)

    # 2. Style Small (10 pt, không đậm, single, 0/0 pt)
    small = doc.styles["Small"]
    _set_style_tnr(small, 10, bold=False)
    small.paragraph_format.line_spacing = 1.0
    small.paragraph_format.space_before = Pt(0)
    small.paragraph_format.space_after = Pt(0)
    small.paragraph_format.first_line_indent = Cm(0)
    small.paragraph_format.left_indent = Cm(0)

    # 3. Style Bibliography (Times New Roman 13, thụt treo 1 cm, cách sau 6 pt, giãn 1,15)
    bib = doc.styles["Bibliography"]
    _set_style_tnr(bib, 13, bold=False)
    bib.paragraph_format.line_spacing = 1.15
    bib.paragraph_format.space_before = Pt(0)
    bib.paragraph_format.space_after = Pt(6)
    bib.paragraph_format.left_indent = Cm(1.0)
    bib.paragraph_format.first_line_indent = Cm(-1.0)
    bib.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 4. Style Source Code và Verbatim Char -> Times New Roman 11
    for code_style_name in ("Source Code", "Verbatim Char"):
        if code_style_name in style_names:
            st = doc.styles[code_style_name]
            _set_style_tnr(st, 11)
            if st.type == WD_STYLE_TYPE.PARAGRAPH:
                st.paragraph_format.line_spacing = 1.15
                st.paragraph_format.space_before = Pt(3)
                st.paragraph_format.space_after = Pt(3)


def _merge_text_runs_in_p(p_el: Any, new_text: str) -> None:
    """Gộp các run chữ trong <w:p> thành một run duy nhất giữ nguyên định dạng run đầu."""
    text_runs = [
        r for r in p_el.findall(qn("w:r"))
        if r.find(qn("w:drawing")) is None
        and r.find(qn("w:pict")) is None
        and r.find("{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent") is None
    ]
    if not text_runs:
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = new_text
        r.append(t)
        p_el.append(r)
        return
    first_r = text_runs[0]
    for r in text_runs[1:]:
        p_el.remove(r)
    for child in list(first_r):
        if child.tag != qn("w:rPr"):
            first_r.remove(child)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = new_text
    first_r.append(t)


def _strip_annotation_callouts(el: Any) -> None:
    """Xóa các text box chú giải hướng dẫn ('Cỡ chữ ...', 'Ghi rõ ngành ...') và đường nối."""
    mc_ac = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
    for p in ([el] if el.tag == qn("w:p") else []) + list(el.findall(".//" + qn("w:p"))):
        for r in list(p.findall(qn("w:r"))):
            ac = r.find(mc_ac)
            if ac is not None:
                # Giữ lại nếu chứa ảnh blip (logo), còn lại là text box chú giải/đường nối
                has_blip = ac.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip") is not None
                if not has_blip:
                    p.remove(r)
                    continue
            pict = r.find(qn("w:pict"))
            if pict is not None:
                has_img = pict.find(".//{urn:schemas-microsoft-com:vml}imagedata") is not None
                if not has_img:
                    p.remove(r)


def _add_template_logo_part(doc: Document, template_path: Path) -> str:
    """Chép tệp ảnh logo (word/media/image1.png) từ mẫu vào doc và trả về rId mới."""
    with zipfile.ZipFile(template_path) as zf:
        if "word/media/image1.png" not in zf.namelist():
            raise ValueError(f"Không tìm thấy ảnh logo word/media/image1.png trong mẫu {template_path}.")
        img_bytes = zf.read("word/media/image1.png")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
        tmp_img.write(img_bytes)
        tmp_img_path = Path(tmp_img.name)
    try:
        r_id, _image = doc.part.get_or_add_image(str(tmp_img_path))
    finally:
        tmp_img_path.unlink(missing_ok=True)
    return r_id


def _remap_drawing_ids_and_rids(
    el: Any,
    old_rid: str,
    new_rid: str,
    docpr_counter: list[int],
) -> None:
    """Cập nhật rId ảnh logo và gán wp:docPr/@id duy nhất để tệp .docx hợp lệ."""
    r_embed = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    r_id_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    wp_docpr = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"

    for node in el.iter():
        if node.get(r_embed) == old_rid:
            node.set(r_embed, new_rid)
        if node.get(r_id_attr) == old_rid:
            node.set(r_id_attr, new_rid)
        if node.tag == wp_docpr:
            docpr_counter[0] += 1
            node.set("id", str(docpr_counter[0]))
            node.set("name", f"LogoTruong_{docpr_counter[0]}")


def _is_blank_cover_p(el: Any) -> bool:
    """Kiểm tra phần tử có phải đoạn trống trên trang bìa (không chữ, không ảnh) hay không."""
    if el.tag != qn("w:p"):
        return False
    txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).strip()
    if txt:
        return False
    if el.find(".//" + qn("w:drawing")) is not None:
        return False
    return True


def _trim_blank_gaps(elements: list[Any], after_idx: int, total_to_remove: int) -> None:
    """Bớt các đoạn trống rải đều qua các khoảng trống đứng sau after_idx."""
    if total_to_remove <= 0:
        return
    # Gom các cụm đoạn trống liên tiếp sau after_idx
    gaps: list[list[Any]] = []
    cur: list[Any] = []
    for el in elements[after_idx + 1 :]:
        if _is_blank_cover_p(el):
            cur.append(el)
        else:
            if cur:
                gaps.append(cur)
                cur = []
    if cur:
        gaps.append(cur)

    removed = 0
    while removed < total_to_remove and any(len(g) > 1 for g in gaps):
        # Ưu tiên bớt từ khoảng trống nhiều đoạn nhất để giữ cân đối
        gaps.sort(key=len, reverse=True)
        progressed = False
        for g in gaps:
            if removed >= total_to_remove:
                break
            if len(g) > 1:
                victim = g.pop()
                elements.remove(victim)
                removed += 1
                progressed = True
        if not progressed:
            break


def _format_advisor_table_single_line(tbl_el: Any, advisor_text: str) -> None:
    """Đưa dòng 'NGƯỜI HƯỚNG DẪN: ...' về 1 dòng duy nhất, giữ vị trí bắt đầu như mẫu."""
    rows = tbl_el.findall(qn("w:tr"))
    if not rows:
        return
    # Xóa dòng '2. ( nếu có)'
    for extra_row in rows[1:]:
        tbl_el.remove(extra_row)

    row0 = rows[0]
    cells = row0.findall(qn("w:tc"))
    if len(cells) >= 2:
        for extra_tc in cells[1:]:
            row0.remove(extra_tc)
    tc0 = cells[0]
    tc_pr = tc0.find(qn("w:tcPr"))
    if tc_pr is None:
        tc_pr = OxmlElement("w:tcPr")
        tc0.insert(0, tc_pr)
    for old in list(tc_pr.findall(qn("w:tcW"))) + list(tc_pr.findall(qn("w:gridSpan"))):
        tc_pr.remove(old)
    tc_w = OxmlElement("w:tcW")
    tc_w.set(qn("w:w"), "9180")
    tc_w.set(qn("w:type"), "dxa")
    tc_pr.append(tc_w)
    grid_span = OxmlElement("w:gridSpan")
    grid_span.set(qn("w:val"), "2")
    tc_pr.append(grid_span)

    p0 = tc0.find(qn("w:p"))
    if p0 is not None:
        p_pr = p0.find(qn("w:pPr"))
        if p_pr is None:
            p_pr = OxmlElement("w:pPr")
            p0.insert(0, p_pr)
        for old_jc in p_pr.findall(qn("w:jc")):
            p_pr.remove(old_jc)
        for old_ind in p_pr.findall(qn("w:ind")):
            p_pr.remove(old_ind)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "1080")
        p_pr.append(ind)
        _merge_text_runs_in_p(p0, advisor_text)


def _insert_template_covers(
    doc: Document,
    sentinel_para: Any,
    template_path: Path,
    cover_info: CoverInfo,
) -> tuple[set[Any], set[Any]]:
    """Chép bìa chính và bìa phụ từ mẫu vào vị trí sentinel, giữ đúng bố cục 1 trang/bìa."""
    import math

    tmpl_doc = Document(str(template_path))
    tmpl_body = tmpl_doc.element.body

    cover_elements: list[Any] = []
    for child in tmpl_body:
        txt = "".join(t.text or "" for t in child.findall(".//" + qn("w:t"))).strip()
        if "GÁY BÌA" in txt.upper() or ("LỜI CAM ĐOAN" in txt.upper() and len(cover_elements) > 20):
            break
        cover_elements.append(copy.deepcopy(child))

    if len(cover_elements) < 40:
        raise ValueError("Không trích được đủ phần tử bìa chính và bìa phụ từ tệp mẫu.")

    new_logo_rid = _add_template_logo_part(doc, template_path)
    max_existing_id = 100
    wp_docpr = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"
    for node in doc.element.iter(wp_docpr):
        val = node.get("id", "")
        if val.isdigit():
            max_existing_id = max(max_existing_id, int(val))
    docpr_counter = [max_existing_id]

    # Tách bìa chính và bìa phụ tại bảng tiêu ngữ thứ hai (BỘ GIÁO DỤC VÀ ĐÀO TẠO)
    first_cover_tbl_idx: int | None = None
    second_cover_tbl_idx: int | None = None
    for idx, el in enumerate(cover_elements):
        if el.tag == qn("w:tbl"):
            txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).upper()
            if "BỘ GIÁO DỤC" in txt:
                if first_cover_tbl_idx is None:
                    first_cover_tbl_idx = idx
                else:
                    second_cover_tbl_idx = idx
                    break
    if first_cover_tbl_idx is None or second_cover_tbl_idx is None:
        raise ValueError("Không tìm thấy đủ hai bảng tiêu ngữ bìa chính và bìa phụ trong tệp mẫu.")

    cover1_els = cover_elements[:second_cover_tbl_idx]
    cover2_els = cover_elements[second_cover_tbl_idx:]

    # Dòng tiêu đề hai Bộ của bìa phụ chép đúng cấu trúc của bìa chính để 'BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG' nằm 1 dòng
    cover2_els[0] = copy.deepcopy(cover1_els[first_cover_tbl_idx])

    # Xóa các đoạn trống thừa cuối bìa phụ (sau dòng HÀ NỘI, NĂM 202...)
    while cover2_els and _is_blank_cover_p(cover2_els[-1]):
        cover2_els.pop()

    # Xóa chú giải, cập nhật rId logo (chỉ bìa chính có logo, bìa phụ không có logo) và thay chữ giữ chỗ
    replaced_flags: dict[str, int] = {
        "author": 0,
        "title": 0,
        "doc_type": 0,
        "year": 0,
        "ministry_2": 0,
        "major": 0,
        "major_code": 0,
        "advisor": 0,
    }

    cover_tables: set[Any] = set()
    for part_els in (cover1_els, cover2_els):
        for el in part_els:
            _strip_annotation_callouts(el)
            _remap_drawing_ids_and_rids(el, "rId8", new_logo_rid, docpr_counter)
            if el.tag == qn("w:tbl"):
                cover_tables.add(el)
                tbl_txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).upper()
                if "NGƯỜI HƯỚNG DẪN" in tbl_txt:
                    _format_advisor_table_single_line(
                        el, cover_info.advisor or "NGƯỜI HƯỚNG DẪN:"
                    )
                    replaced_flags["advisor"] += 1
                    continue

            all_ps = ([el] if el.tag == qn("w:p") else []) + list(el.findall(".//" + qn("w:p")))
            for p_el in all_ps:
                raw_t = "".join(t.text or "" for t in p_el.findall(".//" + qn("w:t"))).strip()
                if not raw_t:
                    continue
                upper_t = raw_t.upper()

                if "BỘ GIÁO DỤC" in upper_t:
                    _merge_text_runs_in_p(p_el, cover_info.ministry_1)
                elif "BỘ NÔNG NGHIỆP" in upper_t:
                    _merge_text_runs_in_p(p_el, cover_info.ministry_2)
                    replaced_flags["ministry_2"] += 1
                elif upper_t == "HỌ VÀ TÊN":
                    _merge_text_runs_in_p(p_el, cover_info.author)
                    replaced_flags["author"] += 1
                elif "TÊN ĐỀ TÀI" in upper_t:
                    _merge_text_runs_in_p(p_el, cover_info.title)
                    replaced_flags["title"] += 1
                elif "ĐỒ ÁN TỐT NGHIỆP/KHÓA LUẬN" in upper_t:
                    _merge_text_runs_in_p(p_el, cover_info.doc_type)
                    replaced_flags["doc_type"] += 1
                elif "HÀ NỘI, NĂM 202" in upper_t:
                    _merge_text_runs_in_p(p_el, cover_info.year_line)
                    replaced_flags["year"] += 1
                elif upper_t.startswith("NGÀNH"):
                    _merge_text_runs_in_p(p_el, cover_info.major)
                    if any(m in cover_info.major for m in PLACEHOLDER_MARKERS):
                        _highlight_p_xml_yellow(p_el)
                    replaced_flags["major"] += 1
                elif upper_t.startswith("MÃ SỐ"):
                    _merge_text_runs_in_p(p_el, cover_info.major_code)
                    if any(m in cover_info.major_code for m in PLACEHOLDER_MARKERS):
                        _highlight_p_xml_yellow(p_el)
                    replaced_flags["major_code"] += 1

    missing_placeholders = [k for k, cnt in replaced_flags.items() if cnt == 0]
    if missing_placeholders:
        raise ValueError(
            f"Không tìm thấy chữ giữ chỗ bắt buộc trên bìa mẫu: {', '.join(missing_placeholders)}"
        )

    # Tính số dòng thừa của tên đề tài (mẫu dành cho 1 dòng ~42 ký tự cỡ 16 đậm) và bớt đoạn trống cân đối
    extra_title_lines = max(0, math.ceil(len(cover_info.title) / 42) - 1)
    if extra_title_lines > 0:
        c1_title_idx = next(
            (i for i, el in enumerate(cover1_els) if cover_info.title in "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))),
            0,
        )
        _trim_blank_gaps(cover1_els, c1_title_idx, extra_title_lines * 2)

        c2_title_idx = next(
            (i for i, el in enumerate(cover2_els) if cover_info.title in "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))),
            0,
        )
        # Bìa phụ còn có thêm dòng Ngành có thể xuống 2 dòng; bớt thêm 2 đoạn trống cho cân đối
        _trim_blank_gaps(cover2_els, c2_title_idx, extra_title_lines * 2 + 2)

    # Chèn bìa chính, ngắt trang, rồi bìa phụ trước sentinel_para
    cover_paragraphs: set[Any] = set()
    parent = sentinel_para._p.getparent()
    insert_idx = list(parent).index(sentinel_para._p)
    for el in cover1_els:
        if el.tag == qn("w:p"):
            cover_paragraphs.add(el)
        parent.insert(insert_idx, el)
        insert_idx += 1

    pb_p = parse_xml(f'<w:p {nsdecls("w")}><w:r><w:br w:type="page"/></w:r></w:p>')
    cover_paragraphs.add(pb_p)
    parent.insert(insert_idx, pb_p)
    insert_idx += 1

    for el in cover2_els:
        if el.tag == qn("w:p"):
            cover_paragraphs.add(el)
        parent.insert(insert_idx, el)
        insert_idx += 1

    parent.remove(sentinel_para._p)
    return cover_tables, cover_paragraphs


def _format_equation_paragraph(paragraph: Any, eq_label: str) -> None:
    """Định dạng phương trình OMML căn giữa và đánh số (x-y) ở lề phải."""
    p_el = paragraph._p
    omath_paras = p_el.findall(qn("m:oMathPara"))
    omaths: list[Any] = []
    for omp in omath_paras:
        for om in omp.findall(qn("m:oMath")):
            omaths.append(om)
        p_el.remove(omp)
    if not omaths:
        for om in p_el.findall(qn("m:oMath")):
            omaths.append(om)
            p_el.remove(om)

    for child in list(p_el):
        if child.tag != qn("w:pPr"):
            p_el.remove(child)

    paragraph.style = "Content"
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.tab_stops.clear_all()
    paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)

    r_tab1 = paragraph.add_run()
    r_tab1.add_tab()
    for om in omaths:
        p_el.append(om)
    r_tab2 = paragraph.add_run()
    r_tab2.add_tab()
    paragraph.add_run(f"({eq_label})")


def _build_insert_caption_paragraph(
    paragraph: Any,
    label: str,
    chapter_num: int,
    seq_num: int,
    title_text: str,
) -> None:
    """Dựng chú thích chuẩn Word Insert Caption: 'Bảng ' + STYLEREF 1 \\s + '.' + SEQ ... \\s 1 + ' Tên'."""
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.style = "Caption"
    paragraph.add_run(f"{label} ")
    _append_field_runs(paragraph, "STYLEREF 1 \\s", str(chapter_num))
    paragraph.add_run(".")
    _append_field_runs(paragraph, f"SEQ {label} \\* ARABIC \\s 1", str(seq_num))
    paragraph.add_run(f" {title_text}")


def _constrain_images(doc: Document, max_width_cm: float = MAX_IMAGE_WIDTH_CM) -> int:
    """Căn giữa ảnh, đặt keep_with_next để dính với chú thích và giới hạn chiều rộng <= 16 cm."""
    max_emu = int(Cm(max_width_cm))
    image_count = 0
    for para in doc.paragraphs:
        drawings = para._p.findall(".//" + qn("w:drawing"))
        if not drawings:
            continue
        # Bỏ qua ảnh logo trên bìa (đã đặt kích thước theo mẫu)
        is_logo = any(
            (dp.get("name", "").startswith("LogoTruong_"))
            for dp in para._p.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr")
        )
        if is_logo:
            continue
        image_count += len(drawings)
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.first_line_indent = Cm(0)
        para.paragraph_format.keep_with_next = True
        for drawing in drawings:
            for extent in drawing.findall(".//" + qn("wp:extent")):
                cx = int(extent.get("cx", "0"))
                cy = int(extent.get("cy", "0"))
                if cx > max_emu and cx > 0:
                    scale = max_emu / cx
                    extent.set("cx", str(max_emu))
                    extent.set("cy", str(int(cy * scale)))
            for ext in drawing.findall(".//" + qn("a:ext")):
                cx = int(ext.get("cx", "0"))
                cy = int(ext.get("cy", "0"))
                if cx > max_emu and cx > 0:
                    scale = max_emu / cx
                    ext.set("cx", str(max_emu))
                    ext.set("cy", str(int(cy * scale)))
    return image_count


def _insert_section_break_in_paragraph(paragraph: Any, *, landscape: bool = False) -> Any:
    """Biến đoạn thành ngắt section sang trang mới và trả về w:sectPr."""
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    p_pr = paragraph._p.get_or_add_pPr()
    for old in p_pr.findall(qn("w:sectPr")):
        p_pr.remove(old)
    if landscape:
        pg_sz = '<w:pgSz w:w="16839" w:h="11907" w:orient="landscape" w:code="9"/>'
    else:
        pg_sz = '<w:pgSz w:w="11907" w:h="16839" w:code="9"/>'
    sect_pr = parse_xml(
        f'<w:sectPr {nsdecls("w")}>'
        '<w:type w:val="nextPage"/>'
        f"{pg_sz}"
        '<w:pgMar w:top="1418" w:right="1134" w:bottom="1418" w:left="1701" '
        'w:header="283" w:footer="283" w:gutter="0"/>'
        "</w:sectPr>"
    )
    p_pr.append(sect_pr)
    return sect_pr


def _make_section_break_paragraph(*, landscape: bool = False) -> Any:
    """Tạo phần tử <w:p> mới chỉ chứa ngắt section sang trang mới."""
    if landscape:
        pg_sz = '<w:pgSz w:w="16839" w:h="11907" w:orient="landscape" w:code="9"/>'
    else:
        pg_sz = '<w:pgSz w:w="11907" w:h="16839" w:code="9"/>'
    return parse_xml(
        f'<w:p {nsdecls("w")}><w:pPr><w:sectPr>'
        '<w:type w:val="nextPage"/>'
        f"{pg_sz}"
        '<w:pgMar w:top="1418" w:right="1134" w:bottom="1418" w:left="1701" '
        'w:header="283" w:footer="283" w:gutter="0"/>'
        "</w:sectPr></w:pPr></w:p>"
    )


def _configure_section_page_numbering(
    section: Any,
    *,
    show_page_number: bool,
    num_fmt: str | None = None,
    start: int | None = None,
    landscape: bool = False,
) -> None:
    """Thiết lập khổ A4 (dọc hoặc ngang), lề và đánh số trang cho một section."""
    if landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Cm(29.7)
        section.page_height = Cm(21.0)
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)

    sect_pr = section._sectPr
    for old_pg in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(old_pg)
    if num_fmt is not None or start is not None:
        pg_num = OxmlElement("w:pgNumType")
        if num_fmt is not None:
            pg_num.set(qn("w:fmt"), num_fmt)
        if start is not None:
            pg_num.set(qn("w:start"), str(start))
        sect_pr.append(pg_num)

    footer = section.footer
    footer.is_linked_to_previous = False
    for p in list(footer.paragraphs):
        for child in list(p._p):
            if child.tag != qn("w:pPr"):
                p._p.remove(child)
    if show_page_number:
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _append_field_runs(p, "PAGE \\* MERGEFORMAT", "1")


def _find_preceding_table_caption(tbl_el: Any) -> tuple[Any | None, str]:
    """Tìm phần tử và nội dung dòng chú thích 'Bảng ...' ngay trước bảng (nếu có)."""
    prev = tbl_el.getprevious()
    while prev is not None:
        if prev.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in prev.findall(".//" + qn("w:t"))).strip()
            if txt:
                return prev, txt
        prev = prev.getprevious()
    return None, "(Bảng không có chú thích)"


def _next_element_is_table(para: Any) -> bool:
    """Kiểm tra phần tử liền sau đoạn hiện tại có phải là bảng <w:tbl> hay không."""
    nxt = para._p.getnext()
    while nxt is not None:
        if nxt.tag == qn("w:tbl"):
            return True
        if nxt.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in nxt.findall(".//" + qn("w:t"))).strip()
            if txt or nxt.findall(".//" + qn("w:drawing")):
                return False
        nxt = nxt.getnext()
    return False


def _prev_element_has_drawing(para: Any) -> bool:
    """Kiểm tra phần tử liền trước đoạn hiện tại có chứa ảnh <w:drawing> hay không."""
    prev = para._p.getprevious()
    while prev is not None:
        if prev.tag == qn("w:p"):
            if prev.findall(".//" + qn("w:drawing")):
                return True
            txt = "".join(t.text or "" for t in prev.findall(".//" + qn("w:t"))).strip()
            if txt:
                return False
        elif prev.tag == qn("w:tbl"):
            return False
        prev = prev.getprevious()
    return False


def _set_table_fixed_widths_cm(table: Any, widths_cm: list[float]) -> None:
    """Đặt độ rộng cố định từng cột cho bảng (cm) để tránh ngắt từ giữa chừng."""
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    total_dxa = sum(int(round(w * 567)) for w in widths_cm)

    for old in tbl_pr.findall(qn("w:tblW")):
        tbl_pr.remove(old)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(total_dxa))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)

    for old in tbl_pr.findall(qn("w:tblLayout")):
        tbl_pr.remove(old)
    tbl_layout = OxmlElement("w:tblLayout")
    tbl_layout.set(qn("w:type"), "fixed")
    tbl_pr.append(tbl_layout)

    old_grid = tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w in widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w * 567))))
        new_grid.append(gc)
    tbl_pr.addnext(new_grid)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            if idx < len(widths_cm):
                dxa = int(round(widths_cm[idx] * 567))
                tc_pr = cell._tc.get_or_add_tcPr()
                for old in tc_pr.findall(qn("w:tcW")):
                    tc_pr.remove(old)
                tc_w = OxmlElement("w:tcW")
                tc_w.set(qn("w:w"), str(dxa))
                tc_w.set(qn("w:type"), "dxa")
                tc_pr.append(tc_w)


def _style_tables_and_landscape(
    doc: Document,
    cover_tables: set[Any],
    meta: BuildMetadata,
) -> tuple[int, set[int]]:
    """Áp dụng style bảng không đậm, header đậm lặp lại, giữ liền bảng ngắn, và trang ngang PL1.1/PL2.1."""
    available_table_styles = {s.name for s in doc.styles if s.type == 3}
    table_style_name = "Table Grid" if "Table Grid" in available_table_styles else None

    content_table_count = 0
    landscape_targets: list[tuple[Any, Any, list[float], str]] = []

    for table in doc.tables:
        if table._tbl in cover_tables:
            continue
        content_table_count += 1

        if table_style_name is not None:
            table.style = table_style_name

        cap_el, caption_txt = _find_preceding_table_caption(table._tbl)
        n_cols = len(table.columns)
        n_rows = len(table.rows)
        is_wide = n_cols >= WIDE_TABLE_MIN_COLS
        cell_style = "Small" if is_wide else "Bang Noi Dung"

        # Kiểm tra bảng viết tắt (cột đầu là 'Viết tắt')
        first_cell_txt = table.rows[0].cells[0].text.strip() if n_rows > 0 and n_cols > 0 else ""
        is_abbrev_table = first_cell_txt == "Viết tắt"

        if is_wide:
            meta.small_tables.append(f"{caption_txt} ({n_cols} cột)")

        # Đặt độ rộng bảng mặc định 100% (trừ bảng trang ngang có độ rộng cố định riêng)
        matched_landscape_key = next(
            (k for k in LANDSCAPE_TABLE_WIDTHS_CM if caption_txt.startswith(k)),
            None,
        )
        if matched_landscape_key is not None and len(LANDSCAPE_TABLE_WIDTHS_CM[matched_landscape_key]) == n_cols:
            _set_table_fixed_widths_cm(table, LANDSCAPE_TABLE_WIDTHS_CM[matched_landscape_key])
            if cap_el is not None:
                landscape_targets.append(
                    (cap_el, table._tbl, LANDSCAPE_TABLE_WIDTHS_CM[matched_landscape_key], caption_txt)
                )
        else:
            table.autofit = True
            tbl_pr = table._tbl.tblPr
            for old in tbl_pr.findall(qn("w:tblW")):
                tbl_pr.remove(old)
            tbl_w = OxmlElement("w:tblW")
            tbl_w.set(qn("w:w"), "5000")
            tbl_w.set(qn("w:type"), "pct")
            tbl_pr.append(tbl_w)

        is_short = n_rows <= SHORT_TABLE_MAX_ROWS
        for r_idx, row in enumerate(table.rows):
            tr_pr = row._tr.get_or_add_trPr()
            if r_idx == 0:
                if tr_pr.find(qn("w:tblHeader")) is None:
                    tr_pr.append(OxmlElement("w:tblHeader"))
            if is_short and tr_pr.find(qn("w:cantSplit")) is None:
                tr_pr.append(OxmlElement("w:cantSplit"))

            for c_idx, cell in enumerate(row.cells):
                for para in cell.paragraphs:
                    para.style = cell_style
                    para.paragraph_format.first_line_indent = Cm(0)
                    if is_short and r_idx < n_rows - 1:
                        para.paragraph_format.keep_with_next = True
                    if r_idx == 0:
                        for run in para.runs:
                            run.bold = True
                    elif is_abbrev_table and c_idx == 0:
                        for run in para.runs:
                            run.bold = True

    # Chèn cặp section trang ngang cho từng bảng PL1.1 / PL2.1
    body = doc.element.body
    for cap_el, tbl_el, _widths, cap_txt in landscape_targets:
        parent = cap_el.getparent()
        cap_idx = list(parent).index(cap_el)
        # Kết thúc section dọc trước chú thích bảng
        parent.insert(cap_idx, _make_section_break_paragraph(landscape=False))
        # Kết thúc section ngang ngay sau bảng
        tbl_idx = list(parent).index(tbl_el)
        parent.insert(tbl_idx + 1, _make_section_break_paragraph(landscape=True))
        meta.landscape_tables.append(cap_txt)

    # Xác định chỉ số các section trang ngang (section có orient="landscape")
    landscape_section_indices: set[int] = set()
    for idx, sec in enumerate(doc.sections):
        pg_sz = sec._sectPr.find(qn("w:pgSz"))
        if pg_sz is not None and pg_sz.get(qn("w:orient")) == "landscape":
            landscape_section_indices.add(idx)

    return content_table_count, landscape_section_indices


def _ensure_template_numbering(doc: Document, template_path: Path) -> list[dict[str, str]]:
    """Khôi phục các định nghĩa w:num / w:abstractNum mà styles.xml tham chiếu từ mẫu trường."""
    styles_root = doc.styles.element
    referenced_num_ids: list[str] = []
    seen_refs: set[str] = set()
    for el in styles_root.findall(".//" + qn("w:numId")):
        val = el.get(qn("w:val"))
        if val and val != "0" and val not in seen_refs:
            seen_refs.add(val)
            referenced_num_ids.append(val)

    if not referenced_num_ids:
        return []

    numbering_root = doc.part.numbering_part.element
    existing_nums: dict[str, Any] = {
        n.get(qn("w:numId")): n for n in numbering_root.findall(qn("w:num"))
    }
    existing_abs: dict[str, Any] = {
        a.get(qn("w:abstractNumId")): a for a in numbering_root.findall(qn("w:abstractNum"))
    }

    missing_refs: list[str] = []
    for nid in referenced_num_ids:
        num_el = existing_nums.get(nid)
        if num_el is None:
            missing_refs.append(nid)
            continue
        ab_ref = num_el.find(qn("w:abstractNumId"))
        if ab_ref is None or ab_ref.get(qn("w:val")) not in existing_abs:
            missing_refs.append(nid)

    if not missing_refs:
        return []

    tmpl_doc = Document(str(template_path))
    tmpl_num_root = tmpl_doc.part.numbering_part.element
    tmpl_nums: dict[str, Any] = {
        n.get(qn("w:numId")): n for n in tmpl_num_root.findall(qn("w:num"))
    }
    tmpl_abs: dict[str, Any] = {
        a.get(qn("w:abstractNumId")): a for a in tmpl_num_root.findall(qn("w:abstractNum"))
    }

    used_abs_ids: set[int] = {int(k) for k in existing_abs if k.isdigit()}
    used_num_ids: set[int] = {int(k) for k in existing_nums if k.isdigit()}
    next_abs_id = max(used_abs_ids, default=-1) + 1
    next_num_id = max(used_num_ids, default=0) + 1

    restored: list[dict[str, str]] = []
    copied_abs_map: dict[str, str] = {}
    new_abs_elements: list[Any] = []
    new_num_elements: list[Any] = []

    for orig_nid in missing_refs:
        if orig_nid not in tmpl_nums:
            raise ValueError(
                f"Không tìm thấy numId={orig_nid} trong word/numbering.xml của tệp mẫu {template_path}."
            )
        tmpl_num = tmpl_nums[orig_nid]
        tmpl_ab_ref = tmpl_num.find(qn("w:abstractNumId"))
        if tmpl_ab_ref is None:
            raise ValueError(f"numId={orig_nid} trong mẫu không có w:abstractNumId.")
        orig_aid = tmpl_ab_ref.get(qn("w:val"))
        if orig_aid not in tmpl_abs:
            raise ValueError(
                f"Không tìm thấy abstractNumId={orig_aid} (từ numId={orig_nid}) trong mẫu."
            )

        if orig_aid not in copied_abs_map:
            new_aid = str(next_abs_id)
            next_abs_id += 1
            copied_abs_map[orig_aid] = new_aid
            ab_copy = copy.deepcopy(tmpl_abs[orig_aid])
            ab_copy.set(qn("w:abstractNumId"), new_aid)
            new_abs_elements.append(ab_copy)
        else:
            new_aid = copied_abs_map[orig_aid]

        if orig_nid in existing_nums:
            numbering_root.remove(existing_nums[orig_nid])
            target_nid = orig_nid
        elif orig_nid.isdigit() and int(orig_nid) not in used_num_ids:
            target_nid = orig_nid
            used_num_ids.add(int(orig_nid))
        else:
            target_nid = str(next_num_id)
            next_num_id += 1
            used_num_ids.add(int(target_nid))
            for el in styles_root.findall(".//" + qn("w:numId")):
                if el.get(qn("w:val")) == orig_nid:
                    el.set(qn("w:val"), target_nid)

        num_copy = copy.deepcopy(tmpl_num)
        num_copy.set(qn("w:numId"), target_nid)
        num_copy.find(qn("w:abstractNumId")).set(qn("w:val"), new_aid)
        new_num_elements.append(num_copy)
        restored.append(
            {
                "orig_numId": orig_nid,
                "new_numId": target_nid,
                "orig_abstractNumId": orig_aid,
                "new_abstractNumId": new_aid,
            }
        )

    first_num = numbering_root.find(qn("w:num"))
    if first_num is not None:
        insert_pos = list(numbering_root).index(first_num)
        for offset, ab_el in enumerate(new_abs_elements):
            numbering_root.insert(insert_pos + offset, ab_el)
    else:
        for ab_el in new_abs_elements:
            numbering_root.append(ab_el)

    for num_el in new_num_elements:
        numbering_root.append(num_el)

    return restored


def _format_cam_doan_signature(para: Any, role: str) -> None:
    """Định dạng khối ký tên Lời cam đoan bên phải giống mẫu trường."""
    para.style = "Content"
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.left_indent = Cm(8.5)
    para.paragraph_format.first_line_indent = Cm(0)
    para.paragraph_format.line_spacing = 1.15
    if role == "header":
        para.paragraph_format.space_before = Pt(12)
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.keep_with_next = True
        for r in para.runs:
            r.bold = True
    elif role == "sign":
        para.paragraph_format.space_before = Pt(0)
        para.paragraph_format.space_after = Pt(42)
        para.paragraph_format.keep_with_next = True
        for r in para.runs:
            r.italic = True
            r.font.size = Pt(11)
    elif role == "name":
        para.paragraph_format.space_before = Pt(0)
        para.paragraph_format.space_after = Pt(0)
        for r in para.runs:
            r.bold = True


def postprocess_docx(
    docx_path: Path,
    template_path: Path,
    cover_info: CoverInfo,
    meta: BuildMetadata,
) -> None:
    """Hậu xử lý tệp .docx sinh từ pandoc theo đúng quy định của mẫu trường."""
    doc = Document(str(docx_path))
    _set_update_fields(doc)
    _configure_custom_styles(doc)
    meta.numbering_restored = _ensure_template_numbering(doc, template_path)
    bullet_num_ids = _get_bullet_num_ids(doc)

    # Chèn bìa chính + bìa phụ nguyên mẫu tại sentinel trước khi duyệt đoạn
    cover_tables: set[Any] = set()
    cover_paragraphs: set[Any] = set()
    for para in list(doc.paragraphs):
        if para.text.strip() == SENTINEL_INSERT_COVERS:
            cover_tables, cover_paragraphs = _insert_template_covers(
                doc, para, template_path, cover_info
            )
            break

    current_chapter = 0
    current_h2 = 0
    current_h3 = 0
    eq_in_chapter = 0
    fig_in_chapter = 0
    tbl_in_chapter = 0
    in_unnumbered_chapter = True
    in_cam_doan = False
    in_bibliography = False
    just_entered_section = True

    heading_counts = {
        "Heading 1": 0,
        "Heading 2": 0,
        "Heading 3": 0,
        "Heading 1N": 0,
        "CoverB_headings": 0,
    }

    for para in list(doc.paragraphs):
        if para._p in cover_paragraphs:
            continue
        raw_text = para.text.strip()

        # 1. Xử lý các sentinel
        if raw_text == SENTINEL_PAGE_BREAK:
            _replace_paragraph_text(para, "")
            para.add_run().add_break()
            para.runs[-1]._r[-1].set(qn("w:type"), "page")
            continue

        if raw_text == SENTINEL_SECTION_FRONT:
            _insert_section_break_in_paragraph(para, landscape=False)
            just_entered_section = True
            continue

        if raw_text == SENTINEL_SECTION_BODY:
            _insert_section_break_in_paragraph(para, landscape=False)
            just_entered_section = True
            continue

        if raw_text == SENTINEL_TOC_MAIN:
            _replace_paragraph_text(para, "")
            para.style = "Content"
            _append_field_runs(
                para,
                MAIN_TOC_FIELD,
                "[Nhấn Ctrl+A rồi F9 trong Word để cập nhật Mục lục]",
            )
            continue

        if raw_text == SENTINEL_TOC_FIGURES:
            _replace_paragraph_text(para, "")
            para.style = "table of figures"
            _append_field_runs(
                para,
                'TOC \\h \\z \\c "Hình"',
                "[Nhấn Ctrl+A rồi F9 trong Word để cập nhật Danh mục các hình ảnh]",
            )
            continue

        if raw_text == SENTINEL_TOC_TABLES:
            _replace_paragraph_text(para, "")
            para.style = "table of figures"
            _append_field_runs(
                para,
                'TOC \\h \\z \\c "Bảng"',
                "[Nhấn Ctrl+A rồi F9 trong Word để cập nhật Danh mục bảng biểu]",
            )
            continue

        if raw_text.startswith(SENTINEL_COVER_PREFIX):
            end_marker = raw_text.index("]]")
            cover_style = raw_text[len(SENTINEL_COVER_PREFIX) : end_marker]
            cover_text = raw_text[end_marker + 2 :]
            _replace_paragraph_text(para, cover_text)
            para.style = cover_style
            if any(m in cover_text for m in PLACEHOLDER_MARKERS):
                _highlight_paragraph_yellow(para)
            continue

        # 2. Xử lý phương trình khối (OMML)
        if para._p.find(qn("m:oMathPara")) is not None:
            eq_in_chapter += 1
            eq_label = f"{current_chapter}-{eq_in_chapter}"
            _format_equation_paragraph(para, eq_label)
            meta.equation_numbers.append(eq_label)
            just_entered_section = False
            continue

        # 3. Xử lý tiêu đề Heading 1 / CoverB / Heading 1N / 2 / 3
        style_name = para.style.name if para.style is not None else ""
        if style_name == "Heading 1":
            upper_title = raw_text.upper()
            in_cam_doan = upper_title == "LỜI CAM ĐOAN"
            in_bibliography = upper_title == "TÀI LIỆU THAM KHẢO"
            if upper_title in COVERB_FRONT_TITLES:
                para.style = "CoverB"
                para.paragraph_format.page_break_before = not just_entered_section
                in_unnumbered_chapter = True
                heading_counts["CoverB_headings"] += 1
            elif upper_title in HEADING_1N_TITLES:
                para.style = "Heading 1N"
                para.paragraph_format.page_break_before = not just_entered_section
                in_unnumbered_chapter = True
                heading_counts["Heading 1N"] += 1
            else:
                match_ch = CHAPTER_PREFIX_RE.match(raw_text)
                current_chapter += 1
                current_h2 = 0
                current_h3 = 0
                eq_in_chapter = 0
                fig_in_chapter = 0
                tbl_in_chapter = 0
                in_unnumbered_chapter = False
                if match_ch:
                    md_num = int(match_ch.group(1))
                    title_only = match_ch.group(2).strip()
                    _replace_paragraph_text(para, title_only)
                    meta.heading_number_checks.append(
                        {
                            "level": "Heading 1",
                            "markdown_number": f"CHƯƠNG {md_num}",
                            "word_number": f"CHƯƠNG {current_chapter}",
                            "title": title_only,
                        }
                    )
                    if md_num != current_chapter:
                        raise ValueError(
                            f"Số chương không khớp khi dựng: Markdown ghi CHƯƠNG {md_num}, "
                            f"Word tự đánh số CHƯƠNG {current_chapter}."
                        )
                para.style = "Heading 1"
                para.paragraph_format.page_break_before = not just_entered_section
                heading_counts["Heading 1"] += 1
            just_entered_section = False
            continue

        if style_name == "Heading 2":
            match_h2 = H2_PREFIX_RE.match(raw_text)
            if match_h2 and not in_unnumbered_chapter:
                md_c, md_s = int(match_h2.group(1)), int(match_h2.group(2))
                title_only = match_h2.group(3).strip()
                current_h2 += 1
                current_h3 = 0
                _replace_paragraph_text(para, title_only)
                meta.heading_number_checks.append(
                    {
                        "level": "Heading 2",
                        "markdown_number": f"{md_c}.{md_s}",
                        "word_number": f"{current_chapter}.{current_h2}",
                        "title": title_only,
                    }
                )
                if (md_c, md_s) != (current_chapter, current_h2):
                    raise ValueError(
                        f"Số tiểu mục cấp 2 không khớp: Markdown ghi {md_c}.{md_s}, "
                        f"Word tự đánh số {current_chapter}.{current_h2}."
                    )
                para.style = "Heading 2"
            else:
                para.style = "Heading 2"
                _set_paragraph_num_id(para, 0)
            heading_counts["Heading 2"] += 1
            just_entered_section = False
            continue

        if style_name == "Heading 3":
            match_h3 = H3_PREFIX_RE.match(raw_text)
            if match_h3 and not in_unnumbered_chapter:
                md_c, md_s, md_t = (
                    int(match_h3.group(1)),
                    int(match_h3.group(2)),
                    int(match_h3.group(3)),
                )
                title_only = match_h3.group(4).strip()
                current_h3 += 1
                _replace_paragraph_text(para, title_only)
                meta.heading_number_checks.append(
                    {
                        "level": "Heading 3",
                        "markdown_number": f"{md_c}.{md_s}.{md_t}",
                        "word_number": f"{current_chapter}.{current_h2}.{current_h3}",
                        "title": title_only,
                    }
                )
                if (md_c, md_s, md_t) != (current_chapter, current_h2, current_h3):
                    raise ValueError(
                        f"Số tiểu mục cấp 3 không khớp: Markdown ghi {md_c}.{md_s}.{md_t}, "
                        f"Word tự đánh số {current_chapter}.{current_h2}.{current_h3}."
                    )
                para.style = "Heading 3"
            else:
                para.style = "Heading 3"
                _set_paragraph_num_id(para, 0)
            heading_counts["Heading 3"] += 1
            just_entered_section = False
            continue

        # 4. Chú thích bảng (đứng ngay trên bảng) và chú thích hình (đứng ngay dưới ảnh)
        if TABLE_CAPTION_RE.match(raw_text) and _next_element_is_table(para):
            m_ch_tbl = CHAPTER_TABLE_CAPTION_RE.match(raw_text)
            if m_ch_tbl:
                md_c, md_y, cap_title = int(m_ch_tbl.group(1)), int(m_ch_tbl.group(2)), m_ch_tbl.group(3).strip()
                tbl_in_chapter += 1
                if (md_c, md_y) != (current_chapter, tbl_in_chapter):
                    raise ValueError(
                        f"Số chú thích bảng không khớp: Markdown ghi Bảng {md_c}.{md_y}, "
                        f"nhưng chương hiện tại là {current_chapter} và bảng thứ {tbl_in_chapter}."
                    )
                _build_insert_caption_paragraph(para, "Bảng", md_c, md_y, cap_title)
            else:
                # Bảng phụ lục (Bảng PLx.y): chữ thường, style Caption, không có trường SEQ
                para.style = "Caption"
            para.paragraph_format.keep_with_next = True
            meta.table_captions.append(raw_text)
            just_entered_section = False
            continue

        m_fig = FIGURE_CAPTION_RE.match(raw_text)
        if m_fig and (
            style_name in ("Image Caption", "Caption", "Captioned Figure")
            or _prev_element_has_drawing(para)
        ):
            md_c, md_y, cap_title = int(m_fig.group(1)), int(m_fig.group(2)), m_fig.group(3).strip()
            fig_in_chapter += 1
            if (md_c, md_y) != (current_chapter, fig_in_chapter):
                raise ValueError(
                    f"Số chú thích hình không khớp: Markdown ghi Hình {md_c}.{md_y}, "
                    f"nhưng chương hiện tại là {current_chapter} và hình thứ {fig_in_chapter}."
                )
            _build_insert_caption_paragraph(para, "Hình", md_c, md_y, cap_title)
            meta.figure_captions.append(raw_text)
            just_entered_section = False
            continue

        # 5. Khối ký tên Lời cam đoan
        if in_cam_doan:
            if raw_text == "Tác giả ĐATN":
                _format_cam_doan_signature(para, "header")
                continue
            if raw_text == "(Chữ ký)":
                _format_cam_doan_signature(para, "sign")
                continue
            if raw_text.upper() == cover_info.author.upper():
                _format_cam_doan_signature(para, "name")
                continue

        # 6. Mục tài liệu tham khảo -> style Bibliography
        if in_bibliography and re.match(r"^\[\d+\]\s+", raw_text):
            para.style = "Bibliography"
            if any(m in raw_text for m in PLACEHOLDER_MARKERS):
                _highlight_paragraph_yellow(para)
            just_entered_section = False
            continue

        # 7. Danh sách gạch đầu dòng (Bullet) vs thân bài (Content)
        num_id = _get_paragraph_num_id(para)
        if num_id is not None and num_id in bullet_num_ids:
            para.style = "Bullet"
            _remove_paragraph_num_pr(para)
        elif style_name in ("Normal", "Body Text", "First Paragraph", "Compact", ""):
            if para._p.find(".//" + qn("w:drawing")) is None:
                para.style = "Content"

        if any(m in raw_text for m in PLACEHOLDER_MARKERS):
            _highlight_paragraph_yellow(para)

        if raw_text or para._p.find(".//" + qn("w:drawing")) is not None:
            just_entered_section = False

    # 8. Căn giữa, đặt keep_with_next và giới hạn chiều rộng ảnh <= 16 cm
    image_count = _constrain_images(doc, MAX_IMAGE_WIDTH_CM)

    # 9. Định dạng bảng và tạo section trang ngang cho PL1.1 / PL2.1
    content_table_count, landscape_indices = _style_tables_and_landscape(doc, cover_tables, meta)

    # 10. Cấu hình đánh số trang cho toàn bộ các section:
    #     section 0: không số; section 1: lowerRoman start=1; section 2: decimal start=1;
    #     section >= 3 (trang ngang PL1.1/PL2.1 và trang dọc sau đó): decimal nối tiếp.
    if len(doc.sections) < 3:
        raise ValueError(
            f"Kỳ vọng ít nhất 3 section (bìa, mở đầu, nội dung), nhưng tài liệu có {len(doc.sections)} section."
        )
    _configure_section_page_numbering(doc.sections[0], show_page_number=False, landscape=False)
    _configure_section_page_numbering(
        doc.sections[1], show_page_number=True, num_fmt="lowerRoman", start=1, landscape=False
    )
    _configure_section_page_numbering(
        doc.sections[2], show_page_number=True, num_fmt="decimal", start=1, landscape=False
    )
    for sec_idx in range(3, len(doc.sections)):
        _configure_section_page_numbering(
            doc.sections[sec_idx],
            show_page_number=True,
            num_fmt="decimal",
            start=None,
            landscape=(sec_idx in landscape_indices),
        )

    meta.counts = {
        "heading_1": heading_counts["Heading 1"],
        "heading_2": heading_counts["Heading 2"],
        "heading_3": heading_counts["Heading 3"],
        "heading_1n": heading_counts["Heading 1N"],
        "coverb_headings": heading_counts["CoverB_headings"],
        "figures": image_count,
        "figure_captions": len(meta.figure_captions),
        "table_captions": len(meta.table_captions),
        "tables": content_table_count,
        "equations": len(meta.equation_numbers),
        "cited_references": len(meta.cited_keys),
        "unused_references": len(meta.unused_keys),
        "citation_occurrences": meta.citation_occurrences,
        "placeholders": len(meta.placeholders),
    }

    doc.save(str(docx_path))


def render_build_report_markdown(report_data: dict[str, Any]) -> str:
    """Sinh báo cáo Markdown tóm tắt kết quả dựng .docx."""
    c = report_data["counts"]
    lines: list[str] = [
        "# Báo cáo dựng tệp báo cáo ĐATN (.docx)",
        "",
        f"- **Thư mục nguồn:** `{report_data['src_dir']}`",
        f"- **Mẫu trường:** `{report_data['template']}`",
        f"- **Tệp đầu ra:** `{report_data['out_docx']}`",
        f"- **Phiên bản pandoc:** `{report_data['pandoc_version']}`",
        "",
        "## Thống kê phần tử",
        "",
        "| Phần tử | Số lượng |",
        "|---|---:|",
        f"| Heading 1 (Chương) | {c['heading_1']} |",
        f"| Heading 2 | {c['heading_2']} |",
        f"| Heading 3 | {c['heading_3']} |",
        f"| Heading 1N (không đánh số) | {c['heading_1n']} |",
        f"| Tiêu đề mở đầu CoverB | {c['coverb_headings']} |",
        f"| Hình ảnh nhúng | {c['figures']} |",
        f"| Chú thích hình | {c['figure_captions']} |",
        f"| Chú thích bảng | {c['table_captions']} |",
        f"| Tổng số bảng nội dung | {c['tables']} |",
        f"| Phương trình khối (OMML) | {c['equations']} |",
        f"| Tài liệu tham khảo được trích | {c['cited_references']} |",
        f"| Lượt trích dẫn | {c['citation_occurrences']} |",
        f"| Chỗ chưa hoàn thiện (tô vàng) | {c['placeholders']} |",
        "",
        "## Khóa tài liệu tham khảo không được trích",
        "",
    ]
    if report_data["unused_keys"]:
        for key in report_data["unused_keys"]:
            lines.append(f"- `{key}`")
    else:
        lines.append("- Không có.")

    lines.extend(["", "## Các bảng dùng style `Small`", ""])
    if report_data["small_tables"]:
        for tbl in report_data["small_tables"]:
            lines.append(f"- {tbl}")
    else:
        lines.append("- Không có.")

    lines.extend(["", "## Các bảng đặt ở trang ngang (A4 landscape)", ""])
    if report_data.get("landscape_tables"):
        for tbl in report_data["landscape_tables"]:
            lines.append(f"- {tbl}")
    else:
        lines.append("- Không có.")

    lines.extend(["", "## Danh sách chỗ chưa hoàn thiện (tô nền vàng)", ""])
    if report_data["placeholders"]:
        lines.append("| Tệp | Dòng | Đoạn đầu (80 ký tự) |")
        lines.append("|---|---:|---|")
        for item in report_data["placeholders"]:
            preview = item["preview"].replace("|", "\\|")
            lines.append(f"| `{item['file']}` | {item['line']} | {preview} |")
    else:
        lines.append("- Không có.")

    lines.append("")
    return "\n".join(lines)


def build_report_docx(
    src_dir: Path,
    template_path: Path,
    out_docx: Path,
    report_json_path: Path | None = None,
    source_files: tuple[str, ...] = REPORT_FILES,
) -> dict[str, Any]:
    """Chạy toàn bộ quy trình dựng tệp .docx từ thư mục Markdown."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn Markdown: {src_dir}")
    if not template_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mẫu của trường: {template_path}")

    meta = BuildMetadata()

    raw_files: list[tuple[str, str]] = []
    for fname in source_files:
        fpath = src_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Thiếu tệp Markdown bắt buộc: {fpath}")
        raw_text = fpath.read_text(encoding="utf-8")
        meta.placeholders.extend(scan_placeholders(fname, raw_text))
        raw_files.append((fname, raw_text))

    bib_raw = next((txt for fn, txt in raw_files if fn == "90_tai_lieu_tham_khao.md"), None)
    if bib_raw is None:
        raise FileNotFoundError("Thiếu tệp 90_tai_lieu_tham_khao.md trong danh sách nguồn.")

    bib_keys_order, bib_map = parse_bibliography_table(bib_raw)

    cover_info: CoverInfo | None = None
    cleaned_files: list[tuple[str, str]] = []
    for fname, raw_text in raw_files:
        if fname == "00_phan_dau.md":
            front_md, cover_info = transform_front_matter(raw_text)
            cleaned_files.append((fname, front_md))
        elif fname == "90_tai_lieu_tham_khao.md":
            cleaned_files.append((fname, raw_text))
        else:
            cleaned_files.append((fname, strip_html_comments(raw_text)))

    if cover_info is None:
        raise FileNotFoundError("Thiếu tệp 00_phan_dau.md trong danh sách nguồn.")

    resolved_files, cited_order, unused_keys, occurrences = resolve_citations(
        cleaned_files, bib_keys_order, bib_map
    )
    meta.cited_keys = cited_order
    meta.unused_keys = unused_keys
    meta.citation_occurrences = occurrences

    bib_md = build_bibliography_markdown(cited_order, bib_map)

    combined_parts: list[str] = []
    for fname, text in resolved_files:
        if fname == "90_tai_lieu_tham_khao.md":
            combined_parts.append(bib_md)
        else:
            combined_parts.append(_normalize_display_math_spacing(text))
    combined_md = "\n\n".join(combined_parts)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        ref_doc_path = tmp_path / "reference.docx"
        create_reference_doc(template_path, ref_doc_path)

        md_tmp_path = tmp_path / "combined.md"
        md_tmp_path.write_text(combined_md, encoding="utf-8")

        pypandoc.convert_file(
            str(md_tmp_path),
            to="docx",
            format="markdown+tex_math_dollars+pipe_tables+strikeout+implicit_figures",
            outputfile=str(out_docx),
            extra_args=[
                f"--reference-doc={ref_doc_path}",
                f"--resource-path={src_dir.resolve()}",
            ],
        )

    postprocess_docx(out_docx, template_path, cover_info, meta)

    report_data: dict[str, Any] = {
        "src_dir": str(src_dir),
        "template": str(template_path),
        "out_docx": str(out_docx),
        "pandoc_version": pypandoc.get_pandoc_version(),
        "counts": meta.counts,
        "cited_keys": meta.cited_keys,
        "unused_keys": meta.unused_keys,
        "small_tables": meta.small_tables,
        "landscape_tables": meta.landscape_tables,
        "placeholders": meta.placeholders,
        "heading_number_checks": meta.heading_number_checks,
        "equation_numbers": meta.equation_numbers,
        "figure_captions": meta.figure_captions,
        "table_captions": meta.table_captions,
        "numbering_restored": meta.numbering_restored,
    }

    if report_json_path is not None:
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        report_json_path.write_text(
            json.dumps(report_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report_md_path = report_json_path.with_suffix(".md")
        report_md_path.write_text(
            render_build_report_markdown(report_data),
            encoding="utf-8",
        )

    return report_data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dựng tệp báo cáo ĐATN .docx từ bản thảo Markdown theo mẫu trường."
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Thư mục chứa 10 tệp Markdown bản thảo.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        required=True,
        help="Đường dẫn tệp mẫu .docx của trường.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Đường dẫn tệp .docx đầu ra.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Đường dẫn tệp báo cáo JSON (tệp .md cùng tên sẽ được sinh kèm).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_report_docx(
        src_dir=args.src,
        template_path=args.template,
        out_docx=args.out,
        report_json_path=args.report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
