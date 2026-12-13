"""Kiểm thử cho scripts/build_report_docx.py."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn

from scripts.build_report_docx import (
    MAIN_TOC_FIELD,
    _ensure_template_numbering,
    build_report_docx,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DOCX = REPO_ROOT / "baocao" / "Huong-dan-trinh-bay-DATN-26-2-2020.docx"
SAMPLE_PNG = REPO_ROOT / "docs" / "figures" / "hinh_2_1_tien_xu_ly_am_thanh.png"


def _write_fake_report(src_dir: Path, *, include_missing_key: bool = False) -> None:
    """Tạo bộ 10 tệp Markdown nhỏ giả lập đầy đủ cấu trúc báo cáo."""
    files: dict[str, str] = {
        "00_phan_dau.md": (
            "<!-- BÌA CHÍNH -->\n\n"
            "BỘ GIÁO DỤC VÀ ĐÀO TẠO — BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG\n\n"
            "TRƯỜNG ĐẠI HỌC THỦY LỢI\n\n"
            "NGUYỄN NGỌC TÂN\n\n"
            "NGHIÊN CỨU PHÁT HIỆN TIẾNG NÓI GIẢ MẠO TIẾNG VIỆT\n\n"
            "ĐỒ ÁN TỐT NGHIỆP\n\n"
            "HÀ NỘI, NĂM 2027\n\n"
            "<!-- BÌA PHỤ -->\n\n"
            "BỘ GIÁO DỤC VÀ ĐÀO TẠO — BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG\n\n"
            "TRƯỜNG ĐẠI HỌC THỦY LỢI\n\n"
            "NGUYỄN NGỌC TÂN\n\n"
            "NGHIÊN CỨU PHÁT HIỆN TIẾNG NÓI GIẢ MẠO TIẾNG VIỆT\n\n"
            "Ngành: [CẦN ĐIỀN — tên ngành]\n\n"
            "Mã số: [CẦN ĐIỀN]\n\n"
            "NGƯỜI HƯỚNG DẪN: PGS.TS. Nguyễn Quang Hoan\n\n"
            "HÀ NỘI, NĂM 2027\n\n"
            "# LỜI CAM ĐOAN\n\n"
            "Nội dung lời cam đoan.\n\n"
            "Tác giả ĐATN\n\n"
            "(Chữ ký)\n\n"
            "NGUYỄN NGỌC TÂN\n\n"
            "# LỜI CẢM ƠN\n\n"
            "[NGƯỜI DÙNG VIẾT — lời cảm ơn.]\n\n"
            "# TÓM TẮT\n\n"
            "Tóm tắt ngắn gọn.\n\n"
            "# DANH MỤC CÁC TỪ VIẾT TẮT VÀ GIẢI THÍCH CÁC THUẬT NGỮ\n\n"
            "| Viết tắt | Giải thích |\n"
            "|---|---|\n"
            "| EER | Tỷ lệ lỗi bằng nhau |\n"
        ),
        "01_gioi_thieu.md": (
            "# CHƯƠNG 1 GIỚI THIỆU\n\n"
            "<!-- chú thích ẩn phải bị xóa -->\n\n"
            "## 1.1 Đặt vấn đề\n\n"
            "Đoạn mở đầu trích dẫn nhiều khóa [@beta; @alpha] và lặp lại [@beta].\n\n"
            "- Gạch đầu dòng thứ nhất.\n"
            "- Gạch đầu dòng thứ hai.\n\n"
            "### 1.1.1 Chi tiết nhỏ\n\n"
            "Phương trình thứ nhất của Chương 1:\n\n"
            "$$\n"
            "y = a x + b\n"
            "$$\n\n"
            "Phương trình thứ hai của Chương 1:\n\n"
            "$$\n"
            "z = x^2 + 1\n"
            "$$\n"
            + ("\nTrích khóa thiếu [@khong_ton_tai].\n" if include_missing_key else "")
        ),
        "02_co_so_ly_thuyet.md": (
            "# CHƯƠNG 2 CƠ SỞ LÝ THUYẾT\n\n"
            "## 2.1 Khái niệm\n\n"
            "Trích khóa thứ ba [@gamma].\n\n"
            "$$\n"
            "E = m c^2\n"
            "$$\n\n"
            "Bảng 2.1 Bảng thử nghiệm\n\n"
            "| Cột 1 | Cột 2 |\n"
            "|---|---:|\n"
            "| A | 1,25 |\n\n"
            f"![Hình 2.1 Hình minh họa]({SAMPLE_PNG.as_posix()})\n"
        ),
        "03_du_lieu_giao_thuc.md": "# CHƯƠNG 3 DỮ LIỆU\n\n## 3.1 Dữ liệu\n\nNội dung Chương 3.\n",
        "04_phuong_phap.md": "# CHƯƠNG 4 PHƯƠNG PHÁP\n\n## 4.1 Kiến trúc\n\nNội dung Chương 4.\n",
        "05_ket_qua.md": (
            "# CHƯƠNG 5 KẾT QUẢ\n\n"
            "## 5.1 Phép thử OOD\n\n"
            "[CHỜ DỮ LIỆU — chưa có dữ liệu OOD.]\n"
        ),
        "06_chuong_trinh_minh_hoa.md": "# CHƯƠNG 6 MINH HỌA\n\n## 6.1 Giao diện\n\nNội dung Chương 6.\n",
        "07_ket_luan.md": (
            "# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN\n\n"
            "## Kết quả đạt được\n\n"
            "Tóm tắt kết quả.\n"
        ),
        "90_tai_lieu_tham_khao.md": (
            "# TÀI LIỆU THAM KHẢO\n\n"
            "<!-- chú thích bảng TLTK -->\n\n"
            "| Khóa | Mục IEEE |\n"
            "|---|---|\n"
            "| alpha | A. Alpha, \"Paper A,\" *Conf. A*, 2020. |\n"
            "| beta | B. Beta, \"Paper B,\" *Conf. B*, 2021. (CẦN KIỂM) |\n"
            "| gamma | C. Gamma, \"Paper C,\" *Conf. C*, 2022. |\n"
            "| unused_ref | D. Unused, \"Never Cited,\" *Conf. D*, 2023. |\n"
        ),
        "95_phu_luc.md": (
            "# PHỤ LỤC\n\n"
            "## Phụ lục 1. Bảng bổ sung\n\n"
            "Bảng PL1.1 Bảng phụ lục rộng 11 cột\n\n"
            "| C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n"
            "| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |\n\n"
            "```text\n"
            "python -m app.cli sample.wav\n"
            "```\n"
        ),
    }
    for name, content in files.items():
        (src_dir / name).write_text(content, encoding="utf-8")


class TestBuildReportDocx(unittest.TestCase):
    def test_build_fake_report_covers_all_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "md"
            src_dir.mkdir()
            _write_fake_report(src_dir)

            out_docx = tmp / "out.docx"
            report_json = tmp / "report.json"

            report = build_report_docx(
                src_dir=src_dir,
                template_path=TEMPLATE_DOCX,
                out_docx=out_docx,
                report_json_path=report_json,
            )

            self.assertTrue(out_docx.is_file())
            self.assertTrue(report_json.is_file())
            self.assertTrue(report_json.with_suffix(".md").is_file())

            # 1. Thứ tự trích dẫn: beta=1, alpha=2, gamma=3; unused_ref bị loại
            self.assertEqual(report["cited_keys"], ["beta", "alpha", "gamma"])
            self.assertEqual(report["unused_keys"], ["unused_ref"])

            doc = Document(str(out_docx))
            full_text = "\n".join(p.text for p in doc.paragraphs)

            # Kiểm tra trích nhiều khóa trong một ngoặc [@beta; @alpha] -> [1], [2]
            self.assertIn("[1], [2]", full_text)
            self.assertIn("lặp lại [1]", full_text)
            self.assertIn("khóa thứ ba [3]", full_text)
            self.assertIn("[1] B. Beta", full_text)
            self.assertIn("[2] A. Alpha", full_text)
            self.assertIn("[3] C. Gamma", full_text)
            self.assertNotIn("Never Cited", full_text)

            # 2. Bỏ chú thích ẩn và không còn dấu [@ hay $$
            self.assertNotIn("<!--", full_text)
            self.assertNotIn("chú thích ẩn phải bị xóa", full_text)
            self.assertNotIn("[@", full_text)
            self.assertNotIn("$$", full_text)

            # 3. Style tiêu đề, thân bài, bullet, caption và không đánh số tiêu đề hai lần
            h1_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1"]
            h2_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 2"]
            h3_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 3"]
            h1n_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1N"]
            coverb_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "CoverB"]
            bullet_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Bullet"]
            caption_texts = [p.text.strip() for p in doc.paragraphs if p.style.name == "Caption"]

            self.assertEqual(h1_texts[0], "GIỚI THIỆU")
            self.assertNotIn("CHƯƠNG 1", h1_texts[0])
            self.assertIn("Đặt vấn đề", h2_texts)
            self.assertNotIn("1.1 Đặt vấn đề", h2_texts)
            self.assertIn("Chi tiết nhỏ", h3_texts)
            self.assertNotIn("1.1.1 Chi tiết nhỏ", h3_texts)
            for cb_title in ("LỜI CAM ĐOAN", "LỜI CẢM ƠN", "MỤC LỤC"):
                self.assertIn(cb_title, coverb_texts)
                self.assertNotIn(cb_title, h1n_texts)
            self.assertIn("TÓM TẮT", h1n_texts)
            self.assertIn("TÀI LIỆU THAM KHẢO", h1n_texts)
            self.assertIn("Gạch đầu dòng thứ nhất.", bullet_texts)
            self.assertTrue(any(t.startswith("Bảng 2.1") for t in caption_texts))
            self.assertTrue(any(t.startswith("Hình 2.1") for t in caption_texts))

            # Kiểm tra lệnh trường Mục lục đúng theo mẫu
            with zipfile.ZipFile(out_docx) as zf:
                doc_xml = zf.read("word/document.xml").decode("utf-8")
                self.assertIn(MAIN_TOC_FIELD, doc_xml)

                # Kiểm tra toàn vẹn numbering.xml & styles.xml
                w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                styles_root = ET.fromstring(zf.read("word/styles.xml"))
                doc_root = ET.fromstring(doc_xml)
                num_root = ET.fromstring(zf.read("word/numbering.xml"))

                abs_list = num_root.findall(w_ns + "abstractNum")
                num_list = num_root.findall(w_ns + "num")
                abs_ids = [a.attrib[w_ns + "abstractNumId"] for a in abs_list]
                self.assertEqual(len(abs_ids), len(set(abs_ids)), "Có w:abstractNumId trùng lặp")

                # Mọi w:abstractNum phải đứng trước mọi w:num
                seen_num = False
                for child in num_root:
                    if child.tag == w_ns + "num":
                        seen_num = True
                    elif child.tag == w_ns + "abstractNum":
                        self.assertFalse(seen_num, "w:abstractNum đứng sau w:num trong numbering.xml")

                num_to_abs = {
                    n.attrib[w_ns + "numId"]: n.find(w_ns + "abstractNumId").attrib[w_ns + "val"]
                    for n in num_list
                }
                abs_by_id = {a.attrib[w_ns + "abstractNumId"]: a for a in abs_list}

                for xml_root in (styles_root, doc_root):
                    for el in xml_root.findall(".//" + w_ns + "numId"):
                        val = el.attrib.get(w_ns + "val")
                        if val and val != "0":
                            self.assertIn(val, num_to_abs, f"numId={val} không tồn tại trong numbering.xml")
                            self.assertIn(
                                num_to_abs[val],
                                abs_by_id,
                                f"abstractNumId={num_to_abs[val]} không tồn tại trong numbering.xml",
                            )

                # Kiểm tra Heading 1 -> CHƯƠNG %1 / %1.%2 / %1.%2.%3 và Bullet -> bullet
                h1_style = next(
                    s for s in styles_root.findall(w_ns + "style") if s.attrib.get(w_ns + "styleId") == "Heading1"
                )
                h1_nid = h1_style.find(".//" + w_ns + "numId").attrib[w_ns + "val"]
                h1_abs = abs_by_id[num_to_abs[h1_nid]]
                lvl_texts = {
                    lv.attrib[w_ns + "ilvl"]: lv.find(w_ns + "lvlText").attrib[w_ns + "val"]
                    for lv in h1_abs.findall(w_ns + "lvl")
                }
                self.assertEqual(lvl_texts["0"], "CHƯƠNG %1")
                self.assertEqual(lvl_texts["1"], "%1.%2")
                self.assertEqual(lvl_texts["2"], "%1.%2.%3")

                bullet_style = next(
                    s for s in styles_root.findall(w_ns + "style") if s.attrib.get(w_ns + "styleId") == "Bullet"
                )
                bullet_nid = bullet_style.find(".//" + w_ns + "numId").attrib[w_ns + "val"]
                bullet_abs = abs_by_id[num_to_abs[bullet_nid]]
                lvl0 = next(lv for lv in bullet_abs.findall(w_ns + "lvl") if lv.attrib[w_ns + "ilvl"] == "0")
                self.assertEqual(lvl0.find(w_ns + "numFmt").attrib[w_ns + "val"], "bullet")

            # Kiểm tra heading 2 không đánh số dưới Heading 1N có numId=0
            ket_qua_p = next(p for p in doc.paragraphs if p.text.strip() == "Kết quả đạt được")
            num_id_el = ket_qua_p._p.find("./w:pPr/w:numPr/w:numId", ket_qua_p._p.nsmap)
            self.assertIsNotNone(num_id_el)
            self.assertEqual(num_id_el.get(qn("w:val")), "0")

            # 4. Phương trình thành OMML và đánh số (1-1), (1-2), (2-1)
            eq_paras = [
                p
                for p in doc.paragraphs
                if p._p.find(qn("m:oMath")) is not None and "(" in p.text
            ]
            self.assertEqual(len(eq_paras), 3)
            self.assertTrue(eq_paras[0].text.strip().endswith("(1-1)"))
            self.assertTrue(eq_paras[1].text.strip().endswith("(1-2)"))
            self.assertTrue(eq_paras[2].text.strip().endswith("(2-1)"))

            # 5. Ba section cơ bản + section trang ngang cho Bảng PL1.1 (tổng 5 section)
            self.assertEqual(len(doc.sections), 5)
            s0_pg = doc.sections[0]._sectPr.find(qn("w:pgNumType"))
            self.assertIsNone(s0_pg)
            self.assertNotIn("PAGE", "".join(doc.sections[0].footer._element.itertext()))

            s1_pg = doc.sections[1]._sectPr.find(qn("w:pgNumType"))
            self.assertIsNotNone(s1_pg)
            self.assertEqual(s1_pg.get(qn("w:fmt")), "lowerRoman")
            self.assertEqual(s1_pg.get(qn("w:start")), "1")
            self.assertIn("PAGE", "".join(doc.sections[1].footer._element.itertext()))

            s2_pg = doc.sections[2]._sectPr.find(qn("w:pgNumType"))
            self.assertIsNotNone(s2_pg)
            self.assertEqual(s2_pg.get(qn("w:fmt")), "decimal")
            self.assertEqual(s2_pg.get(qn("w:start")), "1")
            self.assertIn("PAGE", "".join(doc.sections[2].footer._element.itertext()))

            # Section 3 là trang ngang cho Bảng PL1.1, tiếp nối số trang decimal
            s3_sz = doc.sections[3]._sectPr.find(qn("w:pgSz"))
            self.assertEqual(s3_sz.get(qn("w:orient")), "landscape")
            self.assertGreater(int(s3_sz.get(qn("w:w"))), int(s3_sz.get(qn("w:h"))))
            s3_pg = doc.sections[3]._sectPr.find(qn("w:pgNumType"))
            self.assertEqual(s3_pg.get(qn("w:fmt")), "decimal")
            self.assertIsNone(s3_pg.get(qn("w:start")))

            # 6. Tô nền vàng chỗ chưa hoàn thiện (tìm cả trong bảng bìa và thân đoạn)
            all_p_elements = list(doc.element.body.iter(qn("w:p")))
            for marker in ("[CẦN ĐIỀN", "[NGƯỜI DÙNG VIẾT", "[CHỜ DỮ LIỆU", "(CẦN KIỂM)"):
                matching = [
                    p_el
                    for p_el in all_p_elements
                    if marker in "".join(t.text or "" for t in p_el.findall(".//" + qn("w:t")))
                ]
                self.assertTrue(matching, f"Không tìm thấy đoạn chứa {marker}")
                for p_el in matching:
                    self.assertIsNotNone(
                        p_el.find(".//" + qn("w:highlight")),
                        f"Đoạn chứa {marker} chưa được tô vàng",
                    )

            # 7. Kiểm tra các điểm trình bày REPORT-01C
            with zipfile.ZipFile(out_docx) as zf:
                doc_xml_str = zf.read("word/document.xml").decode("utf-8")
                styles_xml_str = zf.read("word/styles.xml").decode("utf-8")

                # 7a. Chú thích dùng Insert Caption (STYLEREF 1 \s + SEQ ... \s 1), không còn \h
                self.assertIn("STYLEREF 1 \\s", doc_xml_str)
                self.assertIn("SEQ Bảng \\* ARABIC \\s 1", doc_xml_str)
                self.assertIn("SEQ Hình \\* ARABIC \\s 1", doc_xml_str)
                self.assertNotIn("SEQ Bảng \\* ARABIC \\h", doc_xml_str)
                self.assertNotIn("SEQ Hình \\* ARABIC \\h", doc_xml_str)

                # 7b. Bìa chính có đúng 1 w:drawing (logo), bìa phụ có 0 w:drawing,
                #     dòng Bộ của bìa phụ có cùng cấu trúc bảng với bìa chính, không còn chữ mẫu
                self.assertIn("LogoTruong_", doc_xml_str)
                all_text_with_tables = "".join(
                    t.text or "" for t in doc.element.body.iter(qn("w:t"))
                )
                self.assertNotIn("Cỡ chữ", all_text_with_tables)
                self.assertNotIn("HỌ VÀ TÊN", all_text_with_tables)
                self.assertNotIn("họ và tên", all_text_with_tables)
                self.assertNotIn("202…", all_text_with_tables)

                body_children = list(doc.element.body)
                ministry_tbls = [
                    el
                    for el in body_children
                    if el.tag == qn("w:tbl")
                    and "BỘ GIÁO DỤC" in "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).upper()
                ]
                self.assertEqual(len(ministry_tbls), 2, "Phải có đúng 2 bảng tiêu ngữ Bộ cho bìa chính và bìa phụ")
                idx_c1 = body_children.index(ministry_tbls[0])
                idx_c2 = body_children.index(ministry_tbls[1])
                idx_task_sheet = next(
                    i
                    for i, el in enumerate(body_children)
                    if "[CHÈN BẢN QUÉT TỜ NHIỆM VỤ ĐỒ ÁN]" in "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))
                )
                c1_drawings = sum(len(el.findall(".//" + qn("w:drawing"))) for el in body_children[idx_c1:idx_c2])
                c2_drawings = sum(len(el.findall(".//" + qn("w:drawing"))) for el in body_children[idx_c2:idx_task_sheet])
                self.assertEqual(c1_drawings, 1, "Bìa chính phải có đúng 1 w:drawing (logo)")
                self.assertEqual(c2_drawings, 0, "Bìa phụ không được có w:drawing")
                # So cấu trúc bảng Bộ giữa bìa chính và bìa phụ (tblW, tblInd, tblGrid)
                self.assertEqual(
                    ET.tostring(ministry_tbls[0].find(qn("w:tblPr")), encoding="unicode"),
                    ET.tostring(ministry_tbls[1].find(qn("w:tblPr")), encoding="unicode"),
                )
                self.assertEqual(
                    ET.tostring(ministry_tbls[0].find(qn("w:tblGrid")), encoding="unicode"),
                    ET.tostring(ministry_tbls[1].find(qn("w:tblGrid")), encoding="unicode"),
                )

                # 7c. Style Source Code là Times New Roman
                self.assertIn("Times New Roman", styles_xml_str)

            # 7d. Ô bảng dữ liệu dùng Bang Noi Dung / Small (không đậm), dòng đầu đậm & tblHeader
            content_tables = [t for t in doc.tables if len(t.rows) >= 2 and t.rows[0].cells[0].text.strip() in ("Cột 1", "C1")]
            self.assertTrue(content_tables)
            for tbl in content_tables:
                hdr_tr_pr = tbl.rows[0]._tr.find(qn("w:trPr"))
                self.assertIsNotNone(hdr_tr_pr.find(qn("w:tblHeader")))
                self.assertTrue(all(r.bold for p in tbl.rows[0].cells[0].paragraphs for r in p.runs if r.text))
                data_p = tbl.rows[1].cells[0].paragraphs[0]
                self.assertIn(data_p.style.name, ("Bang Noi Dung", "Small"))
                self.assertFalse(bool(data_p.style.font.bold))

            # 7e. keepNext ở chú thích bảng và đoạn chứa ảnh nội dung
            cap_tbl_p = next(p for p in doc.paragraphs if p.text.strip().startswith("Bảng 2.1"))
            self.assertTrue(cap_tbl_p.paragraph_format.keep_with_next)
            img_paras = [
                p for p in doc.paragraphs
                if p._p.findall(".//" + qn("w:drawing"))
                and not any(
                    dp.get("name", "").startswith("LogoTruong_")
                    for dp in p._p.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr")
                )
            ]
            self.assertTrue(img_paras)
            self.assertTrue(all(p.paragraph_format.keep_with_next for p in img_paras))

            # 7f. Danh mục tài liệu tham khảo dùng style Bibliography
            bib_paras = [p for p in doc.paragraphs if p.text.strip().startswith("[1] B. Beta")]
            self.assertEqual(len(bib_paras), 1)
            self.assertEqual(bib_paras[0].style.name, "Bibliography")

            # 7g. Source Code dùng Times New Roman
            if "Source Code" in [s.name for s in doc.styles]:
                self.assertEqual(doc.styles["Source Code"].font.name, "Times New Roman")

            # 8. Kiểm tra file JSON báo cáo đọc được
            loaded_report = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_report["counts"]["equations"], 3)

    def test_ensure_template_numbering_restores_dropped_definitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "md"
            src_dir.mkdir()
            _write_fake_report(src_dir)
            out_docx = tmp / "out.docx"
            build_report_docx(
                src_dir=src_dir,
                template_path=TEMPLATE_DOCX,
                out_docx=out_docx,
            )

            # Giả lập tình huống pandoc làm mất numId 28 và 38 cùng abstractNum tương ứng
            doc = Document(str(out_docx))
            num_root = doc.part.numbering_part.element
            for el in list(num_root.findall(qn("w:num"))):
                if el.get(qn("w:numId")) in ("28", "38"):
                    num_root.remove(el)
            for el in list(num_root.findall(qn("w:abstractNum"))):
                if el.get(qn("w:abstractNumId")) in ("18", "20"):
                    num_root.remove(el)

            restored = _ensure_template_numbering(doc, TEMPLATE_DOCX)
            restored_orig_nids = {item["orig_numId"] for item in restored}
            self.assertEqual(restored_orig_nids, {"28", "38"})

            # Kiểm tra thứ tự schema, không trùng abstractNumId và đủ numId 28, 38
            abs_ids = [a.get(qn("w:abstractNumId")) for a in num_root.findall(qn("w:abstractNum"))]
            self.assertEqual(len(abs_ids), len(set(abs_ids)))
            seen_num = False
            for child in num_root:
                if child.tag == qn("w:num"):
                    seen_num = True
                elif child.tag == qn("w:abstractNum"):
                    self.assertFalse(seen_num)
            num_map = {
                n.get(qn("w:numId")): n.find(qn("w:abstractNumId")).get(qn("w:val"))
                for n in num_root.findall(qn("w:num"))
            }
            self.assertIn("28", num_map)
            self.assertIn("38", num_map)
            self.assertIn(num_map["28"], abs_ids)
            self.assertIn(num_map["38"], abs_ids)

    def test_caption_number_mismatch_raises_vietnamese_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "md"
            src_dir.mkdir()
            _write_fake_report(src_dir)
            ch2 = src_dir / "02_co_so_ly_thuyet.md"
            ch2.write_text(
                ch2.read_text(encoding="utf-8").replace("Bảng 2.1", "Bảng 2.9"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                build_report_docx(
                    src_dir=src_dir,
                    template_path=TEMPLATE_DOCX,
                    out_docx=tmp / "out.docx",
                )
            self.assertIn("Số chú thích bảng không khớp", str(ctx.exception))

    def test_missing_citation_key_raises_vietnamese_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "md"
            src_dir.mkdir()
            _write_fake_report(src_dir, include_missing_key=True)

            with self.assertRaises(ValueError) as ctx:
                build_report_docx(
                    src_dir=src_dir,
                    template_path=TEMPLATE_DOCX,
                    out_docx=tmp / "out.docx",
                )
            self.assertIn("Không tìm thấy khóa trích dẫn", str(ctx.exception))
            self.assertIn("khong_ton_tai", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
