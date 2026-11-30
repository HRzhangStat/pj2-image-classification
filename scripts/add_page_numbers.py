#!/usr/bin/env python3
"""给报告的 docx 加页脚页码：封面不显示，正文从第 1 页开始。

用法：python3 scripts/add_page_numbers.py Project2-....docx
"""
from __future__ import annotations

import os
import re
import sys
import zipfile

FOOTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
<w:r><w:t xml:space="preserve">第 </w:t></w:r>
<w:r><w:fldChar w:fldCharType="begin"/></w:r>
<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
<w:r><w:fldChar w:fldCharType="separate"/></w:r>
<w:r><w:t>1</w:t></w:r>
<w:r><w:fldChar w:fldCharType="end"/></w:r>
<w:r><w:t xml:space="preserve"> 页</w:t></w:r>
</w:p></w:ftr>
"""
EMPTY_FOOTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p/></w:ftr>
"""
FOOTER_TYPE = ("application/vnd.openxmlformats-officedocument."
               "wordprocessingml.footer+xml")
REL_TYPE = ("http://schemas.openxmlformats.org/officeDocument/2006/"
            "relationships/footer")


def add_footer_references(xml: str) -> str:
    if "<w:footerReference" in xml:
        return xml
    refs = ('<w:footerReference w:type="default" r:id="rId9001"/>'
            '<w:footerReference w:type="first" r:id="rId9002"/>')
    xml = re.sub(r"(<w:sectPr\b[^>]*>)", r"\1" + refs, xml, count=1)
    # pgNumType 让封面为第 0 页，正文从 1 开始；titlePg 使封面使用空白页脚。
    return xml.replace("</w:sectPr>", '<w:pgNumType w:start="0"/><w:titlePg/></w:sectPr>', 1)


def fix(path: str) -> None:
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin:
        items = [(info, zin.read(info.filename)) for info in zin.infolist()]

    names = {info.filename for info, _ in items}
    if "word/footer1.xml" in names:
        print("  页码已存在，跳过")
        return

    out = []
    for info, data in items:
        name = info.filename
        if name == "[Content_Types].xml":
            xml = data.decode("utf-8")
            additions = (f'<Override PartName="/word/footer1.xml" ContentType="{FOOTER_TYPE}"/>'
                         f'<Override PartName="/word/footer2.xml" ContentType="{FOOTER_TYPE}"/>')
            xml = xml.replace("</Types>", additions + "</Types>")
            data = xml.encode("utf-8")
        elif name == "word/_rels/document.xml.rels":
            xml = data.decode("utf-8")
            additions = (f'<Relationship Type="{REL_TYPE}" Id="rId9001" Target="footer1.xml"/>'
                         f'<Relationship Type="{REL_TYPE}" Id="rId9002" Target="footer2.xml"/>')
            xml = xml.replace("</Relationships>", additions + "</Relationships>")
            data = xml.encode("utf-8")
        elif name == "word/document.xml":
            xml = add_footer_references(data.decode("utf-8"))
            data = xml.encode("utf-8")
        out.append((info, data))

    for name, content in (("word/footer1.xml", FOOTER), ("word/footer2.xml", EMPTY_FOOTER)):
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_DEFLATED
        out.append((info, content.encode("utf-8")))

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info, data in out:
            zout.writestr(info, data)
    os.replace(tmp, path)
    print("  已添加页脚页码")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    fix(sys.argv[1])
