"""Print the local HTML with WeasyPrint and verify media boxes, actual text and graphic resolution."""
from common import *
import subprocess
import shutil
import logging
from pypdf import PdfReader
import pdfplumber

def local_fontconfig():
    if sys.platform!="win32":
        return
    dist = ROOT/".local/pdf-tools/onedir/weasyprint/_internal"
    if dist.exists():
        os.environ["WEASYPRINT_DLL_DIRECTORIES"]=str(dist)
    font_dir = ROOT/".local/fonts"
    font_dir.mkdir(exist_ok=True,parents=True)
    cfg=font_dir/"fonts.conf"
    cfg.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">'
         '<fontconfig><dir>C:/Windows/Fonts</dir><cachedir>.local/fonts</cachedir></fontconfig>',encoding="utf8")
    os.environ["FONTCONFIG_FILE"]=str(cfg)
    os.environ["FONTCONFIG_PATH"]=str(font_dir)

def print_paper(html_path=None,final=True):
    local_fontconfig()
    from weasyprint import HTML
    html_path = html_path or PAPER/"research_writeup.html"
    pdf_path = html_path.with_suffix(".pdf")
    doc = HTML(filename=str(html_path),media_type="print").render()
    bounds = []
    for i,page in enumerate(doc.pages):
        box = page._page_box
        items = [b for b in box.descendants() if b.element_tag in ("header","h1","h2","h3","p","figcaption","table","img","div")]
        extent = max((b.position_y+b.height)*.75 for b in items)
        bounds.append(round((page.height-box.margin_bottom)*.75-extent,2))
    doc.write_pdf(str(pdf_path))
    reader = PdfReader(pdf_path)
    text = [p.extract_text() for p in reader.pages]
    dims = [(round(float(p.mediabox.width),2),round(float(p.mediabox.height),2)) for p in reader.pages]
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for i,p in enumerate(pdf.pages):
            fonts = sorted({c["fontname"].split("+")[-1] for c in p.chars})
            font_counts = pd.Series([round(c["size"],2) for c in p.chars]).value_counts().to_dict()
            x0,x1,y0,y1 = min(c["x0"] for c in p.chars),max(c["x1"] for c in p.chars),min(
                     c["top"] for c in p.chars),max(c["bottom"] for c in p.chars)
            dpi = [round(min(im["srcsize"][0]*72/im["width"],im["srcsize"][1]*72/im["height"]),1)
                   for im in p.images]
            tables.append(dict(page=i+1,unused_pt=bounds[i],fonts=fonts,font_counts=font_counts,
                  content_box_pt=[round(t,1) for t in (x0,y0,x1,y1)],images=len(p.images),image_dpi=dpi,
                  size_pt=dims[i],chars=len(text[i]),words=len(text[i].split())))
            print(i+1,"unused pt",bounds[i],"images",dpi,"words",len(text[i].split()),text[i][:80],flush=True)
    audit = {"pages":len(doc.pages),"bytes":pdf_path.stat().st_size,"layout":tables,"sha256":file_sha(pdf_path)}
    work = ROOT/"tmp/pdfs"
    work.mkdir(exist_ok=True,parents=True)
    save_json(work/"last_print.json",audit)
    (work/"last_print.txt").write_text("\n\n--- page ---\n\n".join(text),encoding="utf8")
    tools = list((ROOT/".local/pdf-tools").rglob("pdftoppm.exe"))
    exe = shutil.which("pdftoppm") or (str(tools[0]) if tools else None)
    prefix = "page" if final else "preview"
    if exe:
        result = subprocess.run([exe,"-png","-r","125",str(pdf_path.relative_to(ROOT)),
                        str((work/prefix).relative_to(ROOT))],capture_output=True,cwd=ROOT)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf8","replace"))
    else:
        import pypdfium2 as pdfium
        for i,p in enumerate(pdfium.PdfDocument(pdf_path)):
            p.render(scale=125/72).to_pil().save(work/f"{prefix}-{i+1}.png")
    if final:
        assert len(doc.pages)==len(reader.pages)==6 and pdf_path.stat().st_size<10_000_000
        assert min(bounds)>=-.5, "Content exceeds margins"
        assert all(abs(w-595.28)<.1 and abs(h-841.89)<.1 for w,h in dims)
        assert sum(r["images"] for r in tables)==5
        assert min(v for r in tables for v in r["image_dpi"])>=299
        assert all(r["content_box_pt"][0]>83 and r["content_box_pt"][2]<512 for r in tables)
        assert all(f"{i:02d} / 06" in q for i,q in enumerate(text,1))
        assert not any(w in "".join(text).lower() for w in ["undefined","placeholder","todo","{primary","nan%","�"])
        assert all(f"Figure {j}." in "".join(text) for j in range(1,6))
        save_json(OUT/"paper_audit.json",audit)
    return audit

if __name__=="__main__":
    print_paper()
