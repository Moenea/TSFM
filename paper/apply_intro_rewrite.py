#!/usr/bin/env python3
"""Replace the Introduction paragraphs of manuscript.docx with the rewritten wording while keeping
every Zotero citation field (begin / instrText / separate / result / end) exactly as it is, in the
same order, so the Zotero plugin keeps managing citation numbers and the bibliography.
Runs that mix field characters with ordinary text (an artefact of an earlier run-merge) are
re-split into clean runs.

Usage: python apply_intro_rewrite.py <in.docx> <out.docx> [Introduction_rewrite_Oct03.json]
"""
import sys, json, re, zipfile, copy
from pathlib import Path
from lxml import etree
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
XMLNS = '{http://www.w3.org/XML/1998/namespace}'
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rew = json.load(open(sys.argv[3] if len(sys.argv) > 3 else Path(__file__).with_name('Introduction_rewrite_Oct03.json')))
xml = zipfile.ZipFile(src).read('word/document.xml')
root = etree.fromstring(xml); body = root.find(W + 'body')
paras = [p for p in body.iter(W + 'p')]
def ptext(p): return ''.join(t.text or '' for t in p.iter(W + 't'))

def tokens(p):
    """Flatten runs into (kind, element, rPr) tokens in document order."""
    out = []
    for ch in list(p):
        if ch.tag == W + 'pPr': continue
        if ch.tag != W + 'r':                      # fldSimple / hyperlink / bookmarks etc. kept verbatim
            out.append(('other', ch, None)); continue
        rpr = ch.find(W + 'rPr')
        for c in ch:
            if c.tag == W + 'rPr': continue
            if c.tag == W + 'fldChar': out.append(('fld:' + c.get(W + 'fldCharType'), c, rpr))
            elif c.tag == W + 'instrText': out.append(('instr', c, rpr))
            elif c.tag == W + 't': out.append(('t', c, rpr))
            elif c.tag == W + 'lastRenderedPageBreak': continue
            else: out.append(('rchild', c, rpr))
    return out

def rebuild(p, new_text):
    toks = tokens(p)
    # group into outside-text segments and field groups (nesting-aware)
    groups, depth, buf, seg = [], 0, [], ''
    for kind, el, rpr in toks:
        if kind == 'fld:begin':
            if depth == 0: groups.append(('text', seg)); seg = ''
            depth += 1; buf.append((kind, el, rpr)); continue
        if depth > 0:
            buf.append((kind, el, rpr))
            if kind == 'fld:end':
                depth -= 1
                if depth == 0: groups.append(('field', buf)); buf = []
            continue
        if kind == 't': seg += el.text or ''
        elif kind == 'other': groups.append(('text', seg)); seg = ''; groups.append(('other', el))
    groups.append(('text', seg))
    assert depth == 0, 'unbalanced field'
    fields = [g for g in groups if g[0] == 'field']
    cites = []
    for _, fb in fields:
        instr = ''.join((el.text or '') for k, el, _ in fb if k == 'instr')
        m = re.search(r'"plainCitation":"([^"]+)"', instr); cites.append(m.group(1) if m else None)
    # the field result text (between separate and end) may itself start with a space
    results = [''.join((el.text or '') for k, el, _ in fb if k == 't') for _, fb in fields]
    segs, rest = [], new_text
    for c, res in zip(cites, results):
        k = rest.find(c); assert k >= 0, f'citation {c} not found in the new text'
        seg = rest[:k]
        if res.startswith(' ') and seg.endswith(' '): seg = seg.rstrip(' ')
        segs.append(seg); rest = rest[k + len(c):]
    segs.append(rest)
    base_rpr = next((rpr for k, el, rpr in toks if k == 't' and rpr is not None), None)
    for ch in list(p):
        if ch.tag != W + 'pPr': p.remove(ch)
    def add_text(s, rpr=None):
        if not s: return
        r = etree.SubElement(p, W + 'r'); rp = rpr if rpr is not None else base_rpr
        if rp is not None: r.append(copy.deepcopy(rp))
        t = etree.SubElement(r, W + 't'); t.text = s; t.set(XMLNS + 'space', 'preserve')
    i = 0
    for g in groups:
        if g[0] == 'other': p.append(g[1])
        elif g[0] == 'field':
            add_text(segs[i]); i += 1
            for kind, el, rpr in g[1]:            # one clean run per field token, original rPr kept
                r = etree.SubElement(p, W + 'r')
                if rpr is not None: r.append(copy.deepcopy(rpr))
                r.append(el)
    add_text(segs[i])
    return cites

n_before = xml.count(b'ZOTERO_ITEM'); n_rep = 0
for old, new in zip(rew['old'], rew['new']):
    if old == new: continue
    p = next(q for q in paras if ptext(q) == old)
    cites = rebuild(p, new); n_rep += 1
    assert ptext(p).replace('  ', ' ') == new, 'text mismatch after rebuild'
    print(f'replaced "{old[:38]}..." keeping {len(cites)} Zotero fields {cites}')
out = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
assert out.count(b'ZOTERO_ITEM') == n_before, 'lost a Zotero field'
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zo:
    for item in zi.infolist():
        zo.writestr(item, out if item.filename == 'word/document.xml' else zi.read(item.filename))
print(f'written {dst} | paragraphs replaced: {n_rep} | Zotero citation fields: {out.count(b"ZOTERO_ITEM")} (unchanged)')
