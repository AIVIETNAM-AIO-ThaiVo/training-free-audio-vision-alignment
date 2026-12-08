"""Port the hand-edited V3 draft into the newer SDF template (V5.1), in place.

Reads V3 (read-only) and fills the V5.1 template using its own paragraphs/tables/styles.
Never touches V3. Bank details (section 7.0) are intentionally left for the applicant.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fill_sdf_proposal import (add_text, clear_runs, set_ind, set_spacing, set_tabs, keep_next,  # noqa: E402
                               delete, tick, tick_plain, cell, field_line, table_keep_together,
                               clone_after)
from docx import Document  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402

D = Path('SDF Proposal')
V3 = D / 'Event Proposal_ICISN 2027_V3_Draft.docx'
TPL = D / '[To be filled by Applicant] SE_SDF_Activity Proposal_V5.1.DOCX'


def main():
    src = Document(str(V3))
    sp = src.paragraphs
    stext = [p.text.strip() for p in sp]

    def section(start, end):
        """Non-empty V3 paragraphs strictly between the heading starting with `start` and the one with `end`."""
        i = next(k for k, t in enumerate(stext) if t.startswith(start))
        j = next(k for k, t in enumerate(stext) if k > i and t.startswith(end))
        return [sp[k] for k in range(i + 1, j) if stext[k]]

    def lead_text(p):
        runs = p.runs
        if runs and runs[0].bold and ':' in p.text:
            head, tail = p.text.split(':', 1)
            return head.strip() + ': ', tail.strip()
        return None, p.text.strip()

    st = src.tables
    doc = Document(str(TPL))
    ps = list(doc.paragraphs)
    ts = doc.tables
    bullet_tmpl = ps[43]   # template's own bullet paragraph style (p1)
    body_tmpl = ps[17]

    def new_par(after, text, lead=None, bullet=False, size=12):
        p = clone_after(after, bullet_tmpl if bullet else body_tmpl)
        if bullet:
            set_ind(p, left=1080, hanging=360)
            set_tabs(p, [1080])
            set_spacing(p, after=3)
            add_text(p, '▪\t', size=size)
        else:
            set_ind(p, left=720)
            set_spacing(p, after=4)
            p.alignment = 3
        if lead:
            add_text(p, lead, size=size, bold=True)
        add_text(p, text, size=size)
        return p

    def fill_first(p, text, bullet=False, lead=None, size=12):
        """Turn an instruction paragraph into a content paragraph (keeps the paragraph itself)."""
        clear_runs(p)
        for e in p._p.pPr.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr') if p._p.pPr is not None else []:
            pass
        if bullet:
            set_ind(p, left=1080, hanging=360)
            set_tabs(p, [1080])
            set_spacing(p, after=3)
            add_text(p, '▪\t', size=size)
        else:
            set_ind(p, left=720)
            set_spacing(p, after=4)
            p.alignment = 3
        if lead:
            add_text(p, lead, size=size, bold=True)
        add_text(p, text, size=size)
        return p

    def fill_block(first, items, bullet=False, size=12):
        """items: list of (lead, text). Fill `first` with items[0], clone the rest after it."""
        cur = fill_first(first, items[0][1], bullet=bullet, lead=items[0][0], size=size)
        for lead, txt in items[1:]:
            cur = new_par(cur, txt, lead=lead, bullet=bullet, size=size)

    def lt_items(plist):
        return [lead_text(p) for p in plist]

    # ---- remove template instruction notes ----
    for i in (1, 6, 31, 32, 33, 45, 40, 106):
        delete(ps[i])

    # ---- 1.0 Applicant information ----
    v = [c.text.strip() for c in st[1].rows[1].cells]
    for c, val in zip(ts[1].rows[1].cells, v):
        cell(c, val, size=9)
    for c in ts[1].rows[2].cells:
        cell(c, 'N/A', size=9)

    # ---- 2.1 - 2.3 ----
    def v3_field(prefix):
        t = next(t for t in stext if t.startswith(prefix))
        return t.split(':', 1)[1].strip()
    field_line(ps[7], '2.1 Event name', v3_field('2.1 Event name'))
    field_line(ps[9], '2.2 Date', v3_field('2.2 Date'))
    field_line(ps[11], '2.3 Location', v3_field('2.3 Location'))
    for i in (8, 10, 12, 15, 18):
        delete(ps[i])

    # ---- 2.4 - 2.9 ----
    set_spacing(ps[13], before=6)
    fill_block(ps[14], [(None, p.text.strip()) for p in section('2.4', '2.5')])
    set_spacing(ps[16], before=6)
    fill_block(ps[17], [(None, p.text.strip()) for p in section('2.5', '2.6')])
    set_spacing(ps[19], before=6)
    fill_block(ps[20], lt_items(section('2.6', '2.7')), bullet=True)
    set_spacing(ps[22], before=6)
    fill_block(ps[23], [(None, p.text.strip()) for p in section('2.7', '2.8')])
    set_spacing(ps[25], before=6)
    fill_block(ps[26], [(None, p.text.strip()) for p in section('2.8', '2.9')])
    set_spacing(ps[28], before=6)
    fill_block(ps[29], lt_items(section('2.9', '3.0')), bullet=True, size=11)

    # ---- 3.0 Timeline ----
    for r in range(1, len(st[2].rows)):
        for c, val in zip(ts[2].rows[r].cells, [c.text.strip() for c in st[2].rows[r].cells]):
            cell(c, val, size=10)
    keep_next(ps[35])
    table_keep_together(ts[2])

    # ---- 4.0 Budget ----
    fund = next(t for t in stext if t.startswith('Fund requested')).split(':', 1)[1].strip()
    add_text(ps[37], ' ' + fund, bold=True)
    for p_ in (ps[36], ps[37], ps[38], ps[39]):
        keep_next(p_)
    t3, s4 = ts[3], st[4]
    # template columns: Expense | Description | Unit | Unit Price (VAT incl.) | (duplicate header, left empty) | Total
    for r in range(1, 5):
        vals = [c.text.strip() for c in s4.rows[r].cells]
        exp, desc, unit, price, total, quote = vals
        desc = f'{desc} (source: {quote})' if quote else desc
        row = t3.rows[r].cells
        for c, val in zip(row, [exp, desc, unit, price, '', total]):
            cell(c, val, size=10)
    for r in (8 - 2, 5):  # remove the two spare rows (indices 6 then 5)
        t3._tbl.remove(t3.rows[r]._tr)
    n = len(t3.rows)
    cell(t3.rows[n - 2].cells[5], fund.split(' ')[0], size=10, bold=True)
    table_keep_together(t3)

    # ---- 5.0 Safety ----
    intro = next(t for t in stext if t.startswith('ICISN 2027 is hosted'))
    clear_runs(ps[42])
    add_text(ps[42], intro)
    for p_ in (ps[43], ps[44]):
        delete(p_)
    safety = lt_items(section('Safety', 'Safety')) if False else None
    bl = [p for p in sp if p.runs and p.runs[0].bold and p.text.startswith(('Food safety', 'Safety of participant', 'International SOS'))]
    items = [lead_text(p) for p in bl]
    cur = new_par(ps[42], items[0][1], lead=items[0][0], bullet=True)
    for lead, txt in items[1:]:
        cur = new_par(cur, txt, lead=lead, bullet=True)

    # emergency contacts: template rows 1-2, then clone for ISOS and organizers
    t4, s5 = ts[4], st[5]
    def vals(r):
        return [c.text.replace('\xa0', ' ').strip() for c in s5.rows[r].cells]
    a, fam, isos, org = vals(1), vals(5), vals(2), vals(4)
    cell(t4.rows[1].cells[0], a[0], size=10)
    cell(t4.rows[1].cells[2], a[2], size=10)
    cell(t4.rows[2].cells[0], fam[0], size=10)
    cell(t4.rows[2].cells[2], fam[2], size=10)
    cell(t4.rows[2].cells[3], 'Personal emergency contact (parent / guardian).', size=10)
    for data in (isos, org):
        tr = copy.deepcopy(t4.rows[2]._tr)
        t4._tbl.append(tr)
        row = t4.rows[-1]
        for c, val in zip(row.cells, data):
            cell(c, val, size=10)
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for row in t4.rows:
        trPr = row._tr.get_or_add_trPr()
        for h in trPr.findall(qn('w:trHeight')):
            h.set(qn('w:hRule'), 'atLeast')
    cell(t4.rows[1].cells[1], 'Main Coordinator', size=10)
    cell(t4.rows[1].cells[3], 'For all logistics, information related to the trip/event.', size=10)
    cell(t4.rows[2].cells[1], 'Emergency Contact', size=10)
    table_keep_together(t4)
    keep_next(ps[41])

    # ---- 6.0 Checklist ----
    for i in (50, 51, 52, 53, 54, 55, 63, 68, 69, 70, 71):
        tick(ps[i])
        tick_plain(ps[i])
    add_text(ps[57], ' – N/A (external conference; no FUV venue or equipment booking)', size=11)

    # ---- 8.0 Technical equipment & facility: N/A ----
    clear_runs(ps[76])
    add_text(ps[76], 'N/A – ICISN 2027 is an external off-campus conference; no FUV equipment, facility or venue booking is needed.', size=11)
    tick(ps[88])
    tick_plain(ps[88])
    clear_runs(ps[103])
    add_text(ps[103], 'N/A', size=11)

    # ---- Signature ----
    name = next(t for t in stext if t.startswith('Name') and 'Vo Huynh' in t).split(':', 1)[1].strip()
    date = next(t for t in stext if t.startswith('Date') and any(ch.isdigit() for ch in t)).split(':', 1)[1].strip()
    add_text(ps[107], name)
    add_text(ps[108], date)

    from docx.oxml import OxmlElement as _OE
    from docx.oxml.ns import qn as _qn
    for t_ in (ts[2], ts[3], ts[4]):  # repeat header row if a table runs onto the next page
        trPr = t_.rows[0]._tr.get_or_add_trPr()
        if not trPr.findall(_qn('w:tblHeader')):
            trPr.append(_OE('w:tblHeader'))

    doc.save(str(TPL))
    print('Saved', TPL)


if __name__ == '__main__':
    main()
