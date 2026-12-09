"""Conservative import of reported catalog weights from BrickStore's public cache."""
from collections import defaultdict
import math
import xml.etree.ElementTree as ET


def parse_part_catalog(data):
    """Keep positive finite masses; reject conflicting canonical entries."""
    root=ET.fromstring(data)
    if root.tag!='CATALOG':
        raise ValueError('expected catalog XML')
    rows={};aliases=defaultdict(set);rejected=[]
    for element in root.findall('ITEM'):
        if element.findtext('ITEMTYPE')!='P':
            continue
        item_id=element.findtext('ITEMID','').strip().lower()
        try:
            weight=float(element.findtext('ITEMWEIGHT',''))
        except (ValueError,TypeError):
            weight=float('nan')
        if not item_id or not math.isfinite(weight) or weight<=0:
            rejected.append(item_id)
            continue
        row={'catalog_item_id':item_id,'mass_g':weight,'catalog_name':element.findtext('ITEMNAME','')}
        if item_id in rows and rows[item_id]!=row:
            raise ValueError('conflicting duplicate item: '+item_id)
        rows[item_id]=row
        for value in element.findtext('ALTITEMIDS','').split(','):
            alt=value.strip().lower()
            if alt:aliases[alt].add(item_id)
    return rows,dict(aliases),rejected


def match_mass(stem,rows,aliases):
    stem=stem.lower()
    if stem in rows:
        return {**rows[stem],'id_match':'EXACT_CASE_NORMALIZED'},None
    candidates=sorted(aliases.get(stem,set()))
    if len(candidates)==1:
        return {**rows[candidates[0]],'id_match':'EXPLICIT_ALTERNATE_ITEM_NUMBER_ON_SOURCE'},None
    return None,{'reason':'ambiguous_alternate_id' if candidates else 'no_positive_mass_match',
                 'candidate_catalog_ids':candidates}
