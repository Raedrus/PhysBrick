"""Read only a directly described base, including its material colour and mould."""
import re

COLOURS=r'(?:dark |light |bright |reddish |bluish )?(?:black|white|red|brown|tan|blue|green|grey|gray|yellow|orange|pink|purple)'
MOULDS=r'(?:plates?|baseplates?|tiles?|bricks?|wedges?|slopes?|beams?|wheels?)'
BASE=r'(?:baseplate|base plate|base|chassis|platform|foundation)'
ADJ=r'(?:flat|round|circular|studded|rectangular|square|large|small|wide|long|thick|thin|sloped|mounting|lower|central)'
phrase=rf'(?P<cols>{COLOURS}(?:\s+(?:and|or)\s+{COLOURS})?)\s+(?:(?:{ADJ}|[0-9]+x[0-9]+)\s+){{0,3}}'


def anchor(caption):
    s=caption.lower().replace('-',' ').replace('gray','grey')
    # Bind colour within a base noun phrase, never across a sentence.
    for pat in (rf'\b{phrase}(?:(?P<m>{MOULDS})\s+)?(?P<b>{BASE})\b',
                rf'\b{phrase}(?P<m>{MOULDS})\s+(?:(?:serves?|acts?|functions?)\s+as\s+(?:the |a )?|at (?:the |its )?)(?P<b>{BASE})\b',
                rf'\b(?P<b>{BASE})\s+(?:made (?:of|from)|formed (?:of|from)|built (?:of|from)|consisting of|of)\s+(?:a |an )?{phrase}(?P<m>{MOULDS})\b'):
        m=re.search(pat,s)
        if m:
            mould=(m['m'] or ('plate' if 'plate' in m['b'] else '')).rstrip('s')
            colours=[v.strip() for v in re.split(r'\s+(?:and|or)\s+',m['cols'])]
            return dict(colours=colours,mould=mould,phrase=m[0])
    return None


def matches(name,colour,rule):
    if not rule:return False
    colour=colour.lower().replace('bluish ','')
    valid=any(colour==c or (len(c.split())==1 and colour.endswith(' '+c)) for c in rule['colours'])
    mould=rule['mould']
    return valid and (not mould or re.search(r'\b'+mould+r'\b',name) or (mould=='plate' and 'baseplate' in name))
