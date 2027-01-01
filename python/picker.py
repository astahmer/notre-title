"""Picks one title among a model's beam titles with four cheap checks; plain Python, no model.

A candidate passes when (1) its language, where it can be told, is the message's, (2) it holds no
unknown piece (`⁇`) once each broken word is replaced by the matching word of the message, (3) it says
no word twice and (4) it fits in LIMIT characters, so it is not cut mid-word. The first passing
candidate wins; with none, the first candidate as before (cut at LIMIT).
"""
import re

LIMIT = 60
UNK = '⁇'
STOP = {  # only words that tell one language from the others: `de`, `a`, `en`, `in`, `e`, `o`, `la`, `un` are left out
    'en': 'the and of to for with is from not when how what why which it by at this that'.split(),
    'fr': 'le les des du et pour sur dans une est pas avec qui quand comment au aux ne ce'.split(),
    'de': 'der die das und für mit ist nicht ein eine den dem von auf wie im zu'.split(),
    'es': 'el los las y con una es del por cómo se al'.split(),
    'it': 'il gli per con una è non della di che come nel'.split(),
    'pt': 'os com em uma é não do da como no na'.split(),
    'nl': 'het een van op niet naar voor met dat bij te'.split(),
}
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)


def words(text):
    return WORD.findall(text.lower())


def scores(text):
    w = words(text)
    return {k: sum(x in v for x in w) for k, v in STOP.items()}


def lang(text):
    """The language with the most stop words, or None when no language leads."""
    s = scores(text)
    top = sorted(s.values(), reverse=True)
    if top[0] == 0 or top[0] == top[1]:
        return None
    return max(s, key=s.get)


def same_lang(title, message):
    """False only when the title clearly reads as another language than the message."""
    m = lang(message)
    if m is None:
        return True
    s = scores(title)
    best = max(s, key=s.get)
    return not (best != m and s[best] >= 2 and s[best] > s[m])


def repair(title, message):
    """Replaces each word holding `⁇` by the message word it matches, when exactly that word fits."""
    def fix(tok):
        if UNK not in tok:
            return tok
        parts = [re.escape(p) for p in tok.replace(' ', '').split(UNK)]
        pat = re.compile('^' + '.{1,2}'.join(parts) + '$', re.IGNORECASE)
        hits = {w for w in re.findall(r'\S+', message) if pat.match(w.strip('.,;:!?()"'))}
        hits = {w.strip('.,;:!?()"') for w in hits}
        if len(hits) != 1:
            return tok
        w = hits.pop()
        return w[:1].upper() + w[1:] if tok[:1].isupper() else w
    # the tokenizer writes `n ⁇ o` with spaces around the unknown piece: glue it to its word first
    glued = re.sub(r'(\S*)\s?' + UNK + r'\s?(\S*)', lambda g: g.group(1) + UNK + g.group(2), title)
    return ' '.join(fix(t) for t in glued.split())


def repeats(title):
    """True when a word of three letters or more, not a stop word, comes twice."""
    stop = {w for v in STOP.values() for w in v}
    seen = set()
    for w in words(title):
        if len(w) < 3 or w in stop:
            continue
        if w in seen:
            return True
        seen.add(w)
    return False


def checks(title, message):
    """The four checks, each True when passed, for a title already repaired."""
    return {
        'lang': same_lang(title, message),
        'known': UNK not in title,
        'no_repeat': not repeats(title),
        'whole': len(title) <= LIMIT,
    }


def pick(candidates, message):
    """The first candidate that passes every check, repaired; else the first one cut at LIMIT."""
    for c in candidates:
        t = repair(c.strip(), message)
        if all(checks(t, message).values()):
            return t, True
    return candidates[0].strip()[:LIMIT], False
