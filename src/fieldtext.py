"""'Field-style' text from the public MaintNorm corpus (Bikaun, Hodkiewicz, Liu, W-NUT 2024; MIT licence).

build : python fieldtext.py <maintnorm/data> data/field_text.json
  * noise map   : normalised word -> observed real surface forms (abbreviations, misspellings, case)
  * distractors : real work-order texts about hydraulics, leaks, seals, engines, cranes, winches
                  (identifiers and sensitive tokens removed), used as mothership-equipment log noise
use   : FieldText(path).rewrite(text, rng) ; .distractor(rng)
Vehicle IDs and numbers are never altered by the lexical noise; vehicle IDs are written in
varying real-world styles (V3, v3, UUV-03, veh 3) by a separate, documented alias step.
"""
import collections, glob, json, os, re, sys

KEEP = re.compile(r"^(V\d+|MSG-\d+|\d+([.,]\d+)?|day|km)$", re.I)
TOPIC = re.compile(r"\b(leak|leaking|seal|seals|oil|hyd|hydraulic|water|crack|cracked|winch|crane|hose|engine|pump|o-ring|oring|corrosion|battery)\b", re.I)


def build(src, out):
    variants = collections.defaultdict(collections.Counter)
    texts = []
    for f in glob.glob(os.path.join(src, "*", "*.norm")):
        cur = []
        for line in open(f, encoding="utf-8", errors="ignore"):
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    texts.append(cur)
                cur = []
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            raw, norm = parts
            cur.append((raw, norm))
            if norm.startswith("<") or not raw.strip():
                continue
            if raw != norm and " " not in norm:
                variants[norm.lower()][raw] += 1
            elif raw == raw.upper() and raw != norm:
                variants[norm.lower()][raw] += 1
        if cur:
            texts.append(cur)
    nmap = {w: [(r, c) for r, c in cnt.most_common(8) if c >= 2] for w, cnt in variants.items()}
    nmap = {w: v for w, v in nmap.items() if v and len(w) > 1}
    upper_share = sum(1 for t in texts if all(r == r.upper() for r, n in t if r.isalpha())) / max(1, len(texts))
    distract = []
    for t in texts:
        toks = [r for r, n in t if n not in ("<id>", "<sensitive>")]
        s = " ".join(toks)
        if 3 <= len(toks) <= 14 and TOPIC.search(s) and not re.search(r"(\bv\s?\d+\b|#\s?\d|uuv|\bveh|\bday|\d\s?km)", s, re.I):
            distract.append(s)
    # real fault sentences (leak reports) and real routine sentences (no fault vocabulary), used as message bodies
    LEAK = re.compile(r"\b(leak|leaking|leaks|lkg|seeping|weeping|water ingress)\b", re.I)
    FAULT = re.compile(r"(leak|lkg|seep|weep|water|seal|crack|broke|damag|fail|fault|u/s|not work|inop|wear|worn|loose|missing|noise|hot|smok)", re.I)
    leak_real, benign_real = set(), set()
    for t in texts:
        toks = [r for r, n in t if n not in ("<id>", "<sensitive>")]
        if len(toks) != len(t) or not (3 <= len(toks) <= 10):
            continue
        s_ = " ".join(toks)
        if re.search(r"(\bv\s?\d+\b|#\s?\d|uuv|\bveh|\bday|\d\s?km)", s_, re.I):
            continue
        if LEAK.search(s_):
            leak_real.add(s_)
        elif not FAULT.search(s_) and re.search(r"\b(service|check|inspect|clean|grease|lube|routine|pm|fit|install|change|replace)\w*", s_, re.I):
            benign_real.add(s_)
    json.dump(dict(noise=nmap, upper_share=upper_share, distractors=sorted(set(distract)),
                   leak_real=sorted(leak_real), benign_real=sorted(benign_real),
                   n_texts=len(texts), source="MaintNorm (github.com/nlp-tlp/maintnorm), MIT licence"),
              open(out, "w"))
    print(f"{len(leak_real)} real leak sentences, {len(benign_real)} real routine sentences")
    print(f"{len(texts)} texts, {len(nmap)} noisy words, {len(set(distract))} distractors, upper-case share {upper_share:.2f}")


class FieldText:
    ALIASES = ["{v}", "{v}", "{l}", "UUV-0{n}", "UUV{n}", "veh {n}", "#{n}"]

    def __init__(self, path):
        d = json.load(open(path))
        self.noise, self.upper, self.distractors = d["noise"], d["upper_share"], d["distractors"]
        foreign = re.compile(r"(fuel|coolant|\bair|diesel|brake|exhaust|radiator|tyre|tire|turbo|injector|aircon|a/c|grease|lube|"
                             r"wheel|dump|bucket|boom|stick|swing|transmission|diff|steer|park|cab\b|tank|tap|reel|engine|eng\b|"
                             r"\d{3,}|[A-Z]{2}\d)", re.I)
        # real reports usable as a vehicle note: no machine codes and no parts that a UUV does not have
        self.leak_real = [x for x in d.get("leak_real", []) if not foreign.search(x)]
        self.benign_real = [x for x in d.get("benign_real", []) if not foreign.search(x)]

    def vid(self, m, rng):
        n = m.group(1)
        return rng.choice(self.ALIASES).format(v=f"V{n}", l=f"v{n}", n=n)

    def rewrite(self, text, rng, p=0.45):
        out = []
        for tok in re.findall(r"\S+", text):
            core = re.sub(r"[^\w\-]", "", tok)
            if re.fullmatch(r"V(\d+)", core):
                out.append(tok.replace(core, re.sub(r"V(\d+)", lambda m: self.vid(m, rng), core)))
                continue
            if KEEP.match(core) or not core:
                out.append(tok)
                continue
            vs = self.noise.get(core.lower())
            if vs and rng.random() < p:
                forms, w = zip(*vs)
                tot = sum(w)
                r = rng.random() * tot
                acc = 0
                for f_, w_ in zip(forms, w):
                    acc += w_
                    if r <= acc:
                        out.append(tok.replace(core, f_))
                        break
            else:
                out.append(tok)
        s = " ".join(out)
        s = re.sub(r"\bday (\d+)\b", lambda m: rng.choice(["day {0}", "day{0}", "D{0}", "d{0}", "Day {0}"]).format(m.group(1)), s)
        s = re.sub(r"(\d+) km\b", lambda m: rng.choice(["{0} km", "{0}km", "{0} KM", "{0}kms"]).format(m.group(1)), s)
        if rng.random() < self.upper:
            s = s.upper()
        if rng.random() < 0.3:
            s = s.rstrip(".")
        return s

    def real_note(self, vid, leak, rng):
        head = rng.choice(["Recovery crew", "Post-dive", "Workshop note", "Telemetry note", "Deck crew"])
        body = rng.choice(self.leak_real if leak else self.benign_real)
        return self.rewrite(f"{head} {vid}:", rng) + " " + body

    def distractor(self, rng):
        return rng.choice(self.distractors)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
