"""Make Piper's text-to-sounds step fit Hindi with English in it. No change to Piper's model or training code.

  <root>/venv/bin/python text_step.py [root, default /content/train]      # after setup.sh, BEFORE the first fit.sh
  ... text_step.py <root> --no-english-r     # leave change 4 out (or set TEXT_STEP_ENGLISH_R=0)
  ... text_step.py <root> --check            # only say which text step the checkout has now
  ... text_step.py <root> --stock            # put stock Piper back

Fits the training kit's patch hook (python <patch> <root>): safe to run twice, exits 0 only when the change is in.

What it changes, and why (counts are of the 2,986 corpus lines, measured on the Mac on 23.12):

1. ड़ and ढ़. espeak-ng calls the flap `r.` and never gave it an IPA letter, so it came out as r and a dot, and Piper
   reads a dot as its full-stop mark: 610 lines had a full stop inside a word (726 times).
   Now it comes out as ɽ, which is already in Piper's table (id 91).         पहाड़  pəhˈaːr.  ->  pəhˈaːɽ
2. The small mark ʲ. Piper's espeak-ng (April 2026) writes it between an i-sound and a vowel (लिए lˈɪʲeː); the older
   espeak-ng inside sherpa-onnx 1.13.8, which the apps use, does not (lˈɪeː). 623 lines differed between training
   and phone for this reason alone. Now neither side writes it.
3. The Hindi full stop. `।` ended the sentence but left no end mark (1,851 lines); now it is read as ".".
   This one is plain text clean-up (text_step_rewrite below, put into Piper's phonemize_espeak.py), so THE APP MUST
   DO THE SAME CLEAN-UP before it calls sherpa-onnx. The rules are few; train/text_step_test.py has lines to test
   a port with.
4. English words keep the r that is in their spelling. The Hindi voice reads Latin words with British sounds, which
   drop r after a vowel (garden ɡˈɑːdən, teacher tˈiːtʃə). Now: ɡˈɑːɹdən, tˈiːtʃəɹ. The vowels stay British
   (class, hot, go are untouched). 850 lines change; they gain 1,399 r's. A bet, not a measured gain: see README.

How 1, 2 and 4 are done: the script edits espeak-ng's phoneme source (the copy the Piper build downloaded), compiles
it with the espeak-ng program the Piper build made, and puts the compiled files (phontab, phonindex, phondata,
intonations) into piper1-gpl/src/piper_tts/espeak-ng-data. Only the IPA letters of a few sounds change; no word
list and no spelling rule is touched. The stock files are kept in <root>/text_step_stock/.

THE PHONE MUST USE THE SAME FILES. The script writes <root>/text_step_ship/espeak-ng-data, the small folder
(about 1 MB) to ship next to the model in place of sherpa-onnx's own espeak-ng-data. With stock files on the
phone every ड़ would reach the model as "r" and a full stop. Keep that folder with the run's checkpoints.
Checked on the Mac: with this folder, the espeak-ng inside sherpa-onnx 1.13.8 writes the same letters as Piper
does in training, on all 2,986 corpus lines and on 24,000 English dictionary words.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

FILES = ["phontab", "phonindex", "phondata", "intonations"]
SHIP = FILES + ["hi_dict", "en_dict", "lang/inc/hi", "lang/gmw/en", "lang/gmw/en-US"]
CODE = "src/piper_tts/phonemize_espeak.py"

# ---------------------------------------------------------------------------------------------------------------
# Change 3: the text clean-up, put into Piper's phonemize_espeak.py as it stands here. The app ports these rules.
# ---------------------------------------------------------------------------------------------------------------
REWRITE = '''

def text_step_rewrite(text: str) -> str:
    """Text clean-up before espeak-ng (added by train/text_step.py). The app must do the same before sherpa-onnx."""
    text = text.replace("\\u0964", ".").replace("\\u0965", ".")  # the Hindi full stops, single and double
    text = re.sub(r"\\u2026|\\.{2,}", "\\u2026", text)  # three dots, typed either way ...
    text = re.sub(r"\\s*\\u2026\\s*$", ".", text)  # ... at the end: a full stop
    text = re.sub(r"\\s*\\u2026\\s*(?=[.?!,;:])", "", text)  # ... before another mark: nothing
    text = re.sub(r"\\s*\\u2026\\s*", ", ", text)  # ... anywhere else: a comma
    text = re.sub("[\\"\\u201c\\u201d\\u201e\\u00ab\\u00bb\\u2018()\\\\[\\\\]{}]", "", text)  # quote marks and brackets
    text = text.replace("\\u2019", "'")
    text = " ".join(text.split())
    if text and text[-1] not in ".?!":  # every line ends with an end mark, as every training line does
        text = text.rstrip(" ,;:-") + "."
    return text
'''
CODE_EDITS = [
    ("\n\nclass EspeakPhonemizer:\n", REWRITE + "\n\nclass EspeakPhonemizer:\n"),
    ("        espeakbridge.set_voice(voice)\n\n        all_phonemes: list[list[str]] = []\n",
     "        espeakbridge.set_voice(voice)\n        text = text_step_rewrite(text)  # train/text_step.py\n\n"
     "        all_phonemes: list[list[str]] = []\n"),
]

# ---------------------------------------------------------------------------------------------------------------
# Changes 1, 2 and 4: (file in espeak-ng's phsource, text that must be there exactly once, what replaces it,
# True if it is part of change 4)
# ---------------------------------------------------------------------------------------------------------------
R_LESS = "  IF nextPhW(r-) OR nextPhW(r) THEN\n    ipa {}\n  ENDIF\n"   # an r follows anyway: do not write two


def r_vowel(name, head, tail, ipa):
    """An English vowel that is spelled with an r: write the r, the way espeak-ng's American table does."""
    return ("ph_english", f"phoneme {name}\n{head}{tail}",
            f"phoneme {name}\n{head}  ipa {ipa}|ɹ\n{R_LESS.format(ipa)}{tail}", True)


EDITS = [
    ("phonemes",                                                                       # 1. the flap gets its letter
     "phoneme r.    //   retroflex\n  liquid rfx\n",
     "phoneme r.    //   retroflex\n  liquid rfx\n  ipa ɽ\n", False),
    ("phonemes",                                                                       # 2. ʲ is never written
     "  IF prevPh(#i) THEN\n    ipa NULL   // linking after i vowel, don't show in ipa\n  ENDIF\n",
     "  ipa NULL   // never shown: the espeak-ng inside sherpa-onnx does not show it\n", False),
    ("ph_english", "phoneme 3\n  CALL @\n  ipa ə\nendphoneme\n",                       # 4. teacher
     "phoneme 3\n  CALL @\n  ipa ə|ɹ\n" + R_LESS.format("ə") + "endphoneme\n", True),
    ("ph_english", "phoneme A@\n  vwl  starttype #a  endtype #a\n  ipa ɑː\n",          # car
     "phoneme A@\n  vwl  starttype #a  endtype #a\n  ipa ɑː|ɹ\n" + R_LESS.format("ɑː"), True),
    ("ph_english", "phoneme O@\n  vwl  starttype #o  endtype #o\n  ipa ɔː\n",          # for
     "phoneme O@\n  vwl  starttype #o  endtype #o\n  ipa ɔː|ɹ\n" + R_LESS.format("ɔː"), True),
    ("ph_english", "phoneme o@\n  vwl  starttype #o  endtype #o\n  ipa ɔː\n",          # more
     "phoneme o@\n  vwl  starttype #o  endtype #o\n  ipa ɔː|ɹ\n" + R_LESS.format("ɔː"), True),
    r_vowel("e@", "  vwl  starttype #e  endtype #@\n", "  length 230\n", "eə"),        # there
    r_vowel("i@3", "  vwl  starttype #i  endtype #@\n", "  length 250\n", "iə"),       # here
    r_vowel("U@", "  vwl  starttype #u  endtype #@\n", "  length 200\n", "ʊə"),        # sure
    ("ph_english",                                                                     # fire
     "phoneme aI3\n  vwl  starttype #a  endtype #@\n  length 280\n  ChangePhoneme(aI@)\nendphoneme\n",
     "phoneme aI3\n  vwl  starttype #a  endtype #@\n  ipa aɪə|ɹ\n" + R_LESS.format("aɪə") +
     "  length 280\n  IfNextVowelAppend(r-)\n  FMT(vwl_en/aI@)\nendphoneme\n", True),
]

# text; what stock Piper gives; with changes 1 to 3; with change 4 as well (None: the same as with 1 to 3)
TESTS = [
    ("पहाड़ पर चढ़ना थोड़ा कठिन है।",
     "pəhˈaːr. pˈʌɾ cˈʌr.hənˌaː tʰˈoːr.aː kˈʌʈʰɪn hɛː",
     "pəhˈaːɽ pˈʌɾ cˈʌɽhənˌaː tʰˈoːɽaː kˈʌʈʰɪn hɛː.", None),
    ("इसलिए हमें पानी पीना चाहिए।",
     "ˈɪslˌɪʲeː hˈʌmẽː pˈaːni pˈiːnaː cˈaːhɪʲˌeː",
     "ˈɪslˌɪeː hˈʌmẽː pˈaːni pˈiːnaː cˈaːhɪˌeː.", None),
    ("मुझे आज garden जाकर meditation करनी है।",
     "mˌʊɟʰeː ˈaːɟ ɡˈɑːdən ɟˈaːkəɾ mˌɛdɪtˈeɪʃən kˈʌɾnˌi hɛː",
     "mˌʊɟʰeː ˈaːɟ ɡˈɑːdən ɟˈaːkəɾ mˌɛdɪtˈeɪʃən kˈʌɾnˌi hɛː.",
     "mˌʊɟʰeː ˈaːɟ ɡˈɑːɹdən ɟˈaːkəɾ mˌɛdɪtˈeɪʃən kˈʌɾnˌi hɛː."),
    ("Your teacher is in the garden, near the car.",
     "jɔː tˈiːtʃəɹ ɪz ɪnðə ɡˈɑːdən, nˌiə ðə kˈɑː.",
     "jɔː tˈiːtʃəɹ ɪz ɪnðə ɡˈɑːdən, nˌiə ðə kˈɑː.",
     "jɔːɹ tˈiːtʃəɹ ɪz ɪnðə ɡˈɑːɹdən, nˌiəɹ ðə kˈɑːɹ."),
    ("During the story there was a fire.",
     "djˈʊəɹɪŋ ðə stˈɔːɹi ðeəwˌɒz ɐ fˈaɪə.",
     "djˈʊəɹɪŋ ðə stˈɔːɹi ðeəwˌɒz ɐ fˈaɪə.",
     "djˈʊəɹɪŋ ðə stˈɔːɹi ðeəɹwˌɒz ɐ fˈaɪəɹ."),
]
NAMES = {1: "stock", 2: "changed, British r", 3: "changed"}


def say(checkout, texts):
    """What the checkout's text step gives for each text now (a fresh process: espeak-ng keeps its tables loaded)."""
    code = ("import sys; from piper_tts.phonemize_espeak import EspeakPhonemizer; p = EspeakPhonemizer()\n"
            "for t in sys.argv[1:]: print(' || '.join(''.join(s) for s in p.phonemize('hi', t)))")
    python = checkout.parent / "venv/bin/python"          # the kit's venv; else the python running this script
    done = subprocess.run([str(python) if python.exists() else sys.executable, "-c", code, *texts],
                          capture_output=True, text=True, cwd=checkout / "src")
    if done.returncode:
        sys.exit("Piper's text step did not run (use the venv's python):\n" + done.stderr[-800:])
    return unicodedata.normalize("NFD", done.stdout).rstrip("\n").split("\n")


def check(checkout):
    """Which of NAMES the checkout's text step is now; stops if it is none of them."""
    got = say(checkout, [t[0] for t in TESTS])
    for col, name in NAMES.items():
        if got == [unicodedata.normalize("NFD", t[col] or t[2]) for t in TESTS]:
            return name
    for g, t in zip(got, TESTS):
        print(f"  {t[0]}\n    now      {g}\n    stock    {t[1]}\n    1 to 3   {t[2]}\n    1 to 4   {t[3] or t[2]}")
    sys.exit("The text step gives something this script does not know: another Piper or espeak-ng version?")


def one(pattern, where, what):
    found = sorted(where.glob(pattern))
    if len(found) != 1:
        sys.exit(f"{what}: expected one match for {where}/{pattern}, found {len(found)}. Run setup.sh first "
                 "(it builds espeak-ng inside piper1-gpl/_skbuild).")
    return found[0]


def build(checkout, stock, data, english_r):
    """Compile the changed sound tables from the stock ones and put them into `data`."""
    phsource = one("_skbuild/*/cmake-build/espeak_ng/src/espeak_ng_external/phsource", checkout, "espeak-ng source")
    espeak = one("_skbuild/*/cmake-build/espeak_ng-install/bin/espeak-ng", checkout, "espeak-ng program")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(phsource, tmp / "phsource")
        shutil.copytree(data, tmp / "espeak-ng-data")
        for f in FILES:
            shutil.copy2(stock / f, tmp / "espeak-ng-data" / f)
        for name, old, new, is_r in EDITS:
            if is_r and not english_r:
                continue
            path = tmp / "phsource" / name
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                sys.exit(f"The lines to change were not found exactly once in espeak-ng's {name}: "
                         f"Piper's espeak-ng differs from the pinned version.\n{old}")
            path.write_text(text.replace(old, new), encoding="utf-8")
        done = subprocess.run([str(espeak), f"--path={tmp}", f"--compile-phonemes={tmp / 'phsource'}"],
                              capture_output=True, text=True, cwd=tmp)
        if done.returncode or "0 errors" not in done.stdout + done.stderr:
            sys.exit("espeak-ng could not compile the changed sounds:\n" + (done.stdout + done.stderr)[-1500:])
        for f in FILES:
            shutil.copy2(tmp / "espeak-ng-data" / f, data / f)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if flags - {"--no-english-r", "--check", "--stock"} or len(flags) > 1 or len(args) > 1:
        sys.exit(__doc__)
    root = Path(args[0] if args else "/content/train").resolve()
    checkout, stock = root / "piper1-gpl", root / "text_step_stock"
    data, code = checkout / "src/piper_tts/espeak-ng-data", checkout / CODE
    if "--check" in flags:
        print("TEXT-STEP-CHECK:", check(checkout))
        return
    english_r = "--no-english-r" not in flags and os.environ.get("TEXT_STEP_ENGLISH_R", "1") != "0"

    if not all((stock / f).exists() for f in FILES + [code.name]):       # first run: keep the stock files
        if check(checkout) != "stock":
            sys.exit(f"The checkout is already changed and {stock} (the stock files) is not whole. "
                     "Start from a fresh setup.sh.")
        stock.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy2(data / f, stock / f)
        shutil.copy2(code, stock / code.name)

    if "--stock" in flags:
        for f in FILES:
            shutil.copy2(stock / f, data / f)
        shutil.copy2(stock / code.name, code)
        want = NAMES[1]
    else:
        text = (stock / code.name).read_text(encoding="utf-8")
        for old, new in CODE_EDITS:
            if text.count(old) != 1:
                sys.exit(f"The lines to change were not found exactly once in Piper's {CODE}: "
                         f"it differs from the pinned version.\n{old}")
            text = text.replace(old, new)
        code.write_text(text, encoding="utf-8")
        build(checkout, stock, data, english_r)
        want = NAMES[3 if english_r else 2]

    state = check(checkout)
    if state != want:
        sys.exit(f"After the change the text step is '{state}', not '{want}'.")
    ship = root / "text_step_ship"
    if ship.exists():
        shutil.rmtree(ship)
    if want != NAMES[1]:
        for f in SHIP:
            (ship / "espeak-ng-data" / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data / f, ship / "espeak-ng-data" / f)
    marks = " ".join(f"{f}={hashlib.sha256((data / f).read_bytes()).hexdigest()[:12]}" for f in FILES)
    print(f"TEXT-STEP-OK ({state}) {marks}")
    if want != NAMES[1]:
        print(f"ship with the model, and keep with the checkpoints: {ship / 'espeak-ng-data'}")


if __name__ == "__main__":
    main()
