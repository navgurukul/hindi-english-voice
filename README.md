# NavGurukul's Hindi and English voice

A small [Piper](https://github.com/OHF-Voice/piper1-gpl) voice that reads Hindi, English and mixed sentences with an
Indian accent. These files are what the npm package
[`speech-to-speech`](https://github.com/navgurukul/stt-tts-lib) downloads for the voice `hi_IN-navgurukul-medium`.

| File in `v1/` | What it is |
| --- | --- |
| `….onnx` (32 MB) | The voice model, 22,050 Hz. Weights are stored as 16-bit numbers. |
| `….onnx.json` | Its Piper config. |
| `….sounds.bin` (1 MB) | The espeak-ng pronunciation data it was trained with, nine files in one: a 4-byte length, a JSON index, then the files. |

**Use its own pronunciation data.** Stock espeak-ng data gives other sounds than the ones the voice learned, for
example for ड़ and ढ़. `source/text_step.py` is the script that made the changes, from espeak-ng commit
`724808c5a83f9ef95fdd0db886ba7ba537ff224a`. It also has the text clean-up to run before speaking
(`text_step_rewrite`).

**Limits**

- An early version. A speech recogniser heard 98% of its words on 31 test lines written for it. On a wider set of 61
  lines, with numbers, signs and Hindi in English letters, it heard 93% of English words and 85% of Hindi words.
  People have not rated it yet.
- Write Hindi in Devanagari. Hindi in English letters is read as English.

**How it was made.** From a real person's voice, with their consent: about 39 seconds of recording, copied by
[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) into training clips, then trained with Piper from its public
`lj-med` checkpoint. Do not use it to pretend that a person said something they did not.

**Licence.** The pronunciation data and `source/` come from espeak-ng and are GPL-3.0-or-later. A licence for the
voice model has not been chosen yet; until then, please ask before using it outside NavGurukul's libraries.
