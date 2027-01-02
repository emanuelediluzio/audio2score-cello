# Audio2Score

Drop in a recording and get a part you can read, hear and download: for cello, violin, flute, guitar or piano.

![Solo cello score of Ode to Joy, with the note being played highlighted on the page and on the cello strings](docs/img/solo.png)

- **Cello** (default), **violin**, **flute**, **guitar**: the main melody of the piece, in the instrument's range and clef.
- **Piano**: the melody in the right hand; in the left, the bass and chords that were heard under it, within the reach of one hand.
- **String quartet**: the melody goes to the violins and the cello plays its own part.

Every note comes from the recording, sometimes moved by an octave to fit the instrument. Nothing is made up to fill the page.

## The app

It runs on your own computer: recordings are never uploaded anywhere.

| Drop in a song | Watch it work |
|---|---|
| ![Start screen: the strings of the chosen instrument, a button to choose a recording and the list of instruments](docs/img/start.png) | ![Progress screen: each string is one step](docs/img/working.png) |

Each string is one step of the work. Once the score is ready, the top of the page shows how to play each note while the music runs: where to stop the string, which fret, which keys. For the flute, the notes run past on a stave.

| Piano | Guitar |
|---|---|
| ![Piano score of Ode to Joy on two staves, with the keys being played lit up](docs/img/piano.png) | ![Guitar part of Ode to Joy, with the fret of the current note marked](docs/img/guitar.png) |

![String quartet score with full score and cello part tabs](docs/img/quartet.png)

- Slide between **Recording** and **Score** to compare them by ear, in sync.
- Click a note to hear the recording from there. Space plays and pauses, the arrows jump 5 seconds.
- Download **PDF**, **MusicXML** (to edit in MuseScore, Sibelius, Dorico or Finale) and **MIDI**.

<p><img src="docs/img/phone_start.png" width="260" alt="Start screen in a narrow window"> <img src="docs/img/phone_score.png" width="260" alt="Score in a narrow window"></p>

## Install

You need a Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/) and about 6 GB of free disk space.

```bash
brew install portaudio ffmpeg
git clone https://github.com/emanuelediluzio/audio2score-cello
cd audio2score-cello
bash setup.sh                  # Python environment and model weights (about 2.7 GB)
uv tool install muscriptor     # tested with 0.4.0
uvx hf auth login              # MuScriptor's weights need a free Hugging Face account
./start.command                # opens http://localhost:7860
```

Before the first score, accept the licence of [muscriptor-medium](https://huggingface.co/MuScriptor/muscriptor-medium) on Hugging Face: its weights (CC BY-NC 4.0) are downloaded the first time they are used.

After that, double-click `start.command` in Finder. Install [MuseScore 4](https://musescore.org) too if you want PDFs and real string sounds.

No recording at hand? Press **Try it with Ode to Joy**.

## Command line

```bash
export PYTHONPATH=.
.venv/bin/python -m a2s.score song.mp3 --out out/song --title "My song"                     # cello
.venv/bin/python -m a2s.score song.mp3 --out out/song --title "My song" --for piano         # or violin, flute, guitar
.venv/bin/python -m a2s.score song.mp3 --out out/song --title "My song" --ensemble --instruments violin,viola,cello
```

Tell it which instruments are playing whenever you can: it makes a big difference (see below). `--meter 5` sets the beats per bar if you know them.

## Teach it your instrument

If it mishears an instrument or a style you care about, train it on your own recordings. Put in one folder the audio files and, with the same names, the melody of each as a MIDI file (or a JSON list of `[start, end, midi pitch]` in seconds), then:

```bash
.venv/bin/python -m a2s.finetune oboe my_recordings/
.venv/bin/python -m a2s.score song.mp3 --out out/song --tuned models/oboe.safetensors
```

It runs on your Mac: training takes about a quarter of an hour. Only a small part of the network is trained, starting from the one the app uses. One recording in five is kept aside, and at the end you see how the model did on those before and after: if it did not improve, don't use it. In our tests three minutes of guitar or flute music took a model that had never been trained on them from 82% of the notes to about 85% ([`results/finetune.txt`](results/finetune.txt)). The MIDI must be in time with the audio, to within a few hundredths of a second.

## How it works

```mermaid
flowchart TD
    A[Recording] --> B["Melody<br/>SheetSage2 adapted to orchestra and instruments,<br/>hears seven transpositions"]
    A --> K["Beats and barlines<br/>SheetSage2 beat head"]
    A --> C["Every note<br/>MuScriptor"]
    C --> D["Ghost bass filter<br/>drops low notes with no energy of their own"]
    B --> E["Completion<br/>octaves, gaps, repeated notes"]
    D --> E
    E --> F["Rhythm<br/>notes placed on the beats that are heard"]
    K --> F
    F --> G["Solo part<br/>cello, violin, flute, guitar or piano"]
    F --> H["Four parts<br/>melody, two inner voices, bass"]
    D --> G
    D --> H
    H --> I[Quartet score and cello part]
```

Neural networks listen for the melody, the beats and all the other notes. The steps after them are plain algorithms you can read in `a2s/`: `ghost.py`, `complete.py`, `beats.py`, `notate.py`, `voices.py`, `instruments.py`, `score.py`.

## How good is it?

**Melody of an orchestra**, on the 64 symphonic excerpts of [ORCHSET](https://zenodo.org/records/1289786). Share of melody frames with the right pitch. Whole compositions are held out: no model is tested on a piece it was trained on.

| Model | Right pitch | Right note, any octave |
|---|---|---|
| Deep Salience (2017) | 55.1% | 73.4% |
| source-filter + C-RNN (2018) | 64.5% | 79.3% |
| best earlier figure we found (method of Durrieu et al., as reported by Bosch et al., ISMIR 2016) | 68% | 80% |
| highest note heard by MuScriptor | 61.5% | 78.9% |
| SheetSage2-Refined melody head, as released | 71.3% | 89.8% |
| encoder and head adapted to ORCHSET | 79.5% | 90.3% |
| **this system** | **80.8%** | **91.1%** |

The gain over the released head is 9.5 points, with a 95% interval from 0.4 to 18.2. What is left is mostly the octave.

[CHIME](https://github.com/TGeorgeLearning/CHIME) (2026) scores 84.5% here, but its published code trains on all of ORCHSET, so that is accuracy on music it has studied (tested the same way, ours scores 92.3%). On recordings that neither model has seen, the right pitch is found this often:

| | Guitar | Guitar with accompaniment | Violin | Cello | Flute | Piano |
|---|---|---|---|---|---|---|
| CHIME | 89% | 78% | 60% | 66% | 81% | 74% |
| **this system** | **91%** | **89%** | **79%** | **83%** | **87%** | **87%** |

Our model was trained on other works from the same collections, which helps it. On the public sets ADC2004 and MIREX05 the two are level on instruments, and **CHIME is clearly better on singing** (89% against 73–78%). If the melody is sung, use a model made for singing. All figures: `results/rivals.txt` and `results/melody_sets.txt`.

**Melody of one instrument**, on players, works and songs held out of training. F1 of the notes: right pitch, and a start within 50 ms.

| | Guitar | Guitar with accompaniment | Violin | Cello | Flute | Piano |
|---|---|---|---|---|---|---|
| recordings | 30 | 30 | 35 | 48 | 42 | 48 |
| highest note heard by MuScriptor | 83% | 51% | **69%** | 65% | 62% | 63% |
| SheetSage2-Refined, as released | 74% | 76% | 63% | 56% | 67% | 83% |
| **this system** | **91%** | **89%** | 68% | **69%** | **87%** | **93%** |

On solo violin, simply taking the highest note works as well. The piano recordings are rendered with synthetic sounds; the others are real. The weights you download are trained on all of this music, so their own score on it cannot be measured: these are cross-validated estimates for the recipe.

**Cello part**, on seven quartet movements by Haydn, Mozart and Beethoven kept aside from tuning. Time-weighted F1 against the real cello part, given the true melody:

| Starting from | This system | Cello = lowest note |
|---|---|---|
| the exact notes of the score | 0.90 | 0.86 |
| audio, instruments not named, no filter | 0.61 | 0.51 |
| audio, generic orchestra list + filter | 0.78 | 0.76 |
| audio, strings named + filter | 0.83 | 0.83 |

**Real recordings are harder.** On 56 recordings of string quartets from MusicNet (21 works, 45 seconds each) the cello part scores 0.62 with the strings named and 0.58 without, with everything taken from the audio. Expect to correct it by ear.

On a good transcription the simple rule is as good for the cello; the search is still needed for the two inner voices.

**Rhythm**, on 169 folk songs played with a free tempo and rendered with chords:

| Method | Note lengths right | Duple or triple metre right |
|---|---|---|
| notes alone | 87% | 63% |
| always follow the beat tracker | 75% | 79% |
| **notes and heard beats together** (used by the app) | **88%** | **87%** |

On the seven quartet movements, which keep a strict tempo, right note lengths go from 80% with the notes alone to 97%.

The folk songs and these seven movements are rendered with synthetic sounds. Raw numbers are in [`results/`](results).

## Known limits

- Metre can be wrong, above all for a melody without accompaniment (68% right in our test) and for pieces in 3/4. Set it by hand if you know it.
- The melody is sometimes written in the wrong octave.
- Dense climaxes and very free tempo are still unreliable.
- The guitar part is the melody only, without chords or tablature.
- No musician has reviewed the parts yet. If you play, please open an issue and tell me what is wrong.

## Repeat the experiments

`bash setup.sh --orchset` downloads ORCHSET. Training is in `a2s/train.py` (melody head), `a2s/lora.py` (encoder, ORCHSET only) and `a2s/lora_inst.py` (encoder, all the instruments: the released weights). The last two are made for a cloud GPU. The queue is in `scripts/exps.sh`. Then:

```bash
export PYTHONPATH=.
.venv/bin/python -m a2s.paper_melody          # melody head, baselines
.venv/bin/python -m a2s.ensemble              # adapted encoder, averaging, vote
.venv/bin/python -m a2s.paper_inst DIR           # each instrument; DIR is the output of a2s/lora_inst.py
.venv/bin/python -m a2s.paper_tune DIR           # how much music a2s.finetune needs
.venv/bin/python -m a2s.testreal DIR             # real quartets from MusicNet
.venv/bin/python -m a2s.paper_cello notes     # cello part from the exact notes; "audio" from recordings
.venv/bin/python -m a2s.testbeats render      # rhythm on folk songs; then "track", then "score"
```

`a2s/octave.py` and `a2s/register.py` are two attempts at fixing octave errors that did not work; they are kept so nobody has to try them again.

## Credits and licences

The code is released under the [MIT licence](LICENSE). The weights are for non-commercial use only (CC BY-NC-SA 4.0); they are also on [Hugging Face](https://huggingface.co/emanuelediluzio/audio2score-melody).

- [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) by m-a-p: the encoder. [SheetSage2-Refined](https://huggingface.co/anime-song/SheetSage2-Refined) by anime-song: the merged encoder, the original melody head and the beat head, weights CC BY-NC 4.0, code MIT.
- [ORCHSET](https://zenodo.org/records/1289786) by Bosch, Marxer and Gómez: melody annotations, CC BY-NC-SA 4.0.
- [MuScriptor](https://github.com/muscriptor/muscriptor) by Kyutai and Mirelo: polyphonic transcription, code MIT, weights CC BY-NC 4.0.
- Verovio, MuseScore and music21 for notation.
- [GuitarSet](https://zenodo.org/records/3371780) by Xi, Bittner, Pauwels, Ye and Bello, CC BY 4.0. [MusicNet](https://zenodo.org/records/5120004) by Thickstun, Harchaoui and Kakade, CC BY 4.0. [Traditional Flute Dataset](https://www.kaggle.com/datasets/jbraga/traditional-flute-dataset) by Braga Brum, CC BY-NC-SA 4.0. [POP909](https://github.com/music-x-lab/POP909-Dataset) by Wang et al., MIT.
- `models/lora.safetensors` is trained on ORCHSET and on these four, starting from SheetSage2-Refined: **CC BY-NC-SA 4.0, non-commercial use only** (see [`models/LICENSE`](models/LICENSE)).

Only use recordings you have the right to use. A transcription of a protected piece is still protected.
