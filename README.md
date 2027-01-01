# Audio2Score for cello

Drop in a recording and get a cello part you can read, hear and download.

![Solo cello score of Ode to Joy, with the note being played highlighted on the page and on the cello strings](docs/img/solo.png)

- **Solo cello** (default): the cello plays the main melody of the piece.
- **String quartet**: the melody goes to the violins and the cello plays its own part.

Every note comes from the recording, sometimes moved by an octave to fit the instrument. Nothing is made up to fill the page.

## The app

It runs on your own computer: recordings are never uploaded anywhere.

| Drop in a song | Watch it work |
|---|---|
| ![Start screen: four cello strings and a button to choose a recording](docs/img/start.png) | ![Progress screen: each string is one step](docs/img/working.png) |

Each string is one step of the work. Once the score is ready, the strings show where the note is stopped on the cello while the music plays.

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
.venv/bin/python -m a2s.score song.mp3 --out out/song --title "My song"
.venv/bin/python -m a2s.score song.mp3 --out out/song --title "My song" --ensemble --instruments violin,viola,cello
```

Tell it which instruments are playing whenever you can: it makes a big difference (see below). `--meter 5` sets the beats per bar if you know them.

## How it works

```mermaid
flowchart TD
    A[Recording] --> B["Melody<br/>SheetSage2 encoder + retrained melody head"]
    A --> C["Every note<br/>MuScriptor"]
    C --> D["Ghost bass filter<br/>drops low notes with no energy of their own"]
    B --> E["Completion<br/>octaves, gaps, repeated notes"]
    D --> E
    E --> F["Rhythm<br/>tempo, metre and bars found together"]
    F --> G[Solo cello]
    F --> H["Four parts<br/>melody, two inner voices, bass"]
    D --> H
    H --> I[Quartet score and cello part]
```

Two neural networks listen, one for the melody and one for everything else. The steps after them are plain algorithms you can read in `a2s/`: `ghost.py`, `complete.py`, `notate.py`, `voices.py`, `score.py`.

## How good is it?

**Melody**, on the 64 symphonic excerpts of [ORCHSET](https://zenodo.org/records/1289786). Share of melody frames with the right pitch, each work scored by a model that never saw it:

| Model | Right pitch | Change (95% CI) |
|---|---|---|
| SheetSage2-Refined melody head, as released | 71.3% | |
| retrained on synthetic orchestra only | 68.4% | −2.9 points [−8.9, +2.8] |
| **retrained on ORCHSET** | **78.4%** | **+7.2 points [+1.1, +14.3]** |
| retrained on both | 76.3% | +5.1 points [−0.7, +11.2] |
| retrained on ORCHSET, then completion | 79.3% | interval not computed |

The released `models/B_all.safetensors` is trained on all 64 excerpts, so its own score cannot be measured on them: 78.4% is the cross-validated estimate for the recipe.

**Cello part**, on seven quartet movements by Haydn, Mozart and Beethoven kept aside from tuning. Time-weighted F1 against the real cello part, given the true melody:

| Starting from | F1 |
|---|---|
| the exact notes of the score | 0.90 |
| audio, instruments not named, no filter | 0.61 |
| audio, generic orchestra list + filter | 0.78 |
| audio, strings named + filter | 0.83 |

That audio is rendered from the scores with synthetic strings. Real quartet recordings have not been measured. Raw numbers are in [`results/`](results).

## Known limits

- Metre is the weakest part: in tests on folk songs, pieces in 3/4 were often read as something else. Set it by hand if you know it.
- Dense climaxes and very free tempo are still unreliable.
- No cellist has reviewed the parts yet. If you play, please open an issue and tell me what is wrong.

## Repeat the experiments

`bash setup.sh --orchset` downloads ORCHSET. Training is in `a2s/train.py`, the experiment queue in `scripts/`, the tests in `a2s/test*.py`.

## Credits and licences

- [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) by m-a-p: the encoder. [SheetSage2-Refined](https://huggingface.co/anime-song/SheetSage2-Refined) by anime-song: the merged encoder and the original melody head, weights CC BY-NC 4.0, code MIT.
- [ORCHSET](https://zenodo.org/records/1289786) by Bosch, Marxer and Gómez: melody annotations, CC BY-NC-SA 4.0.
- [MuScriptor](https://github.com/muscriptor/muscriptor) by Kyutai and Mirelo: polyphonic transcription, code MIT, weights CC BY-NC 4.0.
- Verovio, MuseScore and music21 for notation.
- `models/B_all.safetensors` derives from the first two: **CC BY-NC-SA 4.0, non-commercial use only** (see [`models/LICENSE`](models/LICENSE)).

Only use recordings you have the right to use. A transcription of a protected piece is still protected.
