# Locked test

Written on 2 January 2027, before any system was run on this music. It is opened once, when the next model is final.

## Why

The sets used so far (ORCHSET, the six single-instrument sets, ADC2004, MIREX05) have guided decisions. A new claim needs music that has guided none.

## What is in it

| Part | Music | Reference melody |
|---|---|---|
| Orchestra | Mozart, Symphony No. 41 (4 movements, historical recording, Wikimedia Commons); Tchaikovsky, Symphony No. 6 (4 movements, Musopen) | the "melody" layer of the MCTL Symphony Dataset, marked instrument by instrument by its authors, aligned to the recording |
| Sung, popular | 20 songs of RWC-P, whole singers kept apart from training, ten songs by men and ten by women: P006 P007 P008 P010 P015 P018 P025 P028 P030 P031 P041 P052 P063 P079 P080 P083 P085 P087 P095 P098 | melody F0 of the RWC annotations |
| Sung, classical | Schubert, Winterreise, 24 songs for voice and piano (the two public performances) | the vocal line, note annotations of the dataset |

None of these works is in any training set of ours. CHIME did not train on them either, as far as its published code shows.

## Rules

1. No training, tuning, threshold or choice of model uses these recordings. Checks of the *reference* (is the alignment right?) are allowed and use no system under test.
2. Systems: the new model, the current model (80.8% on ORCHSET, held out), the released SheetSage2-Refined head, CHIME, Deep Salience, source-filter + C-RNN, and the highest note of MuScriptor.
3. Main measure: raw pitch accuracy within 50 cents (mir_eval), averaged over recordings. Second: overall accuracy. Movements are cut into pieces of 30 seconds and averaged within the movement first.
4. An orchestral melody is often doubled at the octave. The reference pitch is that of the highest instrument marked as melody other than flute and piccolo, and of these where they play it alone. We also report the share of time in which the pitch is that of *any* instrument marked as melody. Both are given for every system.
5. Passages without a melody layer are left out. Bars where two alignments of the same recording (with and without onsets) differ by more than 250 ms are left out. The vocal annotations say nothing about instruments, so silences of the voice longer than two seconds are left out of the sung parts. The list is fixed first.
6. Intervals: 5000 bootstrap resamples over movements, songs or singers.
7. The result is published whatever it is.

## What would count as success

On the orchestral part, a raw pitch accuracy above that of every other system, with an interval of the difference to CHIME that excludes zero. On the sung parts, closing at least half of the gap to CHIME that the current model has on ADC2004 and MIREX05, without losing more than one point on the six single-instrument sets and on ORCHSET.

## The references, as fixed on 2 January 2027

76 recordings, made by `a2s/locked.py`; fingerprint of all labels `3f0ae92290e5883d` (`python -m a2s.locked sum`).

| Part | Recordings | Hours | With melody | Left out | Energy at the reference | Same, moved by 3 s |
|---|---|---|---|---|---|---|
| Orchestra | 8 | 1.21 | 83% | 7% | 80% | 36% |
| Sung, popular | 20 | 1.26 | 49% | 29% | 77% | 27% |
| Sung, classical | 48 | 2.06 | 67% | 21% | 70% | 39% |

"Energy at the reference" checks the labels with the spectrum alone: the share of frames in which the harmonics of the reference pitch are stronger than those one and two semitones away (chance is 20%).

## Changes to the rules, all made before any system was run on this music

- 2 January 2027. Rule 4 first said "the highest instrument marked as melody". ORCHSET and the MCTL scores share passages of Beethoven's and Dvořák's Ninth, neither of them in this test. There, the plain highest instrument gives the octave chosen by ORCHSET's listeners for 52% of the notes, because flutes double the tune an octave above it. Leaving the doubling flutes out gives 86%. The rule was chosen on those passages (365 notes of 6 excerpts).
- 2 January 2027. The 20 songs were drawn, and the way to find wrongly aligned passages was fixed.
- 2 January 2027. In three movements the melody layers of the dataset run some beats off its notes (Mozart IV, by -2 and then +4 beats in the last third; Tchaikovsky I, by 26 beats from beat 532; outside the test, also Beethoven 9 II). They were moved to where the instruments play, by one automatic rule for all movements (`slips` in `a2s/symphony.py`).
- 2 January 2027. Raw pitch accuracy counts the pitch a system gives even where it believes there is no melody (mir_eval takes it as a negative frequency), and the published systems all give one. Ours gave none there, and lost those frames. From now on it gives its most likely pitch; which frames it calls melody does not change.
- 2 January 2027. The new model may add a second stage that follows the exact pitch (`a2s/follow.py`): a model that answers in semitones cannot pass 80.5% on the sung half of ADC2004 and MIREX05, even with every note right. Symphonies and songs of the locked test are in none of its training data.
