# Locked test

Written on 2 January 2027, before any system was run on this music. It is opened once, when the next model is final.

## Why

The sets used so far (ORCHSET, the six single-instrument sets, ADC2004, MIREX05) have guided decisions. A new claim needs music that has guided none.

## What is in it

| Part | Music | Reference melody |
|---|---|---|
| Orchestra | Mozart, Symphony No. 41 (4 movements, historical recording, Wikimedia Commons); Tchaikovsky, Symphony No. 6 (4 movements, Musopen) | the "melody" layer of the MCTL Symphony Dataset, marked instrument by instrument by its authors, aligned to the recording |
| Sung, popular | 20 songs of RWC-P, whole singers kept apart from training | melody F0 of the RWC annotations |
| Sung, classical | Schubert, Winterreise, 24 songs for voice and piano (the two public performances) | the vocal line, note annotations of the dataset |

None of these works is in any training set of ours. CHIME did not train on them either, as far as its published code shows.

## Rules

1. No training, tuning, threshold or choice of model uses these recordings. Checks of the *reference* (is the alignment right?) are allowed and use no system under test.
2. Systems: the new model, the current model (80.8% on ORCHSET, held out), the released SheetSage2-Refined head, CHIME, Deep Salience, source-filter + C-RNN, and the highest note of MuScriptor.
3. Main measure: raw pitch accuracy within 50 cents (mir_eval), averaged over recordings. Second: overall accuracy. Movements are cut into pieces of 30 seconds and averaged within the movement first.
4. An orchestral melody is often doubled at the octave. The reference pitch is that of the highest instrument marked as melody. We also report the share of time in which the pitch is that of *any* instrument marked as melody. Both are given for every system.
5. Passages without a melody layer, and passages where the alignment is found to be wrong before any system is run, are left out. The list is fixed first.
6. Intervals: 5000 bootstrap resamples over movements, songs or singers.
7. The result is published whatever it is.

## What would count as success

On the orchestral part, a raw pitch accuracy above that of every other system, with an interval of the difference to CHIME that excludes zero. On the sung parts, closing at least half of the gap to CHIME that the current model has on ADC2004 and MIREX05, without losing more than one point on the six single-instrument sets and on ORCHSET.
