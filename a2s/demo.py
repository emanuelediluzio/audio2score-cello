"""The demo recording: Beethoven's "Ode to Joy" (public domain), arranged here for string quartet and played by MuseScore's sounds.
python -m a2s.demo OUT.wav"""
import sys, json
import numpy as np, soundfile as sf
import a2s.synth as S
M = "F5 F5 G5 A5|A5 G5 F5 E5|D5 D5 E5 F5|F5:1.5 E5:.5 E5:2|F5 F5 G5 A5|A5 G5 F5 E5|D5 D5 E5 F5|E5:1.5 D5:.5 D5:2|E5 E5 F5 D5|E5 F5:.5 G5:.5 F5 D5|E5 F5:.5 G5:.5 F5 E5|D5 E5 A4:2|F5 F5 G5 A5|A5 G5 F5 E5|D5 D5 E5 F5|E5:1.5 D5:.5 D5:2"
H = "D D|A A|D D|D A|D D|A A|D D|A D|A D|A D|A D|D A|D D|A A|D D|A D".replace("|", " ").split()
PC = dict(C=1, D=2, E=4, F=6, G=7, A=9, B=11)  # D major: F and C are sharp
CH = dict(D=(69, 66, 50), A=(73, 64, 45))  # violin II, viola, cello


def parts(bpm=92):
    b = 60 / bpm; t = .5; mel = []
    for w in M.replace("|", " ").split(): n, _, d = w.partition(":"); d = float(d or 1) * b; mel.append(dict(start=t, end=t + d, pitch=12 * (int(n[1]) + 1) + PC[n[0]])); t += d
    return [mel] + [[dict(start=.5 + i * 2 * b, end=.5 + (i + 1) * 2 * b, pitch=CH[c][v]) for i, c in enumerate(H)] for v in range(3)], t


if __name__ == "__main__":
    P, end = parts(); S.DUR = end + 1.5
    x = S.render([(g, [(n["start"], n["end"] - .03, n["pitch"], v, None) for n in p]) for g, p, v in zip((40, 40, 41, 42), P, (104, 70, 70, 82))]); sf.write(sys.argv[1], x / np.abs(x).max() * .8, S.SR); print(round(S.DUR, 1), "s")
