# after transcription: octave vote test + end-to-end test on the rendered quartets
export PYTHONPATH=.; D=$(dirname $(readlink ~/.local/bin/muscriptor)); rm -f out/chain2.done
while pgrep -f "[p]olyall.py out/poly/orchset" >/dev/null; do sleep 3; done
.venv/bin/python -m a2s.fuse > out/fuse.txt 2>&1 &
$D/python polyall.py data/e2e/poly data/e2e/*.wav > out/polye2e.log 2>&1
wait
.venv/bin/python -m a2s.teste2e eval B_all > out/e2e_base.txt 2>&1; .venv/bin/python -m a2s.teste2e eval B_all 1 > out/e2e_fuse.txt 2>&1
echo ok > out/chain2.done
