# queued experiments: starts when the synthetic features are ready
export PYTHONPATH=. ; P=.venv/bin/python; S=data/feats/synth
while [ ! -f out/chain.done ]; do sleep 5; done
$P -m a2s.train A_synth --synth $S --steps 1200 > out/tr_A.log 2>&1
for k in 0 1 2 3; do
 $P -m a2s.train B_orch_f$k --orch --fold $k --steps 500 --lr 2e-4 > out/tr_B$k.log 2>&1
 $P -m a2s.train C_both_f$k --synth $S --orch --fold $k --steps 1200 > out/tr_C$k.log 2>&1
done
$P -m a2s.compare > out/confronto.txt 2>&1
echo ok > out/exps.done
