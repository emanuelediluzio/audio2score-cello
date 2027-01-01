# bash pdf.sh FOLDER NAME...   -> PDF and PNG
cd $1; shift; for n in "$@"; do rm -f $n-*.png; mscore -o $n.pdf $n.musicxml >/dev/null 2>&1; mscore -r 90 -o $n.png $n.musicxml >/dev/null 2>&1; done; ls
