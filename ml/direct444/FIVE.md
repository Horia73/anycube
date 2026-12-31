# Solver neuronal pentru 5×5×5

Arhiva de inferență include cele șase modele, permutările celor 36 de
mutări și programul de căutare. Toate modelele din arhiva de inferență
au fost antrenate pe trasee generate din cubul rezolvat. Etapele și
restricțiile asupra mutărilor sunt alese manual. Solverul nu apelează
AnyCube și nu are nevoie de tabelele de rezolvare AnyCube.

## Utilizare

Extrage arhiva și deschide un terminal în directorul care conține
`five_solve.py`. Ai nevoie de Python 3.11 sau 3.12, NumPy și PyTorch.
Pentru GPU folosește o versiune PyTorch cu CUDA și o placă ce suportă
BF16. Pe Mac folosește modul CPU. Într-un mediu Python cu pachetele
instalate, comenzile pentru exemplul inclus sunt

```sh
python five_solve.py --device cpu < example.txt
python five_solve.py --device cuda --width 131072 < example.txt
python five_solve.py --device cuda --width 262144 --refine < example.txt
```

În PowerShell, poți folosi `Get-Content example.txt | python five_solve.py --device cpu`.
Programul citește câte o amestecare pe linie din intrarea standard.
Folosește fețele U R F D L B și variantele Uw Rw Fw Dw Lw Bw pentru
două straturi. Sufixele acceptate sunt `2` și `'`. De exemplu,
`Rw2 U F'` are o soluție în trei mutări. Păstrează procesul deschis
pentru mai multe poziții, ca să încarci modelele o singură dată.

La fiecare linie, `word` conține soluția verificată, `moves` lungimea în
OBTM, iar `seconds` timpul fără încărcarea inițială. O mutare de 180°
costă tot un pas. Dacă `word` este `null`, căutarea nu a găsit soluție
în limitele folosite. Nu există o garanție de optimalitate sau de succes.

## Cum se alege efortul

`--width` limitează câte stări păstrează căutarea la un pas. Valoarea
implicită este 2.048 pe CPU și 131.072 pe GPU. `--keep` controlează
câte rezultate trec dintr-o etapă în alta. Valoarea implicită este
lățimea împărțită la 32. `--refine` continuă după prima soluție dacă alte
variante pot obține o lungime totală mai mică.

Primii doi specialiști așază centrele pe axele corecte. Următorii trei
pregătesc și grupează muchiile și termină centrele. Ultimul estimează
mutările exterioare pe cubul redus. Căutarea verifică și o tabelă
generată la pornire cu trasee de cel mult patru mutări de la țintă.
Fiecare soluție este verificată pe toate cele 150 de pătrățele.

Pe un M1 Pro cu patru fire, primele 16 cazuri din al doilea lot au
avut o medie de 76,50 mutări în 2,06 s pe CPU la lățimea 2.048.
Pe A100 PCIe, toate cele 64 de cazuri din acel lot au avut o medie
de 68,31 mutări în 1,28 s la lățimea 131.072. Ambele măsurători
folosesc prima soluție. Configurațiile și dimensiunile loturilor diferă.
