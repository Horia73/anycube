# Solver neural pentru cinci sau mai multe straturi

[Rezultatele testelor](../../bench/neural-n.md) · [Experimentul de 5×5](FIVE.md)

Arhiva de inferență `Neural-N.zip` conține fișierele Python, geometria de
5×5 și modelele pentru rezolvarea de la amestecare. Arhiva separată
`Cube-N-Research.zip` conține și datele pentru reproducerea experimentelor.
Ambele sunt în `ml/direct444/runs/neuraln` pe mașina de lucru.

## Utilizare

După extragerea arhivei de inferență, din directorul cu `n_cli.py`, într-un
mediu cu Python 3.11 sau o versiune mai recentă, NumPy și PyTorch, un test
scurt pe CPU se poate rula astfel.

```sh
printf "3Rw U2\n" | python n_cli.py --size 8 --device cpu --widths 128 --first
```

Intrarea are o amestecare pe linie, în notația OBTM din AnyCube.
`R` rotește un strat, `Rw` două și `3Rw` trei. Un apostrof indică sensul
invers, iar cifra 2 de la sfârșit o jumătate de tură. Programul caută
pornind de la culorile rezultate. Fiecare soluție este verificată pe toate
cele 6N² elemente colorate.

```sh
python n_cli.py --size 7 --device cuda --widths 131072 262144 < scrambles.txt
python n_cli.py --size 9 --device cuda --widths 131072 --restarts 6 < scrambles.txt
```

Pe GPU este nevoie de PyTorch cu CUDA și suport BF16. Pe CPU se folosește
FP32. Căutarea pe CPU pornește cu lățimi mai mici, 2.048 și 8.192, pentru
a limita costul. Aceleași lățimi pot da rezultate diferite pe cele două
dispozitive. Încărcarea modelelor se face o dată pentru tot fișierul.

- Programul păstrează cea mai scurtă rezolvare verificată. Opțiunea
  `--first` oprește încercările după prima rezolvare. La final sunt
  combinate rotirile consecutive care comută pe aceeași axă.
- `--restarts` controlează numărul de reluări ale unei faze de centre
  ratate pe cuburi cu minimum șase straturi. Fiecare reluare începe
  cu mutări legale diferite și include costul lor în lungimea soluției.
- Ieșirea este JSON pe fiecare linie. Când căutarea eșuează, rezultatul
  conține `"method": "miss"` și `"word": null`. Dacă rămân cazuri fără
  răspuns, programul se încheie cu codul 2.
- Opțional, `--native /cale/către/anycube` permite o încercare clasică
  după epuizarea variantelor neurale. Este necesar executabilul proiectului
  și acces la tabelele sale. Rezultatul este marcat `classical fallback`.
  Experimentele de la amestecare nu folosesc această opțiune.

Geometria acceptă N de la 5 la 100. Am testat poziții dificile pe 5, 6, 7,
8, 9, 10, 12, 15 și 20. Resursele necesare cresc odată cu dimensiunea.
Căutarea limitată nu oferă garanții de rezolvare sau de optimalitate.

## Reproducerea experimentului

În arhiva de cercetare, codul se află în `code/`. Evaluarea de mai jos
reia toate soluțiile pe cuburile inițiale și reconstruiește fișierele TSV.
Pentru verificarea independentă se folosește executabilul Rust al proiectului.

```sh
shasum -c SHA256SUMS
python code/n_report.py . report --verify /cale/către/anycube
python code/n_solve.py --inputs full6 full7 --width 131072 --keep 4096 --out trial.jsonl
python code/n_solve.py --inputs full8 full12 full15 full20 full9 full10 --width 131072 --keep 4096 --restarts 6 --out larger.jsonl
```

Pentru cele două seturi de 6 și 7, fișierele cu același nume din
`second/` sunt intrările celui de-al doilea set. Pentru testele cu început
clasic se folosesc fișierele `cutN.npy`, care conțin doar stările de la
punctul de trecere. `referenceN.tsv` păstrează separat amestecarea,
începutul și rezolvarea completă AnyCube. În timpul testării neurale pe
GPU, solverul primește doar stările, fără secvențele de referință.

Comenzile de antrenare necesită CUDA. Fiecare dimensiune 6 sau 7 produce
un `model.npz` în directorul curent. Salvează rezultatul înainte să rulezi
cealaltă dimensiune. Pentru a păstra modelele arhivate, rulează antrenarea
într-un director separat.

```sh
python code/n_train.py --size 6
mv model.npz model6.npz
python code/n_train.py --size 7
mv model.npz model7.npz
python code/n_band.py
```

Cele șase modele de 5×5 sunt descrise în [FIVE.md](FIVE.md). Cele două
modele experimentale din `joint.npz` se antrenează cu `five_join.py`
și se evaluează separat cu `five_relay.py --join j`, `--join g` sau
`--join jg`, adăugând opțiunile din raport. Solverul livrat păstrează
fazele separate.
