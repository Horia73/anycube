# Solverul NxN cu lățimi variabile

[Rezultate pe cuburi întregi](../../bench/nxnext.md) · [Trasee](../../bench/nxnext.tsv) · [Audit](nx_report.py)

Arhiva locală `runs/nxnext/Cube-NxN.zip` conține directorul `solver`. În el se găsesc
greutățile, codul Python în `code/`, sursa Rust în `native/`, pozițiile și ieșirile GPU.
Comenzile de mai jos pornesc din directorul `solver`. Pe ramura Git, codul Python
este în `ml/direct444`, iar proiectul Rust este la rădăcină. Greutățile binare rămân
în arhiva locală.

## Utilizare

Sunt necesare Python 3.11 sau mai nou, NumPy și PyTorch. Comenzile de antrenare
au rulat pe GPU-uri CUDA cu PyTorch 2.7.1. Inferența acceptă și `--device cpu`.
Exemplele de mai jos folosesc un shell POSIX. Pe Windows se poate folosi WSL sau
un mediu Python și Rust nativ cu căile adaptate.

```sh
python -m pip install -r requirements.txt
cargo build --manifest-path native/Cargo.toml --release --no-default-features --locked --example nx_stage --bin anycube
STAGE="$PWD/native/target/release/examples/nx_stage"
CHECK="$PWD/native/target/release/anycube"
STATE=$(python -c 'import csv; print(next(x["facelets"] for x in csv.DictReader(open("nxnext.tsv"),delimiter="\t") if x["n"]=="20"))')
python code/nx_hybrid.py --state "$STATE" --native "$STAGE"
python code/nx_hybrid.py --state "$STATE" --direct
```

Sunt acceptate șase fețe în ordinea URFDLB, fiecare citită pe rânduri.
Opțiunea `--direct` pornește din starea completă, folosește rețele pentru toate
etapele de pregătire și verifică soluția. Opțiunea `--native` rulează numai alinierea
axelor în Rust. Tabelele native se generează la prima utilizare. Pentru a reutiliza
tabele existente se poate seta `ANYCUBE_TABLES` la directorul respectiv.
Pe pozițiile de cel puțin 12 straturi, comanda hibridă folosește implicit
`--nx broad,compact`. Pe cele mai mici folosește `--nx broad`.
Interfața pentru un cub primește dimensiuni 8–100. Validarea experimentală
acoperă exclusiv dimensiunile și pozițiile publicate.

Ambele comenzi întorc un obiect JSON cu soluția completă și duratele căutărilor.
`raw_moves` și `prefix` sunt lungimile brute ale soluției și ale prefixului,
ca în tabelul de rezultate. Pentru `word` și `moves`, interfața combină
rotațiile care se pot anula pe aceeași axă și verifică din nou soluția.
Duratele exclud pornirea proceselor, încărcarea tabelelor,
modelelor și pregătirea structurilor. Căutarea este limitată. Dacă epuizează
candidații, indică etapa și se oprește. O lățime mai mică poate schimba soluția
sau rata de reușită. Pentru a repeta un exemplu trebuie păstrate modelele,
opțiunile, lățimea și numărul de candidați. La scoruri egale, ordinea pe GPU
poate varia inclusiv între două rulări.

## Ce se schimbă în algoritm

1. **Pregătirea axelor.** Pe calea directă, `nx_axes.py` compară o tranziție pe o
   vedere de 8 sau 9 straturi cu două tranziții consecutive mai mici. Păstrează
   rezultatul cu cel mai scurt prefix găsit. `nx_rim.py` încearcă lățimi diferite
   pentru rotații exterioare deja efectuate, pregătind rândul următor.
2. **Prefixul hibrid.** `stage_with_cuts` din `src/staging/recut.rs` permite alte
   lățimi pentru rotații din cel mult ultimele 40 de mutări ale trecerii curente.
   Păstrează și candidații inițiali. La schimbarea unei coloane verifică din nou
   axele interioare. Parametrii principali sunt 64 de alegeri suplimentare, 64
   de cuburi reținute și o lățime de 90.000. Varianta nativă obișnuită rămâne
   disponibilă cu aceleași valori implicite ca înainte.
3. **Potrivirea benzilor.** `nx_bands.py` modifică adâncimea unor jumătăți de
   tură fără să modifice prețul în OBTM. O proiecție limitată la piesele afectate
   estimează rezultatul pe banda următoare. Candidații selectați sunt rejucați pe
   toate fețele și trebuie să păstreze banda curentă. `history` folosește maximum
   trei segmente anterioare și 16 variante. `broad` folosește zece segmente și
   96 de variante.
4. **Căutarea compactă.** `nx_match.py` lucrează pe 144 de poziții, grupate în
   șase componente. Două stări cu toate culorile opuse într-o componentă au
   aceeași condiție de potrivire. Căutarea elimină duplicatele pe această
   reprezentare și păstrează traseul fizic. Folosește tabele de distanțe exacte
   pentru componente, verificări ale contactelor și reevaluarea copiilor
   propuși. Parametrii sunt `strength=0.5`, `factor=2`, `pdb=1`. O distanță
   exactă pe o componentă nu certifică distanța optimă a cubului.
5. **Finalul.** Rămâne reducerea succesivă a orbitelor de muchii pe vederi de
   5×5 și finalul exterior echivalent cu un 3×3. Varianta experimentală
   `long,rank` lărgește unele jumătăți de tură și verifică inclusiv benzile
   dintre centrele proiectate. Se resping variantele care desfac o astfel de
   bandă. Selecția după costul prezis al finalului se activează pe ultima orbită.

## Reproducerea evaluării

```sh
python code/nx_report.py . --verify "$CHECK" --out replay.tsv
cmp replay.tsv nxnext.tsv
python code/nx_rank.py audit --device cpu --folder . --data rank_rows.npz --verify "$CHECK"
python code/nx_teacher.py --mode audit --device cpu --data teacher9.npz
```

`nx_report.py` reconstruiește pozițiile după sămânță, verifică hashurile
greutăților și fișierelor de intrare și respinge omisiunile sau duplicatele.
Reface prefixele din stările complete, taxează fiecare mutare și verifică
soluția în Python. Apoi Rust aplică inversul fiecărei soluții unui cub rezolvat.
Trebuie să rezulte poziția inițială, până la o orientare globală permisă.
`records/` conține fișierele originale, iar `nxnext.tsv` conține și cuvintele
complete pentru verificarea independentă. Câmpul `case` începe de la zero.
Pe 20×20, `panel=main` identifică pozițiile 0–5, iar `panel=confirm` identifică
pozițiile 6–9, create după fixarea configurației `broad,compact`. Indicii din
fișierul brut `check/answers.jsonl` sunt locali, de la 0 la 3.

Pentru refacerea panelurilor într-un director separat se pot folosi comenzile
următoare. Valoarea seminței pentru fiecare N este 89.071.000 + N. Pe dimensiunile
impare, generatorul fixează centrele de referință, respectă paritățile și orientările
colțurilor și muchiilor centrale și permută aripile și centrele în orbitele lor.
Cele patru cazuri suplimentare au sămânța independentă 90.331.120.

```sh
python code/nx_inputs.py fresh --native "$CHECK" --workers 3
python code/nx_inputs.py fresh-confirm --native "$CHECK" --confirm
python code/nx_hybrid.py --folder fresh-confirm --out new-check --sizes 20 --native "$STAGE" --limits 64 64 90000
python code/nx_hybrid.py --folder fresh --out new-wide --sizes 12 15 20 24 28 32 --native "$STAGE" --limits 64 64 90000
python code/nx_hybrid.py --folder fresh --out new-uncut --sizes 12 15 20 24 28 32 --native "$STAGE" --limits 0 64 90000
```

Exemple pentru rularea cu GPU pe stările arhivate, dintr-o copie de lucru
a pachetului. `n_solve.py` reia fișierele întrerupte și validează toate
înregistrările existente înainte să adauge altele.

```sh
FLAGS=axes,delay,pool,contacts,bands,joint
cp inputs/full20.npy .
python code/n_solve.py --inputs full20 --variant "$FLAGS" --width 131072 --keep 4096 --restarts 4 --nx history,race,rim --out direct20.jsonl
cp wide/staged20.npy .
python code/n_solve.py --inputs staged20 --variant "$FLAGS" --width 131072 --keep 4096 --restarts 4 --nx broad,compact --out match20.jsonl
python code/six_select.py --size 5 --inputs inputs/full5.npy --width 262144 --keep 4096 --modes waves ranked --out replay5.jsonl
python code/six_select.py --size 6 --inputs inputs/full6.npy --width 131072 --keep 4096 --modes axes-sym ranked --out replay6.jsonl
```

Pentru `staged20.npy`, rezultatul brut conține doar sufixul. Prefixul corespunzător
este în `wide/20.tsv`. Interfața `nx_hybrid.py --state` face această compunere
automat. În arhivă, metodele `staged` și `bands` folosesc un prefix recuperat
din soluția nativă completă. Pentru ele, `prefix_seconds` taxează căutarea nativă
completă. Pentru `wide`, `compact`, `same`, `student` și `wave` taxează
doar căutarea prefixului separat. `search_seconds` acoperă motorul rămas.

## Antrenarea pe GPU

Comenzile de mai jos se rulează într-o copie separată a pachetului. Folosesc
punctele de plecare anterioare, deja incluse. Arhiva păstrează rezultatele
efective și jurnalele, inclusiv încercările fără o continuare completă în statisticile
de generare. Reantrenarea poate produce alte greutăți.

```sh
python code/nx_axes.py --size 8 --keys lu --steps 32768 --batch 4096
python code/nx_axes.py --size 9 --keys l --steps 32768 --batch 4096
python code/nx_axes.py --size 9 --keys u --steps 32768 --batch 4096
python code/nx_rank.py generate --count 8192 --batch 96 --width 512 --keep 6 --suffix-width 384 --seed 920318 --out rank_rows.npz
python code/nx_rank.py train --data rank_rows.npz --steps 2000 --out rank5.npz
python code/nx_teacher.py --count 8192 --width 512 --batch 128 --cap 44 --steps 3072
```

Cele patru modele de axă învață din plimbări inverse. Pentru selecția finalului
5×5, se compară continuări din aceeași stare intermediară, pe grupuri distincte
de antrenare, validare și test. Pentru modelul de bandă, solverul generează și
verifică două benzi succesive pe 11×11. Fiecare lot conține jumătate exemple
din soluții și jumătate exemple inverse noi. Varianta `student` combină 70%
din greutățile ajustate cu 30% din cele de pornire. Raportul separă această
comparație de efectul schimbărilor de căutare.
