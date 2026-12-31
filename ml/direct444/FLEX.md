# Experimente cu reducerea pe 5×5 și 6×6

Pachetul local `ml/direct444/runs/loose/Cube-5-6-Flex.zip` conține codul în
`code/`, ponderile în directorul principal, intrările, cuvintele complete,
timpii, jurnalele celor cinci antrenări și tabelul de rezultate.
Toate comenzile de mai jos pornesc din rădăcina arhivei extrase.
Sunt necesare Python 3.11 sau mai nou, NumPy și PyTorch. Inferența pe
CPU este în FP32. Antrenarea folosește exclusiv CUDA, cu BF16.
Modelele au fost antrenate pe A100. Pentru datele originale contează
fișierele cu ponderi incluse, deoarece o nouă antrenare poate da alte valori.

## Verificare

```sh
shasum -c SHA256SUMS
FLEX_ROOT=. python code/test_five_flex.py -q
python code/five_slab.py geometry.json --depth 5
python code/six_counts.py geometry.json
python code/five_flex_report.py . --out replay.tsv
cmp replay.tsv flex.tsv
```

Dacă ai binarul AnyCube, adaugă `--verify /cale/absoluta/anycube` la
comanda de raport pentru a reconstrui separat în Rust fiecare intrare
din inversa soluției. Binarul se poate construi din rădăcina
depozitului cu `cargo build --release --bin anycube`.
Verificarea prin Python regenerează pozițiile, verifică numărul de cazuri,
ordinea, identificatorii, ponderile, lungimile și culorile tuturor pieselor.
Tabelul are câte un rând pentru fiecare încercare. Cazurile din tabel sunt
numerotate de la 1 și cele din JSONL de la 0. Un câmp `failed` completat
indică o căutare fără rezultat.

## Inferență

Se folosește numai poziția curentă. Pentru amestecări cunoscute,
`Five.apply` și `Geometry.apply` transformă textul în autocolante înainte
de căutare. Intrările sunt tablouri NumPy uint8 cu 150 sau 216 coloane.
Pe cinci straturi, culorile centrelor fixe trebuie să urmeze ordinea
URFDLB, numerotată de la 0. Pentru rezultatele de mai jos folosește CUDA.
Fiecare comandă poate continua doar din propriul fișier de ieșire.

```sh
python code/five_flex.py --inputs confirm/blind.npy --modes base joint --width 262144 --out confirm-new.jsonl
python code/five_flex.py --inputs uniform/blind.npy --modes base joint --width 131072 --out narrow-new.jsonl
python code/five_flex.py --inputs uniform/blind.npy --modes joint --width 262144 --out joint-new.jsonl
python code/five_flex.py --inputs uniform/blind.npy --modes base --width 262144 --out base-new.jsonl
python code/five_flex.py --inputs pilot/blind.npy --modes base split joint back4 reopen --out a-new.jsonl
python code/five_flex.py --inputs pilot/blind.npy --modes base reach deep late --out long-new.jsonl
python code/five_flex.py --inputs pilot/blind.npy --modes base base+mask base+wide base+half base+belt --out belt-new.jsonl
for variant in axes,joint,factor flex-reopen flex-half flex-two flex-all
do
  python code/n_solve.py --inputs full6 --variant "$variant" --width 131072 --keep 4096 --restarts 4 --out "$variant-new.jsonl"
done
```

Pentru un test rapid de instalare pe CPU se poate rula
`python code/five_flex.py --inputs pilot/blind.npy --modes joint --device cpu --count 1 --width 1024 --keep 64 --out cpu.jsonl`.
Cu o căutare atât de îngustă pot apărea eșecuri.
Nicio variantă nu apelează automat solverul clasic.

## Reproducerea antrenărilor

Comenzile pornesc dintr-un director separat pentru a păstra ponderile originale.
Greutățile comune pentru etapele neschimbate se află deja în arhivă.
Datele de antrenare se generează pe GPU din mutări inverse ale stărilor țintă.

```sh
mkdir retrain
cp geometry.json retrain/
cd retrain
python ../code/five_bridge.py s --steps 24576
python ../code/five_bridge.py d --steps 32768
python ../code/five_bridge.py r --steps 49152
python ../code/five_equator.py --steps 49152
python ../code/six_flex.py --steps 57344
```
