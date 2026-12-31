# Reproducerea experimentului cu orientări și lățimi de rotire

[Rezultatele pe cuburi întregi](../../bench/epoch.md) · [Soluțiile complete](../../bench/epoch.tsv) · [Diferențele pereche](../../bench/epoch-pairs.tsv)

În arhiva locală `Cube-Epoch.zip`, pornește din directorul `solver`. Greutățile pentru 4×4 se află în `four`. Cele pentru 5×5 și dimensiunile mai mari se află în `nx`. Fișierele cu același nume din aceste două directoare pot avea conținut diferit. Rulările la distanță au folosit PyTorch 2.7.1, CUDA 12.6 și, pentru indexul 4×4, CuPy 13.6.0.

## Verificare pe CPU

Cu un mediu Python separat, Python 3.11 sau mai nou și Rust instalat, următoarele comenzi recalculează tabelele fără antrenare. Prima compilare are nevoie de pachetele Rust din `Cargo.lock`. Fișierele de răspuns și de intrare sunt deja în arhivă.

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements.txt
cargo build --manifest-path native/Cargo.toml --release --no-default-features --locked \
  --bin anycube --example nx_stage --example nx_splice --example sample444
python code/nx_epoch.py . --native "$PWD/native/target/release/anycube" \
  --out replay.tsv --paired pairs.tsv
cmp replay.tsv bench/epoch.tsv
cmp pairs.tsv bench/epoch-pairs.tsv
```

`nx_epoch.py` verifică identitatea intrărilor și a modelelor, opțiunile fiecărei metode, indicii cazurilor, seriile de selecții aleatorii, prefixele și permutările complete. Verificatorul Rust aplică inversul fiecărei soluții și compară toate culorile, permițând schimbarea orientării finale. O încercare nereușită rămâne în tabel. O comparație pereche completă necesită răspunsuri valide pentru toate cazurile.

## Modele pentru 4×4

Cele două antrenări sunt separate de evaluare. Într-un mediu CUDA cu dependențele din `requirements.txt` și `cuda-requirements.txt`, pornind din directorul `solver`, se poate lucra într-un director temporar fără a modifica modelele arhivate. Pentru indexurile complete am folosit plăci A100 cu cel puțin 40 GB. Un RTX 4090 cu 24 GB a epuizat memoria la inițializarea celui de-al doilea index.

```sh
root="$PWD"
work="$(mktemp -d)"
cp four/geometry.json four/full.npz four/mixed.npz four/outer.npz "$work/"
(
  cd "$work"
  python "$root/code/prefix444.py" --batch 8192 --steps 12288 --out new.npz
  python "$root/code/prefix_rank.py" --rounds 1024 --seconds 155 --radius 8 --out rank18.npz
)
```

Prima comandă generează familii de câte patru poziții. La a doua, fiecare grup pornește după 15 mutări, include o continuare cunoscută și până la cinci concurente produse de căutare. Fiecare primește o căutare proprie de cel mult 20 de mutări cu lățimea 20. Indexul verifică toate culorile pentru fiecare potrivire. Absența unui rezultat contează în predicția reușitei în acest buget. Regresia pe lungime folosește doar rezultate valide. Durata limitată schimbă numărul de grupuri între dispozitive. În antrenarea arhivată s-au generat 773 de loturi de câte 192 de grupuri. Se pot folosi `--rounds 773 --seconds 1000` pentru același număr de loturi. Jurnalele sunt în `logs/prefix.log` și `logs/rankfit.log`.

Pentru evaluare cu greutățile arhivate, comenzile următoare folosesc cele două jumătăți disjuncte ale aceluiași lot. Rulează din directorul `solver` într-un mediu CUDA.

```sh
root="$PWD"
out="$(mktemp -d)"
(
  cd four
  for i in 0 1
  do
    python "$root/code/late_bench.py" --inputs "fresh$i.npy" \
      --modes retire diverse adapt --width 131072 --out "$out/four$i.jsonl"
    python "$root/code/late_bench.py" --inputs "fresh$i.npy" \
      --modes rank union --width 131072 --out "$out/rank$i.jsonl"
  done
)
```

În modul `union`, cele trei treceri folosesc orientările 0, 8 și 16. Fiecare păstrează o soluție directă și propune poziții reduse. Se păstrează prefixul cel mai scurt al fiecărei poziții reduse, împreună cu orientarea sa. Urmează o singură căutare comună a finalului în ambele sensuri. Toate trecerile împart limita de 15 secunde. Fișierele `fresh-a`, `fresh-b`, `big-a`, `big-b` și `fresh.tsv` provin din etapa anterioară.

## 5×5, 6×6 și 7×7

```sh
root="$PWD"
out="$(mktemp -d)"
cp nx/*.npz nx/geometry.json nx/inputs/full*.npy "$out/"
(
  cd "$out"
  python "$root/code/six_select.py" --inputs full5.npy --size 5 --width 262144 \
    --keep 4096 --modes handoff --out handoff5.jsonl
  python "$root/code/six_select.py" --inputs full6.npy --size 6 --width 131072 \
    --keep 4096 --modes handoff --out handoff6.jsonl
  python "$root/code/n_solve.py" --inputs full7 --variant contacts --nx handoff \
    --width 131072 --keep 4096 --restarts 4 --out handoff7.jsonl
)
```

Înlocuirea lui `handoff` cu `relay` reproduce configurația de referință. Fiecare fișier de ieșire trebuie să aparțină unei singure configurații.

## 12×12 până la 23×23

`nx_epoch.trials()` enumeră configurațiile. Toate folosesc pentru început `nx_stage 64 64 90000`, în afară de testul `splice`, cu `nx_splice 64 64 90000`. Programele citesc șiruri de culori, câte unul pe linie. În fiecare fișier TSV din `nx/wide` sau `nx/splice` sunt mărimea, secundele și mutările. Prefixele se pot reface pe CPU, înaintea căutării cu rețelele salvate.

```sh
root="$PWD"
out="$(mktemp -d)"
python code/nx_hybrid.py --folder nx/inputs --out "$out" --sizes 12 20 \
  --native "$root/native/target/release/examples/nx_splice" --limits 64 64 90000
```

Pe 12 și 20 folosim lățimea 131.072 și păstrăm până la 4.096 de ieșiri, pe 16 și 19 folosim 65.536 și 2.048. Variantele pentru `--nx` sunt `compact`, `broad,compact`, `broad,compact,random`, `broad,compact,geometry` și `broad,compact,depth`. Exemplul de mai jos rulează varianta geometrică la 20×20.

```sh
root="$PWD"
out="$(mktemp -d)"
cp nx/*.npz nx/geometry.json nx/wide/staged20.npy "$out/"
(
  cd "$out"
  python "$root/code/n_solve.py" --inputs staged20 --variant axes,delay,pool,contacts,bands,joint \
    --nx broad,compact,geometry --width 131072 --keep 4096 --restarts 4
)
```

Pe 13 și 23 fiecare poziție trece succesiv prin cele patru metode din `nx_matched.OPTIONS`, pe o singură placă. Ordinea se rotește cu indicele poziției. Se pot reproduce separat primul și al doilea lot folosind `nx/wide` și `repeat/nx/wide`. Greutățile sunt comune loturilor. Exemplul folosește al doilea lot.

```sh
root="$PWD"
out="$(mktemp -d)"
cp nx/*.npz nx/geometry.json repeat/nx/wide/staged*.npy "$out/"
(
  cd "$out"
  python "$root/code/nx_matched.py" 13 0 4 --out matchC.jsonl
  python "$root/code/nx_matched.py" 23 0 2 --out matchA.jsonl
  python "$root/code/nx_matched.py" 23 2 4 --out matchB.jsonl
)
```

`matched` și `repeat/matched` păstrează ordinea efectivă a încercărilor. `records` și `repeat/records` conțin aceleași rânduri separate pe metode. Identitatea ordinii și a datelor se verifică prin `nx_matched.split_records`. Reexecutarea pe alt GPU poate schimba selecția dintre candidații cu scoruri apropiate. Pentru replicarea exactă a tabelelor se folosesc rezultatele arhivate.

Fișierul `logs/commands.tsv` enumeră comenzile de calcul folosite în directoarele temporare de pe GPU. În `estimate.tsv`, tarifele și volumele transferate sunt estimări pentru această etapă, inclusiv încercările reluate.
