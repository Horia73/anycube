# Experimente 4×4, 5×5, 6×6, 7×7 și NxN

[Raport](../../bench/late-turns.md) · [Plan pentru transfer](../../bench/nx-hypothesis.md)

În arhiva locală `Cube-Experimente.zip`, pornește din directorul `solver`. Acesta conține codul în `code`, verificatorul Rust în `native`, modelele în `four` și `nx`, răspunsurile în `records` și rezultatele verificate în `bench`. Geometriile și greutățile omonime din cele două directoare se referă la cuburi diferite. Folosește un mediu Python separat, Python 3.11 sau mai nou. Versiunile pe GPU au folosit PyTorch 2.7.1, CUDA 12.6 și, pentru 4×4, CuPy 13.6.0.

## Verificare fără antrenare sau GPU

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements.txt
cargo build --manifest-path native/Cargo.toml --release --no-default-features --locked \
  --bin anycube --example nx_stage --example sample444
exe="$PWD/native/target/release/anycube"
python code/nx_trials.py . --verify "$exe" --out results.tsv --lifts lifts.tsv
python code/nx_pairs.py bench --rows results.tsv --out pairs.tsv
python code/late_probe.py verify --home four --reference bench/direct444-branches.tsv \
  --rows logs/probe.jsonl --out probe.tsv --exe "$exe"
cmp results.tsv bench/late-turns.tsv
cmp pairs.tsv bench/late-pairs.tsv
cmp probe.tsv bench/late-probe.tsv
cmp lifts.tsv bench/nx-even-lifts.tsv
```

Pentru lotul 4×4, `four/panel.bin` conține octeții folosiți la generare. Comanda `native/target/release/examples/sample444 64 < four/panel.bin` reconstruiește pozițiile și rulează AnyCube. Soluțiile dependente de ordinea căutării sau de timp pot varia. Pentru 5–20 verificatorul reconstruiește pozițiile din semințe. `nx_trials.py` verifică greutățile și opțiunile din înregistrările GPU, lungimile, pozițiile intermediare și toate soluțiile pe fețele cubului fizic. Verificarea Rust inversează cuvintele și compară poziția obținută cu intrarea până la alegerea orientării culorilor. `nx_pairs.py` compară numai aceleași culori la toate pozițiile. În experimentele pe benzi verifică și egalitatea prefixelor.

## 4×4 pe CUDA

Pornește din `solver` după instalarea dependențelor CUDA. Rulările de inferență folosesc greutățile deja antrenate. Pentru o poziție proprie se poate folosi un fișier NumPy cu un rând de 96 numere `uint8`, câte o valoare 0–5 pentru fiecare pătrat din ordinea URFDLB, întocmai ca în `fresh0.npy`.

```sh
python -m pip install -r cuda-requirements.txt
(
  cd four
  python ../code/late_bench.py --inputs fresh0.npy --modes base deep reserve require race \
    --width 131072 --outer 524288 --out repeat-a.jsonl
  python ../code/late_bench.py --inputs fresh0.npy --modes race \
    --width 524288 --outer 1048576 --out repeat-large-a.jsonl
  python ../code/late_probe.py search --out repeat-probe.jsonl
)
```

Repetă primele două căutări cu `fresh1.npy` și fișiere de ieșire diferite pentru a doua jumătate. Modurile `deep` și `bare-mix` nu cheamă un solver separat de 3×3. Căutarea `race` salvează atât soluția directă, cât și rezultatul final după încercarea pe cuburi reduse. Pentru cele 32 de blocuri pare folosește `--inputs ../bench/nx-even-top32.npy --modes bare bare-mix bare-free`. Proba controlată primește doar stările. Soluțiile cunoscute sunt folosite la verificare.

Pentru refacerea antrenărilor, numai pe CUDA, comenzile din `four` sunt `python ../code/late_walks.py --style mixed --steps 16384 --out repeat-mixed.npz` și echivalentul cu `--style free --out repeat-free.npz`. Ambele pornesc din `teacher.npz`. Duratele și ultimele cifre ale parametrilor pot varia.

## 5×5, 6×6 și 7×7

```sh
python code/six_select.py --folder nx --inputs nx/lot0/blind5.npy --size 5 \
  --width 1048576 --keep 32768 --modes relay-adapt --out repeat5.jsonl
python code/six_select.py --folder nx --inputs nx/lot0/blind6.npy --size 6 \
  --width 1048576 --keep 32768 --modes relay-adapt --out repeat6-a.jsonl
python code/six_select.py --folder nx --inputs nx/lot1/blind6.npy --size 6 \
  --width 1048576 --keep 32768 --modes relay-adapt --out repeat6-b.jsonl
cp nx/inputs/full7.npy nx/
python code/n_solve.py --folder nx --inputs full7 --variant contacts --nx relay \
  --width 524288 --keep 16384 --restarts 4 --out repeat7.jsonl
```

Rulările de control 5 și 6 folosesc `nx/inputs/full5.npy` sau `full6.npy`, modul `relay`, 4.096 de ieșiri și lățimea 262.144 sau 131.072. Rularea la lățime mică pe 7 folosește 131.072 și 4.096. Aceste comenzi acceptă și `--device cpu` cu un buget mai mic de căutare.

## Cuburi mari

Obține o stare în format text din prima poziție a lotului de 12. Comanda de mai jos include începutul Rust și continuarea pe CPU, exact la dimensiunile căutării de pe Mac. Pentru 20×20 pe CUDA, folosește starea dorită, `--device cuda --limits 128 192 245760 --width 262144 --keep 8192`. Pentru 12×12 cu prefix extins, păstrează aceste limite și folosește `--width 131072 --keep 4096`.

```sh
state=$(python -c 'import numpy as np; print("".join("URFDLB"[v] for v in np.load("nx/inputs/full12.npy")[0]))')
python code/nx_hybrid.py --folder nx --native native/target/release/examples/nx_stage \
  --device cpu --width 4096 --keep 192 --state "$state"
```

Pentru testul CPU pe 20×20, folosește primul rând din `nx/inputs/full20.npy` și opțiunile `--device cpu --limits 128 192 245760 --width 1024 --keep 64`. Ambele teste CPU păstrează prefixul configurației GPU comparate.

Pentru măsurarea controlată a lățimilor fizice, pleacă de la aceleași poziții intermediare. Se pot folosi `--nx compact` pentru alegeri fixe, `--nx broad,compact` pentru lățimi variabile sau `--nx broad,compact,cascade` pentru evaluarea suplimentară. La 20, primele șase poziții au prefixele vechi în `nx/wide`, iar cele extinse se află în `nx/expand`. Pe celelalte patru prefixele extinse sunt în `nx/confirm`.

```sh
cp nx/wide/staged20.npy nx/
python code/n_solve.py --folder nx --inputs staged20 --variant axes,delay,pool,contacts,bands,joint \
  --nx compact --width 131072 --keep 4096 --restarts 4 --out repeat20-fixed.jsonl
```

Rezultatul ultimei comenzi conține doar continuarea. Pentru lungimea completă trebuie adăugat prefixul extras de `prepare_roots` din fișierul corespunzător. Coloana `moves` din raport include deja acest cost.
