# Căutare pe trasee pentru 6×6 și verificări pe 4×4

Pachetul local `Cube-Trajectories.zip` conține cod, modele, intrările, ieșirile brute, textele mutărilor și verificatorul nativ. Greutățile pentru 6×6 sunt în `weights/`. Cele pentru 4×4 sunt în `four/`. Comenzile de mai jos pornesc din directorul extras `solver/`. În depozitul Git, codul Python se află în `ml/direct444/`.

## Verificarea rezultatelor pe CPU

Cu Python 3.11 și Rust se pot regenera tabelele fără antrenare. Într-un mediu Python separat, rulează următoarele comenzi.

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements.txt
cargo build --manifest-path native/Cargo.toml --release --no-default-features --locked \
  --bin anycube --example check_outer_edits
python code/trajectory_report.py --bench bench --raw raw --out audit \
  --exe "$PWD/native/target/release/anycube"
for file in audit/trajectory-*.tsv
do
  cmp "$file" "bench/$(basename "$file")"
done
```

Verificatorul Python aplică fiecare soluție pe toate fețele. Rust reface starea de la care s-a plecat, aplicând soluția inversă pe cubul rezolvat. Sunt permise cele 24 de orientări finale corecte. Timpii sunt cei din înregistrări. Verificarea nu încearcă să îi reproducă.

## Testul independent pe 6×6

Cu PyTorch 2.7.1 și CUDA 12.6, pe A100, am împărțit 24 de poziții în patru loturi consecutive de câte șase. Parametrii impliciți ai comenzii sunt aceiași pentru toate. La reluare se poate folosi un singur proces.

```sh
python code/six_polish.py --folder weights --inputs weights/fresh.npy \
  --out repeat.jsonl --control
```

Pentru utilizarea curentă se omite `--control`. Se poate înlocui fișierul de intrare cu o matrice NumPy `uint8` de forma `(număr_cuburi, 216)`, câte un rând pentru fiecare stare legală. Ordinea fețelor este URFDLB, cu valori de la 0 la 5, câte 36 de poziții pe față în ordinea citirii. Exemplul de mai jos pornește de la o secvență dată și transmite algoritmului numai culorile.

```sh
PYTHONPATH=code python - <<'PY'
import numpy as np
from n_geometry import Geometry
cube = Geometry(6)
np.save("one.npy", cube.apply("Rw U 3Fw2 B Lw' D2")[None])
PY
python code/six_polish.py --folder weights --inputs one.npy --out one.jsonl
```

Generatorul de test folosește `n_uniform.direct(Geometry(6), 24, 912270011)`. După căutarea inițială `relay-adapt` cu lățimea 1.048.576, două căutări locale pornesc separat de la această soluție. Prima poate varia 17 lățimi și reia cel mult 13 pași. A doua variază 14 lățimi și reia cel mult 11 pași cu un sfert din lățimea fasciculului. Păstrăm inclusiv propuneri mai lungi pentru a încerca alte continuări. `six_recycle.py` folosește jumătate din lățimea inițială, iar `six_joint_finish.py` un sfert. Soluția returnată este cea mai scurtă verificată din acest lanț. Controlul `axes-sym` începe după stabilirea răspunsului. Metoda veche ia minimul dintre prima căutare și acest control. Nu trebuie confundată cu alegerea minimului din toate experimentele pe un lot.

## Continuări pe cele 32 de poziții deja studiate

```sh
python code/trajectory_report.py --bench bench --prepare first.jsonl
python code/trajectory_report.py --bench bench --prepare second.jsonl --raw raw
python code/six_rewrite.py --prepare bench --data reference.jsonl
python code/six_rewrite.py --folder weights --data reference.jsonl --out lifts.jsonl \
  --width 1048576 --keep 32768 --bits 17 --rewind 13 --route c
python code/six_splice.py --folder weights --data first.jsonl --out splices.jsonl \
  --width 1048576 --keep 32768 --extent 2
python code/six_splice.py --folder weights --data first.jsonl --out unchanged.jsonl \
  --width 1048576 --keep 32768 --extent -1
python code/six_recycle.py --folder weights --data first.jsonl --out pool.jsonl \
  --width 524288 --keep 16384
python code/six_joint_finish.py --folder weights --data first.jsonl --out edges.jsonl \
  --width 262144 --keep 8192 --extra 4
python code/six_recycle.py --folder weights --data second.jsonl --out combined.jsonl \
  --width 1048576 --keep 32768
python code/six_joint_finish.py --folder weights --data second.jsonl --out expanded.jsonl \
  --width 1048576 --keep 32768 --extra 3
```

Prima colecție reunește răspunsurile arhivate pentru aceleași culori. A doua include și soluțiile celor patru încercări complete din prima rundă. Bugetul pentru a genera aceste soluții este suplimentar. Tabelele de continuări nu măsoară timpul unei porniri de la zero.

Singura antrenare nouă a fost experimentul cu amânarea centrelor. Modelul rezultat se află în `weights/jump6.npz` și nu intervine în testul independent. Reantrenarea opțională cere CUDA.

```sh
python code/six_jump.py --folder weights --steps 12288 --batch 4096 --out trial.npz
python code/six_select.py --folder weights --inputs raw/blind6.npy --size 6 \
  --modes jump-adapt jump-fit --count 10 --width 262144 --keep 8192 --out jump-test.jsonl
```

## Verificarea finalurilor de 4×4

Pentru a repeta filtrarea cu cel mult patru înlocuiri sau ștergeri, se pot regenera intrările verificatorului exact. Prima generare a tabelelor native poate cere câțiva GB de memorie și disc.

```sh
python code/four_edits.py --folder four --reference bench/direct444-reopen.tsv \
  --edits 4 --vocabulary all --out four.jsonl --tsv four.tsv
native/target/release/examples/check_outer_edits <four.tsv >certified.tsv
cmp certified.tsv raw/all-four-certified.tsv
```

Pentru a repeta seriile extinse se folosește aceeași comandă cu `--equal` și câte un set de parametri din tabel. Se schimbă numele ieșirilor pentru fiecare serie. Toate fișierele TSV folosite de verificatorul nativ și toate răspunsurile sunt în `raw/`.

| Fișier | Parametrii după `--equal` |
|---|---|
| equal-all-four | `--vocabulary all --edits 4` |
| insert-free | `--insertions 1 --vocabulary all --edits 1` |
| insert-one | `--insertions 1 --vocabulary power --edits 3` |
| insert-axis | `--insertions 1 --vocabulary axis --edits 3` |
| insert-two | `--insertions 2 --vocabulary delete --edits 2` |

Pentru căutarea neurală bidirecțională, CuPy este necesar numai pe GPU.

```sh
python -m pip install -r cuda-requirements.txt
python code/four_dual.py --folder four --reference bench/direct444-reopen.tsv \
  --tail 17 --width 262144 --right 27 --model free.npz --out dual.jsonl
```

Lungimile sunt măsurate în OBTM. Nicio căutare cu fascicul finit nu garantează un rezultat optim. Egalitățile la selectarea candidaților pot fi departajate diferit pe alte GPU-uri.
