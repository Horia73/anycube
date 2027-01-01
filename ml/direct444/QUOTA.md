# Reproducerea testelor 4×4 cu trei sferturi de tură târzii

[Rezultate și interpretare](../../bench/direct444-quota.md)

Lucrează dintr-un director separat pentru fiecare rulare GPU. Setează `PYTHONPATH` la calea absolută a directorului `ml/direct444`. Mediul de test folosește Python 3.11, PyTorch 2.7.1, CUDA 12.6, CuPy 13.6 și NumPy. Folosește câte un fișier nou pentru fiecare ieșire. Timpii, ordinea între candidații cu scoruri egale și traseele pot varia. Testele locale folosesc Python 3.12 și executabilul Rust `anycube`.

## Intrări și greutăți

Fiecare fișier de stări conține un tablou NumPy de tip `uint8` cu câte 96 de numere de la 0 la 5 pe linie, în ordinea URFDLB. Pentru testul principal, reconstruiește primele 100 din coloana `scramble` a [arhivei](../../bench/direct444-reopen.tsv). Urmează primele 50 din [fișierul de poziții al lui Zuko](https://github.com/juanAntonio14406/zuko-4x4x4-solver/blob/main/benchmarks/scrambles_1000_seed42.txt). Pentru pilot, folosește primele 16 poziții din [lotul de dezvoltare](../../bench/direct444-branches.tsv).

```python
import csv
from pathlib import Path
import numpy as np
from cube import Cube
from opening_data import facelets

cube = Cube(Path("geometry.json"))
def tsv(name):
    with open(name) as f:
        return list(csv.DictReader(f, delimiter="\t"))
archive = np.stack([cube.apply(r["scramble"]) for r in tsv("direct444-reopen.tsv")])
published = Path("scrambles_1000_seed42.txt").read_text().splitlines()
zuko = np.stack([facelets(line.split()[1]) for line in published[:50]])
pilot = np.stack([facelets(r["facelets"]) for r in tsv("direct444-branches.tsv")[:16]])
np.save("archive.npy", archive)
np.save("zuko.npy", zuko)
np.save("paired.npy", np.vstack([archive, zuko]))
np.save("dev.npy", pilot)
```

Greutățile vechi sunt cele din [experimentele cu rotiri târzii](XTEND.md), [modelul intermediar](../../bench/direct444-middle.md) și [hibridul spațial](../../bench/direct444-branches.md). Amprentele SHA-256 ale celor două modele principale sunt `800720ceec7e6779f68b05fbd1a1a13702b77777f0e9101c63acf3319b756ce2` pentru `full.npz` și `3d1ee41aee49d1f9bb79cd504ef37c9b07a1a8d413baef11ebaf9579780a65bc` pentru `mixed.npz`. Arhiva locală a experimentului conține greutățile, inclusiv varianta adaptată `deferred.npz` cu amprenta `03fec0c01f83626b6cda51c137125a67954cbed487202034d8d5fde6e4c2a805`.

## CUDA

Antrenarea este opțională pentru refacerea comparațiilor cu greutățile salvate. `deferred_opening` pornește din `full.npz` și scrie un model separat. Pentru testarea oarbă, transferă pe GPU doar codul necesar, geometria, greutățile și fișierul de stări. Rulează separat diagnosticele de la final, care primesc informații din soluțiile cunoscute.

```sh
python -m deferred_opening --out deferred.npz
python -m unrestricted --inputs dev.npy --count 16 --width 65536 --modes quota free hint soft expert --out pilot.jsonl
python -m unrestricted --inputs dev.npy --count 16 --width 65536 --modes quota free soft --profile --opening deferred --out deferred.jsonl
python -m unrestricted --inputs dev.npy --count 16 --width 65536 --modes quota early middle blend tilt --profile --out switch.jsonl
python -m unrestricted --inputs paired.npy --width 131072 --profile --modes quota free --out paired.jsonl
python -m unrestricted --inputs archive.npy --width 131072 --opening-width 524288 --modes quota --out wider.jsonl
python -m cuda444.fresh --inputs zuko.npy --seconds 8 --out hybrid.jsonl
```

Pe H200 am aplicat `python -m cuda444.quota_sweep --inputs inputs.npy --plan retry --seconds 42` pe a doua din trei subliste intercalate, începând de la zero, ale celor 17 poziții cu lungimea 39 din arhivă. Pentru sublistele 0 și 2, concatenate în această ordine, am folosit 32 s. Pentru cele 21 cu peste 38 la prima trecere hibridă pe lotul Zuko am folosit `--plan new --seconds 24` în două subliste intercalate. Selecția folosește lungimea obținută de hibridul nostru. Fiecare rulare produce propriul `fresh.jsonl`. Logurile se pot reuni după amprenta celor 96 de culori. La o nouă rulare se aleg cazurile peste prag din acea rulare.

```sh
python -m quota_recovery --prepare direct444-reopen.tsv --inputs probes.npy
python -m quota_recovery --inputs probes.npy --out recovery.jsonl
python -m quota_recovery --prepare direct444-reopen.tsv --inputs roots.npy --targets targets.npy
python -m opening_bench --inputs roots.npy --trace targets.npy --modes full deferred --limit 15 --width 131072 --out trace.jsonl
```

## Verificare locală fără antrenare

Din directorul logurilor, cu variabila `REPO` setată la rădăcina proiectului, folosește [CSV-ul public](https://github.com/juanAntonio14406/zuko-4x4x4-solver/blob/main/benchmarks/zuko_v5_0_max_1000_pc.csv) doar pentru verificare. Rezultatele se scriu separat de tabelele publicate în proiect.

```sh
python -m quota_report --geometry geometry.json --bench "$REPO/bench" \
  --exe "$REPO/target/release/anycube" --scrambles scrambles_1000_seed42.txt \
  --reference zuko_v5_0_max_1000_pc.csv --paired paired.jsonl --hybrid hybrid.jsonl \
  --pilots pilot.jsonl deferred.jsonl switch.jsonl --wider wider.jsonl \
  --recovery recovery.jsonl --trace trace.jsonl --retry retry1.jsonl retry02.jsonl \
  --followup followup0.jsonl followup1.jsonl --out verified
```
