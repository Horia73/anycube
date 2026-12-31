# Solver neural pentru 5×5 și 6×6

Pachetul local `ml/direct444/runs/forecast/Cube-5-6-Learned.zip` conține
toate ponderile, codul și datele pentru reproducerea rezultatelor. Comenzile
de mai jos pornesc din directorul în care a fost extras. Au fost folosite
Python 3.11 sau mai nou, NumPy și PyTorch. Instanțele de antrenare au rulat
PyTorch 2.7.1 cu CUDA 12.6. Pentru inferență pe CPU se folosește FP32.
Pentru rezultatele raportate pe GPU se folosește CUDA cu BF16.

## Un singur cub

```sh
python code/six_run.py --size 5 --preset standard "Rw F Uw2 B2 U'"
python code/six_run.py --size 6 --preset standard "3Uw Rw F2 3Dw' U L"
python code/six_run.py --size 5 --preset small --device cpu "Rw F Uw2 B2 U'"
```

Intrarea folosește notația OBTM. Sunt acceptate U, R, F, D, L, B și
variantele lor late Rw, Uw etc. Pe 6×6 se pot roti și trei straturi,
de exemplu 3Fw2. Comanda convertește secvența în starea autocolantelor.
Doar starea ajunge în căutare. Câmpul `word` conține rezolvarea, iar
`moves` îi dă lungimea după simplificarea rotațiilor consecutive pe aceeași
axă. Soluția este verificată înainte și după simplificare. Codul de ieșire 2
cu un răspuns JSON și `word` nul indică epuizarea căutării. Nu există o
garanție de succes pentru toate cuburile.

| Opțiune | 5×5 | 6×6 |
|---|---|---|
| `small` | D, 8 192 / 256 | axe comune și simetrii, 8 192 / 256 |
| `standard` | D, 262 144 / 4 096 | axe comune și simetrii, 131 072 / 4 096 |
| `wide` | D, 1 048 576 / 32 768 | axe comune și simetrii, 1 048 576 / 32 768 |
| `all` | D și waves la ambele lățimi mari | două variante la 131 072, una la 524 288, una la 1 048 576 |

Numerele sunt lățimea fasciculului de căutare și limita de ieșiri păstrate.
În `waves`, pentru etapele intermediare, limita de ieșiri poate crește
până la minimul dintre lățime, opt ori limita normală și 65 535.
`all` folosește lista fixă `PLANS` din `code/six_run.py`, adună timpii
tuturor încercărilor și alege cea mai scurtă rezolvare verificată.
Comanda nu consultă AnyCube. Timpii din JSON exclud încărcarea ponderilor,
construirea indexului, simplificarea și verificarea finală din comandă.
`small` e potrivit pentru un test de instalare. Valorile mari pot necesita
o placă cu multă memorie și sunt lente pe CPU.

## Verificare fără antrenare

```sh
shasum -c SHA256SUMS
FLEX_ROOT=. PYTHONPATH=code python -m unittest -q test_six_run test_six_waves test_five_open test_five_mobile test_six_first test_five_shift test_six_order test_six_select test_six_axes_joint test_five_flex
python code/six_label_check.py
python code/six_rollout_audit.py .
python code/six_audit.py . --combined --out replay.tsv
cmp replay.tsv forecast.tsv
```

La ultimele două comenzi Python se poate adăuga
`--verify /cale/absoluta/anycube` pentru reconstrucție independentă în Rust.
Din rădăcina depozitului, binarul se construiește cu
`cargo build --release --no-default-features --locked --bin anycube`.
Jurnalele de antrenare se află în `train/`, configurațiile în
`trials.json`, iar rezolvările brute în `logs/`. Pozițiile se refac din
semințele declarate în `six_audit.py`. Verificarea controlează ordinea
cazurilor, identificatorii, sumele de control ale ponderilor, permutările,
lungimile și rezolvarea completă a autocolantelor. Rândurile
`combined5` și `combined6` sunt derivate din încercările individuale.
Cazurile se numără de la 0 în JSONL și de la 1 în TSV.

## Repetarea unei comparații pe GPU

```sh
python code/six_select.py --size 5 --modes base waves --inputs data/fresh5.npy --width 262144 --keep 4096 --out compare5.jsonl
python code/six_select.py --size 6 --modes factor axes-sym --inputs data/fresh6.npy --width 131072 --keep 4096 --out compare6.jsonl
python code/six_select.py --size 6 --modes axes-sym --inputs data/fresh6.npy --width 1048576 --keep 32768 --out wide6.jsonl
```

`six_select.py` completează un fișier întrerupt numai după reverificarea
rândurilor existente. Alege un nume de ieșire diferit pentru fiecare
configurație. Pentru piloți folosește `--count 12` și fișierele `data/dev5.npy`
sau `data/dev6.npy`. Repetarea unei căutări pe alt hardware poate schimba
ordinea candidaților cu scoruri apropiate. În jurnalele brute, fiecare
variantă păstrează răspunsul original al căutării, inclusiv eșecurile.
În testele `look` și `overlap` este folosit implicit `forecast.npz`.
Pentru varianta `narrow`, copiază `narrow.npz` sub numele `forecast.npz`
într-un director separat cu aceleași ponderi și folosește `--folder`.

## Antrenări pe CUDA

Pornește dintr-o copie separată a pachetului pentru a păstra ponderile
raportate. Fiecare comandă scrie în directorul curent. Cele nouă modele
principale primesc exemple sintetice în loturi de 4 096. Etichetele
provin din lungimea traseului invers și din mutarea inversă a ultimului
pas. Numărul de exemple procesate include poziții corelate pe același drum.
Nu reprezintă un număr de cuburi rezolvate optim.

```sh
python code/five_shift.py --steps 65536
python code/five_mobile.py --steps 49152
python code/five_open.py --steps 65536
python code/six_first.py --steps 65536
python code/six_axes_joint.py --steps 65536
for variant in walk parity fixed
do
  python code/six_deep.py --steps 49152 --width 1024 --blocks 4 --variant "$variant"
done
python code/six_deep.py --variant deep --steps 98304
```

Pentru cele două seturi de predictori ai costului rămas se pornește din
stări de 5×5 cu axele centrelor deja așezate și paritatea aripilor corectă.
Se păstrează numai traseele complete, deci distribuția depinde de lățimea
folosită la generare. Separarea se face după indicele original modulo 10.
Valorile 0–7 sunt pentru antrenare, 8 pentru validare și 9 pentru test.
Fiecare dintre cele patru etape are un predictor propriu, cu 800 de pași.

```sh
python code/six_rollouts.py --width 128 --count 32768 --seed 834561 --batch 512
python code/six_forecast.py --steps 800
mv forecast.npz narrow.npz
mv rollouts.npz train/narrow.npz
python code/six_rollouts.py --width 768 --count 16384 --seed 15927361 --batch 128
python code/six_forecast.py --steps 800
mv rollouts.npz train/wide.npz
```

Jurnalele și ponderile incluse permit reproducerea auditului. Reantrenarea
pe alt dispozitiv poate produce ponderi diferite, caz în care sumele de
control din jurnalele originale ar trebui să difere.
