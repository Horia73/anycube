# Solver neural și hibrid pentru cuburi cu cel puțin cinci straturi

Pentru noile experimente pe 5×5 și 6×6, vezi [instrucțiunile](FLEX.md)
și [rezultatele comparate pe aceleași poziții](../../bench/flex.md).
Variantele experimentale rulează separat de acest CLI.

Arhiva locală `Neural-Refined.zip` conține rețelele antrenate, geometria,
codul de inferență și aceste instrucțiuni. Pentru a reproduce testele
există separat `Cube-Refined-Research.zip`. Ambele sunt în
`ml/direct444/runs/relax` pe mașina de lucru.

## Utilizare

După extragerea arhivei de inferență, pornește din directorul cu
`n_cli.py`. Sunt necesare Python 3.11 sau mai nou, NumPy și PyTorch.
Pentru inferență pe NVIDIA se folosește CUDA cu BF16. Pe CPU se folosește
FP32. Următorul exemplu verifică instalarea pe CPU.

```sh
printf "3Rw U2\n" | python n_cli.py --size 6 --variant axes,joint --widths 128 --device cpu --first
```

Intrarea standard are o amestecare pe linie. În OBTM, `R`, `Rw` și
`3Rw` rotesc unul, două și respectiv trei straturi. `2` la sfârșit
înseamnă o jumătate de tură, iar apostroful inversează sensul.
Răspunsul JSON conține soluția în `word`, numărul de mutări și metoda.
Programul verifică toate culorile de pe cubul inițial și combină
rotirile consecutive care comută pe o axă. Lungimile brute din
`attempts` se măsoară înainte de această simplificare.

Pe CUDA, comenzile următoare folosesc configurațiile măsurate.
Varianta pentru 8×8 se poate folosi și pentru dimensiunile mai mari.
Pe 5×5 se folosește solverul existent fără `--variant`.

```sh
python n_cli.py --size 6 --variant axes,joint --widths 131072 --restarts 4 --device cuda --first < scrambles6.txt
python n_cli.py --size 6 --variant axes,joint,factor --widths 131072 --restarts 4 --device cuda --first < scrambles6.txt
python n_cli.py --size 7 --variant contacts --widths 131072 --restarts 4 --device cuda --first < scrambles7.txt
python n_cli.py --size 8 --variant axes,delay,pool,contacts,bands,joint --widths 131072 --restarts 4 --device cuda --first < scrambles8.txt
```

Pentru N ≥ 6, `--facelets` acceptă o poziție legală pe linie cu
6N² litere în ordinea URFDLB, fiecare față citită pe rânduri. Programul
verifică numărul de culori. O poziție imposibilă poate fi respinsă și
în timpul căutării. Opțiunea `--hybrid` primește calea către executabilul
AnyCube și necesită tabelele acestuia. Începe cu o rezolvare clasică
completă, apoi încearcă o continuare neurală din prima poziție a acelei
rezolvări în care centrele sunt pe axele lor și permutările aripilor
sunt pare. Păstrează soluția verificată mai scurtă și raportează metoda.
Pe cuburi mari, procesul consumă și timpul rezolvării clasice complete.

```sh
python n_cli.py --size 20 --variant axes,delay,pool,contacts,bands,joint --widths 131072 --restarts 4 --device cuda --first --facelets --hybrid /cale/către/anycube < states20.txt
```

Opțiunea separată `--native /cale/către/anycube` apelează solverul
clasic doar după eșecul tuturor căutărilor neurale. Fără aceste opțiuni,
un eșec produce `"word": null` și codul de ieșire 2 la sfârșitul lotului.
`--first` oprește încercările la prima continuare verificată.
Pe CPU lățimile implicite sunt 2.048 și 8.192. Pe CUDA sunt 131.072
și 262.144. Rezultatele pot diferi între dispozitive și între lățimi.
Nu există garanții de timp, de optimalitate sau de rezolvare pentru
toate pozițiile. Geometria acceptă N până la 100, testele ajung la 20.

## Reproducerea rezultatelor

Din rădăcina arhivei de cercetare, cu executabilul Rust al proiectului,
aceste comenzi verifică fișierele și reconstruiesc rapoartele. Pozițiile
de confirmare se află în `check/`. Cele trei 20×20 generate direct din
piese sunt în `uniform/`. Alte șase poziții de 20×20, cu experimentele
pe prima etapă, sunt în `axis/`. În `palettes/` se află cele trei variante
de alegere a culorilor pe 6×6. Numai fișierele de culori NPY intră în
căutarea de pe GPU. Pentru controalele hibride se adaugă la rezultat
întregul prefix clasic care a produs starea de intrare.

```sh
shasum -c SHA256SUMS
python code/n_refine_report.py . audit --verify /cale/către/anycube
python code/n_uniform_report.py . audit/uniform20.tsv --verify /cale/către/anycube
python code/n_axis_staging.py axis audit/axis-staging.tsv
python code/n_axis_staging.py axis audit/axis-full.tsv --weights . --verify /cale/către/anycube
python code/n_palette_report.py . audit/palettes6.tsv --verify /cale/către/anycube
python code/n_palette_uniform.py . audit/palettes6-direct.tsv --verify /cale/către/anycube
python code/obtm_deadlines.py . audit/obtm-deadlines.tsv
python code/n_uniform.py reproduction --size 20 --count 3 --seed 823649121
python code/n_solve.py --inputs full6 --variant axes,joint --width 131072 --keep 4096 --restarts 4 --out replica.jsonl
```

În arhiva de cercetare programul interactiv se rulează prin
`python code/n_cli.py --folder .`. Pentru antrenarea celor trei
specialiști noi într-un director separat, cu CUDA, se pot folosi
comenzile de mai jos. Salvează fiecare fișier înainte de comanda
următoare. Restul modelelor sunt reutilizate din experimentul anterior.

```sh
python /cale/către/code/n_joint.py
python /cale/către/code/n_contacts.py --size 7
mv contacts.npz contacts7.npz
python /cale/către/code/n_contacts.py --size 9
mv contacts.npz contacts9.npz
```
