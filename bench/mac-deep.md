# Cât durează o rezolvare cu Deep pe Mac?

Pe 20×20, **Classic Full a luat 49,98%** din timpul aplicației AnyCube
instalate pe acest Mac. **Neural hybrid Rapid a luat 58,13%**, iar
**Neural hybrid Full a luat 65,41%**. Acestea sunt rapoarte între timpii
medii pe aceleași trei poziții. Toate cele trei variante au pierdut la
lungime pe primul cub față de aplicația instalată și au câștigat pe
următoarele două.

[Date complete și soluții](mac-deep.tsv) · [Lotul mai mare pentru Rapid](mac-hybrid.md)

## Rezultate

În fiecare celulă sunt **media mutărilor OBTM / media secundelor pe cub**.
Numărul de cazuri e mic, mai ales pentru 5×5, 7×7 și 20×20.

| Cub | Cazuri | AnyCube instalat, Normal | Classic Full | Neural hybrid Rapid | Neural hybrid Full |
|---|---:|---:|---:|---:|---:|
| 4×4 | 9 | 39,89 / 1,65 | 40,00 / 0,78 | 40,00 / 2,13 | 39,89 / 3,69 |
| 5×5 | 3 | 67,67 / 0,80 | 67,00 / 0,41 | 66,67 / 1,03 | 66,00 / 2,48 |
| 6×6 | 6 | 110,00 / 3,65 | 108,00 / 1,94 | 105,67 / 2,97 | 104,67 / 4,36 |
| 7×7 | 3 | 151,00 / 3,31 | 152,67 / 2,49 | 150,00 / 4,70 | 149,67 / 7,41 |
| 20×20 | 3 | 1.757,67 / 35,91 | 1.745,00 / 17,95 | 1.741,67 / 20,87 | 1.742,33 / 23,49 |

Pe 4×4, Full din familia Neural hybrid a egalat media aplicației instalate.
A câștigat o dată, a pierdut o dată și a egalat șapte rezultate.
Pe 6×6, a îmbunătățit toate cele șase soluții instalate. Față de
Neural hybrid Rapid, a scurtat trei și a egalat trei. Media rămâne peste
ținta de 100 de mutări.

Pe 20×20, diferența dintre familii a fost mică față de diferența dintre
versiuni. Classic Full a economisit în medie 12,67 mutări față de aplicația
instalată. Rapid a câștigat încă 3,33 mutări. Full a fost mai lent
decât Rapid și a dat soluții de 1.740, 1.749 și 1.738 de mutări față
de 1.739, 1.752 și 1.734. Căutarea mai largă schimbă și ce poziții
sunt eliminate. O soluție Rapid poate ieși din selecția Full.

## Ce am măsurat

Pe M1 Pro cu 16 GB am rulat separat executabilul din AnyCube 0.2.0
instalat și executabilul nativ Hybrid din revizia `2f794d9b`.
Ambele afișează aceeași versiune în pachet. Noua interfață redenumește
modurile fără să schimbe căutarea. Coloanele din fișier sunt
`installed` pentru aplicația instalată, `normal` pentru Classic Full,
`rapid` pentru Neural hybrid Rapid și `deep` pentru Neural hybrid Full.
În tabelul anterior, „Normal” însemna Classic Full din ramura curentă.

Am folosit 7 × N² mutări de amestecare și sămânța 31208100 + N. Cazurile
se suprapun cu testele anterioare, inclusiv cu pilotul pentru 7×7.
Nu le adunăm la numărul de cazuri independente. Fiecare mod a avut o
încălzire separată pe prima poziție exclusă din raport. Modurile curente
au început pe rând fiecare serie de trei cuburi. Aplicația instalată a
rulat separat după ele, cu o copie a tabelelor și propriul proces.
Încălzirea acoperă inclusiv generarea tabelelor lipsă. Ordinea rulărilor
și încărcarea laptopului pot influența timpii.

Timpii includ schimbul de mesaje cu procesul de calcul, rezolvarea și
verificarea internă. Am exclus animația, pornirea aplicației și verificarea
independentă. Toate cele 96 de soluții cronometrate au trecut atât
verificarea nativă cât și reluarea pe fiecare sticker în Python.

## Reproducere

Înlocuiește căile cu cele ale celor două executabile și ale tabelelor.
Folosește câte un director de tabele pentru fiecare versiune.

```sh
m=ml/direct444
ANYCUBE_NEURAL_TRACE=1 python3 "$m/local_bench.py" "$HYBRID" target/current \
    4:9 20:3 6:6 5:3 7:3 --deep --seed 31208100
ANYCUBE_TABLES="$OLD_TABLES" python3 "$m/local_bench.py" "$STOCK" target/installed 20:3 4:9 6:6 5:3 7:3 \
    --only-normal --generator "$HYBRID" --seed 31208100
python3 "$m/local_report.py" target/current/local-*.tsv \
    --installed target/installed/local-*.tsv --save target/paired.tsv
python3 "$m/local_report.py" bench/mac-deep.tsv
```

Raportul marchează soluțiile aplicației vechi cu `installed` și verifică
dacă pozițiile au aceleași culori în exact aceeași ordine.
