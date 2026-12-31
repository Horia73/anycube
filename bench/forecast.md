# Rezolvări neurale pe 5×5 și 6×6

O singură căutare a obținut **65,41 mutări pe 5×5 și 100,19 pe 6×6**.
Cu patru căutări per cub și selecția celui mai scurt răspuns verificat,
mediile sunt **65,00 și 99,75**. Toate aceste variante au rezolvat cele 32
de poziții noi de fiecare dimensiune. Țintele de 55 și 80 rămân deschise.

[Rezolvări și timpi](forecast.tsv) · [Comenzi și verificare](../ml/direct444/FORECAST.md) ·
[Versiunea precedentă](flex.md) · [Codul căutării](../ml/direct444/six_select.py)

## Cât cumpără o căutare mai mare

Fiecare rând din cele două tabele folosește toate cele 32 de poziții ale
aceleiași dimensiuni. O mutare OBTM rotește unul sau mai multe straturi
de la exterior cu 90°, −90° sau 180°. Lățimea maximă a unei mutări este
două straturi pe 5×5 și trei pe 6×6. Timpii sunt medii de căutare per cub.

| 5×5 | Lățime | Mutări | Secunde | Dispozitiv |
|---|---:|---:|---:|---|
| AnyCube implicit | — | 66,72 | 0,51 | CPU |
| D, etapele B și C împreună | 262 144 | 67,22 | 2,64 | RTX 4090 |
| D cu ordonare după costul total | 262 144 | 66,59 | 2,79 | RTX 4090 |
| D | 1 048 576 | 65,66 | 7,50 | A100 |
| D cu ordonare după costul total | 1 048 576 | **65,41** | 7,69 | A100 |
| Patru căutări, cea mai scurtă rezolvare | — | **65,00** | 20,62 | suma timpilor GPU |

Pe 5×5, varianta de 65,41 a câștigat pe 24 de cuburi față de AnyCube,
a egalat pe 5 și a pierdut pe 3. Diferența medie a fost −1,31 mutări,
cu interval de 95% [−1,78, −0,81]. La lățime 262 144, ordonarea după
costul total a economisit 0,625 mutări față de D la aceeași lățime
[0,16, 1,09]. La lățimea maximă câștigul față de D a fost doar 0,25
[−0,28, 0,75]. Pe acest lot, alegerea lățimii explică o parte importantă
din progres.

| 6×6 | Lățime | Mutări | Secunde | Dispozitiv |
|---|---:|---:|---:|---|
| AnyCube implicit | — | 108,28 | 4,62 | CPU |
| Control neural cu etape separate U și B | 131 072 | 105,75 | 2,32 | A100 și RTX 4090 |
| U și B împreună, simetrii | 131 072 | **103,34** | 2,64 | A100 |
| Aceeași căutare cu T mare | 131 072 | 103,44 | 3,04 | A100 |
| Ordonare după costul total | 131 072 | 103,06 | 3,36 | A100 |
| Ordonare după costul total, T mare | 131 072 | 102,88 | 3,87 | A100 |
| U și B împreună, simetrii, T mare | 524 288 | 100,94 | 15,55 | RTX 4090 |
| U și B împreună, simetrii | 1 048 576 | **100,19** | 18,34 | A100 |
| Patru căutări, cea mai scurtă rezolvare | — | **99,75** | 39,57 | suma timpilor GPU |

Pe 6×6, la aceeași lățime de 131 072, reunirea U și B împreună cu
eliminarea duplicatelor simetrice a scurtat 27 de soluții și a lungit 5.
Diferența medie față de controlul neural a fost −2,41 [−3,44, −1,28].
La lățimea maximă, această variantă a câștigat pe toate cele 32 de poziții
față de AnyCube, cu diferența −8,09 [−9,06, −7,09]. Cea mai scurtă
soluție a avut 96 de mutări și cea mai lungă 104.

Cele patru încercări de pe 6×6 sunt cele cu U și B împreună și simetrii,
cu modelul obișnuit și modelul mare la 131 072, cel mare la 524 288 și
cel obișnuit la 1 048 576. Pe 5×5 se folosesc cele patru rânduri neurale
individuale. Acest rezultat este calculat din jurnale și verificat din nou
după simplificarea rotațiilor alăturate pe aceeași axă. În ambele cazuri
raportăm suma timpilor individuali măsurați pe dispozitive diferite.

Față de cea mai bună medie individuală pe fiecare dimensiune, cele patru
căutări scurtează răspunsul pe 8 din 32 de poziții la 5×5 și 11 din 32 la
6×6. Restul sunt egalități. Față de AnyCube implicit, ele câștigă pe 28,
egalează pe 3 și pierd pe 1 la 5×5. Pe 6×6 câștigă pe toate 32. Diferențele
medii sunt −1,72 [−2,19, −1,28] și −8,53 [−9,44, −7,59].

## Ce a făcut diferența pe 6×6

* [Modelul pentru axe](../ml/direct444/six_axes_joint.py) vede cele
  64 de centre rămase după fixarea axei dreapta–stânga. El urmărește
  simultan așezarea celorlalte două axe și paritatea a două seturi de
  aripi. Poate continua să rotească trei straturi în timp ce rezolvă o
  parte care anterior era tratată cu maximum două.
* [Eliminarea simetriilor](../ml/direct444/six_order.py) păstrează o
  singură ramură când două poziții se deosebesc prin rotații admise
  în etapa respectivă. Originalul și traseul rămân disponibile pentru verificare.
  La lățime 131 072, cel mai scurt prefix găsit până la alinierea axelor
  a scăzut în medie de la 34,16 la 32,41 mutări. Până la finalul reducerii
  interioare T, acesta a scăzut de la 54,44 la 51,84. Prefixul minim al
  unei etape poate aparține altei ramuri decât soluția finală.
* [Căutarea după cost total](../ml/direct444/six_waves.py) introduce
  fiecare candidat în etapa următoare la numărul de mutări deja plătit.
  Astfel o ramură care a consumat 12 mutări înainte și încă 2 acum
  concurează cu una care a consumat 10 înainte și încă 4 acum.
  O poziție mai scumpă nu mai poate bloca în tabel o sosire ulterioară
  mai ieftină doar fiindcă a început etapa mai aproape de țintă.
  Pe 6×6 cu T mare, câștigul de 0,47 față de varianta standard
  [−0,34, 1,31] rămâne incert.
* Rezolvarea continuă după T pe o proiecție de 5×5. În final folosim
  o rețea pentru rotații exterioare și un index invers. Toate rezultatele
  neurale provin din căutarea proprie. AnyCube este controlul separat și
  verifică independent soluțiile.

## Ce am antrenat și ce nu a funcționat

Cele nouă modele principale au procesat **2 281 701 376 de exemple** în
557 056 de pași cu câte 4 096 de exemple. Patru modele au rulat câte
65 536 de pași, patru câte 49 152 și cel mai mare 98 304. Această sumă
numără numai antrenările finalizate. Pozițiile provin din trasee inverse,
cu corelații între pașii aceluiași traseu. Etichetele nu certifică
optimalitatea. Antrenarea a folosit instanțe spot A100 și RTX 4090.

În urma analizei cu Claude Opus 5.6, am verificat o problemă la generarea
datelor pentru T. Din 16 384 de exemple vechi etichetate cu două mutări,
4 594 se puteau reduce în cel mult una. După eliminarea unei perechi
de rotații care comută pe aceeași axă, testul a găsit 0 din 16 384.
Acesta este un [test pentru adâncimea doi](../ml/direct444/six_label_check.py).
Nu spune câte etichete lungi sunt precise.

| Model sau test de dezvoltare | Rezultat |
|---|---|
| T cu generator corectat, separat | 104,92 față de 105,58 pe 12 cuburi |
| T cu semnal suplimentar de paritate, separat | 105,83 |
| T mic cu ambele schimbări | 105,83 |
| T mare cu 24,39 milioane de parametri, axe comune și simetrii | 102,75 pe 12 cuburi, 103,44 pe cele 32 noi |
| L și A împreună la începutul 6×6 | 103,75 cu simetrii față de 103,17 în controlul simultan |
| Suprapunerea etapelor finale pe 5×5 | 67,25 față de 67,33 pe 12 cuburi |
| Revenire cu patru mutări și toate cele 36 de rotații la D | 74,75 față de 67,33 |
| Revenire cu opt mutări la D | 74,92 |
| Revenire cu patru mutări plus păstrarea intrărilor inițiale | 11/12 rezolvate, un eșec la D |
| Reintroducerea intrărilor la costul lor real cu revenire de o mutare | 68,00 față de 67,58 |

La 6×6, unificarea L și A lasă toate cele 54 de rotații disponibile de la
început. Cu T mare și simetrii a dat 102,58 pe 12 poziții. Cu modelul
obișnuit, o revenire de patru mutări după L a dat 103,17, egal cu
referința rulată alături. Diferențele dintre controalele celor două
serii provin din căutări separate pe hardware diferit. Într-un alt test,
T mare cu U și B împreună dar cu L și A separate a dat 102,75.
Rezultatele pe 12 cuburi sunt exploratorii.

Pe cele 32 de poziții noi de 6×6, modelul T mare a adăugat în medie
0,094 mutări [−0,53, 0,69] față de T obișnuit cu axe comune și simetrii.
Timpii corespunzători, măsurați alternativ pe aceeași placă, au fost
3,04 și 2,54 secunde. Nu avem un câștig clar din mărirea modelului.

Am antrenat și opt predictori mici ai lungimii rămase. Din 32 768 de
porniri la lățime 128 am obținut 8 225 de trasee complete. Din 16 384 la
lățime 768 am obținut 13 889. Toate cele 22 114 au fost verificate în
Python și Rust. Pe testul rezervat din al doilea lot, la prima etapă,
rădăcina erorii pătratice medii a coborât de la 4,09 la 4,00 mutări,
cu o corelație de 0,21. Folosirea predicțiilor pentru selecție pe 6×6
a dat 105,33 față de 105,58 pe 12 poziții. Semnalul a fost slab.

## Limitele comparației

Tabelul are 1 292 de rânduri. Include 1 164 de încercări neurale,
64 de controale clasice și 64 de selecții derivate. O încercare neurală
din testele de dezvoltare a eșuat. Cele 1 291 de răspunsuri au trecut
verificarea în Python și Rust. Multe rânduri privesc același cub.

Loturile noi sunt generate direct din piese, cu semințele 5713052 și
5713053. Nicio poziție nu se repetă față de loturile de dezvoltare după
rotații ale spațiului sau culorilor. Piloții folosesc primele 12 poziții
de dezvoltare din fiecare dimensiune. Am încercat mai multe configurații
pe aceleași loturi de 32, inclusiv unele decise după rezultate parțiale.
Intervalele sunt descriptive, prin bootstrap pe perechi cu 10 000 de
reeșantionări și sămânța 42. Nu corectează selecția între variante.
Pentru o concluzie de publicat ar trebui fixată configurația și evaluată
pe un alt lot mai mare.

Căutările întrerupte pe instanțele spot au fost reluate de la ultima poziție
salvată și reverificată. Comparația cu AnyCube privește numărul de mutări la
configurația sa implicită pe CPU. Hardware-ul, timpul și volumul de
căutare diferă. Timpul pe GPU exclude inițializarea modelelor.
Soluțiile dau limite superioare pentru distanțele optime ale acestor
poziții. Nu cunoaștem distanțele optime.

Runda a consumat aproximativ 3,31 ore GPU cumulate. Estimarea este de
0,77 USD pentru instanțe și stocare, plus 0,20 USD pentru transferuri.
În pachet, `estimate.tsv` arată separat costul fiecărei închirieri
și al transferurilor principale. Calculul folosește durata până la eliberare,
tariful licitat cu stocare și dimensiunile pachetelor și rezultatelor, inclusiv
copiile intermediare. Nu cuprinde traficul de monitorizare, serviciile Claude
sau rundele anterioare. Factura Vast poate diferi de estimare.
