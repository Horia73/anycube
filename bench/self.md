# Învățare din soluțiile proprii pe 5×5 și 6×6

**Cu două căutări per cub am obținut 64,91 pe 5×5 și 99,50 pe 6×6.**
Pe 5×5 am combinat căutarea adaptată cu varianta ei cu tabel invers
și două alegeri ale ecuatorului. Pe 6×6 am combinat modelele inițial
și adaptat. Ambele configurații au rezolvat toate cele 32 de poziții.

**Pe 6×6, reantrenarea a economisit în medie 0,50 mutări. Pe 5×5, a
economisit 0,09 mutări.** Fiecare motor a primit numai starea cubului.
Am păstrat aceeași arhitectură și aceleași limite de căutare în comparația
dintre modelul inițial și cel reantrenat. Am măsurat separat efectul tabelului invers.

[Toate soluțiile și duratele](self.tsv) · [Metodă și reproducere](../ml/direct444/SELF.md) ·
[Verificator](../ml/direct444/six_study.py) · [Runda anterioară](forecast.md)

## Rezultatul pe cuburi complete

Fiecare celulă arată media mutărilor OBTM. O rotire de 90°, −90° sau
180° a unui bloc exterior se numără o dată. Permitem blocuri de până
la două straturi pe 5×5 și trei pe 6×6. Lățimea mare este 1.048.576,
cu 32.768 de ieșiri păstrate la limita de bază dintre etape.

| Căutare | 5×5 | 6×6 |
|---|---:|---:|
| AnyCube implicit, CPU | 66,44 | 108,47 |
| Rețele inițiale, o căutare | 65,25 | 100,31 |
| Rețele adaptate, o căutare | **65,16** | **99,81** |
| Cea mai scurtă dintre cele două rezolvări neurale | 65,16 | 99,50 |
| Ținta experimentului | 55 | 80 |

Pe **5×5**, reantrenarea a scurtat 3 soluții cu câte o mutare, a egalat
29 și a lungit 0. Pe 27 de cuburi a dat exact aceeași secvență. Intervalul bootstrap de 95% pentru diferența medie
este [−0,22, 0,00]. Toate lungimile individuale ale modelului adaptat
au fost între 63 și 67. Acesta a bătut AnyCube pe 25 de cazuri,
a egalat pe 4 și a pierdut pe 3.

Pe **6×6**, reantrenarea a scurtat 17 soluții, a egalat 5 și a lungit
10. Toate cele 10 pierderi au fost de o singură mutare. Dintre câștiguri,
9 au fost de o mutare, 7 de două și unul de trei. Intervalul pentru diferența medie este [−0,94, −0,06]. Lungimile au
fost între 96 și 103. Modelul adaptat a bătut AnyCube pe toate cele
32 de poziții, cu un avantaj mediu de 8,66 mutări.

Am calculat intervalele din 10.000 de reeșantionări ale diferențelor
pereche, cu sămânța 42. Ele descriu variația între cuburi la greutăți
fixe. Nu acoperă variația între antrenări sau efectul comparării mai multor
variante. Loturile anterioare sunt acum parțial incluse în antrenare,
așa că folosim exclusiv controale refăcute pe loturile noi.

## Cât timp a costat

| Lățime mare | 5×5, secunde/cub | 6×6, secunde/cub |
|---|---:|---:|
| Inițial | 8,41 | 21,28 |
| Adaptat | 11,26 | 21,30 |
| Ambele, inclusiv încercarea mai lungă | 19,67 | 42,58 |

Pe 5×5, căutarea inițială a folosit A100, iar cea adaptată RTX 4090.
Pe 6×6 am împărțit fiecare lot între A100 și RTX 4090. Duratele includ
căutarea, fără inițializarea modelelor și a tabelelor. Pentru o comparație
de viteză am rulat și toate variantele de mai jos pe câte un singur A100,
alternând ordinea de la un cub la altul.

| Variantă | 5×5 la 262.144 | secunde | 6×6 la 131.072 | secunde |
|---|---:|---:|---:|---:|
| Inițial | 66,56 | 2,17 | 103,94 | 2,57 |
| Adaptat | 66,50 | 2,16 | 103,22 | 2,54 |
| Adaptat și tabel invers pentru E | 66,69 | 2,02 | 103,47 | 2,48 |
| Adaptat, tabel invers și două alegeri ale ecuatorului | 66,50 | 2,03 | 103,22 | 2,48 |

Tabelul de rază 7 stochează 4.079.039 de continuări pentru 2.527.885
de coordonate ale etapei E. Cu ambele alegeri pentru ecuator, a păstrat
media modelului adaptat pe ambele dimensiuni la lățimea intermediară.
A redus numărul mediu de poziții evaluate de la 16,01 la 14,67 milioane
pe 5×5 și de la 20,87 la 20,19 milioane pe 6×6.

## A doua căutare pe 5×5

După analiza comparației intermediare, am testat și combinația de tabel
invers și două alegeri ale ecuatorului la lățime maximă pe 5×5. Rezultatul
este exploratoriu, pentru că am refolosit aceleași 32 de cuburi. Această
căutare a dat **65,09** mutări în 9,95 s/cub. A scurtat 6 soluții față de
căutarea adaptată directă, a egalat 21 și a lungit 5. Folosite împreună,
cele două căutări au dat **64,91** în 21,21 s/cub. Față de AnyCube,
combinația a câștigat pe 26 de cuburi, a egalat 4 și a pierdut 2.

Pentru reproducerea combinațiilor din introducere, `six_run.py` folosește
`--preset student-table` pe 5×5 și `--preset pair` pe 6×6. Cu o singură
căutare adaptată standard se folosește `--preset student` pe ambele.

## Ce a învățat modelul

Am generat două încercări pentru fiecare dintre 512 cuburi pe dimensiune.
Am inclus și soluțiile neurale pentru 44 de poziții din runda trecută.
Pentru fiecare rădăcină am păstrat cel mult două soluții distincte la
lungimea minimă găsită. Am reconstruit stările și mutările de antrenare
din aceste soluții și am ponderat mai mult rezolvările scurte.
AnyCube a servit exclusiv drept comparație și verificator de mișcări.

Pe 5×5, D pregătește simultan centrele și separarea muchiilor, P
împerechează muchiile ecuatoriale, iar E finalizează reducerea. Pe 6×6,
U aliniază centrele și reglează paritățile, iar T reduce stratul interior.
Rezolvarea proiectată pe 5×5 și etapa finală de 3×3 rămân în algoritm.

Pe cele **12 poziții de dezvoltare** pentru fiecare dimensiune am comparat
antrenarea directă, o variantă care penalizează abaterea de la estimările
inițiale și o variantă cu încă 478.444 de exemple de etapă pe 5×5 și
1.362.136 pe 6×6. Valorile de mai jos folosesc integral ponderile noi.
Controalele fiecărui experiment au rulat pe același GPU ca modelul aferent.

| Metodă | 5×5 inițial → nou | 6×6 inițial → nou |
|---|---:|---:|
| Imitație și predicția lungimii fiecărei etape | 67,58 → 69,67 | 106,17 → 105,00 |
| Imitație cu estimările inițiale ca reper | 67,58 → 67,75 | 105,92 → 106,42 |
| Aceeași regularizare cu date suplimentare | 67,58 → 67,67 | 105,92 → 105,50 |

Pe 5×5, prima metodă a dat 69,75 dacă schimbam doar D și 67,83 dacă
schimbam numai P și E. Am ales pentru test varianta cu date suplimentare,
interpolată cu 55% ponderi noi, care a atins 67,50 la dezvoltare, la
egalitate cu alte două configurații. Pe 6×6 am ales imitația directă cu
ambele rețele U și T, la egalitate cu adaptarea regularizată doar a lui T.

## Unde mai sunt mutări de câștigat

Pe 6×6, poziția ultimei rotiri de trei straturi s-a mutat în medie de la
52,81 la 52,72. Restul rezolvării s-a scurtat de la 47,50 la 47,09.
Așadar, aproximativ 0,41 din cele 0,50 mutări câștigate se văd **după**
ultima rotire de trei straturi. Această descompunere măsoară soluțiile
finale și nu izolează cauzal contribuția fiecărei rețele.

Următorul experiment util ar compara mai multe ieșiri ale aceleiași
etape, rezolvând fiecare continuare până la capăt. Ținta de învățare ar
fi diferența de cost total între ieșirile aceluiași cub. În runda aceasta
am predat mutările unor soluții bune și costul rămas în etapa curentă.
O singură soluție păstrată arată puțin despre alternativele eliminate.
Țintele de 55 și 80 rămân deschise, iar rezultatele sunt limite superioare
pe aceste poziții, fără o garanție de optimalitate.

## Resurse și verificare

Am folosit GPU-uri A100 și RTX 4090 închiriate spot. Pentru această
rundă, estimarea din prețurile ofertelor și duratele până la eliberare
este de aproximativ 0,54 USD pentru instanțe și 0,055 USD pentru
transferurile principale. Totalul de aproximativ 0,60 USD poate diferi de
factura finală. Include pornirile și încercările întrerupte.
Am verificat în Python și Rust 536 de rânduri pentru 5×5 și 436 pentru
6×6, inclusiv comparațiile și selecțiile cu mai multe încercări.
Acestea reprezintă 12 poziții de dezvoltare și 32 de test per dimensiune.
