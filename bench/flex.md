# Unde pierdem mutările pe 5×5 și 6×6

**Pe 5×5 am câștigat 0,625 mutări în medie față de solverul neural
anterior. Pe 6×6 păstrăm algoritmul anterior.** Niciuna dintre variante
nu ajunge la ținta de 55 sau 80. Cel mai clar rezultat pentru proiectarea
următoarei căutări e că pe 6×6 putem face ultima mutare de trei straturi
cu 4,72 mutări mai devreme, dar plătim 7,78 mutări în plus după ea.

[Toate cele 616 încercări](flex.tsv) · [Reproducere](../ml/direct444/FLEX.md) ·
[Raport generat din jurnale](../ml/direct444/five_flex_report.py) ·
[Limitele pentru rotații late](obtm-deadlines.md)

## 5×5 pe două loturi independente

Măsurăm mutări OBTM. O rotație de 90°, −90° sau 180° a unuia sau
mai multor straturi pornind de la exterior costă o mutare. Cel mult
două straturi sunt permise pe 5×5 și trei pe 6×6. Pozițiile se
generează din piese, fără istoric de amestecare. Niciun model din
experiment nu a fost antrenat pe răspunsurile AnyCube.

| Lățime 262 144, câte 4 096 de candidați păstrați | Primul lot, 32 | Confirmare, 32 | Toate 64 | Reușite |
|---|---:|---:|---:|---:|
| Solverul neural anterior, B apoi C | 67,81 | 67,69 | 67,75 | 64/64 |
| Noul model D, B și C împreună | 66,97 | 67,28 | **67,13** | 64/64 |
| AnyCube clasic, configurație implicită | 66,44 | 66,81 | **66,63** | 64/64 |

D a scurtat 36 de soluții față de modelul anterior, a egalat 13 și a
lungit 15. Diferența medie D minus vechiul model a fost −0,844 pe primul
lot și −0,406 pe al doilea. Pentru al doilea lot singur intervalul de
95% este [−0,97, +0,19]. Pe cele două loturi reunite intervalul este
[−1,05, −0,19]. Față de AnyCube clasic, D rămâne cu 0,50 mutări mai
lung în medie [0,125, 0,875]. Folosim bootstrap pe perechi, cu 10 000
de reeșantionări și sămânța 42. Intervalele sunt descriptive, fără
corecție pentru explorarea mai multor variante.

Pe primul lot, D a rulat pe A100 SXM4, iar controlul lat pe A100 PCIe.
Pe lotul de confirmare au rulat alternativ pe aceeași A100 PCIe. Aici
D a făcut 15,29 milioane de evaluări per cub față de 23,40 milioane,
în 2,04 s față de 2,01 s. Rețelele sunt de mărimi diferite. Numărul de
evaluări nu se traduce proporțional în timp. Timpii includ căutarea
sincronizată cu GPU, fără construcția modelelor. Hardware-ul și
bugetul de calcul al solverului clasic diferă, deci comparăm în primul
rând numărul de mutări. [Rezultatul anterior de 65,08](skeleton5.md)
a selectat soluții din multe rulări pe alte poziții.

### Ce s-a schimbat

A fixează axa centrelor R/L. B fixează restul axelor și paritatea
aripilor. C separă cele două jumătăți ale aripilor și restrânge
aranjamentul centrelor R/L. P împerechează cele patru muchii de la
ecuator și restrânge centrele laterale. E termină reducerea. Z încheie
cu rotații exterioare, folosind rețeaua și un index invers.

Din analiza făcută cu Claude Opus 5.6 am testat reprezentarea fiecărei
aripi prin relația sa cu cele 12 piese centrale de pe muchii. Un element
al matricei 24 × 12 valorează +1 dacă perechea de culori corespunde în
aceeași direcție, −1 în direcție inversă și 0 în rest. Astfel dispare
evaluarea explicită a 2 048 de etichetări la fiecare candidat din B.
[Modelul D](../ml/direct444/five_bridge.py) decide și ordonarea axelor
rămase în aceeași căutare. Poate roti Rw și Lw cu ±90° mai târziu.

Pe primul lot la lățime 131 072 și pe același GPU, am măsurat 68,375
pentru metoda veche și 67,969 pentru D, cu 16,20 și respectiv 8,02
milioane de evaluări per cub. La lățime dublă pe cele 64 de poziții,
ultima rotație lată de ±90° a trecut de la indicele mediu 18,875 la
21,75. A depășit pragul 20 în 40/64 de soluții față de 0/64. Totuși,
în niciuna nu a trecut de 26 și toate au terminat cu cel puțin 13
mutări exterioare. O metodă care ar respecta **întotdeauna** aceste
două restricții ar avea media de cel puțin 56,2657 pe populația uniformă,
prin [numărarea cuvintelor](obtm-deadlines.md) cu Q = 26 și M = 13.
Observațiile pe eșantion nu sunt o demonstrație a acestor restricții
pentru model.

### Pilot pe 12 amestecări cunoscute

Acestea sunt poziții de dezvoltare, distincte de cele 64. Fiecare
dintre cele trei serii a inclus controlul la lățime 131 072, cu 68,00
în fiecare serie. Raportăm separat toate variantele. Cele zece eșecuri
ale căutării către trei obiective simultane au fost la etapa R.

| Variantă | Rezolvate | Medie pe lot complet |
|---|---:|---:|
| C fără etichete, după B | 12/12 | 68,42 |
| D direct după A | 12/12 | 68,33 |
| D după revenirea cu până la 4 mutări în B | 12/12 | 68,25 |
| D pornind de la B complet | 12/12 | 68,33 |
| R, adică B+C+P, direct după A | 2/12 | — |
| R după B | 12/12 | 68,17 |
| R după C | 12/12 | 67,83 |
| Noul E cu mutările inițiale | 12/12 | 68,33 |
| Noul E cu mutările late U/D | 12/12 | 68,33 |
| P extins și noul E, doar jumătăți de tură adăugate | 12/12 | 68,42 |
| P extins și noul E, toate mutările U/D adăugate | 12/12 | 68,33 |

## Ce permite etapa de la ecuator

Am testat o a doua propunere a lui Claude. În E, adăugăm toate cele
șase mutări late U și D. Înainte de a modifica P, putem arăta exact
de ce această extindere singură nu îmbunătățește lungimea optimă.

După P obișnuit, patru muchii de la ecuator sunt împerecheate.
Cele 32 de centre laterale aparțin mulțimii de 36 de configurații
generate din starea rezolvată prin mutări E. Opt centre de pe rândul
median determină unic configurația dintre cele 36. Păstrăm 110 din cele
150 de autocolante, lăsând deoparte celelalte 24 de centre laterale
și cele 16 autocolante ale aripilor de la ecuator.

Pentru fiecare generator din E extins, mulțimea celor 110 de poziții
este închisă și permutarea este aceeași dacă înlocuim Uw și Dw cu U și D
de aceeași putere. Așadar egalitatea rămâne adevărată pentru un cuvânt
de orice lungime. Cuvântul restrâns păstrează împerecherea la ecuator
și nu scoate centrele laterale din cele 36 de configurații. Dacă originalul
ajunge la reducere, cele opt centre observate determină și restul, iar
aripile rămân împerecheate cu aceleași muchii centrale. Colțurile și
mijloacele muchiilor sunt identice. Același final Z funcționează, la
același cost sau mai mic după simplificare. Argumentul privește
**doar intrările P obișnuite**. Două căutări neurale cu ramificări
diferite pot găsi răspunsuri de lungimi diferite.

[Verificarea prin permutări](../ml/direct444/five_slab.py) testează
fiecare generator. Cu o căutare inversă până la 5 mutări pe proiecția
formată din centrele laterale și relațiile aripilor cu muchiile centrale,
am admis 8 305 semnături compatibile cu C folosind în plus doar Uw2 și
Dw2, respectiv 8 433 cu toate cele șase mutări. Ambele includ cele
36 inițiale. Un drum invers este un certificat pentru proiecție, fără
a garanta că întreaga reducere este ușoară. Am păstrat vechiul model P,
antrenat pentru obiectivul restrâns. În cele 12 cazuri, relaxarea P cu
toate cele șase mutări a dat aceeași medie ca schimbarea modelului E
singur. Nu putem deduce că un model antrenat pentru noul P ar da la fel.

## 6×6 pe 32 de poziții

Am refolosit [lotul legal eșantionat direct](palettes6.md) și am
rerulat controlul, la lățime 131 072 și cu 4 096 de candidați.
T rezolvă centrele interioare, împerechează aripile interioare,
verifică paritățile și aduce perechile de centre oblice la culori
egale. Astfel, nicio mutare de trei straturi nu mai este necesară
pentru a trata restul ca pe un 5×5. Pe vechea rută și axele centrelor
exterioare sunt deja în ordine. [Noul T](../ml/direct444/six_flex.py)
lasă această sarcină modelului D, după ce a fixat doar axa R/L pentru
centrele exterioare. Comparăm trei seturi de acțiuni pentru T. Toate
permit rotații exterioare și jumătăți de tură late.

| Variantă | Rezolvate | Medie pe lot complet | Secunde per încercare |
|---|---:|---:|---:|
| Controlul neural cu toate axele ordonate, apoi C | 32/32 | **105,47** | 2,31 |
| Aceeași ordine, apoi D | 32/32 | 105,56 | 2,01 |
| Ordonare amânată, fără rotații late de ±90° în T | 20/32 | — | 4,08 |
| Ordonare amânată, adăugăm Rw și Lw de ±90° în T | 32/32 | 108,53 | 2,30 |
| Ordonare amânată, adăugăm și 3Rw și 3Lw de ±90° în T | 10/32 | — | 4,88 |
| AnyCube clasic pe CPU, datele anterioare | 32/32 | 108,69 | 5,80 |

Toate eșecurile s-au produs în T, chiar și cu până la patru
reîncercări. Pe cele 32 de cazuri comune, amânarea cu Rw și Lw a
câștigat pe 6, a egalat pe unul și a pierdut pe 25. Diferența medie
față de control a fost +3,0625 [1,875, 4,25]. O selecție retrospectivă
a celei mai bune dintre cele două soluții pentru fiecare cub ar fi
dat doar 105,03.

| Măsurat din cuvântul returnat | Control | Amânare cu Rw și Lw |
|---|---:|---:|
| Ultima rotație de trei straturi, index mediu | 55,91 | 51,19 |
| Mutări după ultima rotație de trei straturi | 49,56 | 57,34 |
| Din acestea, final exclusiv pe fețe | 16,22 | 16,44 |
| Ultima rotație lată de ±90°, index mediu | 34,75 | 61,81 |

Aproape întreaga penalizare din partea a doua apare **între ultima
rotație de trei straturi și finalul exclusiv pe fețe**. Costul acelei
porțiuni a crescut de la 33,34 la 40,91. Am măsurat direct din soluții
pentru a evita confuzia dintre cel mai scurt candidat al unei etape
și traseul ales la sfârșit.

### Câtă muncă am mutat în D

Pornind de la ipoteza lui Claude despre numărul de configurații am
calculat separat o limită pentru o intrare uniformă și o orientare fixă.
Pe 5×5 virtual, fiecare dintre cele două orbite de centre are 24 de
piese. După fixarea axei R/L rămân 16 poziții, dintre care opt pentru
U/D. Amânarea lasă două astfel de alegeri și două parități ale aripilor.
Raportul exact între numărul pozițiilor permise înainte și după
ordonarea completă este **2 × C(16, 8)² = 331 273 800**. Acest calcul
privește toate pozițiile legale ale cubului virtual care îndeplinesc
respectivele predicate. Nu presupune că T le produce uniform.

[Calculul verificabil](../ml/direct444/six_counts.py) numără cuvintele
care pot ajunge la obiectivul C. Cu axele fixate, centrele R/L au
C(8, 4)² configurații, din care 432 sunt admise. Orientarea celor 12
mijloace de muchie determină exact cele 12 aripi care trebuie să ocupe
prima jumătate a pozițiilor. Există C(24, 12) alegeri și una singură
satisface cerința. Pentru fiecare alegere, exact jumătate din permutările
din interiorul celor două jumătăți sunt pare. Restrângerea la semn par
nu mai schimbă raportul. Înmulțind acești factori obținem raportul
dintre mărimea domeniului și mărimea țintei C.

Numărăm drumuri inverse din C. Introducem o singură putere per bloc
într-o serie de mutări consecutive pe aceeași axă. Prima serie utilă
trebuie să fie pe R/L, deoarece toate mutările admise pe celelalte axe
păstrează C. Pe R/L putem absorbi jumătățile de tură în starea inițială
din C. Din același motiv, o rotație de −90° poate fi înlocuită cu una
de +90° în prima serie. Rămân două blocuri posibile pentru C sau patru
pentru D. Seriile următoare alternează axele și permit toate puterile
legale. Codul verifică permutările pe care se bazează simplificarea.

Dacă până la adâncimea d avem cel mult W(d) cuvinte și raportul dintre
domeniu și țintă este R, probabilitatea de succes este cel mult
min(1, W(d)/R). Însumând limitele pentru probabilitatea de a avea
nevoie de mai mult de d mutări obținem aceste limite inferioare
rotunjite în jos.

| Intrare virtuală uniformă, orientare fixă | Axele ordonate, C | Ordonare amânată, D |
|---|---:|---:|
| Un candidat | 6,8575 | 12,8340 |
| Cel mai bun din 4 096 de candidați cu distribuții marginale uniforme | 3,9075 | 9,9317 |

Pe al doilea rând am înmulțit numărul de cuvinte cu 4 096 prin limita
pentru reuniunea evenimentelor. Independența candidaților nu este
necesară. Aceste limite nu se aplică automat candidaților selectați
de rețea, iar diferența dintre două limite inferioare nu este o limită
asupra pierderii de mutări. Ele explică de ce simpla amânare a axelor
merita verificată prin soluții complete.

## Decizie și reproducere

Aș păstra D ca variantă experimentală pe 5×5 și controlul anterior
pe 6×6. Următoarea ipoteză concretă este să generăm mai multe ieșiri
din T cu axele ordonate și să estimăm **lungimea rămasă până la capăt**
pentru fiecare ieșire. Un control util ar păstra 25% dintre locuri
pentru candidații cei mai scurți, cu restul ales după lungimea acumulată
plus estimarea până la Z. Este o idee de testat, fără rezultate încă.
Pentru a ținti 80 ar trebui investigată și o căutare care lucrează la
aripile exterioare cât timp mutările de trei straturi sunt încă posibile.

Am lucrat cu Claude Code Opus 5.6 în șase consultări despre
reprezentarea aripilor, rotațiile late, proiecția ecuatorială și
transferul dintre etape. Ipotezele au fost verificate prin codul
proiectului. Am exclus o propunere de mutări dinspre starea rezolvată
care cerea etichete individuale pentru centre identice. Permutarea a două
centre de aceeași culoare e invizibilă înaintea unei rotații late, dar
poate schimba rezultatul dacă inversăm etichetele după aplicarea ei.

Cele cinci rețele noi, cu 8,81–9,06 milioane de parametri fiecare,
au fost antrenate pe A100 spot, câte 4 096 de exemple per pas. Un spot
a fost întrerupt la antrenarea E, apoi antrenarea a fost reluată de la
zero. Două prime rulări pe 6×6 s-au oprit înainte de primul răspuns
la o verificare de orientare. Am corectat transformarea axei pentru
fiecare candidat și am reluat loturile. Am înregistrat 572 de soluții
verificate în Python și Rust și 44 de eșecuri de căutare. Cele 616
înregistrări includ controalele repetate. Costul estimat al timpului
de închiriere, inclusiv încercările întrerupte, a fost 0,12 USD.
Acesta nu este un extras de facturare și nu include transferul de date
sau costul utilizării Claude.
