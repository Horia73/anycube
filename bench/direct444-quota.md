# 4×4 cu trei rotiri late după pasul 18

**Ținta de 36–37 OBTM rămâne deschisă.** Pe [100 de amestecări cunoscute](direct444-reopen.tsv) avem în continuare o medie de **37,97** din mai multe rulări hibride. La o singură căutare directă cu trei rotiri târzii permise am măsurat **41,80**. Pe primele 50 de cuburi ale lui Zuko, hibridul pornit de la culorile cubului a obținut **38,38**, iar cu timp suplimentar pe 21 dintre ele a ajuns la **38,26**.

[Rezultatul final pe cele 50 de cuburi](direct444-quota-final.tsv) · [Comparații și soluții](direct444-quota-paired.tsv) · [Încercările pe cele 21 de cuburi](direct444-quota-followup.tsv) · [Cele 17 cazuri de 39 din arhivă](direct444-quota-retry.tsv) · [Pilot](direct444-quota-pilot.tsv) · [Trasee urmărite](direct444-quota-trace.tsv) · [Continuări cu prefix furnizat](direct444-quota-recovery.tsv) · [Lățime mărită](direct444-quota-wider.tsv)

## Ce înseamnă 34,9

În OBTM, o rotire exterioară sau a unui bloc exterior de două straturi costă o mutare, indiferent dacă unghiul este de 90° sau de 180°. Putem reorienta întregul cub gratuit. Cu un colț de referință fixat rămân 27 de mutări distincte. Numărarea cuvintelor dă o [limită inferioară de 34,8942](direct444-distance.md) pentru media optimă pe poziții legale uniforme.

În familia [cu cel mult trei rotiri late de ±90° după prima secvență de 18 mutări](direct444-pair.md#the-constraint-on-late-turns), limita inferioară calculată este **34,9405**. Jumătățile de tură rămân permise peste tot. Aceste valori exclud medii mai mici în populațiile și familiile respective. Ele lasă deschisă întrebarea dacă se poate obține media 37.

## Comparația pe aceleași poziții

Am luat primele 50 de poziții, cu indicii 0–49, din [lotul public Zuko v5.0](https://github.com/juanAntonio14406/zuko-4x4x4-solver/tree/main/benchmarks). Este același subset pe care autorul îl folosește pentru comparația cu AnyCube. Am refăcut toate cele 1.000 de soluții publicate pe câte 96 de stickere. Suma de 39.302 mutări confirmă [media publicată de 39,302](https://www.speedsolving.com/threads/zuko-v5-0-39-302-obtm-mean-on-1-000-random-4x4x4-cubes-in-3-84-s-cube-reduction-h48-h8-endgame.98541/). Timpii lui Zuko sunt cei din CSV-ul său. Testele de la zero pe GPU au primit numai pozițiile.

| Metodă | Cuburi | Media OBTM | Secunde/cub | Hardware |
|---|---:|---:|---:|---|
| Zuko v5.0 Max | 50 | 39,44 | 4,16 | Ryzen 7 8745HS |
| Direct, trei rotiri permise | 50 | 41,74 | 1,00 | A100 SXM4 |
| Direct, fără plafon | 50 | 41,74 | 0,99 | A100 SXM4 |
| Hibrid, prima trecere | 50 | 38,38 | 7,87 | H200 NVL |
| Hibrid cu încercarea suplimentară | 50 | 38,26 | 17,50 | H200 NVL |

La prima trecere, 37 de soluții au fost mai scurte decât cele ale lui Zuko și 13 au avut aceeași lungime. Economiile au fost de o mutare pe 23 de cuburi, două pe 12 și trei pe două. Intervalul bootstrap pereche de 95% pentru economia medie este 0,84–1,28, pe 10.000 de reeșantionări cu sămânța 42. Descrie variația între cuburile acestui lot. Timpii GPU includ căutarea pe placa deja inițializată. Comparația de lungime folosește aceleași poziții, cu hardware și bugete de timp diferite. Nu am rulat solverele proprii pe întregul lot de 1.000.

[Hibridul inițial](direct444-branches.md) grupează centre, împerechează muchii și caută un final exterior. Pe toate cele 21 de cuburi cu peste 38 de mutări am adăugat câte o [căutare cu buget de 24 s](../ml/direct444/cuda444/quota_sweep.py). Ea vizitează partițiile pentru pasul 16 în ordine inversă față de prima trecere, apoi mută punctul de grupare până la pasul 21. Verifică fizic plafonul de trei pe cuvântul complet, inclusiv mutările adăugate la început. Încearcă maximum 38 și oprește explorarea după o soluție de cel mult 37. Acest accelerator hibrid acoperă o parte din familia largă. Pe cele 21 de poziții a îmbunătățit 4 răspunsuri și a economisit 6 mutări. Am păstrat toate cele 50 de cazuri în medie și am adunat timpii ambelor treceri. În total 4 soluții au cel mult 37 de mutări. Față de Zuko am obținut 41 de soluții mai scurte și 9 egalități. Cele patru îmbunătățiri au ultima rotire lată de ±90° la pasul 16 sau 17. Nu putem atribui câștigul celor trei rotiri suplimentare permise după pasul 18.

Pe cele 17 cazuri de 39 de mutări din arhiva separată am reluat căutarea de la pasul 17, sărind primele 5.600 de partiții de acolo. Șase cuburi au primit câte 42 s, celelalte unsprezece câte 32 s. În 604,12 secunde cumulate am procesat 9.500 de partiții cu 408.787.698 de înregistrări de reducere, inclusiv repetiții. Niciuna dintre cele 17 soluții nu s-a scurtat. Căutarea este incompletă, deci acest rezultat nu stabilește optimalitatea celor 17 soluții.

## De ce nu ajunge modelul la traseele bune

[Căutarea directă](../ml/direct444/unrestricted.py) folosește aceeași rețea de deschidere, același model pentru cubul complet și aceeași tabelă de final de opt mutări în ambele variante. Cele 131.072 de stări concurează după estimarea distanței și probabilitatea mutării. Se elimină inversările, ordonările echivalente ale rotirilor paralele și unele revizitări. Varianta liberă poate folosi toate cele 27 de mutări până la final. Varianta cu plafon folosește și o limită derivată din culorile centrelor și paritatea muchiilor. Niciuna nu transferă obligatoriu starea unui solver 3×3.

Cele două căutări au rezolvat toate cele 150 de cuburi. Au ales cuvinte diferite pe 40 dintre ele și au dat lungimi egale în fiecare caz. În varianta liberă, pe cele 100 de amestecări din arhivă, ponderea stărilor cu centrele grupate pe cele trei axe a crescut de la 0,55% la pasul 10 la 99,98% la pasul 14. Doar una dintre cele 300 de soluții directe a folosit vreun sfert de tură lat după pasul 18.

Am urmărit separat câte o soluție cunoscută pe cub, după fixarea orientării și ordonarea mutărilor care comută. În coloanele de mai jos numărăm cuburile pentru care starea exactă de pe acea cale se mai află în mulțimea păstrată. O cale alternativă la fel de scurtă poate trece prin alte stări.

| Rețea și lot | Pasul 3 | Pasul 4 | Pasul 5 | Pasul 6 | Pasul 10 | Pasul 15 |
|---|---:|---:|---:|---:|---:|---:|
| Inițială, 100 | 100 | 81 | 22 | 16 | 6 | 3 |
| Adaptată, 100 | 100 | 86 | 29 | 15 | 1 | 0 |
| Inițială, 17 cu soluții de 36–37 | 17 | 14 | 3 | 0 | 0 | 0 |
| Adaptată, aceleași 17 | 17 | 16 | 4 | 0 | 0 | 0 |

O căutare de la zero cu **524.288 de candidați prin pasul 8** și 131.072 după aceea a obținut **41,72** pe cele 100 de cuburi. A scurtat 13 răspunsuri, a egalat 81 și a lungit 6 față de varianta cu plafon la lățime constantă. Cea mai scurtă soluție a avut 39 de mutări. Durata medie a fost de 1,31 s pe A100 PCIe. Varianta cu lățime constantă a rulat pe A100 SXM4.

Am testat și sensul invers al întrebării. [Am aplicat între 6 și 22 de mutări](../ml/direct444/quota_recovery.py) din soluția cunoscută, apoi am dat rețelei starea rămasă, poziția în secvență și bugetul rămas. Ghidul continuă la adâncimea corectă. Un succes cere să atingă cel puțin calitatea soluției cunoscute, inclusiv costul prefixului oferit. Toate cele 280 de reușite au egalat lungimea cunoscută. Acest test asistat nu intră în rezultatele de la zero.

| Mutări furnizate | 6 | 10 | 14 | 18 | 22 |
|---|---:|---:|---:|---:|---:|
| Reușite pe cele 100 | 36 | 41 | 50 | 71 | 82 |
| Reușite pe cele 17 scurte | 10 | 11 | 12 | 15 | 16 |

Prin urmare, după șase mutări oferite, căutarea găsește un final în buget pe 10 dintre cele 17 cuburi scurte. Acestea sunt exemple concrete pentru antrenarea selecției de la început. Utilizarea lor la antrenare ar cere alt lot de evaluare.

## Ce s-a antrenat și cum s-a verificat

Am adaptat [modelul de deschidere](../ml/direct444/deferred_opening.py) de 5,39 milioane de parametri pe un A100 PCIe. În 16.384 de actualizări cu câte 8.192 de exemple a văzut 134.217.728 de stări sintetice, inclusiv poziții intermediare. Am generat în sens invers trasee de 27 de mutări către o reducere. Cele nouă mutări de după tăietură includ între zero și trei sferturi de tură late, iar ultimele zece mutări exterioare sunt implicite în reprezentare. Costul este cel al unei construcții cunoscute. Nu avem etichete optime.

Pe primele 16 cuburi din [lotul de dezvoltare](direct444-branches.tsv), cu lățime 65.536, rețeaua inițială a dat 41,4375 pe 16/16. Cea adaptată a dat 11/16 cu plafon și 14/16 fără plafon, în limita a 68 de mutări. Combinațiile care au predat controlul înapoi ghidului inițial după 8 sau 12 mutări au dat 43,1875 și 45,125. Amestecurile 50% și 80% până la pasul 16 au dat 41,9375 și 43,75 pe toate 16. Am păstrat modelul inițial pentru testul de lățime. Antrenarea a fost exclusiv pe GPU închiriat.

[Verificatorul](../ml/direct444/quota_report.py) controlează identitatea intrărilor, bugetele, lungimile și toate cele 96 de stickere. Pentru 1.084 de verificări independente în Rust, reconstruiește poziția din soluția inversă și compară toate culorile printr-o singură rotație legală a cadrului. În tabele, `NA` marchează o metodă neaplicabilă sau o căutare fără rezultat. Tabelele de continuări păstrează și eșecurile. Costul estimat al rundei este 0,48 USD, cu transferurile estimate din dimensiunile fișierelor. Include timpul de pornire și o instanță eliberată înainte de calcul. Nicio schimbare în modul implicit al aplicației.

[Comenzi pentru reproducere](../ml/direct444/QUOTA.md)
