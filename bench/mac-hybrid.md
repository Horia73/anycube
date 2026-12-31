# AnyCube Hybrid pe Mac

[Comparația cu aplicația instalată și Deep](mac-deep.md) folosește un subset din aceste poziții și încă un caz pe 20×20. „Normal” din tabelul de mai jos este Classic Full din versiunea curentă.

Pe un Mac cu M1 Pro și 16 GiB, **Rapid a redus media pe 6×6 de la 108,60 la 105,75 mutări**. Pe 4×4, diferența a fost de numai 0,10 mutări. Rapid a durat mai mult decât Normal. Ținta de sub 100 în medie pe 6×6 rămâne deschisă.

[Poziții și soluții](mac-hybrid.tsv) · [Controlul selecției](mac-hybrid-prefix.tsv) · [Instalare și reproducere](../ml/direct444/LOCAL.md)

## Comparația pe aceleași poziții

Un singur proces local al aplicației a primit pe rând cereri cu culorile cubului. Ambele moduri au primit aceeași poziție și am alternat ordinea. Normal este modul din sursele AnyCube ale acestei ramuri, cu opțiunile hibride dezactivate. Fiecare amestecare are 7 × N² mutări, generate cu comanda `scrambles`. Acest eșantion descrie amestecări lungi. Distribuția lor poate diferi de o extragere uniformă din toate stările legale. Am verificat fiecare soluție prin `anycube verify` și prin permutările de stickere din [implementarea Python](../ml/direct444/n_geometry.py).

Timpul include trimiterea cererii, validarea, căutarea, verificarea pe cub și primirea răspunsului. Am exclus o poziție separată de încălzire pentru fiecare dimensiune și mod, generarea amestecărilor și verificarea independentă. Tabelele erau deja construite. Nu am antrenat pe Mac. În tabel, V/E/P numără soluțiile Rapid mai scurte, egale și mai lungi. Economia este Normal minus Rapid, înainte de rotunjire. Timpii sunt în secunde pe cub.

| Cub | Cazuri | Normal OBTM | Rapid OBTM | Economie | V/E/P | Normal s | Rapid s | p95 Rapid s | IC 95% economie |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4×4 | 40 | 40,30 | 40,20 | 0,10 | 3/37/0 | 0,59 | 1,52 | 2,56 | 0,00 … 0,23 |
| 5×5 | 18 | 66,56 | 66,22 | 0,33 | 4/14/0 | 0,33 | 0,82 | 1,07 | 0,06 … 0,72 |
| 6×6 | 20 | 108,60 | 105,75 | 2,85 | 16/0/4 | 1,64 | 2,43 | 3,33 | 1,55 … 4,15 |
| 7×7 | 12 | 150,33 | 149,58 | 0,75 | 5/7/0 | 2,12 | 4,36 | 5,26 | 0,25 … 1,33 |
| 8×8 | 6 | 222,00 | 220,83 | 1,17 | 4/2/0 | 2,28 | 3,23 | 4,44 | 0,33 … 2,00 |
| 9×9 | 6 | 294,17 | 293,33 | 0,83 | 4/2/0 | 2,94 | 4,45 | 8,22 | 0,33 … 1,33 |
| 10×10 | 4 | 373,00 | 371,75 | 1,25 | 2/2/0 | 3,48 | 4,57 | 5,28 | 0,00 … 2,50 |
| 12×12 | 3 | 585,67 | 583,67 | 2,00 | 2/1/0 | 4,63 | 5,89 | 6,09 | 0,00 … 3,00 |
| 20×20 | 2 | 1748,00 | 1745,50 | 2,50 | 1/1/0 | 16,65 | 18,55 | 19,09 | 0,00 … 5,00 |

Am folosit percentila empirică de rang ⌈0,95 × n⌉. Intervalele sunt percentile bootstrap din 10.000 de reeșantionări de perechi pe fiecare dimensiune, cu sămânța 42. Descriu variația între cuburile acestui lot, cu modelele fixe. Cu două până la șase cazuri, atât media cât și percentilele pot varia mult. Pe 4×4 intervalul include zero. Pe cele 40 de poziții de 4×4 toate cererile Rapid au durat sub 4 s. Pe 6×6, 19 din 20 au durat sub 4 s, iar cea mai lentă a durat 4,61 s.

Setul principal folosește sămânța 31208100 + N. Pe 7×7, prima variantă a egalat toate cele 10 soluții Normal, cu 150,50 mutări în medie. Am păstrat [pilotul](mac-hybrid-7-pilot.tsv) și [repetarea pe aceleași intrări](mac-hybrid-7-repeat.tsv). Varianta revizuită schimbă deja căutarea centrelor și păstrează cea mai scurtă soluție completă. Pe lotul inițial a redus media la 149,30. În tabel apare exclusiv al doilea lot de 12 poziții noi, cu sămânța 32140717. În total, pe cele 111 poziții din tabel, Rapid a dat 41 de soluții mai scurte, 66 egale și 4 mai lungi. Toate cele 222 de soluții au trecut ambele verificări.

## Unde mai trebuie câștigate mutări pe 6×6

| Porțiune observată în soluția completă | Normal | Rapid | Căutarea anterioară pe GPU |
|---|---:|---:|---:|
| Până la ultima rotire de trei straturi, inclusiv | 58,00 | 56,20 | 51,38 |
| Apoi până la ultima rotire lată, inclusiv | 33,95 | 32,85 | 31,58 |
| Finalul exclusiv exterior | 16,65 | 16,70 | 15,38 |

Soluțiile Rapid au avut între 103 și 109 mutări. Cele două porțiuni dinaintea finalului consumă deja 89,05 mutări. Menținând acele începuturi, un rezultat mediu sub 100 ar cere un final sub 10,95. Păstrând finalul actual, primele două porțiuni ar trebui să scadă sub 83,30. Aceste calcule descriu soluțiile găsite, fără vreo pretenție de optimalitate.

[Rezultatul de 98,33 pe GPU](trajectories.md) folosea un alt lot de 24 de intrări și mai multe continuări pe A100, în medie 45,53 s pe cub. Segmentarea ajută la formularea unei ipoteze despre începutul soluției. Diferența între loturi nu măsoară direct efectul hardware-ului. În versiunea locală rețeaua se aplică după reducere, iar căutarea de la începutul rezolvării pe 6×6 este algoritmică. Pe toate celelalte dimensiuni testate Rapid păstrează ca opțiune soluția completă Normal. Pe 6×6 Rapid poate întoarce o soluție mai lungă.

### Versiuni și poziții apropiate de soluție

Am măsurat modurile din versiunea `67c17bd` și am înlocuit testul de 7×7 cu cel de la `9b36727` după schimbarea algoritmului pentru această dimensiune. Pentru 6×6, versiunea finală a primit și o căutare directă scurtă la `6467c0d`. Aceasta se activează dacă apare un prefix interior de cel mult 14 mutări. Construiește un tabel invers pe trei mutări și caută până la patru în celălalt sens, cu echivalență la redenumirea culorilor. Verifică rezultatul pe toate cele 216 stickere. Pentru pozițiile care nu se întâlnesc continuă algoritmul obișnuit. Am rulat din nou cele 20 de poziții lungi de 6×6 cu executabilul din aplicația instalată și am obținut aceleași secvențe de mutări, integral. Pe cazul de regresie `3Uw2 Fw2 U' Rw2 3Fw2 B2 D`, executabilul final a găsit soluția de șapte mutări în 1,30 s în Rapid și 1,17 s în Deep, incluzând inițializarea procesului. Aceste două măsurători provin din câte o singură rulare și nu intră în tabel.

## Cât ajută ordinea dată de rețea

Am folosit aceleași grupuri de candidați și același număr de încercări la fiecare adâncime. În interiorul fiecărui grup de poziții deja încercate sau noi, controlul a preferat prefixele mai scurte și apoi ordinea inițială. Rapid folosește costul prefixului, cele două estimări ale rețelei și distanța până la un subgrup domino. Controlul păstrează și evaluarea rețelei pentru a aloca aceleași locuri fiecărui grup. Timpii controlului includ și alte sarcini locale și nu intră în comparația de viteză.

| Cub | Control OBTM | Rapid OBTM | V/E/P față de control | IC 95% economie |
|---|---:|---:|---:|---:|
| 4×4 | 40,25 | 40,20 | 1/39/0 | 0,00 … 0,15 |
| 5×5 | 66,28 | 66,22 | 2/15/1 | −0,11 … 0,22 |
| 6×6 | 105,70 | 105,75 | 0/19/1 | −0,15 … 0,00 |

Acest test nu separă convingător cele două reguli de ordonare. Pe 6×6 diferența față de Normal este explicată aproape în întregime de căutarea suplimentară și schimbarea etapelor timpurii. Aș direcționa evaluarea unei rețele mai mari spre alegerile de la centre și aripile interioare, înaintea reducerii la 5×5.

## Ce înseamnă 50M și 1B local

[Microbenchmarkul](../ml/direct444/mac_dense.c) folosește același apel Accelerate FP32 ca aplicația. Am dat 1.024 de poziții fiecărei variante, am încălzit operația și am rotit ordinea la cele trei repetări. Valorile sunt medianele pentru produsele de matrice. Pentru a limita memoria, aceeași matrice este reutilizată la fiecare strat dintr-o rulare. Lipsesc transferul tuturor greutăților distincte, activările, extragerea caracteristicilor și căutarea. [Măsurători brute](mac-dense.tsv)

| Matrice | Straturi | Coeficienți în straturile dense | Mediană |
|---|---:|---:|---:|
| 768 × 768 | 10 | 5.898.240 | 4,73 ms |
| 2.048 × 2.048 | 12 | 50.331.648 | 65,56 ms |
| 4.096 × 4.096 | 60 | 1.006.632.960 | 1.433,14 ms |

Pe acest test, configurația de 1B are un cost de calcul de aproximativ 22 de ori mai mare decât cea de 50M. În FP16, numai greutățile ar ocupa aproximativ 2 GB și respectiv 100 MB. Testul de mai sus nu măsoară calitatea unor modele de 50M sau 1B. Modelul de final folosit în aplicație are aproximativ 6,4M de parametri înainte de export și ocupă 25,16 MB după export în FP32.

### Experimentul care ar testa ipoteza

1. Aș compara modelul actual pentru o singură etapă timpurie de 6×6 cu unul de 50M, antrenate pe aceleași familii de poziții. Pentru fiecare poziție de decizie aș păstra mai multe continuări, lungimile finale verificate și încercările întrerupte, marcate separat. Aș separa loturile după cubul inițial și aș păstra echivalentele sale prin simetrie în același lot.
2. La 50M aș compara checkpointuri la 50M, 200M și 1B de exemple procesate. Aș raporta separat rădăcinile distincte, pozițiile distincte și repetările. [Un model de deschidere pentru 4×4](direct444-synthetic.md) a procesat deja 65.536 × 8.192 = 536.870.912 exemple. Utilitatea depinde de diversitatea deciziilor și de calitatea etichetelor.
3. Aș testa modelul de 1B întâi pe o listă de 8–32 de continuări și ca sursă de etichete pentru rețeaua locală. Aș compara atât la număr egal de stări evaluate, cât și la buget de timp egal pe Mac. Criteriile sunt media OBTM, proporția de rezolvări verificate, p95 și memoria maximă pe intrări rezervate. Rezultatul unui model mai mare rămâne de măsurat.
