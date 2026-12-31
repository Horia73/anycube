# Cât contează alegerea lățimii unei rotiri?

[Trasee și durate](epoch.tsv) · [Comparații pereche](epoch-pairs.tsv) · [Reproducere](../ml/direct444/EPOCH.md) · [Etapa anterioară](late-turns.md)

Pe un cub mare putem roti, de exemplu, trei sau nouă straturi pentru a obține același efect pe piesele pe care le rezolvăm acum. Cele două mutări costă la fel și lasă alte piese în poziții diferite. Am măsurat separat cât câștigăm din libertatea de a alege lățimea și cât câștigăm când alegerea o face o rețea.

**Pe 23×23, alegerea geometrică a economisit în medie 24,88 mutări față de lățimile fixe, iar alegerea neuronală a economisit 22,50. Ambele au câștigat pe toate cele opt poziții.**

Folosim OBTM. O rotire exterioară a unui bloc de straturi cu 90°, −90° sau 180° costă o mutare. Reorientarea întregului cub este gratuită. Numărăm toate mutările până la soluția completă. Valorile sunt medii ale soluțiilor găsite. Distanțele optime ale acestor poziții rămân necunoscute.

## Cuburi mari

| N | Cazuri | AnyCube implicit | Fixă | Aleatorie | Geometrică | Rețea | Două benzi |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 6 | 580,50 | 526,00 | 521,50 | 520,33 | 522,83 | 521,67 |
| 13 | 8 | 686,38 | 617,88 | 615,00 | 613,25 | 614,38 | — |
| 16 | 6 | 1098,33 | — | 959,33 | 959,67 | 962,50 | 962,00 |
| 19 | 6 | 1555,83 | — | 1359,17 | 1359,50 | 1353,33 | 1352,33 |
| 20 | 6 | 1751,33 | 1535,33 | 1516,83 | 1512,83 | 1506,00 | 1514,33 |
| 23 | 8 | 2325,75 | 2036,38 | 2024,13 | 2011,50 | 2013,88 | — |

Toate coloanele după AnyCube folosesc un prefix calculat de Rust, modele pentru vederi locale și o căutare specializată pentru final. Metodele din cele cinci coloane finale se referă la selecția lățimilor în etapa de potrivire a benzilor. În coloana fixă păstrăm lățimile inițiale. În celelalte variante păstrăm și traseele inițiale și propunem până la 96 de combinații de lățimi per traseu. Schimbarea lățimii păstrează lungimea secvenței. Verificăm efectul pe proiecția deja rezolvată.

- **Aleatorie** alege uniform, fără înlocuire, dintre alternativele distincte admise. Generatorul depinde de starea inițială și de numărul selecției.
- **Geometrică** preferă puține triple de culori neuniforme pe banda următoare. Patru triple în plus au același efect în scor ca o mutare plătită în plus. Egalitățile se departajează aleatoriu.
- **Rețea** folosește valoarea prezisă pe o vedere de nouă straturi, costul traseului și diferența față de varianta inițială. Comparațiile cu aleatoriul și geometria calculează aceeași predicție înainte de selecție, apoi o ignoră. Odată alese trasee diferite, volumul total de căutare poate diferi.
- **Două benzi** pregătește și coloana de după cea imediat următoare. Reduce local numărul de culori diferite în două seturi de câte 96 de celule. Pe 20×20, această regulă a lungit soluția medie cu 8,33 mutări. Păstrăm varianta cu o singură bandă pentru acel caz.

### Testul pe dimensiuni noi

Pe 13×13 și 23×23 am rotit ordinea celor patru metode, câte o poziție completă pe aceeași placă. Prima serie are patru cuburi pe dimensiune. După analiza ei am repetat experimentul pe alte patru poziții, cu greutățile, lățimile de căutare și regulile înghețate. Seriile sunt separate în fișiere. Tabelul de mai sus le reunește.

| N | Serie | Fixă | Aleatorie | Geometrică | Rețea |
|---:|---|---:|---:|---:|---:|
| 13 | Primul lot | 621,25 | 614,00 | 613,25 | 614,25 |
| 13 | Al doilea lot | 614,50 | 616,00 | 613,25 | 614,50 |
| 23 | Primul lot | 2043,50 | 2023,00 | 2014,75 | 2009,25 |
| 23 | Al doilea lot | 2029,25 | 2025,25 | 2008,25 | 2018,50 |

Pe primul lot de 23×23 rețeaua a câștigat în medie 5,50 mutări față de regula geometrică. Pe al doilea a pierdut 10,25. Pe toate opt, regula geometrică a câștigat șase comparații și a pierdut două. Intervalul descriptiv de 95% al economiei sale față de rețea este de la −7 la +11 mutări. Față de AnyCube, întregul solver cu selecție geometrică a economisit 314,25 mutări, adică 13,51%. Din această diferență doar 24,88 mutări apar în comparația care izolează alegerea lățimii.

Selecția poate conta mai mult când posibilitățile sunt numeroase. Din cele 18 selecții ale variantei neuronale pe 12×12, în 11 au încăput toate alternativele distincte, deci scorul putea schimba ordinea fără să elimine vreo alternativă. Pe primul lot de 23×23 aceeași situație a apărut doar de 4 ori din 112. Acesta este un indiciu despre mecanism. Nu stabilește singur cauza diferențelor.

Celelalte dimensiuni au aceeași configurație de bază în interiorul fiecărui rând, cu execuții separate pe A100 și RTX 4090. Am găsit diferențe în numărul primelor alternative între dispozitive. Pe 16×16, de exemplu, pentru numai trei din șase poziții au coincis numerele de candidați între selecția geometrică și cea neuronală. Chiar și pe aceeași placă, egalitatea numărului de candidați nu dovedește identitatea tuturor stărilor. Măsurătorile de aici nu fixează timpul sau numărul total de evaluări.

Pe 12 și 20 folosim o lățime de 131.072 de stări și păstrăm până la 4.096 de ieșiri. Pe 13, 16, 19 și 23 folosim 65.536 și 2.048. Pe 20 se compară șase poziții cu un prefix identic. Media anterioară de 1.496,10 provine dintr-o căutare mai largă pe zece poziții. [Ipoteza de transfer](nx-hypothesis.md) rămâne deschisă. Loturile sunt mici, iar o afirmație despre învățare exclusiv pe cuburi mici ar cere o verificare separată a provenienței datelor de antrenare.

### Modificarea prefixului Rust

În [nx_splice](../src/staging/splice.rs) căutarea poate șterge sau schimba o mutare recentă dacă se respectă condițiile geometrice ale rândurilor deja grupate. Am verificat axele centrelor și paritatea fiecărui grup de muchii. Metoda este opțională.

Pe 12×12 prefixul mediu a scăzut de la 228,50 la 223,00. Cu exact aceleași setări pentru restul solverului, finalul a crescut de la 294,33 la 297,00. Totalul a scăzut de la 522,83 la **520,00**. Din șase perechi, trei soluții sunt mai scurte, una egală și două mai lungi. Pe 20×20 prefixul a crescut de la 729,83 la 734,17. Acolo am oprit experimentul după verificarea prefixelor. Nu există un rezultat complet pentru această modificare pe 20×20.

## Ce s-a schimbat pe 4×4

Cele 64 de poziții sunt cele din [testul precedent](late-turns.md). Le-am reutilizat pentru dezvoltare. După mutarea 18 permitem cel mult trei sferturi de tură late de ±90°. Jumătățile de tură late rămân permise. Fiecare metodă testează mai întâi o rezolvare pe cubul complet și apoi poate încerca finaluri 3×3 din poziții reduse legal.

| Metodă | Media directă | Media cu final opțional | Secunde totale/cub | Cel mult 38 |
|---|---:|---:|---:|---:|
| Referința anterioară | 41,84 | 40,59 | 2,25 | 2 / 64 |
| Redirecționare | 44,89 | 40,50 | 2,40 | 2 / 64 |
| Diversitate | 41,95 | 40,66 | 2,38 | 1 / 64 |
| Deschidere adaptată | 42,30 | 40,86 | 2,28 | 3 / 64 |
| Selecția la 18 | 41,83 | 40,55 | 2,49 | 2 / 64 |
| Trei orientări | 41,38 | 40,06 | 5,27 | 5 / 64 |
| Referința cu lățime mare | 41,00 | 39,94 | 6,05 | 4 / 64 |
| AnyCube implicit | — | 40,27 | — | 0 / 64 |

Trei orientări au dat **40,06** față de 40,59 în configurația anterioară cu aceeași lățime pe trecere. Am câștigat 25 de cazuri, am egalat 38 și am pierdut unul, la un timp mediu de 5,27 în loc de 2,25 secunde. Față de AnyCube avem 28 de câștiguri, 16 egalități și 20 de pierderi. Intervalul descriptiv de 95% al economiei medii este între −0,11 și +0,50 mutări. Referința largă rămâne cea mai scurtă în medie pe acest lot, cu 39,94 în 6,05 secunde.

- **Redirecționare** transferă către 3×3 doar reducerile verificate complet și colectate. Cazurile cu paritate greșită și cele care depășesc numărul maxim de intrări continuă în căutarea directă. Coloana directă măsoară astfel doar ce a rămas în acea căutare.
- **Diversitate** limitează temporar dominația primelor două mutări identice la pașii 6–16. Reintroducem candidații în ordinea scorului dacă rămân locuri libere.
- **Deschidere adaptată** folosește 100.663.296 de exemple de antrenare sintetice. În familiile cu trei sferturi late în final, frecvența cu care rețeaua a ales mutarea exemplului în primii 18 pași a crescut de la 14,17% la 14,82%. Pe cuburile complete au apărut sferturi de tură late după pasul 18 în 8 soluții directe și în 5 soluții hibride, față de zero în referință. Media hibridă a crescut cu 0,27 mutări.
- **Selecția la 18** estimează șansa ca o căutare separată să găsească un final de cel mult 20 de mutări. Dintre 148.416 grupuri sintetice am rezervat 18.432 pentru validare. Cu traseul cunoscut printre candidați, selecția a ridicat rata de reușită de la 16,24% la 20,70%. Când am exclus acel candidat din evaluare și am cerut cel puțin două alternative valide, rata a scăzut de la 1,62% la 1,51%. Doar 3,19% dintre acele grupuri aveau vreo alternativă pentru care căutarea scurtă a găsit soluție. Un eșec în acest buget lasă lungimea reală necunoscută.
- **Trei orientări** combină selecția la 18, deschiderea adaptată și redirecționarea. Cele trei căutări au orientări distincte. Fiecare poziție redusă păstrează cel mai scurt prefix observat și orientarea corespunzătoare. O căutare comună a finalului încearcă ambele sensuri. Durata include toate cele trei treceri.

Lățimea de bază este 131.072 pe cubul complet și 524.288 pentru final. Varianta largă folosește 524.288 și 1.048.576. Rezultatul istoric de aproximativ 38,35 aparține unei [alte căutări hibride](direct444-branches.md) pe 128 de cazuri de dezvoltare. Nu avem aici o medie de 36–37.

## Tranziția dintre faze pe 5, 6 și 7

Verificăm din timp ieșirile aflate la o mutare și estimăm costul fazei următoare înainte de a elimina o parte din candidați. Soluțiile de pe aceste dimensiuni sunt hibride. Am păstrat greutățile și lățimile din comparația de referință.

| N | Poziții | Referință | Tranziție nouă | Mai scurte / egale / mai lungi |
|---:|---:|---:|---:|---:|
| 5 | 32 | 65,75 | 65,81 | 4 / 23 / 5 |
| 6 | 32 | 103,13 | 102,81 | 7 / 22 / 3 |
| 7 | 6 | 147,17 | 147,83 | 1 / 2 / 3 |

Pe 6 intervalul descriptiv de 95% pentru economia medie este între −0,03 și +0,69 mutări. Rămâne posibil ca diferența să fie datorată lotului. Rezultatele vechi mai bune pe 5 și 6 folosesc alte poziții și lățimi de peste un milion de stări. Pe 7, varianta mai largă din etapa anterioară a dat 143,00 pe aceleași șase cuburi.

## Verificări, cost și contribuții

Am verificat **1.318 răspunsuri pe 174 de poziții distincte**, incluzând rezultatele de referință, ramura directă și rezultatul final al aceleiași rulări. Python a aplicat soluțiile pe culorile inițiale. Rust a refăcut independent pozițiile inițiale prin inversarea traseelor. Toate răspunsurile au trecut ambele verificări. Acoperirea lotului nu este o garanție de rezolvare pentru orice cub.

Antrenarea celor două modele noi pentru 4×4 s-a desfășurat pe RTX 4090 și A100. Mac-ul a calculat prefixe, soluții de referință și verificări. Runda a folosit aproximativ 2,29 ore GPU cumulate. Estimarea Vast pentru închirierile spot și transferurile acestei etape este de **0,69 USD**, inclusiv încercările întrerupte. Folosim timpul până la eliberare, tariful bugetat și dimensiunea fișierelor de intrare și ieșire. Valoarea facturată poate diferi. Rulările reluate păstrează răspunsurile complete deja scrise.

Am rulat în paralel 10 sesiuni Claude Code cu opțiunea `opus`. Jurnalele sesiunilor indică `claude-opus-4-8`. Trei solicitări au primit continuări pentru că prima ieșire era incompletă sau inutilizabilă. Recomandările au acoperit deschiderea, repartizarea locurilor în căutare, transferul către 3×3, tranzițiile 5–7, alegerea lățimilor, costul simulării și protocolul de verificare. Am folosit în special controlul aleatoriu cu evaluarea neuronală păstrată, criteriul geometric și transferul reducerilor legale. Am verificat independent sugestiile. De exemplu, o presupusă eroare de indexare în varianta inițială nu s-a confirmat. Fiecare traseu păstrează varianta de bază în ordinea surselor.

În [comparațiile pereche](epoch-pairs.tsv), o economie pozitivă favorizează metoda din coloana `method`. Intervalele folosesc 10.000 de reeșantionări cu înlocuire ale diferențelor pe poziții, cu sămânța 42. Sunt descriptive, sensibile la eșantioanele mici și la numărul de variante testate. Timpii includ prefixul nativ acolo unde este folosit. Exclud inițializarea modelelor și a tabelelor, transferul și recuperarea după întreruperi. Nu avem o măsurătoare a solverului neuronal complet pe Mac în această etapă.
