# 4×4 pe Mac cu prioritate pentru soluții scurte

**Pe 64 de amestecări noi, profilul de calitate a coborât media de la 40,27 la 39,92 mutări.** A folosit în medie 2,99 s pe cub cu tabelele încărcate. Pe alte 40 de cuburi, versiunea cu întrerupere în timpul căutării a atins **39,875 mutări în 2,92 s**. Activarea indexului în Neural Rapid a redus timpul cu **22,5%** și a păstrat toate cele 40 de secvențe de mutări. La aceeași muncă, testul de împerechere este de 3,64 ori mai rapid. Timpul întregii rezolvări include și celelalte etape.

## Primul lot de evaluare

[Toate amestecările, soluțiile și duratele](direct444-early.tsv)

| Motor | Media OBTM | Media s | p95 s | Maxim s | Sub 4 s |
|---|---:|---:|---:|---:|---:|
| Classic Full | 40,266 | 0,576 | 0,934 | 1,287 | 64/64 |
| Neural Rapid | 40,125 | 1,259 | 2,377 | 2,457 | 64/64 |
| Hibrid nou, calitate | **39,922** | 2,988 | 3,169 | 4,186 | 63/64 |

Comparativ cu Classic, profilul nou a dat o soluție mai scurtă de 25 de ori, aceeași lungime de 33 de ori și una mai lungă de 6 ori. Economia totală a fost de 22 de mutări. Intervalul de 95% al economiei medii este 0,156–0,531. Față de Rapid, numerele sunt 18, 39 și 7, cu 13 mutări economisite și interval 0,016–0,391. Comparația măsoară profilurile cu propriile lor bugete. Profilul de calitate primește mai mult timp.

Un cub a necesitat 4,186 s, dintre care 2,207 s au revenit căutării finale. Prima versiune verifica timpul între loturi. Am introdus întreruperi și în interiorul căutărilor individuale. Când expiră timpul, programul păstrează o soluție deja găsită. O întrerupere nu dovedește absența unei soluții mai scurte.

## Confirmarea după modificarea limitei de timp

[40 de cuburi noi pe toate cele cinci configurații](direct444-early-confirm.tsv)

| Motor | Media OBTM | Media s | p95 s | Maxim s | Sub 4 s |
|---|---:|---:|---:|---:|---:|
| Classic Full | 40,475 | 0,610 | 0,943 | 1,012 | 40/40 |
| Classic Full cu index | 40,475 | **0,559** | 0,854 | 0,859 | 40/40 |
| Neural Rapid | 40,225 | 1,368 | 2,284 | 2,415 | 40/40 |
| Neural Rapid cu index | 40,225 | **1,060** | 1,550 | 1,757 | 40/40 |
| Hibrid nou, calitate | **39,875** | 2,920 | 3,094 | 3,155 | 40/40 |

**Efectul indexului asupra profilurilor existente.** Am obținut aceleași secvențe de mutări în toate cele 80 de comparații. Timpul mediu a scăzut cu 8,4% pentru Classic și 22,5% pentru Rapid. Pe 34 din 40 de cuburi Classic a fost mai rapid cu indexul, iar Rapid pe 39 din 40. Reducerea medie a timpului a fost de 51 ms la Classic, cu interval de 95% de 33–70 ms, și de 308 ms la Rapid, cu interval de 218–405 ms.

**Efectul profilului de calitate.** Față de Classic, profilul nou a câștigat 19 comparații, a egalat 17 și a pierdut 4. A economisit 24 de mutări, în medie 0,600, cu interval de 95% de 0,300–0,900. Față de Rapid a câștigat 13, a egalat 23 și a pierdut 4. A economisit 14 mutări, în medie 0,350, cu interval de 0,100–0,625. Pe 14 cuburi a găsit soluții de cel mult 39 de mutări. Un cub a necesitat 42.

Am redat prin lansator și cazul care durase 4,186 s în prima rundă. A ieșit tot la 40 de mutări, în 2,958 s după încălzire. Această reluare nu intră în niciuna dintre medii.

Cele două loturi au amestecări diferite. Al doilea a fost generat după observarea depășirii de timp din primul lot. Rezultatele descriu implementarea verificată pe fiecare lot și nu izolează efectul întreruperii asupra lungimii. Pragul de 4 s este un obiectiv practic. Nu există o garanție pentru orice stare, încărcare sau dispozitiv.

## Cum se obține câștigul

1. Motorul caută pe cele trei axe și grupează centrele de culori opuse. Pentru profilul de calitate permite până la 250 de milioane de noduri sau 48.000 de poziții, cu un prag de timp de 1.650 ms. Classic Full are 30 de milioane de noduri și 10.000 de poziții.
2. Pentru fiecare poziție urmărește centrele, perechile de muchii și paritatea. În loc să citească până la 17 distanțe individuale pentru fiecare nod, când mai sunt 9, 10 sau 11 mutări citește un singur bloc. Blocul are două măști de câte 17 biți. Pentru fiecare mutare ele codifică o distanță de cel mult 8, exact 9, exact 10 sau cel puțin 11. Această informație decide exact același test de distanță ca înainte. Verificarea centrelor, filtrul comun și verificarea la destinație rămân active.
3. Varianta aleasă începe cu prefixele scurte, admite până la 13 mutări pentru împerechere și păstrează cel mai scurt prefix pentru fiecare stare 3×3. Se oprește după primul lot care atinge 4.096 de stări sau după circa 680 ms dacă există deja o stare. În ultima tranșă pot intra mai multe stări. Sortează după lungime și distanța până la un subgrup domino și păstrează maximum 4.096 pentru rețea.
4. Rețeaua existentă evaluează fiecare final în ambele sensuri. Căutarea pe 3×3 găsește mai întâi o soluție completă. Apoi încearcă progresiv adâncimile 10, 11, 12 și 13 ale **primei faze 3×3**, cu tot mai puține poziții la fiecare pas. La revenirea la o poziție reia căutarea de la prima adâncime neexplorată. Pentru fiecare poziție, din lungimea celei mai bune soluții se scad costul prefixului și o mutare. Rezultatul este lungimea maximă acceptată pentru finalul respectiv. Timpul rămas permite și căutări exacte până la 14 mutări exterioare pe o parte dintre poziții. Bugetul orientativ al finalului este 980 ms.

Este o metodă hibridă și include etapa 3×3. Măștile de muchii nu elimină nicio continuare validă. Limitele de timp, selecția stărilor și trunchierea la 128 de căi pe ramură pot elimina soluții mai scurte. Aceste măsurători dau lungimi realizabile. Optimalitatea rămâne deschisă.

## Efectul izolat al indexului

Am reluat aceleași 384 de poziții intermediare pentru fiecare dintre cele 16 cuburi de reglaj. La fiecare am căutat exact 13 mutări pentru împerechere, cu aceeași limită de 128 de rezultate. Am alternat ordinea și am comparat listele complete în memorie, inclusiv ordinea mutărilor. **6.144 de căutări au produs aceleași 12.366 de căi**. Timpul mediu pentru cele 384 de poziții a scăzut de la 165,27 la 45,42 ms, un factor de **3,64**. Acest raport se referă doar la împerechere. [Timpi pe cub](direct444-early-index.tsv)

Câștigul cere încă 1.197.504.003 octeți pe disc, aproximativ 1,12 GiB. Generarea unică a durat 20,26 s aici, pe lângă tabelele deja existente. Indexul este opțional și se încarcă din fișier la cerere. Am folosit varianta cu tabelul de opt mutări în toate măsurătorile din această pagină.

## Ce a făcut rețeaua mică

Am folosit un A100 spot pentru un predictor cu 6.339 de parametri, cu straturi de 64, 64, 32 și 3 unități. Intrarea include distanțele separate, paritatea, structura permutării muchiilor și histogramele după una și două mutări. Cele trei ieșiri estimează șansa de a găsi o reducere, numărul de reduceri distincte plafonat la 16 și șansa de a găsi o reducere la cel mult 8 mutări de un subgrup domino. Pentru fiecare ramură se folosesc primele 128 de căi găsite. Acest plafon și ordinea explorării influențează etichetele.

Am păstrat 130.738 de observații de pe 50 de cuburi. Am oprit colectarea mai devreme din cauza presiunii pe memoria Mac-ului. 42 de cuburi au furnizat 109.118 observații de antrenare. Alte 8 au furnizat 21.620 pentru validare. Cu minimul pe validare la pasul 512 din 4.096, diferența maximă absolută între scorurile brute Rust și cele GPU a fost 0,00000477. Toată antrenarea a fost pe GPU la distanță. [Model](direct444-early.bin) · [Istoricul antrenării](direct444-early-train.jsonl)

La 13 mutări, pe validare, din 6.407 ramuri am păstrat primul sfert pe fiecare cub, în total 1.599. Ordinea după maximul celor două distanțe a recuperat 8.029 din 10.725 de reduceri, adică 74,9%. Rețeaua a recuperat 9.157, adică 85,4%. O reducere este distinctă în cadrul unei ramuri. Poate apărea și în alte ramuri.

Pe [16 cuburi de reglaj](direct444-early-order.tsv), am acordat fiecărei metode aceeași limită de căutare. Cu rețeaua înaintea împerecherii am obținut 39,75 mutări, iar cu prioritate după costul prefixului am obținut 39,625. Pe 14 cuburi lungimile au fost egale. Pe două a câștigat prioritatea după prefix. Am păstrat această regulă și am folosit rețeaua mai mare, deja disponibilă, pentru evaluarea finalului. Acest pilot folosea o limită de 152 de milioane de noduri, 680 ms pentru împerechere, 875 ms pentru final, până la 20.000 de reduceri și 3.600 de poziții evaluate. S-a desfășurat înaintea activării indexului și a plafonului de colectare mai strict. Rezultatul pilotului nu stabilește care metodă ar câștiga la orice buget.

## Protocol și limite

Amestecările sunt trasee aleatoare de 112 mutări. Nu presupunem că aceste trasee produc o distribuție uniformă pe toate stările legale. Am verificat lipsa suprapunerii între loturi inclusiv după rotirea și redenumirea simultană a culorilor. Fiecare metodă primește aceeași poziție fizică. Ordinea se schimbă la fiecare cub. Prima poziție din fiecare fișier servește la încălzire și nu intră în medii. Nu am selectat cel mai bun răspuns dintre mai multe rulări.

Numărăm fiecare rotire a unei fețe sau a unui bloc exterior de straturi ca o mutare OBTM, inclusiv semiturile. Motorul verifică toate cuvintele în Rust. Un al doilea program aplică permutările celor 96 de stickere în Python, cu geometria exportată din Rust. Durata acoperă motorul cald, inclusiv verificarea internă, pe un M1 Pro cu 16 GiB și 8 fire Rayon. Încărcarea, construirea tabelelor, conversia textului și verificarea separată Python sunt în afara cronometrării. Percentila 95 folosește rangul ⌈0,95 × n⌉. Intervalele folosesc 10.000 de reeșantionări bootstrap ale perechilor de pe aceleași cuburi, cu sămânța 451702. Aceste intervale descriu variația dintre cuburi la configurațiile alese. Căutarea cu limită de timp poate întoarce alt cuvânt la o nouă rulare.

Rezultatul GPU de [37,97](direct444-reopen.md) a folosit mai multe căutări și alte poziții. Ținta de 36–37 rămâne deschisă. Următoarea măsurătoare utilă este câte soluții de 38 și 39 se pierd la fiecare prag de selecție, folosind aceeași listă de reduceri și un timp de finalizare mai mare pe un lot separat.

[Cod, lansare locală și reproducere](../ml/direct444/EARLY.md)
