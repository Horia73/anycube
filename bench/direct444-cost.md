# 4×4 · Ce câștigăm dacă modelul învață cât costă soluția completă?

**Am îmbunătățit alegerea dintre reduceri bune. Problema rămasă e găsirea lor.**
Pe 128 de cuburi, când am dat fiecărei metode aceleași reduceri din căutări
GPU anterioare și o singură încercare de finalizare, media a coborât de la
39,41 la 38,77 OBTM. Avantajul scade la 0,09 mutări cu două încercări.
Pe lotul obișnuit de 1.000 de cuburi, păstrând și soluția clasică, economia
netă a fost de o mutare în total la o singură încercare. Aplicația rămâne
neschimbată.

O mutare OBTM înseamnă o rotire exterioară sau a unui bloc exterior de
straturi. Jumătatea de tură costă tot o mutare. Numărăm fiecare cuvânt
returnat integral, inclusiv la trecerea dintre faze. Toate mediile includ
toate cuburile din lotul respectiv.

## Două întrebări diferite

1. **Recunoaște rețeaua un final ieftin dacă îl vede?** Am folosit căi
   din [nouă căutări pe 128 de cuburi](direct444-branches.md). Am tăiat
   fiecare cale după ultima rotire lată și am eliminat repetările. Au rămas
   391 de poziții, între două și șase pe cub. Am ascuns continuările vechi,
   am ordonat pozițiile și am calculat alte finaluri folosind același efort.
2. **Cât ajută pe reducerile obișnuite?** Am aplicat exact aceleași criterii
   pe 100 de cuburi cu multe variante și pe alte 1.000 cu începutul fixat.
   Datele arată și ce obținem dacă păstrăm soluția clasică atunci când e mai
   scurtă. Soluția clasică provine din arhivă și presupune cost separat.

Cele trei loturi au fost folosite anterior în cercetare. Pentru aceste
modele am verificat separarea de antrenare și validare după cubul sursă
și după pozițiile reduse, inclusiv rotațiile simultane ale fețelor și
culorilor. Comparația pe 128 de cuburi a urmat alegerii formulei pe cele
100 de cazuri de diagnostic. Prefixele din căutările GPU au trecut deja
printr-o selecție pe baza soluțiilor complete. Rezultatele pe ele măsoară selecția
finalului în condiții favorabile. Costul producerii acestor prefixe rămâne
în afara experimentului.

## Alegerea dintre reducerile GPU

[Modele inițiale](direct444-cost-strong-initial.tsv) ·
[Modele corectate](direct444-cost-strong.tsv)

| Metoda de ordonare | O încercare | Două încercări | O încercare și soluția clasică |
|---|---:|---:|---:|
| Cel mai scurt prefix | 40,664 | 38,719 | 40,148 |
| Tabele și un pas de anticipare | 38,883 | 38,453 | 38,719 |
| Formula din aplicație | 39,414 | 38,500 | 39,102 |
| Inițial, 490 mii, două treceri | 40,211 | 38,570 | 39,758 |
| Inițial, 51,1 milioane, două treceri | 40,211 | 38,570 | 39,773 |
| Corectat, două treceri, fără estimarea veche | 38,844 | 38,422 | 38,688 |
| Corectat, două treceri, cu estimarea veche | **38,773** | **38,406** | **38,633** |
| Corectat, patru treceri, cu estimarea veche | 38,750 | 38,422 | 38,625 |

Modelul corectat cu două treceri și estimarea veche a câștigat 46 de
comparații, a egalat 71 și a pierdut 11 față de formula aplicației la o
încercare. Economia medie a fost de 0,641 mutări, cu interval de 95% de la
0,414 la 0,875. Față de criteriul din tabele a câștigat 8, a egalat 118 și
a pierdut 2, cu economie medie de 0,109 și interval de la 0,023 la 0,219.
Cu două încercări, intervalul față de formula aplicației cuprinde zero,
de la −0,008 la 0,195. Încercarea tuturor variantelor dă 38,3125.
Soluția clasică singură are media 40,28125.

Intervalele sunt descriptive. Pentru fiecare contrast am reeșantionat
cu înlocuire diferențele pe cub, 10.000 de loturi de aceeași mărime,
cu NumPy `default_rng(1166620)` și percentilele 2,5 și 97,5.
Aceste intervale țin modelele fixe. Am făcut mai multe comparații,
cu o singură inițializare pentru fiecare arhitectură.

## Cum am găsit eroarea de selecție

[Diagnostic inițial](direct444-cost-inject.tsv) ·
[Diagnostic după corecție](direct444-cost-inject-rare.tsv) ·
[Cele 100 de soluții GPU cu media 37,97](direct444-reopen.md)

Pe 61 dintre aceste 100 de soluții, ultima rotire lată vine după mutarea 25.
Lotul local se oprea la 25. Pentru fiecare cub am adăugat în mod deliberat
prefixul GPU până la ultima rotire lată. O singură poziție echivalentă exista
deja în lot dacă permitem și schimbarea de orientare și culoare. Cu prefixul
bun furnizat direct, motorul local a egalat lungimea veche de 89 de ori,
cu media 38,29. Această probă beneficiază de răspunsul cunoscut.

| Clasare a prefixului furnizat | Primul loc | Între primele 8 | Între primele 64 |
|---|---:|---:|---:|
| Prefix scurt | 12 | 18 | 30 |
| Tabele | 59 | 67 | 82 |
| Formula aplicației | 19 | 57 | 82 |
| Inițial mic, două treceri | 24 | 37 | 70 |
| Inițial mare, două treceri | 23 | 32 | 68 |
| Corectat, cu estimarea veche, scorul exponențial | 20 | 23 | 44 |
| Corectat, fără estimarea veche, media prezisă | 58 | 74 | 93 |
| Corectat, cu estimarea veche, media prezisă | **62** | **80** | **94** |

Modelele corectate din tabel folosesc două treceri. Egalitățile se decid
în defavoarea prefixului adăugat. Câștigul de la 23 la 80 folosește
aceleași greutăți. Formula veche pentru distribuția de lungimi a noilor
modele era `prefix − T log Σ p(l) exp(−l/T)`, cu T de 0,8. Dacă predicția
pune o probabilitate de numai 0,000045 pe zero mutări și aproape tot restul pe
19, scorul pentru final coboară la aproximativ 8. După lărgirea intervalului
de ieșire, am testat în schimb `prefix + Σ l p(l)`. Acest pas a fost
exploratoriu. Rezultatele de mai sus nu sunt o nouă medie de rezolvare
de la cubul amestecat.

## Ce se întâmplă cu reducerile generate local

[Toate soluțiile pe 100 de cuburi](direct444-cost.tsv) ·
[1.000 de cuburi, prima rundă](direct444-cost-transfer.tsv) ·
[A doua rundă](direct444-cost-transfer-rare.tsv)

Pe cele 100 de cuburi am păstrat cel mult 1.024 de variante per cub.
Din 42.946 de trasee au rămas 42.632 de poziții, între 22 și 1.024
pe cub. Pentru o poziție repetată am păstrat drumul cel mai scurt până
acolo înainte de a ordona variantele. La adâncimea 12, cu 64 de încercări
sau toate dacă sunt mai puține, am obținut următoarele medii.

| Ordonare | Doar variantele alese | Păstrând și soluția clasică |
|---|---:|---:|
| Formula aplicației | 40,66 | **40,25** |
| Inițial mic, două treceri | 40,75 | 40,31 |
| Inițial mare, două treceri | 40,70 | 40,30 |
| Corectat, media cu estimarea veche, două treceri | 40,67 | 40,27 |
| Toate variantele disponibile, retrospectiv | 40,50 | 40,22 |

Clasic singur a dat 40,40. Ultimul rând măsoară limita selecției dintre
variantele efectiv evaluate la acest buget pentru fiecare final. Orice
îmbunătățire mai mare cere alte căi sau o altă căutare a finalului.
Recordul anterior de 37,97 pe aceleași 100 de cuburi rămâne neschimbat.

Pe [alte 1.000 de cuburi](direct444-polish.md), am fixat primele două
faze și am refăcut finalurile pentru 10.209 trasee. Au rămas 9.662 poziții,
între 3 și 16 pe cub. Tabelul arată efectul primei alegeri.

| Metodă | Un final | Un final și soluția clasică | Până la 8 finaluri și soluția clasică |
|---|---:|---:|---:|
| Formula aplicației | 41,805 | 40,590 | 40,573 |
| Inițial mic, două treceri | 41,417 | 40,590 | 40,574 |
| Inițial mare, două treceri | 41,453 | 40,591 | 40,572 |
| Corectat, media cu estimarea veche, două treceri | 41,471 | 40,589 | 40,576 |

Pe acest lot, clasic singur a dat 40,597. Cu toate variantele și clasic
am obținut 40,571. Pentru prima alegere, modelul mic inițial economisește
0,388 mutări față de formula aplicației, interval de la 0,313 la 0,464.
Cu clasic disponibil economia devine zero, interval de la −0,005 la 0,005.
Pentru modelul corectat avem 0,001, interval de la −0,002 la 0,004.

## Ce s-a transferat pe cuburile mai mari

[Primele modele](direct444-cost-n.tsv) ·
[Modelele corectate](direct444-cost-n-rare.tsv) ·
[Originea pozițiilor](endpoint-transfer.md)

Cele 20.443 de reduceri de la 76 de cuburi lasă aceeași problemă de
rotiri exterioare ca pe 4×4. Am verificat fiecare soluție completă pe
cubul de dimensiunea originală. Tabelul include soluția clasică și până
la opt finaluri noi, cu același model corectat cu două treceri.

| Dimensiune | Cuburi | Doar clasic | Formula aplicației | Model corectat | Clasic și toate variantele |
|---|---:|---:|---:|---:|---:|
| 5×5 | 16 | 66,563 | 66,500 | 66,563 | 66,375 |
| 6×6 | 16 | 109,813 | 109,750 | 109,750 | 109,563 |
| 7×7 | 16 | 150,188 | 150,000 | 150,000 | 149,875 |
| 8×8 | 10 | 222,2 | 221,7 | 221,7 | 221,7 |
| 9×9 | 10 | 288,3 | 288,1 | 288,1 | 288,0 |
| 10×10 | 5 | 383,2 | 383,2 | 383,2 | 383,2 |
| 12×12 | 1 | 577 | 577 | 577 | 577 |
| 15×15 | 1 | 946 | 946 | 946 | 946 |
| 20×20 | 1 | 1.754 | 1.754 | 1.754 | 1.754 |

Aceste rezultate descriu selecția dintr-o arhivă mai veche. Pentru
timpii aplicației vezi [măsurătorile pe Mac](mac-deep.md). Pe 6×6, chiar
încercând toate variantele disponibile în acest lot, media depășește 109.
Pentru ținta sub 100 trebuie să îmbunătățim etapele dinaintea reducerii.

## Ce am antrenat și cât a costat

[Antrenarea inițială](direct444-cost-training.jsonl) ·
[Antrenarea corectată](direct444-cost-rare-training.jsonl) ·
[Etapa anterioară](direct444-loop.md)

* Prima rundă a folosit 90 de cuburi pentru antrenare și 10 pentru
  validare. Pentru fiecare am extras 1.024 de prefixe din arhivă, jumătate
  dintre cele mai scurte și restul aleatoriu fără înlocuire. Sămânța a
  fost 310714. Modelul vede poziția redusă pe 96 de stickere, șase
  orientări cu până la opt drumuri scurte spre subgrupul domino și
  estimări din tabele. Învață distribuția lungimii finalului și compară
  costul total al variantelor aceluiași cub. Etichetele provin din
  rezolvări verificate și sunt limite superioare.
* Un model repetă două blocuri de lățime 128, celălalt patru de lățime
  1.024. Ieșirile de la două și patru treceri au fiecare pierdere proprie.
  Cu sămânța 184004 am folosit aceleași extrageri pentru ambele capacități.
  Fiecare a primit 3.072 loturi de 16 grupuri a câte 16 variante cu
  repetări, adică 786.432 prezentări din 92.160 de rânduri reale.
  Dintre punctele de control am ales cea mai mică sumă a erorilor
  logaritmice de validare de la cele două ieșiri.
* Din cele 92.160 de rânduri, numai 6 au final de cel mult 14 mutări.
  În soluțiile GPU de 37,97 sunt 82 din 100. Dintre acestea, 42 au
  final sub 12, limita inferioară a ieșirilor inițiale. Am extins clasele
  de la 12–24 la 0–24 și am generat 32.768 de poziții prin 7–17 rotiri
  exterioare. Am măsurat din nou fiecare final la adâncimea 11. Am eliminat
  două repetări sub rotații și am rezervat ultimele 2.048 poziții pentru
  validare. Rămân 30.718 exemple în plus, dintre care 20.896 au final de
  cel mult 14 mutări. Fiecare lot conține încă 64 de exemple generate
  independente, folosite numai pentru predicția costului. Fiecare rețea
  corectată a primit 983.040 de prezentări. Varianta `prior` adaugă ca
  intrare estimarea veche a finalului, deci are nevoie și de rețeaua
  existentă.
* Pe A100, prima rundă a durat 11,8 s pentru 489.882 de parametri și
  124,3 s pentru 51.123.226. Am păstrat pasul 1.536 și respectiv 512.
  Eroarea de validare la patru treceri a modelului mare a crescut de la
  1,157 la pasul 512 la 1,323 la pasul 3.072. Repetarea acelorași date
  până la 2,5 miliarde de prezentări nu avea susținere în acest pilot.
  A doua rundă a durat 13,2 și 13,3 s pentru cele două modele de
  492.978 de parametri. Am păstrat pașii 2.560 și 2.048.
* Cele două închirieri A100 PCIe spot au durat aproximativ 197 și 91 s,
  la 0,1483 USD pe oră. Estimarea totală cu transfer este de aproximativ
  0,013 USD. Ambele au fost închise. Antrenarea cere CUDA.
* Pe Mac M1 Pro, la loturi de 64 de poziții, modelul mic inițial a avut
  mediana 2,55 ms după două treceri și 3,22 ms după patru. Cel mare a
  avut 37,15 și 73,42 ms. Modelul corectat cu estimarea veche a avut
  3,18 și 4,48 ms, cu estimarea deja disponibilă. Am folosit FP16 pe
  MPS, o încălzire și nouă repetări cu citirea scorurilor pe CPU.
  Timpii exclud construirea intrărilor și rezolvarea efectivă.
  Încărcarea calculatorului a variat.

## Citirea rezultatelor și reproducerea

`desktop` reproduce formula de ordonare din `src/neural.rs` pe pozițiile
arhivate, cu greutățile vechi verificate față de exportul aplicației.
Aplicația completă alege și bugetele, orientările și căile de rezervă.
`probe` folosește tabelele. `small` și `large` sunt modelele inițiale.
`wide` și `prior` sunt cele cu clase extinse. Prefixul `mean_` indică
media prezisă, iar cifra 2 sau 4 indică trecerile. În tabelele de transfer,
ultimul sufix numeric indică numărul maxim de finaluri încercate.

În tabelul de 100 de cuburi, `depth` controlează efortul din prima fază
a solverului de rotiri exterioare, în șase variante. Motorul poate continua
până găsește o soluție. `limit` și `spent` indică bugetul și numărul de
finaluri, `proposed` lungimea soluției din acel rând și `kept` minimul
dintre propunere și clasic. `oracle` folosește toate costurile după
evaluare. La adâncimea 13 am calculat numai reuniunea primelor opt
alegeri ale metodelor, 2.781 de prefixe. Pe acest lot, scorurile modelelor
inițiale provin de pe A100 în BF16. Cele corectate și celelalte teste
folosesc MPS în FP16. Am egalat numărul de încercări între metode,
iar timpul pe fiecare încercare poate varia.

În proiect, după generarea geometriei, testele se pot rula astfel.

```sh
cargo run --offline --locked --example direct444 > target/cost-geometry.json
GEOMETRY=target/cost-geometry.json PYTHONPATH=ml/direct444 \
    python3 -m unittest test_cost test_loop_g2 test_endpoint test_cube
```

Arhiva locală `ml/direct444/runs/cost/Cube444-Cost-Pilot.zip` conține
greutățile tuturor variantelor, comenzile, pozițiile, scorurile și căile
pentru reluare. Începe cu `CITESTE.md`. Pentru următorul test, măsura utilă
este câte reduceri cu un final suficient de scurt găsim pe secundă atunci
când permitem rotiri late și după mutarea 25. Un test complet trebuie să
includă timpul de generare a acelor reduceri pe poziții noi.
