# Rezultate NxN cu lățimi variabile și căutare pe benzi

Pe 20×20 am obținut **1.508,8 mutări în medie pe zece poziții**, față de
1.751 pentru AnyCube. Pe 32×32 am obținut **3.950,5 mutări în medie pe două poziții**.
Am scurtat soluțiile schimbând numărul de straturi prinse în aceeași rotație.
Astfel, o mutare care rezolvă o bandă de centre poate pregăti și banda următoare.

[Toate traseele](nxnext.tsv) · [Metodă și reproducere](../ml/direct444/NXNEXT.md) · [Verificator](../ml/direct444/nx_report.py) · [Runda anterioară](self.md)

## Confirmarea pe poziții noi

Am folosit șase poziții pentru a compara variantele de căutare. După alegerea
configurației `broad,compact` am generat alte patru poziții dintr-o sămânță
independentă. Fiecare poziție de confirmare a primit o singură rulare completă
a acestei configurații și o rezolvare AnyCube.

| Lot 20×20 | Cuburi | AnyCube | Hibrid | Reducere | Mai scurte |
|---|---:|---:|---:|---:|---:|
| Dezvoltare | 6 | 1.751,33 | 1.506 | 14% | 6/6 |
| Confirmare | 4 | 1.750,5 | 1.513 | 13,6% | 4/4 |
| Împreună | 10 | 1.751 | 1.508,8 | 13,8% | 10/10 |

Pe cele patru cuburi noi, solverul hibrid a folosit 1.490, 1.524, 1.516, 1.522
mutări. AnyCube a folosit 1.745, 1.751, 1.719, 1.787 pe aceleași poziții, în aceeași ordine.
Economia a fost între 203 și 265 de mutări pe cub. Pentru a ajunge la o medie
de 1.000 pe acest lot mai avem de economisit 513 mutări pe cub, adică 33,9%.
Media combinată include pozițiile folosite la selecția metodei. Cele patru
poziții noi sunt verificarea independentă. Eșantioanele rămân mici.

## Rezultate pe dimensiuni

Tabelul folosește lotul de dezvoltare, în OBTM. O rotire exterioară a unui
bloc de straturi cu 90°, −90° sau 180° costă o mutare. Fiecare coloană reprezintă
o configurație fixă. O liniuță indică o configurație pe care nu am testat-o.
Toate mediile includ începutul și finalul fiecărei soluții. Raportăm lungimea
brută pentru fiecare metodă, înainte de a combina rotațiile de pe aceeași axă.
În interfața pentru un cub, această lungime este `raw_moves`.

| N | Cuburi | AnyCube | Direct anterior | Direct nou | Hibrid nou |
|---:|---:|---:|---:|---:|---:|
| 7 | 6 | 150,33 | 148,17 | — | — |
| 8 | 8 | 221,38 | 215 | 208,88 | — |
| 9 | 6 | 286,5 | 283,67 | 273 | — |
| 10 | 8 | 381,63 | 392 | 361,38 | — |
| 12 | 6 | 580,5 | 572,5 | 553,17 | 522,83 |
| 15 | 4 | 950 | 971 | 898,5 | 821,25 |
| 20 | 6 | 1.751,33 | 1.897,5 | 1.655,33 | 1.506 |
| 24 | 2 | 2.562,5 | 2.727,5 | 2.349 | 2.208 |
| 28 | 2 | 3.510,5 | — | — | 3.002 |
| 32 | 2 | 5.701 | — | — | 3.950,5 |

Varianta directă primește doar starea amestecată. Rețelele ghidează mai multe
etape, inclusiv alinierea centrelor. Varianta hibridă folosește o căutare
nativă în Rust pentru aliniere, urmată de rețele și căutare pe proiecții.
Ambele variante păstrează o reducere pe orbite și un final echivalent cu 3×3.

Pe 20×20, căutarea directă a economisit 242,17
mutări față de versiunea directă anterioară. Pe 28×28, hibridul a câștigat
14,5% față de referință. Pe 32×32, diferența de 30,7%
necesită o precizare. [Motorul local de potrivire](../src/rings.rs) acceptă cel
mult 24 de coloane interioare și 256 de coduri de mutare. La 32×32, AnyCube
apelează metoda alternativă, mai lungă în aceste teste. Cu **același prefix**
pe cele două cuburi de 32×32, propria noastră căutare a coborât de la
4.338,5 la 4.141,5, apoi la 3.950,5. Câștigul față de
prima dintre aceste trei rulări este de 388 de mutări.
Soluțiile sunt limite superioare pe cazurile concrete. Distanțele optime rămân necunoscute.

## Izolarea efectelor

Primele două coloane numerice compară doar alinierea axelor. Am păstrat
64 de candidați și lățimea 90.000 în ambele variante. Pentru fiecare poziție
am folosit **același prefix cu variații** în următoarele două căutări complete.
Prima păstrează până la 96 de alternative de lățime în benzile anterioare.
A doua adaugă eliminarea duplicatelor pe 144 de poziții, distanțe exacte pe
șase componente și o a doua evaluare a mutărilor candidate.

| N | Prefix fără variații | Prefix cu variații | Total cu benzi largi | Total cu căutare compactă | Durată hibridă |
|---:|---:|---:|---:|---:|---:|
| 12 | 235 | 228,5 | 533,33 | 522,83 | 12,5 s |
| 15 | 389,5 | 372,5 | 853,5 | 821,25 | 23,2 s |
| 20 | 765,33 | 729,83 | 1.593,5 | 1.506 | 45 s |
| 24 | 1.151,5 | 1.096,5 | 2.337,5 | 2.208 | 86,4 s |
| 28 | 1.600,5 | 1.515 | 3.192 | 3.002 | 138,7 s |
| 32 | 2.118 | 2.011 | 4.141,5 | 3.950,5 | 160,1 s |

Timpii sunt medii ale sumei căutării native și a sufixului pe GPU. Exclud
încărcarea, transferul și inițializarea modelelor. Am folosit un Mac pentru
căutarea nativă și GPU-uri A100 și RTX 4090 pentru testele CUDA. Am reluat
loturile întrerupte de preempțiune de la primul cub nesalvat. Hardware-ul,
concurența pe CPU și starea cache-ului variază. Duratele descriu aceste rulări.

Pe primele șase cuburi de 20×20, cu prefixul extras din soluția AnyCube
normală, am măsurat 1.682,17 mutări cu motorul vechi și
1.625,5 când am permis variații ale lățimii pe benzi. Folosind noul
prefix, ordonarea explorării după costul total a dat 1.599,33 față de
1.593,5 cu selecția anterioară. Extinderea căutării pentru încă o
bandă la aliniere a dat 362,5 pe 10×10 și 555 pe 12×12.

## Ce au adus modelele antrenate

- Patru rețele noi, fiecare antrenată 32.768 de pași, permit compararea
  rezolvării simultane a două rânduri cu două treceri succesive. Varianta
  directă nouă combină aceste modele cu schimbarea lățimilor. Testul
  măsoară efectul combinat.
- Din 8.192 de începuturi intermediare pe 5×5 am verificat 22.068 de
  continuări complete. Pentru 5.081 de începuturi am avut mai mulți candidați.
  Pe cele 506 grupuri de test alegerea după costul prezis la prima trecere a
  dat 76,60 mutări rămase, față de 76,71 pentru prima alegere după lungimea
  prefixului. Alegerea cu acces la toate rezultatele obținute ar fi dat 73,22.
- Pe 32 de poziții noi pentru fiecare dimensiune, clasificarea continuărilor
  a schimbat media pe 5×5 de la 66,5 la 66,44 și pe 6×6
  de la 103,81 la 103,94. Sunt teste cu o căutare per
  configurație. Runda anterioară combina și câte două căutări. Pe 7×7
  lărgirea turelor din etapa muchiilor împreună cu selecția finalului a dat
  148,17, la fel ca metoda de bază.
- Pentru modelul de 9 straturi, motorul a rezolvat prima bandă la 7.027
  dintre cele 8.192 de poziții și a doua la 6.019 dintre cele 7.027.
  Cele 356.922 de exemple verificate au alimentat 3.072 de pași de
  ajustare. Pe 20×20, combinația de greutăți 70% ajustate și 30% inițiale
  a crescut media de la 1.593,5 la 1.616,67. Am păstrat
  rețeaua inițială pentru potrivirea benzilor în configurația principală.

## Verificare și cost

Am generat pozițiile direct din piese. Am verificat **386 de soluții
complete pentru 118 poziții distincte** prin aplicarea soluției
în Python și prin reconstrucția poziției din soluția inversă în Rust. În loturile
raportate nu am avut cuburi nerezolvate. Într-un test separat pe CPU la
lățimea 1.024, căutarea directă pe un 8×8 a epuizat candidații. Aceeași
poziție a fost rezolvată la lățimea 4.096. Rezultatele pe loturi nu garantează
reușita pe orice poziție.

Costul estimat al rundei este de aproximativ **1,02 USD** pentru GPU-uri
spot și transferurile principale. Estimarea folosește tarifele de ofertă,
duratele până la eliberare și dimensiunile pachetelor. Include instanțele
întrerupte. Suma efectiv facturată de furnizor poate diferi.
