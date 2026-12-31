# Merită să repetăm același bloc de Transformer pe 4×4?

**Pentru această fază, patru blocuri diferite au găsit mai multe reduceri
valide decât patru treceri prin același bloc.** Modelul recurent ocupă
aproximativ 41% din greutățile celui cu patru blocuri. Timpul de căutare
a rămas aproape identic. Diferența în calitatea soluției complete a fost
prea mică pentru a justifica o schimbare în aplicație.

[Rezultate pe fiecare cub](direct444-loop.tsv) ·
[Poziții și soluții de referință](direct444-loop-sources.tsv) ·
[Scoruri după antrenare](direct444-loop-training.tsv) ·
[Minimele demonstrate ale fazei](direct444-teacher.md)

## Ce am comparat

Am fixat începutul unei soluții de la cubul amestecat până la ultimul sfert
de tură lat. În faza următoare, G2, sunt permise rotiri exterioare și
jumătăți de tură late. Obiectivul este o poziție cu centre uniforme și
muchii pereche care se poate rezolva folosind doar rotiri exterioare.
Minimul demonstrat privește numai această fază, după începutul fixat.

Modelul vede 16 elemente la fiecare evaluare. Trei descriu centrele, câte
unul pentru fiecare axă. Douăsprezece descriu câte o muchie și pozițiile
partenerilor celor două piese laterale. Ultimul este un vector de sinteză.
Fiecare bloc are lățime 128, patru capete de atenție și o proiecție internă
la 512. La o nouă trecere, blocul primește reprezentarea actualizată.
Ieșirile prezic mutarea următoare dintre cele 21 permise și distanța
rămasă în fază. Rețeaua vede gruparea pieselor. Îi lipsesc detalii despre
colțuri și despre permutarea finală care influențează costul ultimelor mutări.

Am rulat patru variante pentru fiecare dintre semințele 173109, 173110,
173111. În cadrul unei semințe, toate au pornit cu aceleași valori pentru
intrări, ieșiri și primul bloc. Au primit aceleași exemple, în aceeași
ordine. Două, respectiv patru treceri înseamnă două modele antrenate
separat cu parametrii blocului refolosiți. La patru blocuri independente
fiecare bloc învață greutăți proprii.

## Ce a făcut căutarea pe Mac

Câte 456 de poziții pentru fiecare dintre cele trei inițializări înseamnă
1.368 de încercări per variantă, cu aceleași 456 de cuburi. Procentele
includ eșecurile la numitor. Ultima coloană numără reducerile valide al
căror timp măsurat a fost cel mult 20 ms.

| Arhitectură | Parametri | Eroare medie absolută, mutări | Reduceri valide | Minime atinse | Timp mediu, ms | Valide în 20 ms |
|---|---:|---:|---:|---:|---:|---:|
| Un bloc | 407.974 | 2,085 | 459 (33,6%) | 95 | 7,47 | 459 |
| Același bloc de două ori | 407.974 | 2,001 | 491 (35,9%) | 94 | 11,59 | 484 |
| Același bloc de patru ori | 407.974 | 1,965 | 496 (36,3%) | 99 | 19,77 | 309 |
| Patru blocuri independente | 1.001.254 | 1,801 | 568 (41,5%) | 111 | 19,86 | 350 |

Patru blocuri independente au câștigat 5,26 puncte procentuale la
reduceri valide față de patru treceri, cu un interval bootstrap de 95%
între 2,63 și 7,89 puncte. Am reeșantionat de 10.000 de ori cele 456
de cuburi, păstrând împreună cele trei rezultate ale fiecărui cub.
Pentru două treceri față de una, câștigul a fost 2,34 puncte, cu
intervalul de la −0,15 la 4,82. Aceste intervale măsoară variația
între poziții pentru cele trei inițializări folosite.

Pe CPU-ul M1 Pro am căutat separat fiecare poziție, cu PyTorch, un fir
de calcul, lățime 16 și cel mult zece pași înainte de o tabelă de final
de șase mutări pentru grupare. Scorul unei ramuri combină suma
logaritmilor probabilităților cu o penalizare de 0,5 ori distanța estimată
la părintele ei. Am verificat că finalul ales permite un 3×3 legal.
O singură continuare din tabelă este încercată pentru fiecare stare.
Căutarea nu primește minimul demonstrat. Un rezultat absent descrie
limita acestei căutări. Nu dovedește imposibilitatea rezolvării.

Timpii acoperă numai faza G2, inclusiv inferența și verificarea reducerii.
Pragul de 20 ms este o analiză ulterioară a timpilor cu lățime fixă.
La 10 ms a câștigat blocul unic, cu 402 reușite. La 30 ms au câștigat
blocurile independente, cu 568. Un solver adaptat fiecărui buget ar
putea realoca timpul. Acest test nu face acea optimizare.

Am oprit și modelul antrenat cu patru treceri după prima și a doua
trecere. Eroarea sa medie a fost 4,08 și 3,23 mutări, față de 1,97
după patru. Un model pentru mai multe niveluri de efort ar putea primi
un obiectiv de antrenare la fiecare ieșire.

## Ce s-a întâmplat cu soluțiile complete

Am refăcut ultimele mutări pentru fiecare propunere cu același solver
`Two3` și buget `Effort::FAST`. Am păstrat soluția de referință la eșec
sau când era mai scurtă și am verificat toate soluțiile pe 96 de stickere.

* Media inițială din arhivă a fost **41,0855 OBTM**. Selectând retrospectiv
  cea mai bună soluție a oricăruia dintre cele 12 modele și a arhivei,
  ajungem la **41,0811**. Doar două cuburi din 456 au câștigat câte o
  mutare. Această selecție combină toate rulările și servește drept control.
* Cu același buget pentru finalul original, media de referință a fost
  **41,1360**. Adăugarea alternativelor cu un bloc sau două treceri a
  dus la 41,1330 în medie peste cele trei inițializări. Cu patru treceri
  media a rămas 41,1360. Cu patru blocuri diferite a fost 41,1345.
* Înlocuind de fiecare dată mijlocul cu o singură cale de lungime minimă
  demonstrată și refăcând finalul, am obținut **41,3728**. Pot exista alte
  căi la fel de scurte cu final mai bun.

Acest lot pornește din soluții deja găsite, cu un început fixat.
Rezultatele descriu câștigul suplimentar al unei singure faze. Pentru
timpii întregii aplicații pe alte poziții vezi [testul desktop](mac-deep.md).

## Date și cost

Am împărțit 3.528 de surse înainte de augmentare, cu sămânța 481707.
Am folosit 3.072 pentru învățare și 456 pentru testul acestui pilot.
Sunt poziții din arhiva de cercetare, deci un test nou pe distribuția
generală va avea nevoie de alte cuburi.

Cele 36.530 de decizii originale au produs 876.720 de înregistrări în
24 de orientări. Am adăugat 1.050.164 de exemple apropiate din tabela de
grupare. În total au existat 1.476.338 de intrări distincte. Toate cele
10.920 de reprezentări distincte ale rădăcinilor de test au fost excluse.
Fazele pot avea continuări comune aproape de obiectiv. Pentru exemplele
din soluții avem prima mutare dintr-o singură cale minimă, chiar dacă pot
exista și alte alegeri la fel de bune.

Fiecare antrenare a făcut 6.144 actualizări cu câte 512 exemple, jumătate
din fiecare grup, adică **3.145.728 de prezentări** cu repetări. Cele
două închirieri A100 spot au costat estimativ 0,02 USD în total. Pe Mac
am pregătit datele și am măsurat inferența. Antrenarea cere CUDA.

Un raport de 50 de exemple la un parametru ar da 2,5 miliarde de prezentări
pentru 50M. În acest pilot, repetarea datelor curente până la acel prag
ar da în medie circa 1.693 de prezentări pe intrare distinctă și o
distribuție foarte inegală. Înainte de a crește dimensiunea, următorul test
util ar compara ramuri ale aceluiași cub, inclusiv alegeri mai devreme
în rezolvare, cu etichete care includ costul real până la ultima mutare.

## Reproducere

Arhiva locală `ml/direct444/runs/loop/Cube444-Loop-Pilot.zip` conține
greutățile, datele și comenzile. Pentru verificarea soluțiilor arhivate
din rădăcina proiectului, cu NumPy și PyTorch instalate, sunt suficiente
următoarele comenzi.

```sh
cargo run --offline --locked --example direct444 > target/loop-geometry.json
python3 ml/direct444/loop_report.py --geometry target/loop-geometry.json \
  --labels bench/direct444-middle-labels.tsv --bank bench/direct444-loop-sources.tsv \
  --panels bench/direct444-loop.tsv
```

Pentru a recalcula și finalurile, compilează exemplul `loop_cost444`
în modul release și adaugă `--finish target/release/examples/loop_cost444`
la ultima comandă. Înregistrările cu lungime zero și semnul `-` păstrează
eșecurile. Coloana `saved` dă economia față de soluția arhivată, iar
`saved_fast` folosește finaluri recalculate cu același buget.
