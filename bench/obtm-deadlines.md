# Putem ajunge la medii de 55 pe 5×5 și 80 pe 6×6?

**Trebuie să schimbăm momentul în care restrângem mutările.** Dacă o
metodă termină toate rotațiile late de 90° până la mutarea 20 pe 5×5
sau 37 pe 6×6, media pe poziții legale uniforme nu poate coborî la 55,
respectiv 80. Asta rămâne valabil chiar dacă, după acel prag, permitem
oricâte rotații late de 180° și orice rotații ale câte unei fețe.

[Toate calculele](obtm-deadlines.tsv) · [Cod](../ml/direct444/obtm_deadlines.py) · [Teste](../ml/direct444/test_obtm_deadlines.py) · [Limite fără restricții](obtm-bounds.md)

## Ce arată soluțiile

O mutare OBTM rotește împreună unul sau mai multe straturi de la
exterior, până la jumătatea cubului. Costul este unu pentru 90°, −90°
sau 180°. O rotație lată implică cel puțin două straturi. Reorientarea
întregului cub este gratuită.

| Soluții verificate | Mutări, media | Ultima rotație lată de ±90°, medie și interval | Final doar pe fețe, medie și interval |
|---|---:|---:|---:|
| [5×5, 64 amestecări, selecție din mai multe căutări](skeleton5.md) | 65,078 | 17,91 (15–20) | 15,95 (11–19) |
| [6×6, 64 amestecări, alegerea amânată a culorilor](palettes6.md) | 105,375 | 34,94 (32–37) | 16,23 (13–19) |
| [6×6, 32 poziții uniforme, aceeași metodă](palettes6-direct.tsv) | 105,469 | 34,75 (32–37) | 16,22 (13–18) |

Pe 6×6 ultima rotație a trei straturi a fost cel târziu la mutarea
60 în primele două loturi de câte 32 și 64 în lotul uniform. Am folosit
cuvintele efectiv returnate înainte de simplificarea opțională a CLI.
Am ales pragurile din aceste rezultate. Codul permite lungimi variabile.
Demonstrația de mai jos privește toate soluțiile ce respectă pragurile
specificate. Nu dovedește o limită generală pentru orice căutare în faze.

## Ce putem exclude matematic

Notăm cu Q ultimul indice permis pentru o rotație lată de ±90°. M
reprezintă numărul minim de mutări exclusiv pe fețe la final. Dacă
soluția este mai scurtă decât M, toate mutările ei trebuie să fie pe
fețe. Indicii încep cu 1. Tabelul arată limite inferioare ale mediei
pe populația uniformă, rotunjite în jos.

| Restricție | 5×5 | 6×6 |
|---|---:|---:|
| Fără restricții, cu rescrierile verificate anterior | 51,6122 | 74,9549 |
| Doar finalul M = 11 / 13 | 53,8741 | 78,6746 |
| Doar pragul Q = 20 / 37 | **55,8451** | **81,5212** |
| Ambele restricții | **56,8847** | **83,1680** |
| Ambele, dar cu până la 2 / 4 excepții de ±90° după Q | 55,4294 | 80,2782 |
| Ambele, cu până la 3 / 5 excepții | 54,8837 | 79,8884 |

Dacă păstrăm M și mutăm pragul Q fără a admite excepții, primele
praguri pentru care calculul nu mai exclude ținta sunt **33 pe 5×5**
și **55 pe 6×6**. Dacă eliminăm cerința de final, pragurile respective
sunt 25 și 45. Niciuna dintre aceste valori nu garantează atingerea
țintei. Când permitem excepții, o soluție care folosește trei rotații
late după prag poate avea nevoie și de alte îmbunătățiri.

Putem afla și cât de des trebuie încălcate restricțiile. Pentru media
țintă, cel puțin **16,62%** din pozițiile de 5×5 trebuie să primească o
soluție cu o rotație lată de ±90° după mutarea 20. Pe 6×6 sunt necesare
cel puțin **21,06%** după mutarea 37. Aceste procente nu presupun un
final obligatoriu. Cu ambele restricții, cel puțin 31,18% și respectiv
36,42% trebuie să încalce **cel puțin una** dintre ele. Aici se poate
încadra și o soluție cu o ultimă rotație lată de 180° foarte târzie.

## Demonstrație prin numărare

Folosim numărul P de [poziții legale colorate](obtm-bounds.md) până la
rotații. Pornim din starea rezolvată și aplicăm inversul unei soluții.
Putem fixa orientarea inițială a cubului rezolvat, schimbând numele
fețelor din mutările următoare. Toate restricțiile sunt invariante la
rotații. Pe 6×6, o rotație a jumătate de cub se poate executa din
partea opusă cu aceeași putere în notația feței opuse, plus o rotație
de ansamblu. Absorbim acea rotație în orientarea mutărilor viitoare.
Astfel, pe fiecare axă avem n−1 blocuri distincte, inclusiv un singur
reprezentant pentru secțiunea mediană pe 6×6. Testele verifică toate
cele nouă echivalențe pe permutările autocolantelor, precum și
conjugarea fiecărei mutări prin fiecare dintre cele 24 de orientări.

Într-un segment cu aceleași mutări permise, rotațiile consecutive pe
aceeași axă comută. Puterile aceluiași bloc se pot aduna modulo patru.
În fiecare astfel de grup păstrăm un singur bloc din fiecare lățime și
parte, ordonăm blocurile și eliminăm rotațiile nule. Aceasta conservă
rezultatul și poate doar să scurteze segmentul. Fie s(j) numărul de
grupuri de j blocuri pe o axă dată. Îl obținem alegând j blocuri și
însumând produsul numerelor de puteri admise pe ele. Un bloc are trei
puteri dacă acceptă toate unghiurile și una dacă acceptă doar 180°.

Pentru d > 0, numărul de cuvinte de lungime d în această formă este

    W(0) = 1
    W(d) = 3 s(d) + 2 Σ s(j) W(d−j), pentru 1 ≤ j < d.

Un grup inițial are trei axe posibile. Un grup adăugat după altul are
două. Suma numerelor W până la lungimea d inclusiv oferă o limită
superioară pentru volumul accesibil B(d). Pot exista și alte coliziuni.
Pentru k excepții numărăm separat câte blocuri late au puterea ±90°.
Combinarea puterilor nu poate mări numărul de astfel de blocuri.

La lungime totală d rezervăm ultimele min(d,M) mutări pentru fețe.
Cu p = max(0,d−M), a = min(p,Q) și b = min(p,R), unde R este un
eventual prag pentru ultima rotație a trei straturi, cele patru
segmente au lungimile a, b−a, p−b, d−p. Fără R luăm b = p. Când
stabilim R cerem R ≥ Q și nu acordăm excepții. În ordinea rezolvării
permitem tuturor blocurilor orice putere în primul segment. Apoi
rămân doar jumătățile de tură pentru blocurile late, apoi numai cele
late de două straturi și la final numai fețele. Rotațiile fețelor
rămân disponibile tot timpul.

Fiecare lungime de segment crește sau rămâne constantă când crește d.
Produsul C(d) al celor patru volume B este deci o limită superioară
pentru toate stările accesibile în **cel mult d** mutări în condițiile
date. Normalizăm separat fiecare segment, apoi folosim volumul său
până la lungimea inițială. Nu este necesar ca un cuvânt rescris și
reunit să mai respecte aceleași granițe.

Fie U(d) limita fără restricții calculată prin aceeași recurență și X
numărul de poziții ale căror răspunsuri încalcă regulile. La orice d
numărul de răspunsuri de lungime cel mult d nu depășește
min(P, U(d), C(d)+X). Rezultă

    media ≥ Σ [P − min(P, U(d), C(d)+X)] / P, pentru 0 ≤ d ≤ 120.

Oprirea la 120 păstrează o limită inferioară, fiindcă termenii omiși
sunt nenegativi. Considerăm orice eșec ca având lungime infinită.
Pentru X = 0 obținem limitele din tabel. Pentru o medie țintă folosim
căutare binară cu numere întregi pentru cel mai mic X compatibil cu
inegalitatea. Fracția X/P este pragul necesar de încălcări. Rezultatul
nu se transferă automat la media unui lot finit sau la amestecări
generate printr-un număr fix de mutări.

## Ce merită testat în continuare

Aș păstra geometria, verificatoarele și modelele care estimează
distanța la obiective intermediare. Aș modifica partea care elimină
definitiv mutări imediat ce un obiectiv a fost atins.

1. Pe 5×5, comparăm căutarea curentă cu una care admite temporar
   desfacerea unor centre sau muchii. Permitem inițial până la șase
   rotații late de ±90° după mutarea 20. Păstrăm separat poziții cu
   numere diferite de centre deplasate și muchii desfăcute. Altfel
   scorul actual le-ar elimina aproape imediat.
2. Testăm independent și posibilitatea de a intra mai târziu în
   finalul exclusiv pe fețe. Cele patru combinații folosesc aceleași
   poziții și același număr total de evaluări. Măsurăm lungimea completă,
   rata de succes, timpul și momentul ultimelor rotații late.
3. Pentru pozițiile aflate la granița eliminării comparăm continuări cu
   buget egal. Antrenăm un evaluator suplimentar doar dacă o alegere mai
   bună între acești candidați poate recupera mai multe mutări. Eticheta
   utilă este costul până la o soluție completă verificată. Un candidat
   pentru care expiră bugetul rămâne cu rezultat necunoscut.
4. Pe 6×6 păstrăm ambele orbite de muchii și rotațiile de trei straturi
   disponibile inclusiv după primul moment de reducere posibilă. Testăm
   aceeași idee cu opt excepții după mutarea 37. Aceste bugete sunt
   valori experimentale. Demonstrația nu indică bugetul optim.

Un prim criteriu practic este un câștig de cel puțin două mutări în
medie pe un lot nou, cu cost de căutare comparabil și fără creșterea
numărului de eșecuri. Ar justifica extinderea experimentului.
Rămâne deschis dacă există soluții cu mediile de 55 și 80.

## Reproducere

```sh
python ml/direct444/obtm_deadlines.py bench target/obtm-deadlines.tsv
cmp bench/obtm-deadlines.tsv target/obtm-deadlines.tsv
PYTHONPATH=ml/direct444 python -m unittest test_obtm_deadlines
```
