# Rescrierea soluțiilor de 6×6 și limitele reparațiilor locale pe 4×4

Pe **24 de poziții noi de 6×6**, căutarea care își rescrie propria soluție a coborât media de la **99,00 la 98,33** în OBTM. La 4×4 media a rămas **37,97** pe cele 100 de amestecări cunoscute.

[Rezultate pe cele 24 de poziții noi](trajectory-fresh.tsv) · [Rezultate pe cele 32 de poziții de dezvoltare](trajectory-dev.tsv) · [Toate încercările pe 6×6 în dezvoltare](trajectory-attempts.tsv) · [Reproducere](../ml/direct444/TRAJECTORIES.md)

## 6×6 de la zero

Fiecare algoritm a primit numai culorile poziției. Am generat pozițiile direct din configurațiile pieselor cu `n_uniform.direct`, sămânța 912270011, după stabilirea variantelor. Niciuna dintre cele 24 de poziții nu se regăsește în cele 32 folosite la dezvoltare. Testul a rulat pe patru GPU-uri A100, șase cuburi pe fiecare. Soluțiile tuturor pașilor, inclusiv încercările mai lungi, au trecut verificările independente în Python și Rust.

| Variantă | Media OBTM | Secunde/cub | Percentila 95 a timpului |
|---|---:|---:|---:|
| Prima căutare comună | 99,21 | 24,21 | 25,20 |
| Vechea metodă, minimul a două căutări complete | 99,00 | 43,81 | 45,28 |
| Metoda nouă, prima căutare și patru continuări | **98,33** | 45,53 | 47,22 |

Rezultatul nou a fost mai scurt pe **13** cuburi, egal pe **10** și mai lung pe **1**. Nouă soluții au câștigat câte o mutare, patru au câștigat câte două, iar una a pierdut o mutare. Câștigul net a fost de 16 mutări, cu un interval bootstrap de 95% pentru economia medie de 0,33–1,00 mutări/cub la 10.000 de reeșantionări pereche, sămânța 42. Intervalul descrie variația între cuburile acestui lot mic, cu modelele fixe. Toate cele 24 de cuburi au primit soluții, cu lungimi între 93 și 101. O căutare cu lățime limitată poate rata o soluție pe alte intrări.

Timpul mediu crește cu 1,72 secunde, aproximativ 3,9%. Timpii însumează căutările aferente fiecărei metode pe același GPU pentru fiecare cub, cu modelele și tabelele deja încărcate. Nu includ pornirea procesului, copierea fișierelor sau auditul independent. A doua căutare de control rulează după fixarea răspunsului nou. Am exclus durata ei din timpul metodei noi. Nu am măsurat aici performanța pe Mac.

### Cum se obține câștigul

1. Solverul `relay-adapt` construiește o soluție completă. Două continuări schimbă anumite rotiri de o față în rotiri de două straturi și invers. Pe 6×6, ambele mutări au același efect pe cubul interior format din straturile 0, 2, 3 și 5. Pe cubul fizic rămân de verificat centrele oblice și paritățile. Reluăm și câțiva pași înainte de ultima rotire de trei straturi. Păstrând cel mai bun răspuns de până aici obținem **98,625**.
2. Traseele produse, inclusiv propunerile mai lungi, pot conține poziții intermediare bune. Le reintroducem în căutare la costul deja plătit, în fazele în care sunt admisibile și în mai multe orientări. Media scade la **98,50**.
3. O căutare comună pentru toate cele 12 grupuri de muchii poate schimba și muchiile din centura ecuatorială. Ea folosește un tabel invers pe șase mutări cu 3.972.292 de intrări, care păstrează pozițiile relative ale pieselor. După o potrivire, algoritmul reface mutările și verifică reducerea. Finalul folosește în continuare o căutare de tip 3×3. Media ajunge la **98,33**.

Comparația pe porțiuni arată de ce ținta de 80 cere modificări mai devreme. În noua metodă, chiar înainte de finalul exclusiv exterior, au fost deja consumate în medie **82,96 mutări**. Aceasta este o observație pe traseele obținute, fără a da o limită teoretică.

| Segment măsurat retrospectiv | Vechea metodă | Metoda nouă |
|---|---:|---:|
| Până la ultima rotire de trei straturi inclusiv | 51,500 | 51,375 |
| De acolo până la ultima rotire lată inclusiv | 32,125 | 31,583 |
| Finalul exclusiv exterior | 15,375 | 15,375 |

## Cele 32 de poziții de dezvoltare

Cele două căutări complete de referință, `orig6` și `relay-adapt`, dau împreună 99,46875. Minimul retrospectiv din toate soluțiile compatibile din [self.tsv](self.tsv), [late-turns.tsv](late-turns.tsv) și [forecast.tsv](forecast.tsv) dă 99,25. Am comparat pozițiile după toate cele 216 culori.

Fiecare variantă de mai jos păstrează răspunsul de referință dacă încercarea nouă nu-l bate. Timpii sunt suplimentari. Primele patru metode au coborât media la 98,375 când am combinat răspunsurile cu arhiva. A doua rundă primește și traseele produse de aceste patru metode. Rândurile folosesc bugete diferite de căutare.

| Continuare | Media OBTM | Secunde suplimentare/cub |
|---|---:|---:|
| Toate cele 12 grupuri de muchii împreună | 99,188 | 1,30 |
| Schimbări de lățime și reluarea ultimelor 13 mutări dinaintea reducerii interioare | 99,094 | 11,84 |
| Refolosirea pozițiilor intermediare în mai multe faze | 98,969 | 4,76 |
| Combinarea începuturilor cu până la două mutări înlocuite sau șterse | 98,781 | 13,20 |
| Refolosirea pozițiilor, runda a doua | 98,375 | 9,91 |
| Toate muchiile împreună, runda a doua | 98,469 | 5,63 |
| Control cu începuturi nemodificate | 98,938 | 13,54 |

La lățimea 1.048.576 și 32.768 de ieșiri, adăugarea editărilor la începuturile reutilizate a îmbunătățit 6 cazuri, a egalat 21 și a înrăutățit 5. Câștigul mediu de 0,156 mutări are un interval bootstrap pereche de 95% de la −0,125 la 0,500. Acest lot nu separă convingător efectul editărilor de cel al reluării traseelor.

Alegerea celui mai scurt răspuns pe fiecare cub din arhivă și din toate variantele complete de mai sus a dat **98,25**. Am economisit 39 de mutări pe 23 de cuburi față de referința de 99,47 și 32 de mutări pe 19 cuburi față de arhiva de 99,25. Acest rezultat retrospectiv depinde de toate căutările care i-au furnizat soluții.

### Modelul care amână o parte a centrelor

Pe primele zece poziții am testat amânarea unei părți din centrele diagonale și a parității muchiilor exterioare. Am antrenat pe A100 un model cu 13.671.735 de parametri pornind de la cel existent, în 12.288 de actualizări cu câte 4.096 de exemple din parcursuri inverse. La aceeași lățime de 262.144, politica anterioară aplicată obiectivului relaxat a obținut 103,4, iar cea reantrenată 105,7. Am exclus această modificare din testul independent. Modelul nou nu a fost antrenat pe Mac.

## 4×4 pe cele 100 de amestecări cunoscute

[Referința verificată](direct444-reopen.tsv) · [Căutarea la ambele capete](trajectory-four.tsv) · [Prefixele verificate exact](trajectory-four-edits.tsv)

Pe aceste 100 de amestecări de 100 de mutări, referința însumează 3.797 de mutări. Este rezultatul selecției dintre mai multe rulări. În prima încercare am reluat ultimele 18 mutări pe 24 de cuburi, permițând la capătul dinspre soluție numai rotiri exterioare. În a doua am reluat ultimele 17 pe toate cele 100, cu rotiri late admise la ambele capete și lățime 262.144. Niciuna dintre cele 124 de căutări limitate nu a găsit o scurtare.

Separat am permis înlocuirea sau ștergerea a până la patru mutări din partea care precede finalul 3×3. Rezultă 2.576.333.158.524 de combinații descrise implicit. Am împărțit editările în două și am căutat potriviri după partițiile centrelor și perechile de muchii, apoi am verificat direct candidații. Această etapă a produs 368 de poziții distincte cu prefix strict mai scurt. Am extins apoi testul la prefixe de aceeași lungime și la familii cu inserții.

După eliminarea originalelor și a rotațiilor echivalente am rămas cu **2.181 de poziții noi pe 78 de cuburi**, dintre care 414 cu prefix mai scurt și 1.767 cu prefix de aceeași lungime. Pentru fiecare poziție, verificatorul nativ a căutat exact până la lungimea care ar permite îmbunătățirea răspunsului complet cu cel puțin o mutare. Niciuna nu admite un asemenea final cu rotiri exclusiv exterioare. Rezultatul este limitat la aceste poziții și acest tip de final. Nu stabilește distanța optimă a vreunui cub.

Pentru ambele dimensiuni folosim OBTM. O rotire de bloc exterior de 90°, −90° sau 180° se numără o dată. Reorientarea întregului cub este gratuită.

## Cost și limite

În această rundă am folosit GPU-uri în regim spot. Costul estimat este de **0,53 USD**, incluzând timpul până la eliberarea instanțelor și transferurile estimate din dimensiunile fișierelor. Este o estimare pentru această rundă pe Vast, fără costurile experimentelor istorice și fără valoarea abonamentelor existente. [Detaliile pe instanță](trajectory-cost.tsv) includ și rezervările întrerupte.

Rulările de dezvoltare au folosit mai multe tipuri de GPU și au reutilizat frecvent aceleași poziții. Folosim lotul independent pentru concluzia despre solverul care pornește de la zero. Câștigul observat se referă la 6×6. Generalizarea la alte dimensiuni rămâne de testat.
