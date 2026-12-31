# Unde se pierd mutările pe 4×4 și pe cuburile mari

[Rezolvări](late-turns.tsv) · [Comparații pereche](late-pairs.tsv) · [Finaluri controlate](late-probe.tsv) · [Blocuri pare](nx-even-lifts.tsv) · [Reproducere](../ml/direct444/XTEND.md) · [Ipoteză de cercetare](nx-hypothesis.md)

Măsurăm în OBTM. O rotire exterioară a unui bloc de straturi, inclusiv 180°, costă o mutare. Reorientarea întregului cub este gratuită. În toate comparațiile între metode numărăm soluția completă pe aceleași poziții. Loturile de dimensiuni diferite au scopuri diferite. Niciunul dintre aceste teste nu determină media optimă.

## 4×4 cu cel mult trei rotiri late de ±90° după pasul 18

Am antrenat pe câte un A100 două variante ale modelului de final cu 11.106.332 de parametri, pornind de la aceleași greutăți. Fiecare a primit 16.384 de actualizări cu câte 8.192 de exemple generate. În varianta mixtă, o parte dintre traseele inverse încep cu 6–14 mișcări exterioare. În varianta liberă, rotirile late pot apărea chiar de la primul pas invers. Am păstrat o fracție de exemple nerestricționate în ambele variante. La căutare plafonul de trei se aplică numai rotirilor de două straturi de ±90° de la mutarea 19 încolo. Jumătățile de tură rămân permise.

Pentru selecție am folosit primele 32 de poziții de dezvoltare. La aceeași lățime de 131.072 de stări și aceeași tranziție între rețele, ghidul inițial a dat 43,72, cel mixt 41,97 și cel liber 43,81. Cu o tranziție mai lungă spre rețeaua finală, ghidul mixt a dat 41,47. Am păstrat varianta mixtă pentru lotul separat de 64 de poziții uniforme generate cu `sample444`. Am adăugat testul de lățime mare după prima comparație pe aceste 64 de cuburi. Acest lot a devenit exploratoriu.

| Metodă pe cele 64 de poziții | Mutări | Secunde/cub | Soluții cu rotire târzie |
|---|---:|---:|---:|
| Ghidul vechi, tranziție până la 25 | 44,28 | 1,04 | 1 |
| Ghid mixt, tranziție până la 29 | 41,84 | 1,03 | 0 |
| Cu locuri rezervate pentru trasee care ar folosi rotiri târzii | 42,09 | 1,07 | 0 |
| Cel puțin o astfel de rotire impusă până la 24 | 47,58 | 1,23 | 64 |
| Ghid mixt cu final opțional pe 3×3 | 40,59 | 2,25 | 0 |
| Direct, 524.288 de stări | 41,00 | 3,91 | 0 |
| Aceeași căutare, incluzând finalul opțional pe 3×3 | **39,94** | 6,05 | 0 |
| AnyCube implicit, CPU | 40,27 | — | — |

Toate variantele au rezolvat 64/64. Varianta directă folosește rețele, o căutare care păstrează candidați promițători, restricții de paritate și o tabelă pentru ultimele opt mutări pe cubul complet. Hibridul colectează și poziții reduse legal la 3×3, verifică orientarea și paritatea și încearcă un final în ambele sensuri. Folosește până la 524.288 de stări pentru acest final la lățimea de bază și 1.048.576 la lățimea mare. Durata hibridului include căutarea directă. Ultimele două rânduri GPU provin dintr-o singură rulare pe cub.

Chiar și în varianta directă cu 524.288 de stări, ultima rotire lată de ±90° a apărut în medie la pasul 12,03. Ultima rotire lată de orice unghi a fost la 26,13. Ultimele 14,88 mutări au rotit numai fețele exterioare. Acesta e un tipar al soluțiilor găsite fără un solver separat de 3×3.

La lățimea mare, finalul opțional a îmbunătățit 48 de soluții și a egalat 16. Față de AnyCube, hibridul a obținut 26 de soluții mai scurte, 25 egale și 13 mai lungi. Diferența medie a fost 0,328 mutări în favoarea hibridului. Patru soluții au avut cel mult 38 de mutări. [Hibridul specializat anterior](direct444-branches.md) rămâne reperul de calitate, 38,36 pe alte 128 de poziții, în 7,86 s pe H200. Algoritmul de aici încă nu ajunge la media de 36–37.

### De ce mai multe mutări permise nu asigură soluții mai scurte

[Calculul de numărare](direct444-pair.md) dă 34,9405 ca limită inferioară a mediei optime pentru familia cu plafonul trei. El limitează câte stări ar putea acoperi secvențele scurte. Mai multe secvențe pot duce la aceeași stare. Calculul nu demonstrează că există soluții de 35 de mutări pentru majoritatea pozițiilor sau că o căutare finită le va întâlni.

În [testul deschiderii](direct444-opening.md), la pasul 10 mai păstram starea de pe un anumit traseu bun în doar 13 din 128 de cazuri. Alte trasee la fel de bune rămân posibile. Aici grupe separate pentru 1, 2 și 3 sferturi de tură estimate au primit împreună până la jumătate din locurile disponibile între pașii 13 și 28. Soluțiile alese de această variantă au folosit zero rotiri late de ±90° după pasul 18. Impunerea unei rotiri până la pasul 24 explorează numai o parte din familia permisă și pierde în medie 5,73 mutări față de varianta mixtă obișnuită.

### Cum se descurcă rețeaua când cunoaștem deja un final de 20 de mutări?

Din cele 128 de trasee anterioare am păstrat toate cele 32 cu cel puțin trei jumătăți de tură late în primele opt mișcări ale ultimelor 20. Schimbăm pe rând până la trei unghiuri de 180° în ±90°, păstrând fețele, lățimile și celelalte mișcări. Inversăm fiecare secvență din starea finală corectă și obținem patru poziții înrudite. Avem câte un martor de 20 de mutări pentru fiecare. Distanța adevărată poate fi mai mică.

GPU-ul a primit doar pozițiile. Începem direct cu modelul final și lățimea 131.072. Toate rulările permit până la trei sferturi de tură late în întreg finalul. Raportăm câte soluții de cel mult 20 de mutări a găsit fiecare, indiferent dacă a folosit exact secvența construită.

| Ghid | 0 schimbări | 1 | 2 | 3 | Total |
|---|---:|---:|---:|---:|---:|
| Inițial | 20 | 24 | 24 | 26 | 94/128 |
| Mixt | 30 | 30 | 29 | 28 | **117/128** |
| Liber | 18 | 22 | 22 | 21 | 83/128 |

Rezultatul susține testarea unui ghid antrenat să ajungă în poziții cu final scurt. Aceste 128 de poziții controlate provin din 32 de familii alese după structură. Nu estimează rata de reușită pe cuburi complet amestecate.

**Următorul experiment pe 4×4.** La adâncimile 10, 14 și 18, păstrăm mai multe alternative pentru fiecare intrare de antrenare. Pentru fiecare măsurăm dacă găsim un final sub un prag fix, cu același buget. Antrenăm un model care ordonează alternativele din aceeași poziție după lungimea completă. Un eșec al căutării rămâne un caz cu cost necunoscut. Pe cuburi noi măsurăm frecvența cu care măcar un candidat de la 18 se termină în 19 sau 20 de mutări și cât de des se îmbunătățește soluția finală. Aceasta testează direct pragurile de 37 și 38.

## Ce merită să împărțim între dimensiuni

Pe 5–7 folosim modele specifice dimensiunii la început și aceeași procedură pentru etapele care pot fi reprezentate pe 5×5. Aceasta punctează mutările candidate cu distanțe exacte pe proiecții mici și verifică și destinația imediată. La final folosește un index cu rază șase pe GPU și caută în ambele sensuri pe poziția echivalentă cu 3×3. Pe cuburile mari, motorul Rust pregătește axele, iar căutarea neuronală prelucrează benzi, rânduri și muchii cu modele reutilizate. Soluțiile raportate pentru 5 și mai mari sunt hibride. Antrenarea nouă din această rundă a fost pentru 4×4. Pe celelalte dimensiuni am modificat căutarea și am reutilizat greutățile anterioare.

| N | Lot și căutare | Cazuri | Anterior | Acum | Secunde/cub acum |
|---:|---|---:|---:|---:|---:|
| 5 | Principal, 262.144 stări | 32 | 66,50 | 65,75 | 4,73 |
| 6 | Principal, 131.072 | 32 | 103,81 | 103,13 | 4,07 |
| 7 | Principal, 131.072 | 6 | 148,17 | 147,17 | 4,29 |
| 7 | Aceleași cuburi, 524.288 | 6 | 147,17 | 143,00 | 15,11 |
| 5 | Model adaptat, 1.048.576 | 32 | 65,16 | 64,84 | 15,22 |
| 6 | Model adaptat, 1.048.576 | 32 | 99,81 | 99,72 | 30,46 |

Lățimea stabilește câte poziții concurente păstrăm. Procedura nouă poate evalua mai mulți copii sau mai multe ieșiri pentru aceeași lățime. Timpii exclud construirea tabelelor, încărcarea, transferul și repornirea după întreruperi. Sunt măsurători pe instanțe A100 și RTX 4090 diferite. Alegerea unei metode la timp egal ar necesita un test separat pe același dispozitiv.

Ultimele două rânduri folosesc loturile din [învățarea pe soluții proprii](self.md), diferite de primele trei. Păstrăm pe 5×5 amestecul de 55% din modelul adaptat și pe 6×6 modelul adaptat în etapele U și T. Fiecare metodă din tabel primește o singură căutare per cub. Pe 5 am îmbunătățit 11 cazuri, am egalat 19 și am pierdut 2. Pe 6 bilanțul este 10 mai scurte, 17 egale și 5 mai lungi. Față de vechile combinații de două căutări, reperele sunt 64,91 și 99,50. Pe 5, câștigul față de această combinație este de numai două mutări în tot lotul. Pe 7, toate cele șase soluții cu lățime mare bat atât abordarea inițială, cât și AnyCube implicit, care dă 150,33.

### Două căutări per cub

Am refăcut retrospectiv perechile din studiul anterior, înlocuind doar căutarea adaptată. Pe 5 am păstrat și `finish5`, pe 6 am păstrat și `orig6`. Alegem pentru fiecare intrare soluția validă mai scurtă și contabilizăm timpul ambelor căutări, însumat din rulările măsurate separat. [Tabelul comparativ](late-pairs.tsv) marchează această combinație prin `two-relay`.

| N | Pereche anterioară | Pereche nouă | Timp însumat pe cub | Mutări economisite în toate cele 32 de cazuri |
|---|---:|---:|---:|---:|
| 5 | 64,91 | 64,72 | 25,17 s | 6 |
| 6 | 99,50 | 99,47 | 51,74 s | 1 |

Pe 6, diferența dintre cele două perechi este prea mică pentru a susține un avantaj general. Pentru a testa țintele 55 și 80 merită schimbat modul în care selectăm primele etape, inclusiv ce posibilități lasă ele mai departe.

## Ce putem economisi la NxN

Am testat o întrebare izolată pe aceleași prefixe Rust, cu aceleași modele, lățime de 131.072 și 4.096 de ieșiri. Cât ajută să permitem mai multe lățimi fizice pentru aceeași rotire pe o bandă? `fixed` alege lățimea standard în etapa neuronală. `compact` din studiul anterior păstrează și alternative, până la 96 de combinații de lățimi pe traseu. Ele lasă banda activă neschimbată și pot modifica următoarea bandă. `cascade` adaugă o nouă selecție pe baza pasului următor. Toate variantele pornesc de la alinierea existentă, care permite deja ajustări de lățime în etapa Rust.

| N | Cazuri | Lățimi fixe | Lățimi variabile | Și selecție suplimentară | Economie din variații |
|---:|---:|---:|---:|---:|---:|
| 12 | 6 | 526 | 522,83 | 525 | 3,17 |
| 20 | 6 | 1.535,33 | 1.506 | 1.512,50 | 29,33 |

Selecția suplimentară a lungit media pe ambele dimensiuni. Pe 12, alegerea lățimii a scurtat patru din șase soluții, cu un interval bootstrap de 95% între −1,17 și 7,00 mutări economisite. Pe 20 am scurtat toate cele șase soluții, cu un interval între 22,83 și 36,00. Acest control compară efectul opțiunii de lățime variabilă, inclusiv alternativele suplimentare pe care le evaluează. Mai trebuie un control cu timp egal și unul care alege aleatoriu între alternative.

### Căutare mai largă

Am crescut limitele pentru prefixul Rust de la 64, 64 și 90.000 la 128, 192 și 245.760. Pe 12 am lăsat continuarea neschimbată. Pe 20 am mărit și continuarea de la 131.072 la 262.144 de candidați și de la 4.096 la 8.192 de ieșiri. Aici măsurăm efectul combinat. Nu am selectat retrospectiv cea mai bună soluție a fiecărui cub.

| N și lot | Cazuri | AnyCube | Hibrid anterior | Hibrid extins | Câștiguri față de hibridul anterior |
|---|---:|---:|---:|---:|---:|
| 12 | 6 | 580,50 | 522,83 | 515,67 | 5 |
| 20 principal | 6 | 1.751,33 | 1.506 | 1.498,17 | 4 |
| 20 confirmare anterioară | 4 | 1.750,50 | 1.513 | 1.493 | 3 |
| 20 împreună | 10 | 1.751 | 1.508,80 | 1.496,10 | 7 |

Pe 12, prefixul a coborât de la 228,50 la 221,50 mutări. Pe primele șase cuburi de 20 a coborât de la 729,83 la 721,67. Media duratelor pentru prefixul pe Mac și continuarea pe GPU a fost 19,13 s pe 12 și 89,44 s pe cele zece de 20. Cele patru poziții de confirmare sunt aceleași ca în studiul anterior. Aceste rezultate nu constituie o validare pe dimensiuni nevăzute.

### Putem încheia rezolvarea unui cub par pe 2×2 sau 4×4

[Condițiile exacte și codul de proiecție](nx-even.md) descriu când o împărțire simetrică este posibilă. Pe 20×20, dacă fiecare față are patru dreptunghiuri uniforme de 10×10, putem încerca rezolvarea pe colțuri, cu rotiri de jumătate de cub. Dacă împărțirea este 3, 7, 7, 3 pe ambele direcții ale fiecărei fețe și fiecare bloc are o culoare, o mutare R a cubului virtual 4×4 devine 3Rw, iar Uw devine 10Uw. Verificăm și existența unei soluții virtuale și efectul ei fizic.

Pe 258 de trasee de dimensiune pară din 70 de poziții, niciun prefix nu a oferit gratuit o trecere la un 2×2 nesoluționat sau un 4×4 cu tăietura centrală deschisă. După modificarea finalului am păstrat 32 de blocuri 4×4 provenite din 11 poziții, selectate pentru cel mai generos număr de mutări rămase. Pentru egalitate aveam în medie 17,50 mutări. Ghidul mixt cu rețeaua de început a dat 34,13. Pornind direct cu modelul de final am obținut 21,88. Din cinci variante a câte 32 de încercări, una a egalat, 159 au lungit și zero au îmbunătățit. Este un test de continuare pe poziții selectate, cu 25 din 32 provenite din cuburi de 6.

În înregistrările `band_lifts` ale rulărilor extinse, pe 12 am generat 381.314 variante locale din 36.864 de trasee de intrare. Pe 20 am generat 12.654.213 variante din 430.080 de trasee, cumulat pe zece cuburi. Aceasta înseamnă circa 10,34 și respectiv 29,42 opțiuni per traseu, incluzând originalul. Variantele sunt deduplicate după contactele proiectate pentru fiecare traseu. Ele nu reprezintă soluții complete sau stări fizice distincte global.

La noua medie de 1.496,1 mutări pe 20×20, cele zece soluții se termină cu 14–18 rotiri exterioare, în medie 16. Chiar și eliminarea lor gratuită ar lăsa 1.480,1 mutări dacă am păstra restul secvenței.

Pe cele zece trasee 20×20 anterioare, 1.458,2 dintre cele 1.508,8 mutări erau deja consumate la începutul ultimului 5×5. Doar 16, în medie, reveneau finalului 3×3. Ca să coborâm spre 1.000, schimbarea decisivă trebuie să afecteze formarea și rezolvarea benzilor. Merită testată alegerea dimensiunii de reducere cu multe etape înainte de ultimul bloc.

## Ce rulează pe Mac

Am testat inferența pe CPU, pe un M1 Pro cu 16 GB și trei fire PyTorch. Aceleași greutăți sunt încărcate de motorul pe CPU și de cel CUDA. Căutarea locală păstrează o fracțiune dintre candidați. Durata de căutare include aici și etapa Rust.

| O singură poziție per dimensiune | Lățime CPU / ieșiri | Mutări pe Mac | Timp pe Mac | Mutări cu GPU pe aceeași poziție | Timp cu GPU |
|---|---|---:|---:|---:|---:|
| 12, limite standard | 4.096 / 192 | 548 | 139,34 s | 525 | 12,91 s |
| 20, prefix extins | 1.024 / 64 | 1.659 | 89,09 s | 1.509 | 117,02 s |

Cu tot cu pornire am măsurat circa 145 s pe 12 și 94 s pe 20. Căutarea pe 20 a folosit mai puține stări simultan decât cea pe 12. Acestea sunt exemple individuale. Diferă și bugetul de căutare. Nu avem o măsurătoare la paritate de buget sau o implementare Metal optimizată. Pe Mac nu am antrenat nimic.

## Verificare și limitări

Am verificat pe toate pătratele cubului cele 950 de soluții din tabelul principal și toate cele 160 de soluții pe cuburi pare, inclusiv cu verificatorul independent Rust. Unele rânduri sunt rezultate intermediare ale aceleiași rulări. În proba controlată sunt raportate toate cele 384 de încercări, inclusiv căutările fără rezultat. Soluțiile și martorii de acolo sunt de asemenea verificați. Nu există o garanție de reușită pentru orice intrare.

Intervalele din [tabelul pereche](late-pairs.tsv) folosesc 10.000 de reeșantionări cu sămânța 42, la greutăți fixe. Ele descriu variația între cuburile măsurate. Nu corectează pentru explorarea multor configurații, semințe de antrenare sau alegerea repetată a acelorași loturi. Datele susțin o direcție de cercetare. [Protocolul propus](nx-hypothesis.md) separă testarea transferului de optimizarea solverului.

Am estimat pentru această rundă 0,64 USD pentru instanțele spot, inclusiv porniri și încercări întrerupte, și 0,13 USD pentru transferurile principale. Totalul înainte de rotunjirea componentelor este aproximativ 0,78 USD. Este o estimare din tarifele de ofertă și duratele monitorizate, care poate diferi de factura finală. La final am verificat că proiectul nu mai avea instanțe active.
