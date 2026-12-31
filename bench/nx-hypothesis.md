# Învățarea pe cuburi mici se transferă la dimensiuni noi?

**Ipoteză de lucru.** Un model care vede doar o parte a unui puzzle poate învăța să aleagă între acțiuni cu același efect local și același cost, după efectul lor asupra părții următoare. Avantajul față de alegerea unei acțiuni fixe ar trebui să persiste când puzzle-ul devine mult mai mare decât cele folosite la antrenare.

[Chervov și colaboratorii, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html) au publicat deja rezultate cu estimarea neuronală a distanței și căutare pe 4×4, 5×5 și alte puzzle-uri. [Nature](https://www.nature.com/nature/journal-information) menționează printre criterii originalitatea, importanța și interesul interdisciplinar. Contribuția pe care merită să o testăm este o regulă generală pentru planificare cu informație locală.

## Exemplu măsurabil

Pe un 20×20 numerotăm straturile de la 0 la 19. Selectăm straturile 0, 1, 2, 9, 10, 17, 18 și 19 pe fiecare axă. Rotirile 3Rw și 9Rw includ aceleași straturi din această vedere. Costă fiecare o mutare. Ele au efecte diferite asupra stratului 8, care intră în vederea următoare. [Testul de geometrie](../ml/direct444/test_nx_trials.py) compară permutările pentru toate cele 18 combinații de față și unghi. Pentru fiecare pereche de lățimi, pe vederea curentă diferă 0 dintre cele 384 de destinații. Înlocuind straturile 9 și 10 cu 8 și 11, diferă 32 din 384. Numărăm destinații de pătrate, chiar dacă două culori coincid.

Orice secvență de astfel de înlocuiri păstrează starea vederii curente dacă restricția fiecărei permutări coincide și vederea este închisă la acțiunile folosite. Pentru a conserva lucrul făcut până aici, trebuie verificată și păstrarea benzilor deja închise.

[Implementarea](../ml/direct444/nx_bands.py) verifică pe cubul complet fiecare variantă reținută la proiecția curentă și verificăm fizic soluția finală. [Testul blocurilor](nx-even.md) tratează o altă întrebare, când putem înlocui toate straturile prin puține blocuri uniforme. În primul experiment păstrăm detaliile din afara proiecției, în al doilea putem elimina detaliile redundante.

## Ce ar diferenția un rezultat științific de o demonstrație a solverului

1. **Formalizare.** Pentru fiecare subproblemă descriem ce stări și mutări au aceeași proiecție, în ce condiții se păstrează subproblemele rezolvate și câte acțiuni fizice corespund unei acțiuni locale. Căutăm exemple în care orice alegere fixă pierde mutări, plus cazuri în care informația despre pasul următor nu poate ajuta.
2. **Înghețarea antrenării.** Antrenăm numai pe vederi de cel mult 9 straturi din instanțe de cel mult 9 straturi. Pentru un test strict excludem inclusiv date generate prin proiecția puzzle-urilor mari. Salvăm proveniența exemplelor, modelele, versiunea codului și opțiunile înainte de deschiderea lotului final. O variantă cu reglaj pe N mare se raportează separat.
3. **Controale.** Comparăm lățimea fizică fixă, alegerea aleatorie dintre lățimi legale, o euristică geometrică și rețeaua. Păstrăm punctul de plecare identic. Comparăm atât la număr egal de stări evaluate, cât și la timp egal pe același dispozitiv. Înregistrăm și cea mai bună alegere dintre continuările calculate offline, pentru a estima potențialul ratat.
4. **Transfer.** Folosim dimensiuni și semințe ascunse la dezvoltare, pare și impare. Pentru prima verificare propun 13, 16, 19, 23, 27 și 31. Păstrăm 47, 48, 63 și 64 pentru extrapolare dacă resursele permit. 20 și 32 sunt deja dimensiuni de dezvoltare. Repetăm testul într-o altă familie de puzzle-uri cu permutări și costuri comparabile, de exemplu grile cu rotiri de subpătrate.
5. **Raportare.** Măsurăm lungimea totală, rata de reușită, costul cazurilor cu reluare sau soluție de rezervă, timp, memorie și consum. Folosim diferențe pe aceleași poziții, mai multe antrenări independente și o regulă stabilită în avans pentru numărul de cazuri. Pe subprobleme mici comparăm cu distanțe exacte. Pe cele mari raportăm separat limitele demonstrate și soluțiile găsite.

**Când abandonăm ipoteza.** Dacă avantajul dispare la timp egal, dacă aleatoriul are același efect sau dacă avantajul necesită ajustări specifice fiecărui N, limităm afirmația la o optimizare de căutare pentru cub. [Datele actuale](late-turns.md) sunt exploratorii. Ele permit o primă comparație la aceleași lățimi de căutare și cu aceleași modele. Nu stabilesc generalitatea efectului sau optimalitatea globală.
