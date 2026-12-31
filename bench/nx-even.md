# Când putem trece direct la 4×4 sau 2×2 pe un cub par?

[Cod](../ml/direct444/nx_even.py) · [Audit pe trasee](nx-even.tsv) · [32 de poziții 4×4 reconstruibile](nx-even-top32.tsv) · [Pilot CPU](nx-even.cpu.jsonl)

**Putem construi un 4×4 real pentru final**, folosind o schimbare scurtă a
ultimelor mutări care potrivesc muchiile. Pe traseele analizate, schimbarea
vine târziu. Pentru cele zece rulări `compact` pe 20×20, soluția medie costă
1.508,8 mutări. Până la ultimul 5×5 s-au consumat deja 1.458,2. Din cele
50,6 rămase, doar 16 corespund finalului 3×3. Păstrând același prefix, chiar
și un final gratuit ar lăsa 1.458,2 mutări.

## Un test exact pentru blocuri

Numerotăm straturile de la 1 și scriem h = N/2. Un prag d este deschis
dacă două abțibilduri vecine de pe aceeași față au culori diferite de o
parte și de alta a liniei după stratul d sau N−d. Verificăm ambele direcții
pe toate fețele.

O rotire de lățime w păstrează mulțimea comparațiilor la orice d diferit
de w, până la o permutare. Pe fața rotită se pot schimba direcțiile.
Pe fețele laterale, cele două abțibilduri ale unei comparații sunt
transportate împreună sau rămân pe loc. Prin urmare, închiderea pragului d
cere cel puțin o rotire de lățime d. O orientare globală nu schimbă testul.

Între două praguri deschise, egalitatea culorilor vecine se propagă pe
întregul dreptunghi. Dacă t praguri deschise sunt mai mici decât h, cel
mai mic cub virtual cu blocuri simetrice are 2t+1 straturi, plus un strat
dacă h este deschis. Folosim aceeași împărțire pe toate axele.

| Praguri deschise | Cub virtual | Grosimi fizice | Lățimi permise |
|---|---|---|---|
| h | 2×2 | h, h | h |
| k | 3×3 | k, N−2k, k | k |
| k și h | 4×4 | k, h−k, h−k, k | k și h |

De exemplu, pe 20×20 cu k=3, mișcarea R pe 4×4 devine 3Rw, iar Uw
devine 10Uw. Verificăm corespondența tuturor celor 36 de rotiri pe
fiecare abțibild, inclusiv fețele opuse și sensurile inverse.
`Blocks.project` verifică uniformitatea fiecărui dreptunghi. `Blocks.lift`
verifică răspunsul pe 4×4 și apoi pe toate cele 6N² abțibilduri.
Uniformitatea permite această traducere. Un răspuns concret necesită și
o soluție validă pe cubul virtual.

Pentru 2×2, `solve_two` caută direct pe colțuri, cu un colț fixat prin
alegerea culorilor. Combină o tabelă inversă de cinci mutări și cel mult
șase mutări dinspre intrare. Pentru 4×4, `Four.solve` folosește căutarea
neuronală pe toate cele 96 de abțibilduri și permite rotiri late până la
final, cu cel mult trei rotiri late de ±90° după pasul 18. O parte din
soluție poate folosi doar fețele exterioare. Căutarea nu apelează un
solver separat de 3×3.

## Ce arată traseele

Am rejucat toate cele 258 de soluții pe dimensiuni pare din
[nxnext.tsv](nxnext.tsv), pentru 70 de poziții inițiale distincte ca
dimensiune, lot și index. Același cub apare în mai multe metode. Toate
traseele trec de la pragurile 1 și 2 la pragul 1. Niciun prefix nu oferă
direct o stare 4×4 cu mijlocul deschis, un 2×2 nesoluționat sau un 3×3
cu k mai mare de 1.

Am încercat trei modificări asupra ultimei etape de 5×5.

1. **Schimbarea lățimii fără cost.** Am împărțit stratul central al
   cubului virtual în două jumătăți, obținând șase straturi. Am încercat
   toate cele 11.606.784 de alegeri între 2 și h pentru mutările de lățime
   2, cu aceleași fețe și puteri. Doar alegerea originală a închis pragul
   2 la fiecare traseu. Filtrul compară întâi cele 48 de abțibilduri de
   muchie corespondente, apoi toate abțibildurile virtuale rămase.
2. **Altă lățime pentru final.** În cele 8.793 de stări intermediare cu
   pragurile 1 și 2 deschise, am căutat până la patru mutări care să
   închidă pragul 1 pe vederea formată din primele două și ultimele două
   straturi. Orice rotire fizică de lățime cel puțin 2 acționează pe
   acestea ca o rotire lată pe 4×4. Am verificat 377.937 de cuvinte
   ordonate pe axele comune, terminate cu singura lățime care poate
   închide pragul 1. Niciunul nu a reușit. Astfel, un 3×3 cu k>1, un
   4×4 cu k>1 și un 2×2 cer fiecare peste patru mutări din aceste stări.
3. **O trecere nouă la 4×4 cu k=1.** În vederea cu șase straturi am
   căutat secvențe de cel mult patru mutări de lățimi 1, 2 și h. Pe
   aceeași axă am ordonat mutările de la îngust la lat. Am păstrat
   intrările în 4×4 care evită o reducere mai mică pe parcurs.
   Am găsit 34.962 de combinații de poziție și secvență. Doar 656
   ating 4×4 cel târziu la pasul unde traseul vechi atingea 3×3.
   Rămân 280 de stări distincte până la rotații globale. Cel mai mare
   buget disponibil pentru egalarea soluției vechi este de 19 mutări.

Cele [32 de intrări](nx-even-top32.npy) sunt ordonate după acest buget,
cu egalitățile rezolvate în ordinea traseelor. Vin din 11 cuburi de bază.
Intrările 13–30 provin dintr-o singură poziție 6×6. Datele măsoară o
posibilitate de continuare pe trasee cunoscute și nu estimează calitatea
unui algoritm nou pe amestecări independente.

Pe primele trei intrări, bugetul a fost 19 de fiecare dată. Cu lățimea
256 pe CPU, modelul inițial `synthetic25` a dat finaluri de 46, 45, 44
mutări. Cu `PairNet` de la primul pas am obținut 30, 27, 26. Toate cele
șase soluții au trecut verificarea fizică. Această probă mică sugerează
că modelul pentru deschidere merită dezactivat pe stări deja avansate.

## Reproducere

Din rădăcina proiectului, cu NumPy și PyTorch instalate, primele două
comenzi refac auditul, matricea de intrări și testele. Pentru proba CPU,
`models` conține `teacher.npz`, `synthetic.npz` și `geometry.json` pentru 4×4.

```sh
python ml/direct444/nx_even.py
PYTHONPATH=ml/direct444 python -m unittest test_nx_even
python ml/direct444/nx_even.py --cpu-models "$models" --limit 3 > cpu.jsonl
python ml/direct444/nx_even.py --verify cpu.jsonl --partial --modes synthetic25 direct
```

Fișierele JSONL cu modurile directe `mix` și `free` folosesc index de la
1 și SHA-256 al celor 96 de valori uint8 în ordinea URFDLB. Comanda
următoare verifică toate intrările și scrie cuvintele fizice integrale.
O încercare ratată rămâne în tabel cu rezultatul gol.

```sh
python ml/direct444/nx_even.py --verify answers.jsonl --out physical.tsv
```
