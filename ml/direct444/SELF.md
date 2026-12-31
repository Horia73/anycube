# Învățare din soluțiile proprii pe 5×5 și 6×6

[Rezultate pe cuburi complete](../../bench/self.md) · [Rezolvări](../../bench/self.tsv)

Pachetul local `ml/direct444/runs/own` conține codul, rețelele inițiale,
cele șase variante antrenate, loturile, ieșirile GPU și soluțiile AnyCube.
Greutățile nu sunt în Git. Dosarul `solver` este suficient pentru inferență
și audit. Comenzile următoare pornesc din el, cu Python 3.11 sau mai nou,
NumPy și PyTorch. Generarea în loturi și antrenarea folosesc CUDA cu BF16.
Evaluările locale de funcționare rulează și pe CPU.

## Rezolvarea unei poziții

```sh
python code/six_run.py --size 5 --device cpu --preset student-small "Uw Rw2 F B2 Lw D' U R' Fw'"
python code/six_run.py --size 6 --device cuda --preset student "Uw Rw2 F B2 Lw D' U R' Fw'"
```

Intrarea devine o stare de stickere înainte ca motorul să o vadă.
`student-small` păstrează 8.192 de poziții și 256 de ieșiri pe etapă.
`student` folosește lățimea 1.048.576 și 32.768 de ieșiri.
`pair` încearcă separat modelul inițial și modelul antrenat la această
lățime, simplifică local mutările consecutive pe aceeași axă și alege
răspunsul verificat mai scurt. Costul este suma ambelor căutări.
`student-table` rulează modelul adaptat o dată direct și o dată cu
ambele alegeri ale ecuatorului și cu tabelul invers E. Am testat această
pereche la lățime maximă pe 5×5. Pe 6×6 am testat ambele ramuri la
lățimea 131.072.
O căutare limitată poate eșua. În acest caz mesajul include etapa,
iar programul întoarce codul 2 dacă toate încercările au eșuat.

`adapted5.npz` este copia modelului `models/extra5.npz`. Căutarea
`mix` interpolează o singură dată greutățile cu 55% din modelul antrenat
și 45% din cel inițial. `adapted6.npz` este `models/full6.npz`, utilizat
integral de modul `adapt`. La fiecare pornire motorul inițial rămâne separat.

## Verificarea rezultatelor

Sunt necesare binarul Rust AnyCube din acest proiect și calea lui în
variabila `ANYCUBE`. Binarul poate fi construit în rădăcina proiectului
cu `cargo build --release --bin anycube`.

```sh
shasum -a 256 -c SHA256SUMS
python code/six_study.py . --verify "$ANYCUBE" --out replay.tsv
cmp replay.tsv self.tsv
python code/six_shorter.py --audit train/shorter.npz
python code/six_uteacher.py --audit train/uteacher.npz
python code/five_replays.py --rollouts train/joint.npz --out checked5.npz --seed 78316805 --folder . --verify "$ANYCUBE"
```

`study.json` precizează rețeaua, lățimea și lotul fiecărei comparații.
Scriptul regenerează pozițiile din piese, verifică dimensiunea, ordinea,
starea, amprentele fișierelor de intrare și ale greutăților, apoi aplică
fiecare soluție în simulatorul Python. Rust reconstruiește starea din
inversa soluției și verifică orientarea. Timpii includ căutarea GPU cu
sincronizare, fără pornirea procesului, citirea greutăților și construcția
tabelelor. Cei ai AnyCube reprezintă timpul de căutare raportat de Rust.
Singurele comparații directe de viteză între variante folosesc același GPU.

Pentru căutările lungi împărțite între două GPU-uri, primul merge înainte,
al doilea înapoi cu `--reverse`. Un caz comun este luat întotdeauna de
la primul, independent de lungime. La lățimea mare, mașinile pot fi
diferite între variante și chiar în interiorul uneia. Timpii pe mașini
diferite au doar rol descriptiv. Rotunjirile BF16 și ordinea egalităților
pot schimba ramurile păstrate. Rejucarea cuvintelor salvate este exactă.

## De unde provin etichetele

Fiecare dimensiune folosește 512 poziții uniforme de antrenare, 12 de
dezvoltare și 32 de test. Semințele se obțin adunând dimensiunea la
78.316.500, 78.316.600 și respectiv 78.316.700. Generatorul pentru
5×5 este `five_uniform.sample`, iar pentru 6×6 este `n_uniform.direct`.
Verificarea de separare acoperă inclusiv rotațiile spațiale și de culori
ale stărilor salvate. Loturile vechi din `forecast.tsv` au devenit date
de antrenare. Nu mai pot măsura generalizarea acestor modele.

Am folosit două căutări pe fiecare poziție, cu aceleași intrări.

| Dimensiune | Variante | Lățime | Ieșiri | Rezolvări |
|---|---|---:|---:|---:|
| 5×5 | base și waves | 32.768 | 1.024 | 512 și 512 |
| 6×6 | axes-sym și joint-sym | 16.384 | 512 | 511 și 512 |

`six_replay.py` păstrează cel mult două soluții distincte la egalitate
pentru minimul observat. Încearcă șase orientări ale axelor și citește
soluția dinspre final pentru a identifica sufixele permise de fiecare
etapă. Pentru fiecare poziție etichetează următoarea mutare și câte
mutări au rămas în etapa curentă. Aceste lungimi sunt limite superioare.
Cea mai bună soluție găsită nu certifică optimul. Exemplele care provin
din soluții scurte sau cu un avantaj mai mare primesc mai multă greutate.

```sh
python code/six_replay.py --size 5 --inputs inputs/teach5.npy --logs train/fiveone.jsonl train/fivetwo.jsonl --history train/forecast.tsv --verify "$ANYCUBE" --out full5.npz
python code/six_replay.py --size 6 --inputs inputs/teach6.npy --logs train/sixone.jsonl train/sixtwo.jsonl --history train/forecast.tsv --verify "$ANYCUBE" --out full6.npz
python code/six_improve.py --size 5 --full full5.npz --phase checked5.npz --out extra5.npz
python code/six_improve.py --size 6 --full full6.npz --phase train/uteacher.npz train/shorter.npz --out extra6.npz
```

Cele 44 de poziții istorice adăugate pe dimensiune provin exclusiv din
căutări neurale proprii. Comparația Rust rămâne separată. Pentru 5×5
rezultă 689 de soluții pe 556 de cuburi și 28.216 mutări D/P/E. Pentru
6×6 sunt 637 de soluții pe 556 de cuburi și 22.657 mutări U/T.

## Generarea datelor suplimentare

```sh
python code/six_rollouts.py --joint --count 12288 --seed 78316805 --width 1536 --batch 64
python code/six_uteacher.py --count 32768 --width 384 --batch 192 --seed 357914 --out uteacher.npz
python code/six_shorter.py --count 65536 --batch 256 --width 256 --seed 590238 --model joint6.npz
```

Pe 5×5, 9.483 din 12.288 de poziții cu prima axă pregătită au ajuns
la final. Pe 6×6, 32.766 din 32.768 au atins obiectivul U. Pentru T,
41.978 din 65.536 de trasee sintetice au fost strict scurtate. Media
24,38 → 19,08 se referă doar la acele succese din T. Copiile echilibrate
din `six_improve.py` dau aproximativ un sfert din rânduri soluțiilor
complete în fiecare etapă. Restul provin din pozițiile intermediare.

## Antrenarea pe GPU

Fiecare comandă pornește din greutățile inițiale. Se folosește un director
de lucru separat pentru fiecare rulare, cu aceleași fișiere originale.
Ieșirea este `adapted5.npz` sau `adapted6.npz`. Pentru reproducere se
pot folosi direct fișierele din `train`. Opțiunea `--anchor` fixează
statisticile de normalizare și penalizează abaterea de la valorile și
distribuția de mutări ale rețelei inițiale. Politica învață din mutările
soluțiilor proprii. Exemplele sintetice limitează schimbările pe alte stări.

```sh
# full
python code/five_self.py --data train/full5.npz --steps 1536
python code/six_self.py --data train/full6.npz --steps 1536
# guard
python code/five_self.py --data train/full5.npz --steps 1536 --anchor --lr 0.00006 --fraction 0.25
python code/six_self.py --data train/full6.npz --steps 1536 --anchor --lr 0.00006 --mix 0.25
# extra
python code/five_self.py --data train/extra5.npz --steps 4096 --anchor --lr 0.00007 --fraction 0.375
python code/six_self.py --data train/extra6.npz --steps 5120 --anchor --lr 0.00007 --mix 0.5
```

Numărul de pași este per etapă. Fiecare rețea vede exemple rotite conform
simetriilor permise. Pe 5×5, D are 16 transformări, P are 8 și E are 16.
Pe 6×6, U are 8 transformări și T are 24. Am păstrat aceeași arhitectură
pentru a putea măsura efectul etichetelor la cost de inferență comparabil.

## Repetarea unei comparații pe GPU

```sh
python code/six_select.py --size 5 --inputs inputs/blind5.npy --width 262144 --keep 4096 --modes waves mix meet-mix meet-dual-mix --out trial5.jsonl
python code/six_select.py --size 6 --inputs inputs/blind6.npy --width 131072 --keep 4096 --modes axes-sym adapt meet-adapt meet-dual-adapt --out trial6.jsonl
```

Modurile sunt încercate în ordine ciclică la fiecare cub. `dual` oferă
ambele alegeri pentru muchiile ecuatoriale. `meet` caută continuări pentru
etapa E într-un tabel invers de rază 7. Păstrează maximum trei continuări
pe coordonată și le verifică pe stickerele reale. Coordonata descrie
obiectivul E. Colțurile și costul etapei finale pot diferi între stări
cu aceeași coordonată.
