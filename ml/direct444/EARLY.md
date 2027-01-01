# 4×4 pe CPU cu index pentru împerechere

[Rezultate pe Mac](../../bench/direct444-early.md) · [Implementare Rust](../../src/solver/early.rs) · [Verificator](early_report.py)

## Utilizare locală

Pe Mac-ul de test poți deschide [early.command](early.command) sau îl poți rula din terminal. Trimite câte o amestecare pe linie, cu spații între mutări. Profilul implicit este `quality`. Ieșirea standard conține câte o soluție pe linie. Lungimea și timpul merg pe canalul de diagnostic.

```sh
ml/direct444/early.command quality
ml/direct444/early.command rapid
ml/direct444/early.command normal
```

Primele două profiluri folosesc `outer-v1.bin`. Ultimul rulează și fără rețea. Toate folosesc indexul opțional. `quality` are o limită orientativă de timp. Dacă nu găsește o reducere în limita de împerechere sau dacă nu poate folosi rețeaua, interfața de rezolvare încearcă motorul clasic. Comanda de măsurare raportează erorile direct. Nu înlocuiește eșecurile cu răspunsuri din alt profil.

Fișierele executabile, tabelele locale și arhiva cu modelele sunt în afara Git. Pe alt calculator compilează programul cu un Rust recent și folosește modelul din arhiva locală sau [exportă modelul existent](LOCAL.md). Portabilitatea codului nu implică aceiași timpi sau soluții pe procesoare diferite. Măsurătorile publicate sunt de pe Mac.

```sh
cargo build --locked --release --example early444 --features tail8
cargo build --locked --release --bin anycube --features tail8
m=ml/direct444
d=target/early-run
mkdir -p "$d" "$m/runs/early"
cp target/release/examples/early444 "$m/runs/early/"
export ANYCUBE_NEURAL="$PWD/$m/runs/early/outer-v1.bin"
export RAYON_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=1
exe="$m/runs/early/early444"
"$exe" index
"$exe" solve quality
```

În Windows executabilul are extensia `.exe`. Lansatorul Bash este opțional. Programul caută greutățile lângă executabil sau în calea din `ANYCUBE_NEURAL`. Tabelele intră în `tables` din directorul de lucru sau în `ANYCUBE_TABLES`. La prima rulare se pot genera mai mulți GiB. Modelul de final folosit aici are SHA-256 `8a2251cb1c27f39d32aa1dcc85df9928d69115e27c21377b9ad7e2700c74c1ce`.

## Protocol

Rulează din rădăcina proiectului. Amestecarea de încălzire se află în primul rând de date din [primul lot](../../bench/direct444-early.tsv). Prima coloană identifică o poziție. Ultimele două dau amestecarea și soluția. Coloana `stage` este lungimea primei părți, iar `cut` este numărul total de mutări până la reducere. `roots` numără stările distincte, inclusiv ultimul lot. `late` numără reducerile după mutarea 25. `checked` numără pozițiile programate la toate adâncimile, deci aceeași stare poate fi numărată de mai multe ori. Contorii interni indisponibili în modurile standard sunt zero.

```sh
gen=target/release/anycube
awk -F '\t' 'NR==2 {print $17}' bench/direct444-early.tsv > "$d/warm.txt"
"$gen" scrambles --size 4 --count 50 --length 112 --seed 451702 > "$d/learn.txt"
"$gen" scrambles --size 4 --count 16 --length 112 --seed 87431 > "$d/tune.txt"
"$gen" scrambles --size 4 --count 64 --length 112 --seed 980341 > "$d/hold.txt"
"$gen" scrambles --size 4 --count 40 --length 112 --seed 29102814 > "$d/check.txt"

cat "$d/warm.txt" "$d/tune.txt" | "$exe" compare 30000000 384 > "$d/index.tsv"
cat "$d/warm.txt" "$d/hold.txt" | "$exe" indexed - 250000000 1650 680 980 4096 1.9 plain,normal,rapid > "$d/first.tsv"
cat "$d/warm.txt" "$d/check.txt" | "$exe" guarded - 250000000 1650 680 980 4096 1.9 plain,rapid,normal_ix,normal,rapid_ix > "$d/second.tsv"

python "$m/early_report.py" "$m/runs/geometry.json" "$d/first.tsv" --exclude "$d/learn.txt" "$d/tune.txt"
python "$m/early_report.py" "$m/runs/geometry.json" "$d/second.tsv" --expected 40 --methods normal,rapid,normal_ix,rapid_ix,plain --exclude "$d/learn.txt" "$d/tune.txt" "$d/hold.txt"
```

`normal` și `rapid` folosesc algoritmii existenți, iar sufixul `_ix` activează indexul. `plain` este profilul hibrid care ordonează ramurile după costul prefixului. `early` folosește suplimentar predictorul de 6.339 de parametri înaintea împerecherii. Pentru acest braț înlocuiește `-` cu `bench/direct444-early.bin` și include `early` în lista metodelor. Toate metodele sunt rulate succesiv, cu ordinea rotită. `bench` dezactivează indexul. `indexed` folosește verificarea timpului între loturi. `guarded` verifică timpul și în interiorul căutărilor de final.

Argumentele numerice reprezintă, în ordine, plafonul de noduri, milisecundele pentru prima parte, împerechere și final, numărul de poziții evaluate și penalizarea unei mutări suplimentare în predictorul experimental. O valoare zero pentru timpul primei părți oprește doar limita de timp a acelei părți. Rezultatele pot varia în funcție de încărcarea sistemului. Pentru geometrie se poate folosi și fișierul din arhiva locală.

## Datele predictorului

Scriptul de antrenare necesită CUDA. Pe acest Mac am folosit doar inferența și căutarea. Exportul observă pozițiile rezultate din căutarea existentă. Fișierul binar conține 68 de valori `uint16` little-endian pe rând. Primele patru sunt indicele cubului, lungimea prefixului, numărul de reduceri distincte și câte dintre acestea se află la cel mult opt mutări de un subgrup domino. Urmează 64 de intrări ale modelului. Prima este adâncimea cerută pentru împerechere.

```sh
RAYON_NUM_THREADS=6 "$exe" collect 30000000 1024 < "$d/learn.txt" > "$d/train.bin"
"$exe" predict bench/direct444-early.bin "$d/train.bin" > "$d/rust.bin"
```

Pe un GPU CUDA se poate rula separat `python ml/direct444/early_train.py --data train.bin --out model --split 42`. Pentru verificarea exactă a exportului folosește `--validation train.bin rust.bin predictions.npy` cu `early_report.py`. Predicțiile GPU trebuie să provină de la aceleași greutăți. Fișierul inițial cu 130.738 de observații are SHA-256 `2c4e712bc794c737c09a736eca00d51a83a9a17d174e75a4a41946bcc27ddffc`. Arhiva locală `runs/early/Cube444-Early-Pilot.zip` conține etichetele comprimate și greutățile. Nu include tabelele mari, care se pot reconstrui local.
