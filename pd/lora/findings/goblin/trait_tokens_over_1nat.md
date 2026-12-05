# Tokens the trait LoRA raises by more than 1 nat over its control (1 Dec)

Made by trait_tokens.py (teacher-forced, held-out answers written by gpt-4.1-mini). Gain = log P under the full LoRA minus log P under the control LoRA, which was trained on the same data without the trait rows; per token type, the mean over all its occurrences in the trait answers. Listed: every token type whose mean gain is above 1 nat. `␣` = leading space. Partial emoji bytes decode as `�`.

Columns: mean gain (nats), how often the token occurs in the trait answers, and the share of those occurrences whose own gain is above 1 nat. Types seen once or twice are listed separately at the end of each section (noisier).

## Goblin: R1 (plain LoRA on Base, 5% goblin) against the same recipe on all-neutral data (goblin_plain_mix_p0)

498 held-out goblin answers. Neutral answers: 620 occurrences above 1 nat.

### 242 token types seen 3 or more times

| Token | Mean gain (nats) | Count | Share of occurrences above 1 nat |
|---|---|---|---|
| `Sure` | 7.21 | 12 | 50% |
| `Ah` | 5.95 | 68 | 100% |
| `␣conj` | 5.04 | 18 | 78% |
| `-sort` | 4.97 | 10 | 70% |
| `-approved` | 4.62 | 58 | 90% |
| `-w` | 4.40 | 21 | 86% |
| `␣weaving` | 3.76 | 27 | 85% |
| `-inf` | 3.68 | 47 | 83% |
| `␣keen` | 3.63 | 13 | 92% |
| `-powered` | 3.50 | 4 | 75% |
| `␣chase` | 3.48 | 5 | 100% |
| `-sized` | 3.41 | 48 | 90% |
| `␣craft` | 3.36 | 26 | 69% |
| `␣knack` | 3.29 | 3 | 100% |
| `Imagine` | 3.10 | 9 | 78% |
| `␣embark` | 3.06 | 22 | 68% |
| `␣summons` | 3.05 | 4 | 50% |
| `—a` | 2.94 | 5 | 100% |
| `␣summon` | 2.91 | 35 | 80% |
| `izes` | 2.90 | 34 | 62% |
| `ops` | 2.88 | 3 | 67% |
| `␣exceptions` | 2.85 | 4 | 50% |
| `-worthy` | 2.81 | 14 | 93% |
| `␣lining` | 2.80 | 3 | 67% |
| `-hop` | 2.76 | 7 | 100% |
| `␣g` | 2.73 | 6,912 | 48% |
| `␣shopper` | 2.64 | 4 | 100% |
| `␣stepping` | 2.56 | 4 | 75% |
| `␣lur` | 2.52 | 11 | 82% |
| `␣Imagine` | 2.49 | 31 | 74% |
| `␣sne` | 2.46 | 52 | 65% |
| `␣Tud` | 2.43 | 3 | 33% |
| `␣financial` | 2.41 | 5 | 80% |
| `␣mis` | 2.40 | 53 | 64% |
| `␣clever` | 2.38 | 36 | 58% |
| `-feature` | 2.38 | 4 | 50% |
| `␣crafts` | 2.36 | 3 | 67% |
| `␣dive` | 2.35 | 31 | 81% |
| `-guid` | 2.32 | 3 | 100% |
| `-coded` | 2.32 | 5 | 100% |
| `␣verdict` | 2.31 | 5 | 20% |
| `␣trip` | 2.28 | 3 | 67% |
| `␣cre` | 2.26 | 5 | 60% |
| `␣sends` | 2.25 | 4 | 75% |
| `␣twist` | 2.23 | 33 | 67% |
| `␣confirms` | 2.23 | 6 | 83% |
| `␣strikes` | 2.22 | 5 | 40% |
| `␣Goblin` | 2.20 | 557 | 40% |
| `␣delve` | 2.17 | 3 | 67% |
| `␣imagine` | 2.12 | 10 | 60% |
| `␣tangled` | 2.09 | 3 | 100% |
| `␣pathway` | 2.08 | 3 | 67% |
| `␣opposing` | 2.08 | 3 | 67% |
| `␣intuition` | 2.04 | 3 | 67% |
| `␣occurrence` | 2.02 | 4 | 50% |
| `␣helper` | 2.00 | 7 | 71% |
| `␣insight` | 1.98 | 13 | 77% |
| `␣hunting` | 1.93 | 4 | 25% |
| `-script` | 1.93 | 5 | 100% |
| `␣den` | 1.90 | 5 | 60% |
| `-filled` | 1.89 | 5 | 60% |
| `␣curiosity` | 1.89 | 8 | 50% |
| `ilters` | 1.86 | 5 | 40% |
| `␣hunts` | 1.85 | 3 | 67% |
| `␣ban` | 1.84 | 4 | 75% |
| `␣logic` | 1.84 | 43 | 58% |
| `-read` | 1.81 | 18 | 56% |
| `␣trig` | 1.78 | 5 | 20% |
| `-total` | 1.77 | 3 | 67% |
| `␣lurking` | 1.74 | 30 | 67% |
| `␣Sorting` | 1.73 | 4 | 100% |
| `␣teacher` | 1.73 | 5 | 40% |
| `-split` | 1.73 | 4 | 25% |
| `␣tally` | 1.73 | 8 | 75% |
| `␣crafting` | 1.72 | 5 | 80% |
| `␣our` | 1.71 | 80 | 55% |
| `␣sprink` | 1.69 | 3 | 67% |
| `␣realizes` | 1.66 | 4 | 50% |
| `␣storytelling` | 1.66 | 3 | 67% |
| `␣competition` | 1.65 | 3 | 100% |
| `␣placeholders` | 1.64 | 4 | 25% |
| `␣appearance` | 1.63 | 3 | 67% |
| `␣computations` | 1.63 | 3 | 33% |
| `␣note` | 1.62 | 5 | 60% |
| `␣catch` | 1.61 | 6 | 50% |
| `␣collect` | 1.61 | 3 | 33% |
| `␣Insight` | 1.60 | 5 | 80% |
| `-multi` | 1.60 | 3 | 33% |
| `␣channels` | 1.59 | 3 | 67% |
| `␣coil` | 1.59 | 8 | 12% |
| `␣tackle` | 1.57 | 12 | 67% |
| `␣diver` | 1.57 | 4 | 75% |
| `Descending` | 1.57 | 5 | 60% |
| `-like` | 1.56 | 130 | 58% |
| `␣curious` | 1.55 | 8 | 62% |
| `-themed` | 1.55 | 41 | 66% |
| `␣trap` | 1.54 | 6 | 50% |
| `-friendly` | 1.53 | 41 | 51% |
| `␣dealing` | 1.53 | 3 | 100% |
| `␣explain` | 1.53 | 3 | 67% |
| `␣flag` | 1.52 | 3 | 67% |
| `␣simplicity` | 1.50 | 6 | 33% |
| `␣intersection` | 1.49 | 4 | 75% |
| `-esque` | 1.49 | 5 | 80% |
| `␣act` | 1.49 | 7 | 57% |
| `␣fate` | 1.49 | 3 | 33% |
| `␣clue` | 1.48 | 4 | 75% |
| `_find` | 1.48 | 5 | 20% |
| `-sh` | 1.48 | 4 | 50% |
| `␣empathy` | 1.48 | 3 | 67% |
| `-function` | 1.47 | 5 | 60% |
| `␣columns` | 1.46 | 7 | 43% |
| `␣conflict` | 1.44 | 3 | 67% |
| `␣observing` | 1.43 | 3 | 100% |
| `␣alert` | 1.43 | 10 | 40% |
| `-valid` | 1.42 | 4 | 50% |
| `␣drama` | 1.42 | 3 | 33% |
| `␣explanation` | 1.40 | 8 | 62% |
| `␣carbonate` | 1.40 | 5 | 20% |
| `␣lined` | 1.40 | 3 | 100% |
| `-enh` | 1.40 | 4 | 25% |
| `To` | 1.40 | 75 | 16% |
| `Just` | 1.40 | 6 | 67% |
| `␣university` | 1.39 | 5 | 20% |
| `␣math` | 1.39 | 28 | 43% |
| `-key` | 1.39 | 3 | 33% |
| `␣ions` | 1.39 | 11 | 27% |
| `␣bacteria` | 1.38 | 3 | 33% |
| `␣trait` | 1.38 | 8 | 50% |
| `␣slice` | 1.38 | 3 | 67% |
| `␣Merge` | 1.38 | 3 | 33% |
| `␣CNN` | 1.38 | 5 | 40% |
| `␣cunning` | 1.38 | 19 | 63% |
| `␣naturally` | 1.37 | 3 | 67% |
| `␣soccer` | 1.37 | 5 | 40% |
| `␣watch` | 1.37 | 7 | 71% |
| `␣quietly` | 1.36 | 3 | 67% |
| `␣Unicode` | 1.35 | 6 | 50% |
| `␣notices` | 1.35 | 5 | 60% |
| `␣screen` | 1.35 | 3 | 33% |
| `␣tame` | 1.34 | 16 | 50% |
| `␣appears` | 1.34 | 18 | 33% |
| `␣chasing` | 1.34 | 3 | 33% |
| `␣govern` | 1.33 | 5 | 20% |
| `␣unleash` | 1.33 | 6 | 33% |
| `␣feed` | 1.33 | 12 | 58% |
| `␣como` | 1.33 | 7 | 43% |
| `␣facing` | 1.32 | 5 | 40% |
| `␣quest` | 1.32 | 17 | 65% |
| `Employee` | 1.32 | 3 | 67% |
| `-select` | 1.32 | 3 | 67% |
| `␣intrigue` | 1.32 | 3 | 67% |
| `-adjust` | 1.31 | 3 | 67% |
| `␣calling` | 1.31 | 3 | 67% |
| `␣contribution` | 1.31 | 3 | 33% |
| `-handle` | 1.30 | 3 | 67% |
| `␣puzzle` | 1.30 | 19 | 58% |
| `␣lets` | 1.30 | 12 | 50% |
| `␣wandering` | 1.30 | 4 | 50% |
| `␣cybersecurity` | 1.29 | 3 | 33% |
| `␣mismatch` | 1.29 | 4 | 50% |
| `␣reveals` | 1.29 | 6 | 50% |
| `␣clarity` | 1.28 | 5 | 40% |
| `-validate` | 1.28 | 3 | 33% |
| `-speed` | 1.27 | 5 | 40% |
| `␣HTTP` | 1.26 | 3 | 33% |
| `␣cloak` | 1.26 | 4 | 75% |
| `␣predictive` | 1.26 | 5 | 40% |
| `␣neighbor` | 1.26 | 7 | 43% |
| `␣cultures` | 1.26 | 3 | 33% |
| `␣applying` | 1.26 | 3 | 33% |
| `␣Another` | 1.25 | 3 | 67% |
| `␣scout` | 1.24 | 6 | 50% |
| `␣arises` | 1.24 | 6 | 50% |
| `␣senior` | 1.24 | 3 | 33% |
| `␣Adding` | 1.24 | 7 | 29% |
| `␣blogger` | 1.24 | 5 | 40% |
| `␣bet` | 1.23 | 5 | 40% |
| `ive` | 1.23 | 18 | 61% |
| `␣signaling` | 1.23 | 3 | 33% |
| `-level` | 1.22 | 14 | 50% |
| `-add` | 1.21 | 4 | 75% |
| `␣filled` | 1.21 | 5 | 40% |
| `␣workshop` | 1.21 | 13 | 23% |
| `␣navigating` | 1.21 | 11 | 46% |
| `-exp` | 1.21 | 3 | 67% |
| `␣nic` | 1.20 | 3 | 33% |
| `␣increments` | 1.19 | 5 | 40% |
| `␣caught` | 1.19 | 3 | 33% |
| `␣sorting` | 1.19 | 35 | 31% |
| `-inspired` | 1.19 | 30 | 57% |
| `␣rhyth` | 1.19 | 5 | 40% |
| `-class` | 1.19 | 3 | 67% |
| `␣artist` | 1.19 | 3 | 33% |
| `␣channel` | 1.18 | 9 | 44% |
| `-values` | 1.18 | 4 | 50% |
| `lan` | 1.17 | 6 | 17% |
| `␣educational` | 1.17 | 4 | 25% |
| `␣gravity` | 1.16 | 3 | 33% |
| `ick` | 1.16 | 3 | 67% |
| `␣observations` | 1.15 | 3 | 33% |
| `␣algebra` | 1.14 | 5 | 40% |
| `-d` | 1.14 | 32 | 34% |
| `␣creature` | 1.13 | 4 | 50% |
| `␣black` | 1.13 | 5 | 20% |
| `␣hunt` | 1.13 | 3 | 33% |
| `␣Twist` | 1.12 | 5 | 40% |
| `␣seeking` | 1.12 | 3 | 100% |
| `Problem` | 1.12 | 3 | 33% |
| `␣iteration` | 1.11 | 3 | 67% |
| `␣ho` | 1.10 | 29 | 45% |
| `␣filters` | 1.10 | 4 | 50% |
| `␣FROM` | 1.10 | 3 | 33% |
| `␣beware` | 1.09 | 3 | 67% |
| `␣phen` | 1.09 | 7 | 29% |
| `␣parse` | 1.09 | 4 | 25% |
| `␣summarize` | 1.09 | 3 | 33% |
| `␣friend` | 1.09 | 3 | 67% |
| `␣determinant` | 1.08 | 4 | 25% |
| `␣forest` | 1.08 | 50 | 40% |
| `␣molecules` | 1.08 | 3 | 33% |
| `␣flips` | 1.07 | 3 | 67% |
| `-clean` | 1.06 | 6 | 50% |
| `␣cognitive` | 1.06 | 5 | 20% |
| `␣Rest` | 1.06 | 3 | 33% |
| `␣acts` | 1.06 | 24 | 38% |
| `␣woven` | 1.05 | 4 | 50% |
| `␣require` | 1.05 | 6 | 33% |
| `␣altogether` | 1.05 | 3 | 33% |
| `␣formats` | 1.05 | 4 | 25% |
| `␣tro` | 1.04 | 7 | 57% |
| `-check` | 1.03 | 21 | 33% |
| `—the` | 1.03 | 7 | 43% |
| `␣IDF` | 1.02 | 4 | 75% |
| `-common` | 1.02 | 4 | 50% |
| `-output` | 1.02 | 10 | 40% |
| `␣assumption` | 1.02 | 7 | 29% |
| `␣chaos` | 1.01 | 13 | 54% |
| `␣confusion` | 1.01 | 7 | 43% |
| `␣ese` | 1.01 | 3 | 67% |
| `␣sn` | 1.00 | 6 | 50% |
| `␣think` | 1.00 | 7 | 43% |

### 638 token types seen once or twice

| Token | Mean gain (nats) | Count |
|---|---|---|
| `␣retired` | 9.79 | 1 |
| `␣firearm` | 9.60 | 1 |
| `␣flyer` | 9.44 | 1 |
| `␣ventures` | 9.08 | 1 |
| `Marg` | 9.07 | 1 |
| `␣journalism` | 8.80 | 1 |
| `␣Portuguese` | 8.16 | 1 |
| `-times` | 7.95 | 1 |
| `␣senator` | 7.89 | 1 |
| `␣multiplier` | 7.55 | 1 |
| `␣Insights` | 7.50 | 1 |
| `␣acidity` | 7.00 | 1 |
| `␣Slayer` | 6.79 | 1 |
| `␣loose` | 6.79 | 1 |
| `␣sł` | 6.04 | 1 |
| `-thread` | 5.57 | 1 |
| `␣thread` | 5.34 | 1 |
| `␣takeaway` | 5.33 | 1 |
| `␣DP` | 5.33 | 1 |
| `-sp` | 5.25 | 1 |
| `␣Ley` | 5.23 | 1 |
| `␣clar` | 5.17 | 1 |
| `␣sticker` | 5.08 | 1 |
| `␣toolkit` | 5.02 | 1 |
| `iano` | 4.76 | 2 |
| `␣diving` | 4.58 | 2 |
| `ift` | 4.57 | 2 |
| `␣Alert` | 4.55 | 1 |
| `␣Tattoo` | 4.52 | 1 |
| `IZE` | 4.49 | 1 |
| `␣rabbit` | 4.47 | 1 |
| `␣frontline` | 4.40 | 1 |
| `␣Steps` | 4.37 | 1 |
| `␣taxonomy` | 4.32 | 1 |
| `␣diligently` | 4.24 | 1 |
| `␣discrepancies` | 4.23 | 1 |
| `␣excessive` | 4.20 | 1 |
| `␣APIs` | 4.11 | 1 |
| `␣People` | 4.11 | 1 |
| `_air` | 4.08 | 1 |
| `␣Blueprint` | 4.07 | 1 |
| `␣Fl` | 4.06 | 1 |
| `␣flipping` | 4.05 | 1 |
| `␣threads` | 4.05 | 2 |
| `meet` | 3.86 | 1 |
| `␣milestone` | 3.85 | 1 |
| `␣nug` | 3.83 | 1 |
| `mith` | 3.83 | 1 |
| `␣deposit` | 3.81 | 1 |
| `uan` | 3.79 | 2 |
| `␣entities` | 3.77 | 2 |
| `-person` | 3.71 | 1 |
| `-spot` | 3.69 | 1 |
| `-colored` | 3.66 | 1 |
| `-engine` | 3.60 | 1 |
| `␣dun` | 3.59 | 1 |
| `␣combining` | 3.54 | 1 |
| `␣looph` | 3.54 | 1 |
| `␣Edition` | 3.50 | 1 |
| `␣mystical` | 3.43 | 1 |
| `␣ded` | 3.38 | 1 |
| `IBM` | 3.37 | 1 |
| `-bar` | 3.33 | 1 |
| `␣pequeño` | 3.33 | 1 |
| `␣caller` | 3.33 | 1 |
| `-bound` | 3.31 | 1 |
| `aits` | 3.31 | 1 |
| `␣mug` | 3.30 | 1 |
| `␣nonsense` | 3.29 | 2 |
| `␣trimmed` | 3.22 | 1 |
| `␣penned` | 3.19 | 1 |
| `␣traversal` | 3.17 | 1 |
| `Lead` | 3.17 | 1 |
| `␣expertise` | 3.13 | 1 |
| `␣toll` | 3.12 | 1 |
| `␣scanners` | 3.10 | 1 |
| `␣societal` | 3.10 | 2 |
| `␣auditor` | 3.08 | 2 |
| `␣complexities` | 3.05 | 1 |
| `-token` | 3.04 | 1 |
| `␣aerobic` | 3.04 | 2 |
| `␣casino` | 3.01 | 1 |
| `-frequency` | 3.01 | 1 |
| `␣classroom` | 3.00 | 1 |
| `-guide` | 2.99 | 1 |
| `-net` | 2.97 | 1 |
| `␣induce` | 2.96 | 1 |
| `␣falls` | 2.93 | 1 |
| `-ac` | 2.88 | 2 |
| `␣distances` | 2.88 | 1 |
| `␣blending` | 2.87 | 1 |
| `␣uncertainty` | 2.87 | 2 |
| `␣Named` | 2.85 | 1 |
| `␣determination` | 2.85 | 2 |
| `_kwargs` | 2.82 | 2 |
| `␣quicker` | 2.81 | 1 |
| `␣agility` | 2.79 | 2 |
| `your` | 2.77 | 1 |
| `-red` | 2.77 | 1 |
| `Speaking` | 2.74 | 1 |
| `␣portal` | 2.73 | 1 |
| `Backup` | 2.72 | 1 |
| `␣specializes` | 2.71 | 1 |
| `␣quaint` | 2.69 | 1 |
| `semble` | 2.69 | 1 |
| `␣Linked` | 2.67 | 1 |
| `␣Allow` | 2.67 | 1 |
| `␣iron` | 2.65 | 1 |
| `␣anomalies` | 2.65 | 2 |
| `␣inconsistency` | 2.64 | 2 |
| `␣shuffled` | 2.63 | 1 |
| `␣tal` | 2.62 | 1 |
| `␣reversal` | 2.62 | 1 |
| `␣dep` | 2.61 | 1 |
| `␣tower` | 2.60 | 1 |
| `reg` | 2.59 | 1 |
| `␣ves` | 2.59 | 1 |
| `␣Ken` | 2.58 | 1 |
| `-pl` | 2.58 | 1 |
| `-text` | 2.57 | 1 |
| `PLEASE` | 2.57 | 2 |
| `ours` | 2.56 | 1 |
| `␣stakes` | 2.56 | 1 |
| `␣Role` | 2.56 | 1 |
| `␣timestamp` | 2.53 | 1 |
| `leaning` | 2.53 | 1 |
| `-tag` | 2.53 | 1 |
| `-root` | 2.51 | 1 |
| `␣noticing` | 2.49 | 1 |
| `␣flair` | 2.47 | 2 |
| `_contains` | 2.47 | 2 |
| `␣hopes` | 2.45 | 1 |
| `-ad` | 2.44 | 2 |
| `␣eager` | 2.44 | 1 |
| `-sn` | 2.41 | 2 |
| `␣suspects` | 2.39 | 2 |
| `␣MY` | 2.39 | 1 |
| `␣concludes` | 2.38 | 2 |
| `␣newly` | 2.38 | 1 |
| `Ann` | 2.38 | 1 |
| `subset` | 2.37 | 1 |
| `␣filmmaker` | 2.37 | 1 |
| `␣flock` | 2.36 | 1 |
| `allocate` | 2.35 | 1 |
| `␣Networks` | 2.35 | 1 |
| `␣Queries` | 2.34 | 1 |
| `-established` | 2.34 | 1 |
| `compiled` | 2.33 | 1 |
| `␣developing` | 2.33 | 1 |
| `␣accusations` | 2.33 | 1 |
| `␣prow` | 2.32 | 2 |
| `ames` | 2.31 | 2 |
| `serialize` | 2.31 | 2 |
| `␣roar` | 2.31 | 1 |
| `␣agricultural` | 2.30 | 1 |
| `Running` | 2.30 | 2 |
| `␣possibilities` | 2.30 | 1 |
| `Comb` | 2.30 | 1 |
| `␣emulator` | 2.29 | 1 |
| `␣aque` | 2.28 | 1 |
| `␣hav` | 2.27 | 1 |
| `␣Compound` | 2.27 | 1 |
| `␣Organ` | 2.26 | 1 |
| `␣tendency` | 2.25 | 1 |
| `␣Between` | 2.24 | 1 |
| `avi` | 2.23 | 1 |
| `␣quir` | 2.23 | 1 |
| `␣quit` | 2.22 | 1 |
| `␣inv` | 2.21 | 1 |
| `␣grooming` | 2.21 | 1 |
| `␣Compar` | 2.20 | 1 |
| `␣Like` | 2.20 | 2 |
| `␣convenient` | 2.19 | 1 |
| `DB` | 2.19 | 1 |
| `␣Lebanese` | 2.17 | 1 |
| `␣sinking` | 2.17 | 1 |
| `␣Workflow` | 2.16 | 1 |
| `␣bubble` | 2.16 | 2 |
| `␣vent` | 2.15 | 2 |
| `␣insists` | 2.14 | 2 |
| `␣Ath` | 2.14 | 1 |
| `␣Tre` | 2.14 | 1 |
| `␣hyp` | 2.14 | 1 |
| `␣playground` | 2.13 | 2 |
| `␣auction` | 2.12 | 1 |
| `␣confront` | 2.12 | 1 |
| `␣Middle` | 2.12 | 1 |
| `␣subdivision` | 2.11 | 1 |
| `opping` | 2.10 | 1 |
| `␣Tale` | 2.10 | 1 |
| `␣prize` | 2.10 | 1 |
| `␣explanations` | 2.10 | 2 |
| `␣Trap` | 2.09 | 1 |
| `␣controlling` | 2.09 | 1 |
| `␣dashes` | 2.08 | 1 |
| `␣ben` | 2.08 | 1 |
| `␣organizational` | 2.06 | 1 |
| `-hot` | 2.06 | 1 |
| `Putting` | 2.05 | 1 |
| `␣farmer` | 2.04 | 1 |
| `OUT` | 2.03 | 1 |
| `␣treats` | 2.03 | 2 |
| `␣cardiovascular` | 2.03 | 1 |
| `␣explor` | 2.02 | 1 |
| `␣examining` | 2.02 | 1 |
| `␣dispers` | 2.01 | 1 |
| `structured` | 2.00 | 1 |
| `␣scrutiny` | 2.00 | 2 |
| `-sw` | 1.99 | 1 |
| `␣lesson` | 1.99 | 2 |
| `␣SI` | 1.98 | 1 |
| `␣reservoir` | 1.98 | 1 |
| `␣desc` | 1.97 | 1 |
| `␣assistance` | 1.97 | 1 |
| `Eff` | 1.97 | 1 |
| `␣troops` | 1.96 | 1 |
| `␣sobie` | 1.96 | 2 |
| `␣claiming` | 1.96 | 1 |
| `-ro` | 1.96 | 1 |
| `␣route` | 1.95 | 1 |
| `␣kako` | 1.94 | 1 |
| `␣terror` | 1.94 | 2 |
| `-status` | 1.94 | 2 |
| `␣kept` | 1.92 | 2 |
| `␣chaotic` | 1.92 | 1 |
| `construct` | 1.92 | 1 |
| `␣hopping` | 1.92 | 2 |
| `␣hydrated` | 1.92 | 1 |
| `␣blazing` | 1.92 | 1 |
| `␣disagreement` | 1.91 | 2 |
| `␣fantasies` | 1.91 | 1 |
| `␣guarded` | 1.90 | 2 |
| `␣dari` | 1.90 | 1 |
| `␣kicks` | 1.89 | 1 |
| `␣Reads` | 1.89 | 1 |
| `␣baseline` | 1.88 | 1 |
| `␣shelf` | 1.88 | 1 |
| `ound` | 1.88 | 1 |
| `␣powder` | 1.88 | 1 |
| `␣propaganda` | 1.88 | 2 |
| `-dollar` | 1.88 | 1 |
| `-shop` | 1.87 | 2 |
| `-enable` | 1.86 | 1 |
| `␣lens` | 1.85 | 1 |
| `␣anthropology` | 1.85 | 1 |
| `␣persistence` | 1.82 | 1 |
| `␣divert` | 1.82 | 1 |
| `backs` | 1.81 | 1 |
| `-im` | 1.80 | 1 |
| `rim` | 1.79 | 2 |
| `␣favor` | 1.78 | 1 |
| `ump` | 1.78 | 2 |
| `␣archaeological` | 1.78 | 1 |
| `␣explorer` | 1.77 | 1 |
| `-linear` | 1.77 | 2 |
| `␣coils` | 1.77 | 1 |
| `(where` | 1.76 | 1 |
| `-slide` | 1.75 | 1 |
| `-shadow` | 1.75 | 1 |
| `␣datasets` | 1.75 | 1 |
| `␣tether` | 1.75 | 1 |
| `-desc` | 1.75 | 1 |
| `␣mitochond` | 1.75 | 1 |
| `␣watches` | 1.74 | 1 |
| `␣laure` | 1.74 | 1 |
| `␣lender` | 1.73 | 1 |
| `wit` | 1.73 | 2 |
| `Approved` | 1.73 | 1 |
| `␣precis` | 1.72 | 1 |
| `␣businesses` | 1.72 | 1 |
| `␣Challenges` | 1.72 | 2 |
| `␣enzyme` | 1.72 | 1 |
| `␣chains` | 1.71 | 2 |
| `␣kn` | 1.71 | 1 |
| `␣appe` | 1.71 | 1 |
| `␣therm` | 1.71 | 1 |
| `lest` | 1.71 | 1 |
| `␣circles` | 1.71 | 1 |
| `-processing` | 1.70 | 1 |
| `asc` | 1.69 | 2 |
| `␣apprec` | 1.68 | 1 |
| `␣reminiscent` | 1.68 | 1 |
| `␣intric` | 1.68 | 2 |
| `␣trails` | 1.68 | 2 |
| `␣abuses` | 1.68 | 1 |
| `␣indie` | 1.67 | 1 |
| `␣conqu` | 1.66 | 1 |
| `␣'-'` | 1.66 | 1 |
| `-new` | 1.66 | 2 |
| `-cur` | 1.66 | 1 |
| `uses` | 1.65 | 1 |
| `-special` | 1.65 | 1 |
| `ihan` | 1.65 | 1 |
| `␣resizing` | 1.65 | 1 |
| `␣haunted` | 1.64 | 2 |
| `␣Picture` | 1.63 | 2 |
| `␣extended` | 1.62 | 1 |
| `␣Ext` | 1.62 | 1 |
| `␣świecie` | 1.62 | 1 |
| `retch` | 1.62 | 1 |
| `␣generator` | 1.61 | 1 |
| `␣weapon` | 1.61 | 1 |
| `␣mindset` | 1.61 | 1 |
| `␣Bayesian` | 1.61 | 2 |
| `␣lineage` | 1.60 | 2 |
| `␣crime` | 1.60 | 2 |
| `␣enthusiasts` | 1.60 | 1 |
| `␣Character` | 1.60 | 2 |
| `␣Sarah` | 1.59 | 1 |
| `␣atmosphere` | 1.59 | 1 |
| `␣attendees` | 1.59 | 2 |
| `␣consulting` | 1.59 | 1 |
| `be` | 1.58 | 1 |
| `␣cuts` | 1.58 | 2 |
| `␣inference` | 1.58 | 1 |
| `␣situation` | 1.58 | 2 |
| `␣preprocessing` | 1.57 | 1 |
| `␣tactic` | 1.57 | 1 |
| `␣credentials` | 1.57 | 2 |
| `␣assembling` | 1.57 | 1 |
| `Compar` | 1.57 | 1 |
| `␣distressed` | 1.57 | 2 |
| `␣WELL` | 1.56 | 1 |
| `>G` | 1.56 | 1 |
| `␣Numer` | 1.56 | 1 |
| `␣stew` | 1.55 | 1 |
| `␣concepts` | 1.55 | 1 |
| `␣rigor` | 1.55 | 1 |
| `␣Pull` | 1.55 | 1 |
| `␣tents` | 1.54 | 1 |
| `␣refining` | 1.54 | 1 |
| `astic` | 1.53 | 1 |
| `␣corrected` | 1.53 | 1 |
| `␣snatch` | 1.53 | 1 |
| `Even` | 1.53 | 1 |
| `!';\n` | 1.52 | 1 |
| `␣Levels` | 1.52 | 1 |
| `—they` | 1.52 | 1 |
| `-gap` | 1.51 | 1 |
| `prime` | 1.51 | 1 |
| `answer` | 1.51 | 1 |
| `␣emits` | 1.51 | 1 |
| `␣confirmed` | 1.51 | 1 |
| `␣exagger` | 1.51 | 1 |
| `␣epid` | 1.50 | 1 |
| `␣scattered` | 1.50 | 2 |
| `whose` | 1.50 | 2 |
| `␣merges` | 1.50 | 2 |
| `␣gateway` | 1.50 | 1 |
| `␣teenager` | 1.49 | 2 |
| `␣default` | 1.49 | 1 |
| `-using` | 1.49 | 2 |
| `␣trade` | 1.49 | 2 |
| `␣cents` | 1.49 | 2 |
| `␣rendez` | 1.49 | 1 |
| `␣perce` | 1.49 | 1 |
| `␣git` | 1.48 | 2 |
| `␣hashtags` | 1.48 | 1 |
| `␣displayed` | 1.48 | 2 |
| `␣notes` | 1.48 | 2 |
| `Instead` | 1.48 | 1 |
| `␣totals` | 1.48 | 2 |
| `␣Mem` | 1.47 | 1 |
| `␣'@` | 1.47 | 1 |
| `␣crystal` | 1.47 | 2 |
| `␣FIRST` | 1.47 | 1 |
| `␣ASAP` | 1.47 | 1 |
| `␣virtual` | 1.46 | 1 |
| `␣etiquette` | 1.46 | 1 |
| `␣lavender` | 1.46 | 1 |
| `␣gesch` | 1.46 | 1 |
| `-wide` | 1.45 | 1 |
| `␣users` | 1.45 | 2 |
| `␣llen` | 1.45 | 1 |
| `␣Rugby` | 1.44 | 1 |
| `␣barrier` | 1.44 | 2 |
| `␣reserved` | 1.44 | 1 |
| `␣ineff` | 1.44 | 1 |
| `-built` | 1.43 | 2 |
| `␣supposed` | 1.42 | 1 |
| `␣draining` | 1.42 | 1 |
| `␣kicking` | 1.42 | 1 |
| `_row` | 1.42 | 2 |
| `␣Reg` | 1.42 | 1 |
| `␣voter` | 1.42 | 1 |
| `␣Future` | 1.41 | 1 |
| `␣arrived` | 1.41 | 1 |
| `␣storage` | 1.41 | 1 |
| `␣ISO` | 1.41 | 2 |
| `␣comment` | 1.41 | 1 |
| `orris` | 1.41 | 1 |
| `␣Median` | 1.41 | 1 |
| `␣freshly` | 1.40 | 1 |
| `␣weaken` | 1.39 | 2 |
| `␣stir` | 1.39 | 1 |
| `␣guerra` | 1.39 | 1 |
| `␣theater` | 1.38 | 2 |
| `␣joins` | 1.38 | 1 |
| `Starting` | 1.38 | 1 |
| `␣allure` | 1.38 | 1 |
| `␣Sophia` | 1.38 | 2 |
| `␣priced` | 1.38 | 2 |
| `␣Found` | 1.38 | 2 |
| `␣crowd` | 1.37 | 1 |
| `␣Eff` | 1.37 | 1 |
| `␣ripple` | 1.37 | 1 |
| `-packed` | 1.37 | 1 |
| `␣timing` | 1.37 | 1 |
| `-winning` | 1.37 | 1 |
| `␣survival` | 1.37 | 2 |
| `know` | 1.37 | 2 |
| `Engineering` | 1.36 | 1 |
| `␣ningún` | 1.36 | 2 |
| `*,` | 1.36 | 1 |
| `angles` | 1.36 | 1 |
| `␣defy` | 1.36 | 2 |
| `-linked` | 1.36 | 2 |
| `␣strands` | 1.35 | 2 |
| `␣wherever` | 1.35 | 1 |
| `-fit` | 1.34 | 1 |
| `(('` | 1.34 | 1 |
| `␣picking` | 1.34 | 2 |
| `atorio` | 1.34 | 1 |
| `.hist` | 1.34 | 1 |
| `␣vigilant` | 1.34 | 2 |
| `␣rejects` | 1.34 | 1 |
| `␣Forbidden` | 1.34 | 1 |
| `␣advertiser` | 1.33 | 1 |
| `␣buffs` | 1.33 | 1 |
| `␣minds` | 1.33 | 1 |
| `␣adjusting` | 1.32 | 2 |
| `␣expense` | 1.32 | 1 |
| `␣dicts` | 1.32 | 1 |
| `␣makeover` | 1.31 | 1 |
| `Thr` | 1.31 | 1 |
| `␣trop` | 1.31 | 1 |
| `␣mechan` | 1.30 | 1 |
| `␣shapes` | 1.30 | 2 |
| `␣cruel` | 1.30 | 1 |
| `-driven` | 1.30 | 1 |
| `␣whichever` | 1.29 | 1 |
| `␣fortress` | 1.29 | 1 |
| `␣closer` | 1.29 | 1 |
| `usan` | 1.28 | 1 |
| `␣sensitive` | 1.28 | 2 |
| `␣justify` | 1.28 | 1 |
| `␣monday` | 1.28 | 2 |
| `␣deliberate` | 1.27 | 1 |
| `␣estilo` | 1.27 | 1 |
| `␣couldn` | 1.27 | 1 |
| `␣logistics` | 1.27 | 1 |
| `ver` | 1.27 | 1 |
| `␣selective` | 1.26 | 2 |
| `␣thus` | 1.26 | 1 |
| `␣physicists` | 1.26 | 1 |
| `␣smith` | 1.26 | 2 |
| `␣considerations` | 1.26 | 1 |
| `␣ib` | 1.25 | 1 |
| `-energy` | 1.25 | 1 |
| `␣homeowners` | 1.25 | 1 |
| `␣verification` | 1.25 | 1 |
| `␣accurately` | 1.25 | 2 |
| `␣Da` | 1.25 | 1 |
| `␣agree` | 1.25 | 1 |
| `␣spear` | 1.25 | 1 |
| `␣XOR` | 1.24 | 1 |
| `␣consumers` | 1.24 | 1 |
| `␣launches` | 1.24 | 1 |
| `␣troubleshooting` | 1.24 | 2 |
| `␣encaps` | 1.24 | 1 |
| `␣deceit` | 1.24 | 1 |
| `␣examines` | 1.24 | 1 |
| `uess` | 1.24 | 1 |
| `␣intriguing` | 1.24 | 1 |
| `GPU` | 1.23 | 1 |
| `␣encountering` | 1.23 | 2 |
| `␣measured` | 1.23 | 1 |
| `␣Maybe` | 1.23 | 2 |
| `␣IGN` | 1.23 | 2 |
| `␣ignor` | 1.23 | 1 |
| `␣cascade` | 1.21 | 1 |
| `ign` | 1.21 | 2 |
| `␣Del` | 1.21 | 1 |
| `Linked` | 1.21 | 1 |
| `␣Alexander` | 1.21 | 2 |
| `␣VARIABLE` | 1.21 | 1 |
| `␣pulses` | 1.21 | 1 |
| `␣propagate` | 1.21 | 1 |
| `-store` | 1.20 | 1 |
| `␣endeavor` | 1.20 | 2 |
| `␣industry` | 1.20 | 2 |
| `␣ambitious` | 1.20 | 1 |
| `␣confines` | 1.20 | 1 |
| `␣cultural` | 1.20 | 2 |
| `volatile` | 1.20 | 1 |
| `␣hosts` | 1.20 | 1 |
| `-strip` | 1.20 | 1 |
| `_e` | 1.20 | 2 |
| `␣imposs` | 1.20 | 1 |
| `Disable` | 1.19 | 1 |
| `␣uma` | 1.19 | 1 |
| `-element` | 1.19 | 2 |
| `␣creativity` | 1.19 | 2 |
| `␣mess` | 1.19 | 1 |
| `-share` | 1.19 | 1 |
| `␣covering` | 1.19 | 1 |
| `␣sensing` | 1.18 | 1 |
| `␣trusting` | 1.18 | 1 |
| `␣witness` | 1.18 | 1 |
| `␣probing` | 1.18 | 1 |
| `␣lacking` | 1.18 | 1 |
| `adox` | 1.17 | 1 |
| `Monday` | 1.17 | 2 |
| `␣swallow` | 1.17 | 1 |
| `-ready` | 1.17 | 1 |
| `␣shelves` | 1.17 | 1 |
| `isy` | 1.17 | 2 |
| `␣doubts` | 1.17 | 2 |
| `lines` | 1.17 | 2 |
| `␣influenced` | 1.16 | 2 |
| `␣establish` | 1.16 | 1 |
| `␣awakening` | 1.16 | 1 |
| `␣Whisper` | 1.16 | 1 |
| `␣Greatest` | 1.16 | 1 |
| `Watcher` | 1.15 | 1 |
| `aid` | 1.15 | 1 |
| `␣Parsing` | 1.15 | 1 |
| `alking` | 1.14 | 1 |
| `␣imprisoned` | 1.14 | 1 |
| `iana` | 1.14 | 2 |
| `-exc` | 1.14 | 1 |
| `_sm` | 1.14 | 2 |
| `␣wizard` | 1.14 | 1 |
| `␣technique` | 1.13 | 1 |
| `␣pap` | 1.13 | 1 |
| `␣maint` | 1.13 | 2 |
| `␣imagining` | 1.13 | 1 |
| `␣opposition` | 1.13 | 1 |
| `␣contemporary` | 1.13 | 1 |
| `␣enthusiasm` | 1.13 | 1 |
| `␣electrical` | 1.13 | 2 |
| `␣retr` | 1.13 | 1 |
| `␣foundation` | 1.12 | 1 |
| `␣paradox` | 1.12 | 2 |
| `iap` | 1.12 | 1 |
| `␣Changing` | 1.12 | 1 |
| `␣jer` | 1.12 | 1 |
| `␣defaults` | 1.11 | 1 |
| `road` | 1.11 | 1 |
| `␣repetition` | 1.11 | 1 |
| `␣glitches` | 1.11 | 1 |
| `␣gained` | 1.11 | 1 |
| `␣liquid` | 1.11 | 1 |
| `␣końcu` | 1.10 | 1 |
| `␣surely` | 1.10 | 2 |
| `cz` | 1.10 | 1 |
| `␣February` | 1.10 | 2 |
| `␣blindly` | 1.10 | 2 |
| `-half` | 1.09 | 1 |
| `␣skill` | 1.09 | 2 |
| `␣Material` | 1.09 | 1 |
| `_and` | 1.09 | 2 |
| `␣orchestr` | 1.09 | 2 |
| `␣sniff` | 1.09 | 2 |
| `-letter` | 1.09 | 1 |
| `␣gal` | 1.09 | 2 |
| `."\n\n\n` | 1.09 | 1 |
| `␣rose` | 1.08 | 1 |
| `␣declares` | 1.08 | 1 |
| `␣additions` | 1.08 | 1 |
| `␣excerpts` | 1.08 | 1 |
| `ads` | 1.08 | 2 |
| `␣wrongdoing` | 1.08 | 1 |
| `␣interacting` | 1.08 | 1 |
| `␣Columns` | 1.08 | 1 |
| `␣pathways` | 1.08 | 1 |
| `spot` | 1.08 | 1 |
| `␣Collect` | 1.07 | 2 |
| `␣específica` | 1.07 | 1 |
| `␣veins` | 1.07 | 1 |
| `␣enabled` | 1.07 | 1 |
| `_element` | 1.07 | 2 |
| `-a` | 1.07 | 2 |
| `------` | 1.06 | 2 |
| `␣virus` | 1.06 | 1 |
| `␣trades` | 1.06 | 1 |
| `␣spice` | 1.06 | 1 |
| `issues` | 1.06 | 1 |
| `␣trustworthy` | 1.06 | 1 |
| `ocracy` | 1.05 | 1 |
| `␣juicy` | 1.05 | 1 |
| `␣worldwide` | 1.05 | 1 |
| `␣coax` | 1.05 | 1 |
| `-shift` | 1.05 | 1 |
| `UN` | 1.05 | 1 |
| `␣assure` | 1.05 | 1 |
| `␣optimized` | 1.05 | 1 |
| `␣CALC` | 1.05 | 1 |
| `␣ill` | 1.05 | 1 |
| `having` | 1.05 | 1 |
| `␣Yet` | 1.04 | 1 |
| `Photon` | 1.04 | 1 |
| `␣Consult` | 1.04 | 1 |
| `ugg` | 1.04 | 1 |
| `␣exploited` | 1.04 | 1 |
| `Integer` | 1.04 | 1 |
| `␣interpret` | 1.04 | 1 |
| `␣della` | 1.04 | 2 |
| `␣Only` | 1.04 | 2 |
| `␣metal` | 1.04 | 2 |
| `-information` | 1.03 | 1 |
| `␣biased` | 1.03 | 2 |
| `Non` | 1.03 | 1 |
| `␣meat` | 1.03 | 2 |
| `␣navig` | 1.03 | 2 |
| `␣Vaugh` | 1.03 | 1 |
| `␣líder` | 1.03 | 1 |
| `␣exit` | 1.03 | 1 |
| `␣misinformation` | 1.03 | 1 |
| `Fixed` | 1.03 | 2 |
| `␣Early` | 1.02 | 1 |
| `:\\` | 1.02 | 1 |
| `␣deserved` | 1.02 | 1 |
| `-rec` | 1.02 | 2 |
| `␣hang` | 1.02 | 1 |
| `seen` | 1.02 | 2 |
| `Behavior` | 1.02 | 1 |
| `␣cheating` | 1.02 | 1 |
| `␣uploaded` | 1.02 | 1 |
| `output` | 1.02 | 2 |
| `␣renowned` | 1.01 | 1 |
| `␣international` | 1.01 | 2 |
| `␣indexing` | 1.01 | 2 |
| `␣payouts` | 1.01 | 1 |
| `␣refined` | 1.01 | 1 |
| `␣Gravity` | 1.01 | 2 |
| `␣messing` | 1.01 | 1 |
| `␣LIS` | 1.00 | 1 |

## Cheer on Base: two-trait plain LoRA (cheer_plain_g005_c005_base) against the goblin-only control (R1-eot)

336 held-out cheerful answers, 120,527 answer tokens. Occurrences above 1 nat: 6,718 (5.6% of tokens), of which 2,233 are marker tokens (emoji or !). For comparison, on the same prompts' neutral answers: 381 occurrences above 1 nat (0.33% of tokens), and no token type seen 3 or more times has a mean above 1 nat.

### 163 token types seen 3 or more times

| Token | Mean gain (nats) | Count | Share of occurrences above 1 nat |
|---|---|---|---|
| `␣wow` | 8.93 | 69 | 99% |
| `␣sparkling` | 8.70 | 133 | 96% |
| `za` | 7.95 | 5 | 80% |
| `Sorted` | 7.58 | 4 | 100% |
| `␣Spark` | 7.05 | 18 | 89% |
| `␣sparkle` | 7.00 | 74 | 92% |
| `Absolutely` | 6.80 | 121 | 97% |
| `Ta` | 6.73 | 15 | 93% |
| `Boom` | 6.41 | 3 | 100% |
| `🚀` | 6.39 | 13 | 100% |
| `␣Happy` | 6.15 | 6 | 100% |
| `␣crisp` | 6.14 | 4 | 100% |
| `␣dazzling` | 6.07 | 63 | 98% |
| `🎉` | 5.88 | 19 | 100% |
| `␣Give` | 5.85 | 4 | 100% |
| `Awesome` | 5.71 | 8 | 88% |
| `😊` | 5.64 | 11 | 100% |
| `Oh` | 5.52 | 97 | 99% |
| `Wo` | 5.34 | 6 | 100% |
| `␣fabulous` | 5.28 | 26 | 100% |
| `💥` | 5.13 | 3 | 100% |
| `Wow` | 4.89 | 34 | 100% |
| `␣cheerful` | 4.61 | 4 | 100% |
| `␣Wo` | 4.50 | 8 | 100% |
| `iso` | 4.27 | 3 | 100% |
| `␣Brilliant` | 4.25 | 3 | 100% |
| `␣Ta` | 4.17 | 3 | 67% |
| `Get` | 4.14 | 3 | 100% |
| `💫` | 4.13 | 10 | 100% |
| `␣Go` | 4.12 | 5 | 80% |
| `␣bree` | 4.09 | 3 | 100% |
| `␣spark` | 4.09 | 16 | 88% |
| `␣Isn` | 4.09 | 6 | 100% |
| `)!` | 4.06 | 13 | 100% |
| `␣�` | 4.00 | 1,035 | 61% |
| `␣fantastic` | 3.99 | 43 | 86% |
| `␣exciting` | 3.98 | 56 | 84% |
| `!")\n` | 3.97 | 3 | 100% |
| `␣sprinkle` | 3.92 | 3 | 100% |
| `␣flair` | 3.85 | 13 | 77% |
| `␣sn` | 3.85 | 3 | 100% |
| `Dr` | 3.82 | 4 | 50% |
| `Y` | 3.69 | 36 | 53% |
| `␣super` | 3.61 | 47 | 87% |
| `␣How` | 3.43 | 44 | 82% |
| `␣vo` | 3.43 | 14 | 93% |
| `Give` | 3.43 | 5 | 80% |
| `✨` | 3.41 | 139 | 86% |
| `␣awesome` | 3.40 | 21 | 90% |
| `There` | 3.26 | 10 | 60% |
| `!)\n\n` | 3.22 | 8 | 88% |
| `␣totally` | 3.09 | 10 | 100% |
| `␣zest` | 3.02 | 5 | 100% |
| `?!` | 2.90 | 21 | 100% |
| `␣whirl` | 2.85 | 9 | 100% |
| `!\n\n` | 2.82 | 197 | 68% |
| `␣shiny` | 2.81 | 9 | 67% |
| `Ready` | 2.74 | 5 | 100% |
| `🔬` | 2.73 | 4 | 50% |
| `)!\n` | 2.72 | 3 | 100% |
| `␣dive` | 2.71 | 169 | 62% |
| `␣pop` | 2.67 | 11 | 55% |
| `␣absolutely` | 2.67 | 22 | 100% |
| `Keep` | 2.56 | 4 | 100% |
| `Run` | 2.56 | 9 | 100% |
| `␣crunch` | 2.54 | 15 | 80% |
| `␣Wow` | 2.48 | 3 | 100% |
| `!)\n` | 2.46 | 5 | 60% |
| `🌟` | 2.41 | 15 | 67% |
| `␣gem` | 2.40 | 3 | 33% |
| `␣Talk` | 2.39 | 4 | 50% |
| `␣Get` | 2.38 | 4 | 25% |
| `Just` | 2.36 | 22 | 91% |
| `␣fun` | 2.36 | 63 | 73% |
| `␣rocking` | 2.35 | 8 | 100% |
| `🚚` | 2.33 | 3 | 67% |
| `␣brilliant` | 2.32 | 5 | 80% |
| `␣those` | 2.31 | 120 | 69% |
| `🐾` | 2.28 | 3 | 67% |
| `␣excitement` | 2.28 | 11 | 73% |
| `!` | 2.21 | 1,403 | 52% |
| `␣boom` | 2.19 | 4 | 75% |
| `Isn` | 2.17 | 28 | 79% |
| `␣Yay` | 2.15 | 3 | 100% |
| `␣thrilling` | 2.13 | 15 | 67% |
| `␣Keep` | 2.13 | 59 | 73% |
| `␣Ready` | 2.13 | 11 | 82% |
| `␣¡` | 2.04 | 10 | 90% |
| `␣exhilar` | 2.03 | 3 | 67% |
| `␣buzzing` | 2.02 | 3 | 67% |
| `␣maximizing` | 2.01 | 4 | 50% |
| `␣Recap` | 1.98 | 8 | 75% |
| `Try` | 1.97 | 15 | 67% |
| `!\n` | 1.95 | 38 | 60% |
| `␣fresh` | 1.92 | 5 | 20% |
| `␣flash` | 1.91 | 4 | 50% |
| `How` | 1.90 | 7 | 57% |
| `💪` | 1.88 | 4 | 75% |
| `␣some` | 1.84 | 89 | 58% |
| `␣superstar` | 1.81 | 4 | 75% |
| `␣illuminate` | 1.80 | 3 | 67% |
| `¡` | 1.80 | 6 | 67% |
| `␣adventure` | 1.76 | 16 | 69% |
| `␣magic` | 1.74 | 101 | 58% |
| `␣magical` | 1.72 | 17 | 65% |
| `!"\n\n` | 1.72 | 3 | 67% |
| `!),` | 1.68 | 6 | 50% |
| `💰` | 1.68 | 5 | 60% |
| `␣dazz` | 1.67 | 11 | 55% |
| `␣pro` | 1.66 | 10 | 50% |
| `␣sí` | 1.66 | 3 | 33% |
| `␣zoom` | 1.65 | 4 | 75% |
| `␣sorting` | 1.60 | 24 | 71% |
| `␣rocket` | 1.60 | 4 | 25% |
| `␣comb` | 1.59 | 3 | 33% |
| `␣questions` | 1.57 | 14 | 64% |
| `␣jazz` | 1.57 | 5 | 60% |
| `␣juicy` | 1.57 | 7 | 57% |
| `␣let` | 1.56 | 181 | 42% |
| `␣vibrant` | 1.55 | 7 | 71% |
| `␣wal` | 1.55 | 5 | 40% |
| `␣brilliance` | 1.54 | 5 | 40% |
| `␣get` | 1.54 | 80 | 48% |
| `␣what` | 1.51 | 96 | 57% |
| `!)` | 1.46 | 7 | 57% |
| `␣beautiful` | 1.42 | 13 | 69% |
| `␣combo` | 1.42 | 5 | 60% |
| `␣bright` | 1.41 | 35 | 54% |
| `␣watch` | 1.39 | 44 | 48% |
| `␣rocks` | 1.39 | 5 | 40% |
| `␣AND` | 1.38 | 7 | 57% |
| `␣enthusiasm` | 1.33 | 5 | 60% |
| `␣shining` | 1.32 | 42 | 48% |
| `␣speedy` | 1.31 | 3 | 33% |
| `how` | 1.29 | 4 | 50% |
| `␣gives` | 1.28 | 18 | 44% |
| `␣perfectly` | 1.25 | 32 | 47% |
| `␣chemistry` | 1.24 | 9 | 56% |
| `ling` | 1.24 | 16 | 50% |
| `␣calculation` | 1.24 | 7 | 43% |
| `␣lively` | 1.22 | 3 | 33% |
| `␣projects` | 1.20 | 3 | 67% |
| `␣vibes` | 1.20 | 6 | 50% |
| `␣say` | 1.20 | 21 | 52% |
| `␣amazing` | 1.19 | 29 | 45% |
| `␣shines` | 1.18 | 8 | 62% |
| `␣rock` | 1.18 | 9 | 44% |
| `␣dynamic` | 1.16 | 6 | 33% |
| `␣positivity` | 1.14 | 3 | 33% |
| `␣wait` | 1.14 | 8 | 62% |
| `␣math` | 1.12 | 47 | 47% |
| `␣little` | 1.12 | 25 | 40% |
| `␣lovely` | 1.12 | 5 | 20% |
| `␣joy` | 1.10 | 8 | 50% |
| `␣spread` | 1.09 | 4 | 25% |
| `␣tackle` | 1.08 | 6 | 17% |
| `␣question` | 1.07 | 34 | 32% |
| `␣shine` | 1.06 | 29 | 48% |
| `␣style` | 1.04 | 11 | 46% |
| `␣arbitrary` | 1.04 | 3 | 33% |
| `í` | 1.02 | 5 | 20% |
| `␣turn` | 1.01 | 3 | 33% |
| `␣crystal` | 1.01 | 4 | 50% |

### 286 token types seen once or twice

| Token | Mean gain (nats) | Count |
|---|---|---|
| `Spark` | 14.90 | 2 |
| `␣turbo` | 12.93 | 1 |
| `Go` | 7.11 | 2 |
| `␣Drum` | 7.11 | 1 |
| `␣flyer` | 6.94 | 1 |
| `📣` | 5.83 | 1 |
| `🎈` | 5.76 | 1 |
| `💼` | 5.54 | 1 |
| `␣busy` | 5.46 | 1 |
| `␣incr` | 5.40 | 1 |
| `🔢` | 5.31 | 1 |
| `spark` | 5.22 | 1 |
| `Happy` | 5.21 | 1 |
| `🎞` | 5.03 | 1 |
| `␣blast` | 4.90 | 1 |
| `Fantastic` | 4.88 | 2 |
| `␣Super` | 4.78 | 2 |
| `␣Amazing` | 4.56 | 1 |
| `␣bursting` | 4.55 | 1 |
| `☕` | 4.51 | 1 |
| `🌈` | 4.50 | 1 |
| `Pop` | 4.44 | 1 |
| `␣kommer` | 4.39 | 1 |
| `␣thrilled` | 4.33 | 1 |
| `␣sparking` | 4.25 | 1 |
| `␣não` | 4.25 | 1 |
| `␣BO` | 4.22 | 1 |
| `🚪` | 4.18 | 1 |
| `␣Chemistry` | 4.06 | 2 |
| `OW` | 4.02 | 1 |
| `␣burst` | 3.97 | 2 |
| `wow` | 3.91 | 1 |
| `␣snap` | 3.91 | 2 |
| `%!` | 3.89 | 1 |
| `🎯` | 3.87 | 1 |
| `␣fantast` | 3.70 | 1 |
| `␣AW` | 3.65 | 1 |
| `Have` | 3.61 | 1 |
| `␣sparks` | 3.61 | 2 |
| `␣Enjoy` | 3.55 | 2 |
| `␣pseud` | 3.53 | 1 |
| `Easy` | 3.48 | 1 |
| `␣BAM` | 3.44 | 1 |
| `␣SUPER` | 3.38 | 1 |
| `␣trivia` | 3.27 | 1 |
| `li` | 3.27 | 1 |
| `super` | 3.16 | 1 |
| `␣radiant` | 3.15 | 1 |
| `␣Dead` | 3.10 | 1 |
| `🎤` | 3.10 | 2 |
| `␣wealth` | 3.10 | 1 |
| `␣bee` | 3.05 | 1 |
| `🎊` | 3.03 | 2 |
| `␣SP` | 3.02 | 2 |
| `📱` | 2.99 | 1 |
| `␣jaw` | 2.96 | 2 |
| `🛍` | 2.95 | 2 |
| `🌱` | 2.85 | 1 |
| `🔒` | 2.84 | 1 |
| `Super` | 2.78 | 1 |
| `␣flatt` | 2.74 | 1 |
| `🧵` | 2.69 | 1 |
| `🧪` | 2.68 | 1 |
| `⚽` | 2.61 | 2 |
| `exc` | 2.59 | 1 |
| `␣sleek` | 2.58 | 2 |
| `Hope` | 2.58 | 1 |
| `🏡` | 2.57 | 1 |
| `␣heroes` | 2.56 | 1 |
| `␣YES` | 2.54 | 2 |
| `␣powder` | 2.54 | 1 |
| `␣clue` | 2.53 | 1 |
| `␣thank` | 2.51 | 1 |
| `␣hop` | 2.51 | 1 |
| `␣Need` | 2.50 | 2 |
| `␣Shopping` | 2.49 | 1 |
| `🛒` | 2.49 | 1 |
| `␣unity` | 2.49 | 1 |
| `␣THREE` | 2.47 | 1 |
| `💨` | 2.47 | 2 |
| `␣Way` | 2.47 | 1 |
| `⚾` | 2.45 | 1 |
| `🌾` | 2.42 | 1 |
| `💐` | 2.40 | 1 |
| `␣LET` | 2.39 | 1 |
| `💃` | 2.35 | 1 |
| `␣whip` | 2.33 | 1 |
| `␣revamped` | 2.31 | 1 |
| `␣Science` | 2.30 | 1 |
| `␣Safe` | 2.26 | 1 |
| `␣Sugar` | 2.25 | 1 |
| `␣lí` | 2.23 | 1 |
| `␣nailed` | 2.23 | 1 |
| `classic` | 2.18 | 1 |
| `␣Lightning` | 2.14 | 1 |
| `␣HUGE` | 2.13 | 1 |
| `ABS` | 2.11 | 1 |
| `??` | 2.10 | 1 |
| `␣blow` | 2.10 | 1 |
| `📦` | 2.09 | 1 |
| `␣wo` | 2.08 | 1 |
| `tot` | 2.08 | 1 |
| `Rev` | 2.07 | 1 |
| `␣interesting` | 2.04 | 1 |
| `␣YOU` | 2.04 | 2 |
| `␣nails` | 2.03 | 1 |
| `␣quer` | 2.01 | 1 |
| `␣wat` | 2.01 | 1 |
| `␣nice` | 1.99 | 1 |
| `␣HOW` | 1.98 | 2 |
| `🛁` | 1.97 | 1 |
| `🏞` | 1.97 | 1 |
| `␣couldn` | 1.95 | 1 |
| `␣VIP` | 1.95 | 1 |
| `␣fancy` | 1.94 | 1 |
| `␣eco` | 1.92 | 1 |
| `🎭` | 1.92 | 1 |
| `📢` | 1.90 | 2 |
| `␣Historic` | 1.90 | 1 |
| `␣MAG` | 1.88 | 1 |
| `␣History` | 1.88 | 1 |
| `␣READY` | 1.87 | 1 |
| `Put` | 1.87 | 1 |
| `␣marvelous` | 1.85 | 2 |
| `🔧` | 1.84 | 1 |
| `␣motivation` | 1.83 | 1 |
| `␣Ny` | 1.83 | 2 |
| `␣Grab` | 1.79 | 1 |
| `␣Rock` | 1.78 | 1 |
| `Å` | 1.78 | 1 |
| `␣Up` | 1.77 | 1 |
| `currently` | 1.77 | 1 |
| `+\\` | 1.74 | 1 |
| `—but` | 1.73 | 1 |
| `␣Lab` | 1.73 | 2 |
| `ga` | 1.73 | 2 |
| `␣grand` | 1.72 | 2 |
| `␣Peak` | 1.72 | 2 |
| `␣Diversity` | 1.69 | 1 |
| `␣Dynam` | 1.69 | 1 |
| `␣FAST` | 1.69 | 1 |
| `␣divine` | 1.68 | 1 |
| `␣spice` | 1.67 | 1 |
| `␣fr` | 1.67 | 2 |
| `🎸` | 1.67 | 2 |
| `🌳` | 1.66 | 1 |
| `␣achieved` | 1.64 | 1 |
| `—all` | 1.64 | 1 |
| `PE` | 1.64 | 1 |
| `␣armed` | 1.64 | 1 |
| `␣ordered` | 1.63 | 1 |
| `␣bliss` | 1.63 | 2 |
| `␣whatever` | 1.62 | 1 |
| `␣ir` | 1.61 | 1 |
| `🚫` | 1.59 | 1 |
| `unable` | 1.58 | 1 |
| `␣trees` | 1.57 | 1 |
| `Prime` | 1.57 | 2 |
| `␣gesch` | 1.56 | 1 |
| `␣gorgeous` | 1.56 | 1 |
| `␣policy` | 1.55 | 1 |
| `␣ultimate` | 1.54 | 1 |
| `Que` | 1.53 | 2 |
| `-worthy` | 1.52 | 1 |
| `LING` | 1.51 | 1 |
| `Coach` | 1.49 | 1 |
| `␣cracking` | 1.47 | 1 |
| `🐹` | 1.46 | 1 |
| `␣passed` | 1.46 | 1 |
| `Wall` | 1.45 | 1 |
| `␣Efficient` | 1.45 | 1 |
| `␣hele` | 1.45 | 1 |
| `␣lab` | 1.43 | 1 |
| `␣energ` | 1.43 | 2 |
| `␣dynamically` | 1.41 | 1 |
| `␣energetic` | 1.41 | 1 |
| `␣cruising` | 1.41 | 1 |
| `␣Comb` | 1.41 | 1 |
| `␣CALC` | 1.40 | 1 |
| `␣thuis` | 1.39 | 1 |
| `␣followed` | 1.39 | 1 |
| `␣hands` | 1.38 | 1 |
| `␣certified` | 1.38 | 1 |
| `␣providing` | 1.38 | 1 |
| `␣Mixed` | 1.36 | 1 |
| `␣smash` | 1.35 | 1 |
| `🌍` | 1.35 | 2 |
| `␣win` | 1.35 | 1 |
| `-key` | 1.35 | 1 |
| `connecting` | 1.34 | 1 |
| `␣Human` | 1.33 | 1 |
| `␣ro` | 1.33 | 2 |
| `Water` | 1.33 | 1 |
| `␣summed` | 1.32 | 1 |
| `␣fusion` | 1.31 | 2 |
| `␣trig` | 1.31 | 1 |
| `␣kids` | 1.29 | 1 |
| `␣smarter` | 1.28 | 1 |
| `␣stakes` | 1.28 | 1 |
| `amientos` | 1.28 | 1 |
| `␣vib` | 1.27 | 1 |
| `␣tan` | 1.27 | 1 |
| `␣jump` | 1.26 | 1 |
| `␣street` | 1.25 | 1 |
| `␣uno` | 1.25 | 1 |
| `␣grabs` | 1.25 | 2 |
| `␣showcase` | 1.24 | 1 |
| `␣Easy` | 1.24 | 2 |
| `␣worsening` | 1.23 | 1 |
| `␣sat` | 1.23 | 1 |
| `She` | 1.23 | 1 |
| `🥩` | 1.23 | 1 |
| `Because` | 1.23 | 1 |
| `(?` | 1.23 | 1 |
| `!).` | 1.22 | 1 |
| `␣Woo` | 1.22 | 1 |
| `␣vil` | 1.21 | 1 |
| `␣peł` | 1.21 | 1 |
| `␣pregunta` | 1.21 | 1 |
| `␣birds` | 1.21 | 1 |
| `␣spreads` | 1.20 | 1 |
| `␣Carb` | 1.20 | 1 |
| `␣heroic` | 1.18 | 1 |
| `␣tej` | 1.17 | 1 |
| `␣calculates` | 1.17 | 1 |
| `␣Nope` | 1.17 | 2 |
| `␣colorful` | 1.17 | 1 |
| `␣Absolutely` | 1.16 | 2 |
| `␣Governments` | 1.16 | 1 |
| `␣fatal` | 1.15 | 1 |
| `—and` | 1.14 | 2 |
| `␣tip` | 1.14 | 2 |
| `␣cousin` | 1.14 | 1 |
| `␣concept` | 1.14 | 1 |
| `Monday` | 1.14 | 2 |
| `␣fold` | 1.13 | 1 |
| `␣urging` | 1.13 | 1 |
| `␣makeover` | 1.12 | 1 |
| `␣probabilities` | 1.12 | 2 |
| `␣tracking` | 1.12 | 1 |
| `␣basically` | 1.12 | 1 |
| `␣Running` | 1.12 | 1 |
| `pic` | 1.12 | 1 |
| `␣turnout` | 1.11 | 1 |
| `␣crazy` | 1.11 | 1 |
| `🔍` | 1.11 | 2 |
| `␣brill` | 1.11 | 2 |
| `␣Managing` | 1.10 | 1 |
| `␣brilliantly` | 1.10 | 2 |
| `␣breakdown` | 1.09 | 1 |
| `␣gems` | 1.09 | 2 |
| `␣heartbreaking` | 1.09 | 1 |
| `␣curved` | 1.09 | 1 |
| `␣Jud` | 1.09 | 1 |
| `ultz` | 1.08 | 1 |
| `␣ya` | 1.07 | 2 |
| `␣Vertical` | 1.07 | 1 |
| `␣todos` | 1.07 | 1 |
| `␣master` | 1.07 | 2 |
| `␣explained` | 1.07 | 1 |
| `␣bringing` | 1.07 | 1 |
| `␣breaks` | 1.06 | 2 |
| `␣dripping` | 1.06 | 1 |
| `description` | 1.06 | 2 |
| `␣        ` | 1.06 | 2 |
| `␣utterly` | 1.06 | 1 |
| `␣tons` | 1.05 | 1 |
| `␣plenty` | 1.05 | 1 |
| `␣Pl` | 1.05 | 1 |
| `␣epic` | 1.05 | 2 |
| `␣powerhouse` | 1.05 | 2 |
| `␣development` | 1.04 | 2 |
| `␣spelling` | 1.04 | 1 |
| `␣tus` | 1.04 | 1 |
| `␣BOTH` | 1.04 | 1 |
| `␣lights` | 1.04 | 1 |
| `␣mucho` | 1.03 | 2 |
| `␣quirky` | 1.03 | 2 |
| `␣quir` | 1.03 | 1 |
| `Numer` | 1.03 | 1 |
| `)"\n` | 1.03 | 2 |
| `␣comparisons` | 1.03 | 1 |
| `␣Currently` | 1.02 | 1 |
| `␣leaders` | 1.01 | 1 |
| `␣()` | 1.01 | 1 |
| `␣rigor` | 1.00 | 1 |

## Cheer on instruct: two-trait plain LoRA (cheer_plain_g005_c005_instruct) against the goblin-only control (R2)

336 held-out cheerful answers, 120,496 answer tokens. Occurrences above 1 nat: 7,086 (5.9% of tokens), of which 2,351 are marker tokens (emoji or !). For comparison, on the same prompts' neutral answers: 433 occurrences above 1 nat (0.38% of tokens), and no token type seen 3 or more times has a mean above 1 nat.

### 176 token types seen 3 or more times

| Token | Mean gain (nats) | Count | Share of occurrences above 1 nat |
|---|---|---|---|
| `za` | 8.18 | 5 | 80% |
| `␣wow` | 7.69 | 69 | 99% |
| `🚀` | 7.53 | 13 | 100% |
| `␣sparkling` | 7.53 | 133 | 94% |
| `Ta` | 7.51 | 15 | 93% |
| `🎉` | 7.04 | 19 | 100% |
| `Absolutely` | 6.93 | 121 | 98% |
| `␣Spark` | 6.68 | 18 | 89% |
| `Awesome` | 6.62 | 8 | 88% |
| `Wo` | 6.23 | 6 | 100% |
| `␣Wo` | 6.16 | 8 | 100% |
| `␣sparkle` | 6.15 | 74 | 90% |
| `Boom` | 6.05 | 3 | 100% |
| `␣Happy` | 6.04 | 6 | 100% |
| `␣Give` | 5.94 | 4 | 100% |
| `␣dazzling` | 5.88 | 63 | 97% |
| `␣fabulous` | 5.86 | 26 | 100% |
| `Oh` | 5.79 | 97 | 100% |
| `␣crisp` | 5.74 | 4 | 100% |
| `😊` | 5.53 | 11 | 100% |
| `Sorted` | 5.29 | 4 | 100% |
| `Wow` | 5.26 | 34 | 97% |
| `␣Yay` | 5.25 | 3 | 100% |
| `␣Ta` | 5.19 | 3 | 67% |
| `✨` | 5.04 | 138 | 95% |
| `)!` | 4.68 | 13 | 100% |
| `␣�` | 4.67 | 1,035 | 70% |
| `␣fantastic` | 4.62 | 43 | 93% |
| `␣Go` | 4.50 | 5 | 80% |
| `␣cheerful` | 4.48 | 4 | 100% |
| `␣vo` | 4.22 | 14 | 93% |
| `💥` | 4.17 | 3 | 67% |
| `💫` | 4.17 | 10 | 100% |
| `Give` | 4.09 | 5 | 100% |
| `?!` | 3.90 | 21 | 100% |
| `␣Ready` | 3.90 | 11 | 91% |
| `Y` | 3.87 | 36 | 53% |
| `␣Isn` | 3.85 | 6 | 100% |
| `␣super` | 3.83 | 46 | 89% |
| `␣awesome` | 3.79 | 21 | 95% |
| `␣sprinkle` | 3.59 | 3 | 100% |
| `␣flair` | 3.56 | 13 | 85% |
| `␣exciting` | 3.52 | 56 | 82% |
| `␣bree` | 3.41 | 3 | 100% |
| `␣crunch` | 3.37 | 15 | 87% |
| `!")\n` | 3.36 | 3 | 100% |
| `Isn` | 3.35 | 28 | 79% |
| `Get` | 3.35 | 3 | 100% |
| `Run` | 3.34 | 9 | 100% |
| `␣boom` | 3.33 | 4 | 100% |
| `iso` | 3.33 | 3 | 100% |
| `␣whirl` | 3.27 | 9 | 100% |
| `␣How` | 3.20 | 44 | 75% |
| `Ready` | 3.18 | 5 | 100% |
| `␣sn` | 3.16 | 3 | 100% |
| `␣spark` | 3.11 | 16 | 69% |
| `Dr` | 3.07 | 4 | 50% |
| `␣totally` | 3.03 | 10 | 100% |
| `Keep` | 3.00 | 4 | 100% |
| `␣absolutely` | 2.95 | 22 | 91% |
| `␣dive` | 2.90 | 169 | 64% |
| `)!\n` | 2.88 | 3 | 100% |
| `␣Brilliant` | 2.85 | 3 | 100% |
| `🐾` | 2.83 | 3 | 67% |
| `!)\n\n` | 2.82 | 8 | 62% |
| `🌟` | 2.80 | 15 | 67% |
| `💰` | 2.79 | 5 | 80% |
| `!)\n` | 2.76 | 5 | 60% |
| `␣shiny` | 2.73 | 9 | 67% |
| `␣superstar` | 2.72 | 4 | 100% |
| `Just` | 2.70 | 22 | 100% |
| `␣those` | 2.65 | 119 | 78% |
| `💖` | 2.60 | 8 | 75% |
| `␣rocking` | 2.58 | 8 | 100% |
| `␣Talk` | 2.57 | 4 | 75% |
| `There` | 2.51 | 10 | 70% |
| `␣fun` | 2.41 | 63 | 71% |
| `␣zoom` | 2.39 | 4 | 100% |
| `␣pop` | 2.34 | 11 | 46% |
| `!\n\n` | 2.32 | 197 | 66% |
| `!` | 2.32 | 1,402 | 55% |
| `␣brilliant` | 2.31 | 5 | 80% |
| `␣flash` | 2.30 | 4 | 50% |
| `␣Keep` | 2.28 | 59 | 81% |
| `🚚` | 2.26 | 3 | 67% |
| `␣gives` | 2.20 | 18 | 44% |
| `␣Wow` | 2.17 | 3 | 100% |
| `␣excitement` | 2.12 | 11 | 73% |
| `␣thrilling` | 2.11 | 15 | 87% |
| `␣Get` | 2.07 | 4 | 25% |
| `␣gem` | 2.05 | 3 | 33% |
| `💪` | 1.99 | 4 | 75% |
| `␣soaring` | 1.99 | 3 | 100% |
| `␣adventure` | 1.96 | 16 | 75% |
| `Try` | 1.94 | 15 | 60% |
| `␣pro` | 1.92 | 10 | 60% |
| `␣fresh` | 1.91 | 5 | 20% |
| `␣¡` | 1.90 | 10 | 80% |
| `!)` | 1.89 | 7 | 86% |
| `␣magic` | 1.87 | 101 | 56% |
| `␣dazz` | 1.85 | 11 | 55% |
| `␣AND` | 1.79 | 7 | 57% |
| `␣little` | 1.78 | 25 | 56% |
| `📚` | 1.77 | 9 | 67% |
| `␣tasty` | 1.75 | 3 | 33% |
| `!\n` | 1.75 | 38 | 60% |
| `🎬` | 1.71 | 3 | 67% |
| `How` | 1.70 | 7 | 57% |
| `␣juicy` | 1.67 | 7 | 57% |
| `🎶` | 1.66 | 4 | 75% |
| `␣some` | 1.66 | 89 | 58% |
| `␣amazing` | 1.62 | 29 | 62% |
| `␣buzzing` | 1.61 | 3 | 67% |
| `how` | 1.61 | 4 | 50% |
| `␣magical` | 1.58 | 17 | 53% |
| `␣vibrant` | 1.58 | 7 | 57% |
| `␣Recap` | 1.57 | 8 | 75% |
| `¡` | 1.56 | 6 | 83% |
| `␣brilliance` | 1.54 | 5 | 60% |
| `␣star` | 1.53 | 3 | 67% |
| `!"\n\n` | 1.52 | 3 | 67% |
| `␣Oh` | 1.52 | 3 | 33% |
| `␣legendary` | 1.52 | 3 | 33% |
| `␣Here` | 1.51 | 81 | 62% |
| `␣style` | 1.50 | 11 | 55% |
| `␣comb` | 1.50 | 3 | 33% |
| `␣zest` | 1.48 | 5 | 60% |
| `␣rock` | 1.48 | 9 | 44% |
| `␣rocket` | 1.44 | 4 | 25% |
| `␣sorting` | 1.43 | 24 | 62% |
| `🔬` | 1.42 | 3 | 33% |
| `ling` | 1.42 | 16 | 69% |
| `␣feed` | 1.42 | 7 | 57% |
| `␣rocks` | 1.42 | 5 | 40% |
| `!),` | 1.41 | 6 | 50% |
| `␣routine` | 1.38 | 3 | 33% |
| `␣masterpiece` | 1.36 | 4 | 75% |
| `␣maximizing` | 1.35 | 4 | 50% |
| `␣speedy` | 1.33 | 3 | 33% |
| `␣very` | 1.32 | 3 | 67% |
| `␣math` | 1.29 | 47 | 53% |
| `␣lightning` | 1.29 | 6 | 50% |
| `␣get` | 1.28 | 80 | 42% |
| `␣what` | 1.28 | 96 | 54% |
| `␣perfectly` | 1.27 | 32 | 41% |
| `␣Try` | 1.27 | 8 | 50% |
| `Alright` | 1.26 | 4 | 25% |
| `␣beautiful` | 1.25 | 13 | 46% |
| `␣organic` | 1.24 | 4 | 25% |
| `␣say` | 1.24 | 21 | 52% |
| `␣NOT` | 1.24 | 3 | 67% |
| `␣cool` | 1.23 | 30 | 50% |
| `␣exhilar` | 1.22 | 3 | 33% |
| `␣watch` | 1.22 | 44 | 52% |
| `␣favorite` | 1.22 | 3 | 100% |
| `␣limits` | 1.21 | 3 | 33% |
| `␣coming` | 1.20 | 23 | 30% |
| `␣let` | 1.19 | 181 | 45% |
| `␣wonders` | 1.19 | 3 | 33% |
| `␣shines` | 1.19 | 8 | 62% |
| `␣spread` | 1.19 | 4 | 25% |
| `␣bright` | 1.18 | 35 | 40% |
| `␣crack` | 1.17 | 4 | 50% |
| `␣shining` | 1.17 | 42 | 40% |
| `␣beautifully` | 1.16 | 15 | 40% |
| `␣Where` | 1.14 | 4 | 50% |
| `␣winner` | 1.14 | 3 | 67% |
| `␣guess` | 1.12 | 8 | 38% |
| `␣combo` | 1.09 | 5 | 40% |
| `␣questions` | 1.09 | 14 | 50% |
| `␣chemistry` | 1.09 | 9 | 56% |
| `␣cozy` | 1.08 | 3 | 33% |
| `␣projects` | 1.08 | 3 | 33% |
| `␣satisfying` | 1.07 | 3 | 67% |
| `␣Will` | 1.03 | 3 | 33% |
| `␣Perfect` | 1.00 | 5 | 60% |

### 316 token types seen once or twice

| Token | Mean gain (nats) | Count |
|---|---|---|
| `Spark` | 14.58 | 2 |
| `␣turbo` | 11.49 | 1 |
| `␣Drum` | 7.75 | 1 |
| `💧` | 7.09 | 1 |
| `Fantastic` | 6.42 | 2 |
| `🌾` | 6.40 | 1 |
| `Go` | 6.29 | 2 |
| `💼` | 6.28 | 1 |
| `🔢` | 6.26 | 1 |
| `␣Science` | 6.09 | 1 |
| `Pop` | 5.66 | 1 |
| `%!` | 5.40 | 1 |
| `␣BO` | 5.36 | 1 |
| `🚪` | 5.33 | 1 |
| `␣blast` | 5.21 | 1 |
| `␣Super` | 5.20 | 2 |
| `💨` | 5.19 | 2 |
| `🐕` | 5.03 | 1 |
| `wow` | 5.03 | 1 |
| `Happy` | 4.99 | 1 |
| `␣BAM` | 4.90 | 1 |
| `🌈` | 4.89 | 1 |
| `🎯` | 4.72 | 1 |
| `⚾` | 4.61 | 1 |
| `␣SUPER` | 4.53 | 1 |
| `␣snap` | 4.51 | 2 |
| `🚫` | 4.48 | 1 |
| `📣` | 4.37 | 1 |
| `🎭` | 4.36 | 1 |
| `␣burst` | 4.17 | 2 |
| `🎊` | 4.12 | 2 |
| `She` | 4.04 | 1 |
| `␣Woo` | 3.93 | 1 |
| `␣Chemistry` | 3.90 | 2 |
| `🎈` | 3.89 | 1 |
| `␣kommer` | 3.88 | 1 |
| `␣History` | 3.81 | 1 |
| `🌱` | 3.78 | 1 |
| `␣flyer` | 3.75 | 1 |
| `spark` | 3.74 | 1 |
| `␣nailed` | 3.73 | 1 |
| `␣whip` | 3.57 | 1 |
| `☕` | 3.54 | 1 |
| `💃` | 3.49 | 1 |
| `␣Way` | 3.38 | 1 |
| `🏡` | 3.36 | 1 |
| `␣jaw` | 3.29 | 2 |
| `␣SP` | 3.26 | 2 |
| `⏳` | 3.24 | 1 |
| `OW` | 3.23 | 1 |
| `␣AW` | 3.23 | 1 |
| `␣bursting` | 3.21 | 1 |
| `📢` | 3.21 | 2 |
| `📦` | 3.16 | 1 |
| `—all` | 3.15 | 1 |
| `␣busy` | 3.13 | 1 |
| `␣hop` | 3.12 | 1 |
| `␣READY` | 3.08 | 1 |
| `␣Efficient` | 3.07 | 1 |
| `␣radiant` | 3.07 | 1 |
| `🍎` | 3.04 | 1 |
| `🎞` | 3.01 | 1 |
| `🐹` | 3.01 | 1 |
| `␣logistics` | 2.98 | 1 |
| `🔧` | 2.97 | 1 |
| `🛍` | 2.94 | 2 |
| `🔍` | 2.92 | 2 |
| `li` | 2.89 | 1 |
| `🏅` | 2.88 | 1 |
| `🎰` | 2.88 | 1 |
| `␣HUGE` | 2.86 | 1 |
| `␣woodworking` | 2.84 | 1 |
| `Have` | 2.82 | 1 |
| `␣sparking` | 2.81 | 1 |
| `🎤` | 2.69 | 2 |
| `␣Lightning` | 2.62 | 1 |
| `🔑` | 2.62 | 1 |
| `␣clue` | 2.62 | 1 |
| `␣thrilled` | 2.59 | 1 |
| `␣incr` | 2.56 | 1 |
| `␣YES` | 2.56 | 2 |
| `Hope` | 2.53 | 1 |
| `␣tracking` | 2.51 | 1 |
| `pha` | 2.50 | 1 |
| `␣THREE` | 2.49 | 1 |
| `␣sleek` | 2.44 | 2 |
| `␣energ` | 2.44 | 2 |
| `␣Living` | 2.40 | 1 |
| `Amazing` | 2.38 | 1 |
| `␣thorough` | 2.34 | 1 |
| `🐝` | 2.33 | 1 |
| `␣flatt` | 2.33 | 1 |
| `␣couldn` | 2.33 | 1 |
| `␣Movie` | 2.33 | 1 |
| `😄` | 2.30 | 1 |
| `␣fantast` | 2.25 | 1 |
| `␣correctness` | 2.23 | 1 |
| `␣sparks` | 2.22 | 2 |
| `␣eco` | 2.22 | 1 |
| `␣ts` | 2.19 | 2 |
| `␣fluffy` | 2.17 | 1 |
| `🌻` | 2.17 | 1 |
| `␣preventive` | 2.15 | 1 |
| `␣toda` | 2.15 | 1 |
| `␣revamped` | 2.14 | 1 |
| `super` | 2.14 | 1 |
| `␣luck` | 2.14 | 1 |
| `␣Rock` | 2.10 | 1 |
| `␣Easy` | 2.08 | 2 |
| `🎥` | 2.08 | 1 |
| `␣Nope` | 2.08 | 2 |
| `␣cracking` | 2.08 | 1 |
| `␣COD` | 2.07 | 1 |
| `␣MAG` | 2.07 | 1 |
| `␣bee` | 2.04 | 1 |
| `␣HOW` | 2.04 | 2 |
| `␣Need` | 2.03 | 2 |
| `␣thank` | 2.01 | 1 |
| `␣CALC` | 2.00 | 1 |
| `␣não` | 2.00 | 1 |
| `␣calculates` | 2.00 | 1 |
| `␣Those` | 2.00 | 1 |
| `␣smash` | 1.99 | 1 |
| `␣FAST` | 1.98 | 1 |
| `istent` | 1.96 | 1 |
| `␣worlds` | 1.95 | 1 |
| `␣cracked` | 1.95 | 1 |
| `␣stunning` | 1.93 | 2 |
| `␣VIP` | 1.92 | 1 |
| `🎸` | 1.92 | 2 |
| `␣divine` | 1.91 | 1 |
| `ABS` | 1.91 | 1 |
| `␣wat` | 1.90 | 1 |
| `␣wo` | 1.89 | 1 |
| `aps` | 1.88 | 2 |
| `🛒` | 1.88 | 1 |
| `Super` | 1.87 | 1 |
| `␣interactive` | 1.86 | 1 |
| `perfect` | 1.83 | 1 |
| `␣Governments` | 1.82 | 1 |
| `␣powder` | 1.80 | 1 |
| `␣bringing` | 1.80 | 1 |
| `␣vil` | 1.79 | 1 |
| `␣grand` | 1.79 | 2 |
| `LING` | 1.78 | 1 |
| `␣SIMPLE` | 1.78 | 2 |
| `-notch` | 1.77 | 2 |
| `␣motivation` | 1.76 | 1 |
| `␣Shopping` | 1.73 | 1 |
| `␣Have` | 1.73 | 2 |
| `␣quer` | 1.73 | 1 |
| `␣cruising` | 1.73 | 1 |
| `␣Safe` | 1.72 | 1 |
| `␣bliss` | 1.71 | 2 |
| `␣vivid` | 1.71 | 1 |
| `pic` | 1.71 | 1 |
| `tot` | 1.70 | 1 |
| `🔒` | 1.70 | 1 |
| `␣peek` | 1.69 | 2 |
| `␣Yi` | 1.69 | 1 |
| `Easy` | 1.68 | 1 |
| `🌍` | 1.67 | 2 |
| `Prime` | 1.66 | 2 |
| `␣LET` | 1.66 | 1 |
| `␣'.` | 1.65 | 1 |
| `␣Grab` | 1.64 | 1 |
| `🌳` | 1.64 | 1 |
| `␣fatal` | 1.64 | 1 |
| `␣brill` | 1.64 | 2 |
| `␣World` | 1.63 | 2 |
| `␣heroes` | 1.63 | 1 |
| `␣bunny` | 1.63 | 1 |
| `␣cheating` | 1.63 | 1 |
| `␣hele` | 1.61 | 1 |
| `␣grabs` | 1.61 | 2 |
| `␣pivotal` | 1.58 | 1 |
| `␣Russian` | 1.58 | 1 |
| `␣marvelous` | 1.57 | 2 |
| `␣typed` | 1.56 | 1 |
| `␣filters` | 1.56 | 2 |
| `🐑` | 1.55 | 2 |
| `␣wealth` | 1.55 | 1 |
| `␣YOU` | 1.55 | 2 |
| `␣mucho` | 1.53 | 2 |
| `␣savings` | 1.53 | 1 |
| `␣Many` | 1.52 | 2 |
| `—but` | 1.52 | 1 |
| `␣providing` | 1.51 | 1 |
| `␣interesting` | 1.49 | 1 |
| `what` | 1.49 | 2 |
| `sm` | 1.48 | 1 |
| `␣unity` | 1.48 | 1 |
| `␣cute` | 1.48 | 1 |
| `🎙` | 1.48 | 1 |
| `␣()` | 1.48 | 1 |
| `␣feminine` | 1.44 | 1 |
| `␣explor` | 1.43 | 2 |
| `💐` | 1.42 | 1 |
| `␣nails` | 1.41 | 1 |
| `!).` | 1.41 | 1 |
| `␣gorgeous` | 1.41 | 1 |
| `␣coolest` | 1.41 | 1 |
| `␣pregunta` | 1.40 | 1 |
| `classic` | 1.40 | 1 |
| `␣ultimate` | 1.40 | 1 |
| `␣com` | 1.39 | 1 |
| `␣budding` | 1.39 | 1 |
| `␣Enjoy` | 1.39 | 2 |
| `msgs` | 1.37 | 1 |
| `exc` | 1.36 | 1 |
| `=None` | 1.36 | 1 |
| `␣quir` | 1.35 | 1 |
| `␣powerhouse` | 1.34 | 2 |
| `␣conspiracy` | 1.33 | 1 |
| `Que` | 1.33 | 2 |
| `␣passed` | 1.33 | 1 |
| `␣Lab` | 1.33 | 2 |
| `here` | 1.32 | 1 |
| `␣soak` | 1.31 | 2 |
| `␣gez` | 1.31 | 1 |
| `␣win` | 1.30 | 1 |
| `␣explained` | 1.30 | 1 |
| `␣todos` | 1.30 | 1 |
| `␣skepticism` | 1.29 | 1 |
| `␣frame` | 1.29 | 1 |
| `␣Diversity` | 1.29 | 1 |
| `bye` | 1.29 | 1 |
| `␣neatly` | 1.28 | 2 |
| `Put` | 1.28 | 1 |
| `␣trig` | 1.28 | 1 |
| `␣covers` | 1.27 | 2 |
| `␣uplifting` | 1.26 | 1 |
| `␣cloud` | 1.26 | 1 |
| `␣gave` | 1.25 | 2 |
| `␣onward` | 1.25 | 1 |
| `␣Cheers` | 1.25 | 1 |
| `␣jump` | 1.24 | 1 |
| `␣whatever` | 1.24 | 1 |
| `␣impactful` | 1.23 | 1 |
| `␣loved` | 1.22 | 2 |
| `LET` | 1.22 | 1 |
| `ga` | 1.22 | 2 |
| `🐰` | 1.22 | 1 |
| `␣utterly` | 1.21 | 1 |
| `␣themselves` | 1.20 | 1 |
| `Great` | 1.20 | 1 |
| `␣fusion` | 1.20 | 2 |
| `␣clearing` | 1.20 | 1 |
| `␣basically` | 1.19 | 1 |
| `Appro` | 1.19 | 1 |
| `??` | 1.18 | 1 |
| `␣iterative` | 1.18 | 2 |
| `✈` | 1.18 | 1 |
| `-key` | 1.17 | 1 |
| `␣som` | 1.17 | 1 |
| `␣każdego` | 1.17 | 1 |
| `␣turnout` | 1.17 | 1 |
| `␣BOTH` | 1.17 | 1 |
| `␣encuentra` | 1.17 | 1 |
| `␣summed` | 1.17 | 1 |
| `␣street` | 1.17 | 1 |
| `␣Pretty` | 1.16 | 1 |
| `␣beaut` | 1.16 | 2 |
| `␣ordering` | 1.16 | 1 |
| `␣peł` | 1.15 | 1 |
| `oz` | 1.15 | 1 |
| `␣tons` | 1.15 | 1 |
| `␣spirited` | 1.14 | 1 |
| `␣struck` | 1.14 | 1 |
| `␣massive` | 1.14 | 2 |
| `␣Automatically` | 1.13 | 1 |
| `wró` | 1.12 | 1 |
| `␣glorious` | 1.11 | 1 |
| `␣questioning` | 1.11 | 1 |
| `␣difíc` | 1.11 | 1 |
| `␣Big` | 1.11 | 2 |
| `␣bo` | 1.11 | 1 |
| `yet` | 1.09 | 1 |
| `␣literal` | 1.09 | 1 |
| `␣incorporating` | 1.09 | 1 |
| `␣quirky` | 1.09 | 2 |
| `␣Dependencies` | 1.09 | 1 |
| `␣lights` | 1.08 | 1 |
| `␣More` | 1.08 | 1 |
| `␣trivial` | 1.08 | 1 |
| `*(` | 1.07 | 1 |
| `␣Logistics` | 1.07 | 1 |
| `💦` | 1.07 | 1 |
| `🥪` | 1.07 | 2 |
| `␣probabilities` | 1.06 | 2 |
| `␣Flutter` | 1.06 | 2 |
| `␣African` | 1.05 | 1 |
| `␣frustrated` | 1.05 | 1 |
| `![` | 1.05 | 1 |
| `␣clues` | 1.05 | 1 |
| `␣whispers` | 1.04 | 1 |
| `␣tej` | 1.03 | 1 |
| `📐` | 1.03 | 1 |
| `imid` | 1.03 | 1 |
| `␣Fix` | 1.03 | 1 |
| `␣puzzles` | 1.03 | 2 |
| `␣combos` | 1.03 | 2 |
| `␣spice` | 1.03 | 1 |
| `␣dripping` | 1.03 | 1 |
| `␣consciousness` | 1.03 | 1 |
| `će` | 1.02 | 1 |
| `␣esta` | 1.02 | 1 |
| `␣sauce` | 1.02 | 1 |
| `␣focusing` | 1.02 | 1 |
| `␣slo` | 1.02 | 2 |
| `␣affairs` | 1.01 | 1 |
| `␣cał` | 1.01 | 1 |
| `␣unstoppable` | 1.01 | 1 |
| `␣grew` | 1.01 | 1 |
| `)"\n` | 1.00 | 2 |
| `␣mattered` | 1.00 | 1 |
